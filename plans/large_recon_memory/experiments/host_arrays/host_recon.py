"""Run ``recon`` with the reconstruction and the Hessian diagonal in host memory.

    with arrays_in_host_memory(model):
        recon, recon_dict = model.recon(sinogram, weights=weights)

The sinogram arrays stay on the GPUs.  The updates are those of ``recon``, in the same order, so the same random seed gives
the same image up to rounding.  This is a prototype outside the package.  See host_recon.md.

**How one subset is updated.**  The pixels of the subset are divided into batches, and only one batch of cylinders is on the
GPUs at a time.

1. For each batch, the GPUs back project the weighted error sinogram.  At the same time, CPU threads copy the cylinders of
   the batch, their neighbors, and the Hessian to the GPUs.  The GPUs then compute the gradient and the prior terms.
2. In cone beam, ``recon`` adds a value c_k to the direction in slice k.  This value depends on all pixels of the subset, so
   the direction is kept as two arrays, d = d0 + c u, until step 1 is done for all batches.
3. For each batch, the GPUs compute d and add its projection to one sinogram.
4. The line search gives the step size.  The GPUs update the error sinogram, and CPU threads add the step to the
   reconstruction in host memory while the GPUs already back project for the next subset.
"""
import collections
import contextlib
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from mbirtorch import _memory_estimate, _sharding, tomography_utils, vcd_utils
from mbirtorch import qggmrf as _qggmrf
from mbirtorch.projectors import maybe_compile
from mbirtorch.tomography_model import _F32_EPS, _forward_lin_quad_const, _forward_lin_quad_weighted

import host_rows

SMALLEST_BATCH = 8192           # smallest number of pixels in a batch
BATCHES_KEPT_ON_GPU = 2         # a subset with more batches keeps d0 and u in host memory
VIEW_BLOCK_BYTES = 2 ** 29      # size of the blocks of views in which a sinogram is read and filtered
VIEWS_KEPT = 1 / 8              # part of the views for which ``TwoSinogramUpdater`` keeps the projection of the direction
RATIO_UPDATE = 0.1              # weight of the newest subset in the running mean of the ratio of all views to the kept views
VIEW_GROUPS = 4                 # the kept views of a device are this many groups of consecutive views


@contextlib.contextmanager
def arrays_in_host_memory(model, gpu_reads=False, two_sinograms=False):
    """Run the reconstructions of ``model`` inside the block with the reconstruction and the Hessian in host memory.

    Args:
        model: The model.  The caller must choose its devices before with ``model.configure_devices``.
        gpu_reads (bool): If True, the pages of the two arrays are locked during the iterations, and the GPUs read the
            cylinders themselves.  If False, CPU threads collect the cylinders for the GPUs.
        two_sinograms (bool): If True, the GPUs hold only the error sinogram and the weights as whole sinograms.  The step size
            is then an accurate estimate instead of the exact value.  See ``TwoSinogramUpdater``.
    """
    original, threads = type(model), torch.get_num_threads()
    model.refresh_device_bindings()      # this gives the model the range of views and of slices of each device
    torch.set_num_threads(max(1, host_rows.available_cpus() // model.sino_placement.n_devices))
    model.__class__ = type('HostArrays' + original.__name__, (HostArrays, original),
                           {'gpu_reads': gpu_reads, 'updater_class': TwoSinogramUpdater if two_sinograms else SubsetUpdater})
    try:
        yield model
    finally:
        model.release_copiers()
        model.__class__ = original
        torch.set_num_threads(threads)


def subset_terms(center, row_next, row_previous, col_next, col_previous, left, right, forward_grad, forward_hess,
                 pixel_edges, slice_edges, valid, qggmrf_params):
    """Compute the direction of a batch of pixels and the sums that the line search needs.

    The arithmetic of the prior is that of ``qggmrf.qggmrf_terms_at_indices``.  Here the rows of the pixels and of their
    neighbors are separate arguments, because they come from host memory.  ``pixel_edges`` and ``slice_edges`` hold the sum of
    the weights of the missing neighbors of each pixel and of each slice.  ``valid`` is 0 for a pixel that does not count.

    Returns:
        d0 and u, where the direction is d = d0 + c u with one value c for each slice; a table of sums over the pixels for
        each slice; and the sums for each pair of slices, in the form of ``qggmrf.qggmrf_slice_pair_sum``.
    """
    b = qggmrf_params[0]
    delta = torch.cat((center[:, :1] - left, center[:, 1:] - center[:, :-1], right - center[:, -1:]), dim=1)
    b_tilde_2 = _qggmrf.get_2_b_tilde(delta, 1.0, qggmrf_params)
    b_tilde_2_delta = b_tilde_2 * delta
    grad = -b[4] * b_tilde_2_delta[:, 1:] + b[5] * b_tilde_2_delta[:, :-1]
    hess = b[4] * b_tilde_2[:, 1:] + b[5] * b_tilde_2[:, :-1]
    slice_b_tilde_2 = b_tilde_2[:, 1:-1]
    for neighbor, b_value in ((row_next, b[0]), (row_previous, b[1]), (col_next, b[2]), (col_previous, b[3])):
        delta = center - neighbor
        b_tilde_2 = _qggmrf.get_2_b_tilde(delta, b_value, qggmrf_params)
        grad = grad + b_tilde_2 * delta
        hess = hess + b_tilde_2
    g = forward_grad + grad
    u = 1.0 / (forward_hess + hess)
    d0 = -g * u
    # A missing neighbor at an edge of the volume adds to the Hessian but not to the exact quadratic term.
    inner_hess = hess - _qggmrf.get_2_b_tilde(torch.zeros_like(valid[:1]), 1.0, qggmrf_params) * (
        pixel_edges + slice_edges)

    def total(values):
        return torch.sum(values * valid, dim=0, dtype=torch.float64)
    sums = torch.stack((total(u), total(u * g), total(grad * d0), total(grad * u), total(inner_hess * d0 * d0),
                        total(inner_hess * d0 * u), total(inner_hess * u * u), total(forward_grad * d0),
                        total(forward_grad * u)))
    w = (b[4] + b[5]) * slice_b_tilde_2 * u[:, :-1] * u[:, 1:]
    slice_sums = torch.stack((total(w * g[:, :-1] * g[:, 1:]), total(w * g[:, :-1]), total(w * g[:, 1:]), total(w)))
    return d0, u, sums, slice_sums


def pair_sums(x_difference, d0_first, u_first, d0_second, u_second, b_value, qggmrf_params):
    """Return, for each slice, the coefficients of 1, c, and c^2 in the sum of b 2b~ d_s d_r over pairs of pixels."""
    b_tilde_2 = _qggmrf.get_2_b_tilde(x_difference, b_value, qggmrf_params)

    def total(values):
        return torch.sum(b_tilde_2 * values, dim=0, dtype=torch.float64)
    return torch.stack((total(d0_first * d0_second), total(d0_first * u_second + u_first * d0_second),
                        total(u_first * u_second)))


class HostArrays:
    """Methods that replace those of a model of mbirtorch.  ``arrays_in_host_memory`` adds them to the model."""

    # ── copies between the host and the devices ───────────────────────────────────────────────────────────────────────
    @property
    def copiers(self):
        """One RowCopier and one CPU thread for each device.  The thread runs the copies in the order of their calls."""
        if getattr(self, '_copiers', None) is None:
            bands = [stop - start for _, (start, stop) in self.recon_placement.shard_ranges()]
            self._copiers = [host_rows.RowCopier(device, band + 2)
                             for device, band in zip(self.sino_placement.devices, bands)]
            self._copy_threads = [ThreadPoolExecutor(1) for _ in bands]
        return self._copiers

    def release_copiers(self):
        """Free the pinned memory and end the CPU threads."""
        if getattr(self, '_copiers', None) is not None:
            for copier, thread in zip(self._copiers, self._copy_threads):
                thread.shutdown()
                copier.close()
            self._copiers = self._copy_threads = None

    def _submit(self, function):
        """Start ``function(i)`` on the CPU thread of every device, and return the futures."""
        self.copiers
        return [thread.submit(function, i) for i, thread in enumerate(self._copy_threads)]

    def _on_devices(self, function):
        """Run ``function(i, device)`` for every device, and return the results."""
        return _sharding.run_per_device(self.sino_placement.devices, function, executor=self._per_device_pool)

    def _bands(self):
        """Return the range of slices of each device."""
        return [band for _, band in self.recon_placement.shard_ranges()]

    def _event(self, device):
        """Return an event at the end of the work that the device has been given so far."""
        return torch.cuda.current_stream(device).record_event() if device.type == 'cuda' else None

    def _after_copies(self, futures):
        """Wait until the copies have been given to the devices, and make the devices wait for their end."""
        for future, copier in zip(futures, self.copiers):
            future.result()
            if copier.on_gpu:
                torch.cuda.current_stream(copier.device).wait_stream(copier.stream)

    def _batch_pixels(self):
        """Return the largest number of pixels in a batch: the size of the smallest subsets."""
        return max(SMALLEST_BATCH, math.ceil(self.full_index_count() / max(self.get_params('granularity'))))

    def _batches(self, num_pixels):
        size = self._batch_pixels()
        return [slice(start, min(start + size, num_pixels)) for start in range(0, num_pixels, size)]

    def _view_blocks(self, i):
        """Yield pairs of slices for device i: a block of views in the whole scan, and the same block on the device."""
        _, num_rows, num_channels = self.get_params('sinogram_shape')
        size = max(1, VIEW_BLOCK_BYTES // (4 * num_rows * num_channels))
        first, last = self.sino_placement.shard_ranges()[i][1]
        for start in range(first, last, size):
            stop = min(start + size, last)
            yield slice(start, stop), slice(start - first, stop - first)

    @staticmethod
    def _read_views(array, views, device):
        return torch.from_numpy(np.ascontiguousarray(array[views], dtype=np.float32)).to(device)

    def _empty_sinogram(self, order):
        """Return a sinogram on the devices in the order of the kernels, or in the usual order if ``order`` is None."""
        _, num_rows, num_channels = self.get_params('sinogram_shape')

        def worker(i, device):
            first, last = self.sino_placement.shard_ranges()[i][1]
            if order is None:
                return torch.zeros((last - first, num_rows, num_channels), device=device)
            return order.zeros(last - first, device)
        return _sharding.Shards(self._on_devices(worker), self.sino_placement)

    @staticmethod
    def _usual(stored, order):
        return stored if order is None else order.usual_view(stored)

    def _sinogram_to_devices(self, array, order):
        """Copy a host sinogram to the devices, one block of views at a time."""
        sinogram = self._empty_sinogram(order)

        def worker(i, device):
            for views, block in self._view_blocks(i):
                self._usual(sinogram.tensors[i], order)[block] = self._read_views(array, views, device)
        self._on_devices(worker)
        return sinogram

    # ── replaced methods of the model ─────────────────────────────────────────────────────────────────────────────────
    def _apply_device_policy(self, workload='recon', **call_arrays):
        """Do nothing, because the user has chosen the devices and the package's memory estimate does not apply here."""

    def _shard_sinogram(self, sinogram):
        """Leave an array in host memory where it is.  The methods below read it in blocks of views."""
        return sinogram if isinstance(sinogram, np.ndarray) else super()._shard_sinogram(sinogram)

    def initialize_recon(self, *args, **kwargs):
        """Keep the partitions in host memory, because the loop needs the pixel indices there."""
        result = list(super().initialize_recon(*args, **kwargs))
        result[3] = [partition.cpu() for partition in result[3]]
        return tuple(result)

    def _gather_recon(self, recon):
        """Return the reconstruction without a copy, because it is in host memory."""
        return recon.numpy() if torch.is_tensor(recon) and recon.device.type == 'cpu' else super()._gather_recon(recon)

    def sparse_forward_project(self, voxel_values, pixel_indices, kernel_order=None, accumulate_into=None, add_to=None):
        """Project voxel cylinders, and add the result to the sinogram ``accumulate_into`` if it is given.

        ``add_to`` gives a part of the views instead of a whole sinogram, as in ``_add_projection``.
        """
        if accumulate_into is not None:
            add_to = [[(0, tensor)] for tensor in accumulate_into.tensors]
        if add_to is None:
            return super().sparse_forward_project(voxel_values, pixel_indices, kernel_order=kernel_order)
        self._add_projection(voxel_values.tensors, pixel_indices, kernel_order, add_to)
        return accumulate_into

    def _add_projection(self, shards, pixel_indices, kernel_order, targets):
        """Add the projection of voxel cylinders to parts of a sinogram.

        ``targets`` has a list for each device.  Each entry holds the first view of a block, counted from the first view of the
        device, and the tensor of this block.
        """
        projectors = self.projector_functions
        size = self._forward_pixel_batch()
        batches = [(start, min(start + size, len(pixel_indices))) for start in range(0, len(pixel_indices), size)]

        def worker(i, device):
            first_view = self.sino_placement.shard_ranges()[i][1][0]
            indices = pixel_indices.to(device)

            def transfer(k):
                return _sharding.transfer_cylinder_batch_async(shards, *batches[k], device, self.dev2dev_safe)
            ahead = transfer(0)
            for k, (start, stop) in enumerate(batches):
                cylinders, ready = ahead
                ahead = transfer(k + 1) if k + 1 < len(batches) else None
                _sharding.wait_for_cylinder_batch(device, ready)
                for view, target in targets[i]:
                    views = (first_view + view, first_view + view + len(target))
                    projectors.sparse_forward_project_view_range(
                        cylinders, indices[start:stop], views, dev_index=i, accumulate_into=target,
                        kernel_order=kernel_order)
        _sharding.open_copy_streams(self.sino_placement.devices)
        try:
            self._on_devices(worker)
        finally:
            _sharding.close_copy_streams(self.sino_placement.devices)

    def sparse_back_project(self, sinogram, pixel_indices, coeff_power=1, kernel_order=None, weights=None, blocks=None,
                            work=None):
        """Back project a sinogram.  If ``blocks`` is given, multiply the sinogram by the weights one block at a time.

        ``blocks`` lists the blocks of views of each device, and ``work`` has an array for the largest block of each device.
        """
        if blocks is None:
            return super().sparse_back_project(sinogram, pixel_indices, coeff_power=coeff_power, kernel_order=kernel_order)
        projectors, bands = self.projector_functions, self._bands()
        by_rows = self.rows_track_slices and kernel_order is None      # the caller selects the detector rows of a band

        def worker(i, device):
            first_view = self.sino_placement.shard_ranges()[i][1][0]
            indices, parts = pixel_indices.to(device), [None] * len(bands)
            for start, stop in blocks[i]:
                values = sinogram.tensors[i][start:stop]
                if weights is not None:
                    values = torch.mul(weights.tensors[i][start:stop], values, out=work.tensors[i][:stop - start])
                for k, (low, high) in enumerate(bands):
                    band = {} if by_rows else {'slice_start': low, 'band_slices': high - low}
                    part = projectors.sparse_back_project_view_range(
                        values[:, low:high] if by_rows else values, indices, (first_view + start, first_view + stop),
                        coeff_power=coeff_power, dev_index=i, kernel_order=kernel_order, **band)
                    parts[k] = part if parts[k] is None else parts[k].add_(part)
            return parts
        parts = self._on_devices(worker)
        return _sharding.Shards([_sharding.sum_band_to_owner([part[k] for part in parts], device, self.dev2dev_safe)
                                 for k, device in enumerate(self.sino_placement.devices)], self.recon_placement)

    def _apply_direct_recon_filter(self, sinogram, filter_name, filter_scale, output_sharded=False, row_weight=None,
                                   post_weight=None, filter_factor=None):
        """Filter a host sinogram one block of views at a time.  The result is on the devices, in the order of the kernels."""
        num_views, _, num_channels = self.get_params('sinogram_shape')
        recon_filter = tomography_utils.generate_direct_recon_filter(num_channels, filter_name=filter_name)
        if filter_factor is not None:
            recon_filter = recon_filter * np.asarray(filter_factor, dtype=np.float32)
        recon_filter = recon_filter * np.float32(filter_scale * (np.pi / num_views))
        order = self.projector_functions.kernel_order()
        filtered = self._empty_sinogram(order)

        def worker(i, device):
            on_device = [None if a is None else a.to(device) for a in (row_weight, post_weight)]
            filter_values = torch.as_tensor(recon_filter, device=device)
            for views, block in self._view_blocks(i):
                values = tomography_utils.apply_row_filter(self._read_views(sinogram, views, device), filter_values,
                                                           row_weight=on_device[0])
                if post_weight is not None:
                    values *= on_device[1]
                self._usual(filtered.tensors[i], order)[block] = values
        self._on_devices(worker)
        return filtered

    def _back_project_to_host(self, sinogram, coeff_power=1, slice_weights=None):
        """Back project a sinogram on the devices, one batch of pixels at a time, and return a volume in host memory."""
        num_rows, num_cols, num_slices = self.get_params('recon_shape')
        volume = host_rows.host_zeros((num_rows * num_cols, num_slices))
        indices = torch.as_tensor(np.asarray(self._full_indices()), dtype=torch.int64)
        order, bands, copies = self.projector_functions.kernel_order(), self._bands(), []
        for batch in self._batches(len(indices)):
            rows = indices[batch]
            cylinders = self.sparse_back_project(sinogram, rows.to(self.torch_device), coeff_power=coeff_power,
                                                 kernel_order=order)
            if slice_weights is not None:
                for values, (start, stop) in zip(cylinders.tensors, bands):
                    values *= torch.as_tensor(slice_weights[start:stop], device=values.device)
            finished = [self._event(values.device) for values in cylinders.tensors]

            def store(i, rows=rows, cylinders=cylinders, finished=finished):
                self.copiers[i].wait_for(finished[i])
                self.copiers[i].download(cylinders.tensors[i], volume[:, bands[i][0]:bands[i][1]], rows)
            self._after_copies(copies)           # at most two batches are on the devices
            copies = self._submit(store)
        self._after_copies(copies)
        return volume

    def recon_direct(self, sinogram, filter_name='ramp', output_sharded=False):
        """Compute the direct reconstruction in host memory, with the shape (pixels, slices)."""
        filtered = self.direct_filter(sinogram, filter_name=filter_name, output_sharded=True)
        slice_weights = None
        if hasattr(self, '_helical_z_weight_row') and np.ptp(np.asarray(self.get_params('view_params_array'))[:, 1]) > 0:
            slice_weights = self._helical_z_weight_row(sinogram).astype(np.float32)
        return self._back_project_to_host(filtered, slice_weights=slice_weights)

    def compute_hessian_diagonal(self, weights=None, output_sharded=False, indices=None):
        """Compute the Hessian diagonal in host memory, with the shape (pixels, slices)."""
        return self._back_project_to_host(weights, coeff_power=2)

    def _initial_error_state(self, sinogram, recon, weights, scale_recon):
        """Return the error sinogram on the devices.  If ``scale_recon`` is True, first scale ``recon`` to fit the sinogram."""
        order, bands = self.projector_functions.kernel_order(), self._bands()
        indices = torch.as_tensor(np.asarray(self._full_indices()), dtype=torch.int64)
        error = self._empty_sinogram(order)
        buffers = [torch.empty((self._batch_pixels(), stop - start), device=device)
                   for device, (start, stop) in zip(self.sino_placement.devices, bands)]
        for batch in self._batches(len(indices)):
            rows, finished = indices[batch], [self._event(buffer.device) for buffer in buffers]

            def load(i):
                self.copiers[i].wait_for(finished[i])
                self.copiers[i].upload(recon[:, bands[i][0]:bands[i][1]], rows, buffers[i])
            self._after_copies(self._submit(load))
            cylinders = _sharding.Shards([buffer[:len(rows)] for buffer in buffers], self.recon_placement)
            self.sparse_forward_project(cylinders, rows.to(self.torch_device), kernel_order=order, accumulate_into=error)

        def dots(i, device):
            square = product = 0.0
            for views, block in self._view_blocks(i):
                projection = self._usual(error.tensors[i], order)[block]
                w = None if weights is None else self._usual(weights.tensors[i], order)[block]
                square += float(_memory_estimate.weighted_square_sum(projection, w))
                product += float(_memory_estimate.weighted_dot(projection, self._read_views(sinogram, views, device), w))
            return square, product
        alpha = 1.0
        if scale_recon:
            sums = self._on_devices(dots)
            square = sum(a for a, _ in sums)
            alpha = sum(b for _, b in sums) / square if square > 0 else 1.0
            for future in self._submit(lambda i: self.copiers[i].scale_rows(
                    recon[:, bands[i][0]:bands[i][1]], indices, alpha)):
                future.result()

        def subtract(i, device):
            for views, block in self._view_blocks(i):
                self._usual(error.tensors[i], order)[block] = self._usual(error.tensors[i], order)[block].mul_(
                    -alpha).add_(self._read_views(sinogram, views, device))
        self._on_devices(subtract)
        return error

    def _iteration_stats(self, error_sinogram, recon, sigma_y, weights, constant_weights, total_sino_size):
        """Return the forward model loss, the L1 norm of the reconstruction, and the RMSE of the error sinogram."""
        order, bands = self.projector_functions.kernel_order(), self._bands()

        def worker(i, device):
            error = self._usual(error_sinogram.tensors[i], order)
            square = float(_memory_estimate.weighted_square_sum(error))
            if weights is None:
                return square, float(error.numel()), square
            w = self._usual(weights.tensors[i], order)
            return float(_memory_estimate.weighted_square_sum(error, w)), float(torch.sum(w)), square
        weighted, weight_sum, square = (sum(values) for values in zip(*self._on_devices(worker)))
        indices = torch.as_tensor(np.asarray(self._full_indices()), dtype=torch.int64)
        norms = self._submit(lambda i: self.copiers[i].sum_of_magnitudes(recon[:, bands[i][0]:bands[i][1]], indices))
        return ((weighted / weight_sum) ** 0.5 / sigma_y, sum(norm.result() for norm in norms),
                (square / total_sino_size) ** 0.5)

    def _vcd_recon(self, sinogram, partitions, partition_sequence, stop_threshold_change_pct, weights=None, init_recon=None,
                   first_iteration=0, rng=None):
        """Run the iterations of ``recon``.  The arguments and results are those of the package's method."""
        if self.get_params('positivity_flag'):
            raise NotImplementedError('This prototype does not support positivity_flag.')
        recon_shape, sinogram_shape, sigma_y = self.get_params(['recon_shape', 'sinogram_shape', 'sigma_y'])
        order = self.projector_functions.kernel_order()
        scale_recon = init_recon is None
        if scale_recon:
            recon = self.recon_direct(sinogram)
        else:
            recon = torch.from_numpy(np.array(init_recon, dtype=np.float32)).reshape(-1, recon_shape[2])
        weights = None if weights is None else self._sinogram_to_devices(weights, order)
        error = self._initial_error_state(sinogram, recon, weights, scale_recon)
        if weights is None:
            ones = self._empty_sinogram(order)
            for tensor in ones.tensors:
                self._usual(tensor, order).fill_(1.0)      # the rows that the order of the kernels adds stay zero
            hessian = self.compute_hessian_diagonal(ones)
            del ones
        else:
            hessian = self.compute_hessian_diagonal(weights)

        num_iterations = partition_sequence.size
        fm_rmse, nmae, alphas = np.zeros(num_iterations), np.zeros(num_iterations), np.zeros(num_iterations)
        norm_per_slice = np.zeros((num_iterations, recon_shape[2]))
        pair_lists, draw = {}, np.random if rng is None else rng
        self.stage_seconds = []          # seconds of each stage of the updates, for each iteration
        if not self.sino_placement.is_trivial:
            self._per_device_pool = _sharding.device_pool(self.sino_placement.n_devices)
        updater = None
        try:
            largest = max(partitions[k].shape[1] for k in partition_sequence)
            updater = self.updater_class(self, recon, hessian, error, weights, largest)
            for iteration in range(num_iterations):
                number = partition_sequence[iteration]
                partition = partitions[number]
                if number not in pair_lists:
                    pair_lists[number] = vcd_utils.gen_neighbor_pair_lists(partition, recon_shape)
                change = 0.0
                for index in draw.permutation(partition.shape[0]):
                    alpha, l1, squares = updater.update(partition[index], [
                        pairs[index][:counts[index]] for pairs, counts in pair_lists[number]])
                    change += l1
                    alphas[iteration] += alpha / partition.shape[0]
                    norm_per_slice[iteration] += squares
                updater.finish()
                self.stage_seconds.append(updater.timer.seconds())
                self.step_errors = getattr(updater, 'step_errors', None)
                fm_rmse[iteration], recon_l1, _ = self._iteration_stats(
                    error, recon, sigma_y, weights, weights is None, float(math.prod(sinogram_shape)))
                nmae[iteration] = change / recon_l1 if recon_l1 > 0 else 0.0
                norm_per_slice[iteration] = np.sqrt(norm_per_slice[iteration])
                if nmae[iteration] < stop_threshold_change_pct / 100:
                    break
        finally:
            if updater is not None:
                updater.close()
            if self._per_device_pool is not None:
                self._per_device_pool.shutdown(wait=True)
                self._per_device_pool = None
        done = iteration + 1
        return recon.reshape(tuple(recon_shape)), (fm_rmse[:done], np.zeros(done), nmae[:done], alphas[:done],
                                                   norm_per_slice[:done])


class StageTimer:
    """Record how long the first device works on each stage of the updates, and how long it waits.

    A mark is an event in the stream of the device.  The time between two marks belongs to the stage of the second mark.
    """

    def __init__(self, device):
        self.device, self.marks = device, []

    def mark(self, stage):
        """Record the end of a stage."""
        if self.device.type == 'cuda':
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
        else:
            event = time.perf_counter()
        self.marks.append((stage, event))

    def seconds(self):
        """Return the seconds of each stage since the last call."""
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        totals = collections.Counter()
        for (_, start), (stage, end) in zip(self.marks, self.marks[1:]):
            totals[stage] += start.elapsed_time(end) / 1000 if self.device.type == 'cuda' else end - start
        self.marks = []      # the time until the next mark, such as the computation of the error, does not count
        return dict(totals)


class SubsetUpdater:
    """Update the reconstruction in host memory and the error sinogram on the devices for one subset at a time.

    Args:
        model: The model with the methods of ``HostArrays``.
        recon, hessian (tensor): Host arrays with the shape (pixels, slices).
        error, weights (Shards): Sinograms on the devices, in the order of the kernels.  ``weights`` can be None.
        largest_subset (int): The largest number of pixels in a subset.
    """

    def __init__(self, model, recon, hessian, error, weights, largest_subset):
        self.model, self.recon, self.hessian, self.error, self.weights = model, recon, hessian, error, weights
        self.order, self.bands = model.projector_functions.kernel_order(), model._bands()
        self.devices = model.sino_placement.devices
        self.recon_shape = model.get_params('recon_shape')
        num_slices = self.recon_shape[2]
        constants = [model._loss_constants(device) for device in self.devices]
        self.fm_constant = [fm for fm, _ in constants]
        self.params = [params for _, params in constants]
        self.b = self.params[0][0]
        self.max_alpha = model.get_params('max_alpha')
        damping = model._dc_damping_slice_profile() if hasattr(model, '_dc_damping_slice_profile') else None
        self.damping = None if damping is None else damping[0]

        def per_device(function):
            return [maybe_compile(function, model.compile_enabled, instance_key=i) for i in range(len(self.devices))]
        self.subset_terms = per_device(subset_terms)
        self.line_sums = per_device(_forward_lin_quad_const if weights is None else _forward_lin_quad_weighted)

        # The range of slices that each device reads includes one slice of each neighboring band.
        self.wide_bands = [(max(start - 1, 0), min(stop + 1, num_slices)) for start, stop in self.bands]
        batch = min(model._batch_pixels(), largest_subset)
        self.rows = [torch.empty((5 * batch, stop - start), device=device)
                     for device, (start, stop) in zip(self.devices, self.wide_bands)]
        self.hessian_rows = [torch.empty((batch, stop - start), device=device)
                             for device, (start, stop) in zip(self.devices, self.bands)]
        self.rows_used = [None] * len(self.devices)      # event after which the two buffers can be overwritten
        self.work = self._work_arrays()
        # These host arrays hold the direction of a subset.  Linux assigns their memory when it is first written.
        self.stored_d, self.stored_u = (host_rows.host_zeros((largest_subset, num_slices)) for _ in range(2))
        # If the GPUs read the cylinders themselves, these tensors give each GPU the two host arrays.
        self.locked = [host_rows.PageLockedArray(array, self.devices[0]) for array in (recon, hessian) if model.gpu_reads]
        self.on_device = [[array.on(device) for array in self.locked] for device in self.devices]
        self.updates = []
        self.timer = StageTimer(self.devices[0])

    def _work_arrays(self):
        """Return a sinogram for the weighted error in the first step and the projection of the direction in the third."""
        return self.model._empty_sinogram(self.order)

    def finish(self):
        """Wait until the reconstruction in host memory holds all updates."""
        for update in self.updates:
            update.result()
        self.updates = []

    def close(self):
        """Wait until all copies are done, and release the pages of the host arrays."""
        self.finish()
        for device in self.devices:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
        self.on_device = []
        for array in self.locked:
            array.release()
        self.locked = []

    def _load(self, pixels):
        """Start to copy the cylinders of a batch, their neighbors, and the Hessian to the devices."""
        num_rows, num_cols = self.recon_shape[:2]
        previous, used = self.updates, list(self.rows_used)

        def load(i):
            # The neighbors of a cylinder can belong to the previous subset, and the end slices to another device.
            for update in previous:
                update.result()
            row, col = pixels // num_cols, pixels % num_cols
            rows = torch.cat((pixels, (row + 1).clamp(max=num_rows - 1) * num_cols + col,
                              (row - 1).clamp(min=0) * num_cols + col, row * num_cols + (col + 1).clamp(max=num_cols - 1),
                              row * num_cols + (col - 1).clamp(min=0)))
            copier, (start, stop), (first, last) = self.model.copiers[i], self.wide_bands[i], self.bands[i]
            copier.wait_for(used[i])
            copy, arrays = copier.upload, (self.recon, self.hessian)
            if self.locked:
                copy, arrays = copier.read_rows, self.on_device[i]
            copy(arrays[0][:, start:stop], rows, self.rows[i])
            copy(arrays[1][:, first:last], pixels, self.hessian_rows[i])
        return self.model._submit(load)

    def _batch_terms(self, i, device, back_projection, pixels, pairs, before):
        """Compute d0, u, and the sums of one batch on one device.

        ``pairs`` holds, for the neighbors in the next row and in the next column, the positions of the two pixels of each
        pair in the array that starts with the rows of ``before``, the last rows of d0 and u of the previous batch.
        """
        count, (start, stop), wide = len(pixels), self.bands[i], self.wide_bands[i]
        rows = self.rows[i][:5 * count].view(5, count, -1)
        band = slice(start - wide[0], stop - wide[0])
        center, neighbors = rows[0][:, band], [rows[k][:, band] for k in range(1, 5)]
        left = rows[0][:, :1] if start > wide[0] else center[:, :1]
        right = rows[0][:, -1:] if stop < wide[1] else center[:, -1:]
        forward_grad = back_projection.mul_(-self.fm_constant[i])
        pixel_edges, slice_edges = self._edge_weights(i, pixels.to(device))
        u = torch.empty_like(forward_grad)
        sums, slice_sums = 0, 0
        # The temporary arrays of one chunk use a limited number of bytes.  The last chunk is padded, so that every chunk has
        # the same shape, and torch compiles the function once.
        chunk = min(count, max(1, _memory_estimate.PRIOR_CHUNK_BYTES // (
            4 * max(1, stop - start) * _memory_estimate.PRIOR_PASS_CYLINDERS_EAGER)))
        for first in range(0, count, chunk):
            last = min(first + chunk, count)
            inputs = [center, *neighbors, left, right, forward_grad, self.hessian_rows[i][:count], pixel_edges]
            inputs = [values[first:last] for values in inputs]
            valid = torch.ones((chunk, 1), device=device)
            if last - first < chunk:
                inputs = [torch.cat((a, a[-1:].expand(chunk - (last - first), -1))) for a in inputs]
                valid[last - first:] = 0
            inputs[8] = inputs[8] * self.fm_constant[i]
            d0, u_chunk, chunk_sums, chunk_slice_sums = self.subset_terms[i](*inputs, slice_edges, valid, self.params[i])
            forward_grad[first:last], u[first:last] = d0[:last - first], u_chunk[:last - first]
            sums, slice_sums = sums + chunk_sums, slice_sums + chunk_slice_sums
        d0 = forward_grad
        pair_total = self._pair_terms(i, center, neighbors, d0, u, pairs, before)
        boundary = None
        if stop < wide[1]:
            boundary = (center[:, -1] - right[:, 0], d0[:, -1].clone(), u[:, -1].clone())
        self.rows_used[i] = self.model._event(device)
        return d0, u, [sums, slice_sums, pair_total], boundary

    def _edge_weights(self, i, pixels):
        """Return the weights of the missing neighbors of each pixel and each slice, as in ``qggmrf.qggmrf_edge_term``."""
        num_rows, num_cols, num_slices = self.recon_shape
        row, col, b, (start, stop) = pixels // num_cols, pixels % num_cols, self.b, self.bands[i]
        weight = (b[0] * (row == num_rows - 1).float() + b[1] * (row == 0).float()
                  + b[2] * (col == num_cols - 1).float() + b[3] * (col == 0).float())
        slices = torch.arange(start, stop, device=pixels.device)
        return weight[:, None], b[5] * (slices == 0).float() + b[4] * (slices == num_slices - 1).float()

    def _pair_terms(self, i, center, neighbors, d0, u, pairs, before):
        """Return the sums of ``pair_sums`` over the pairs whose second pixel is in this batch."""
        total = torch.zeros((3, d0.shape[1]), dtype=torch.float64, device=d0.device)
        offset = 0
        if before is not None and before[0].shape[0] > 0:
            offset = before[0].shape[0]
            d0, u = torch.cat((before[0], d0)), torch.cat((before[1], u))
        chunk = max(1, _memory_estimate.PRIOR_CHUNK_BYTES // (
            4 * max(1, d0.shape[1]) * _memory_estimate.QGGMRF_CYLINDERS_EAGER))
        # The first pixel of a pair is the neighbor of the second pixel in the previous row or in the previous column.
        for (first, second), neighbor, b_value in zip(pairs, (neighbors[1], neighbors[3]),
                                                      (self.b[0] + self.b[1], self.b[2] + self.b[3])):
            for start in range(0, len(first), chunk):
                s, r = (positions[start:start + chunk].to(d0.device) for positions in (first, second))
                total += pair_sums(neighbor[r - offset] - center[r - offset], d0[s], u[s], d0[r], u[r], b_value,
                                   self.params[i])
        return total

    def _boundary_terms(self, results):
        """Return, for each device but the last, the sums over the pairs of slices that belong to two devices."""
        sums = []
        for i, (_, _, _, boundary) in enumerate(results):
            if boundary is None:
                sums.append(None)
                continue
            difference, d0, u = boundary
            d0_next, u_next = (results[i + 1][k][:, 0].contiguous().to(d0.device) for k in (0, 1))
            weight = _qggmrf.get_2_b_tilde(difference, self.b[4] + self.b[5], self.params[i])
            sums.append(torch.stack([torch.sum(weight * a * b, dtype=torch.float64)
                                     for a, b in ((d0, d0_next), (d0, u_next), (u, d0_next), (u, u_next))]))
        return sums

    def update(self, subset, pair_lists):
        """Update one subset.

        Args:
            subset (tensor): The pixel indices of the subset in host memory, in increasing order.
            pair_lists (list): For neighbors in the next row and in the next column, the positions in ``subset`` of the two
                pixels of each pair, with the shape (pairs, 2).

        Returns:
            The step size, the sum of |change|, and the sum of the squared change in each slice.
        """
        model = self.model
        batches = model._batches(len(subset))
        keep = len(batches) <= BATCHES_KEPT_ON_GPU
        # The pairs are sorted by their second pixel.  A batch needs the directions of pixels at most ``reach`` before it.
        pair_lists = [torch.from_numpy(np.ascontiguousarray(pairs)).long() for pairs in pair_lists]
        reach = max([int((pairs[:, 1] - pairs[:, 0]).max()) for pairs in pair_lists if len(pairs)], default=0)
        if len(batches) > 1 and reach > batches[0].stop:
            raise ValueError('A batch must hold at least as many pixels of a subset as one row of the image.')

        # Step 1: the gradient and the prior terms of each batch.
        self.timer.mark('start of a subset')
        loading = self._load(subset[batches[0]])
        self._weight_error()
        kept, totals, boundary_totals, before = [], None, None, [None] * len(self.devices)
        for k, batch in enumerate(batches):
            pixels = subset[batch]
            back_projection = self._back_project(pixels)
            self.timer.mark('back projection')
            model._after_copies(loading)
            self.timer.mark('wait for copies')
            offset = 0 if before[0] is None else before[0][0].shape[0]
            pairs = []
            for both in pair_lists:
                inside = both[(both[:, 1] >= batch.start) & (both[:, 1] < batch.stop)] - batch.start + offset
                pairs.append((inside[:, 0], inside[:, 1]))
            results = model._on_devices(lambda i, device: self._batch_terms(
                i, device, back_projection.tensors[i], pixels, pairs, before[i]))
            if k + 1 < len(batches):
                loading = self._load(subset[batches[k + 1]])
                before = [(d0[-reach:].clone(), u[-reach:].clone()) if reach else None for d0, u, _, _ in results]
            sums, boundary = [result[2] for result in results], self._boundary_terms(results)
            if totals is None:
                totals, boundary_totals = sums, boundary
            else:
                totals = [[a + b for a, b in zip(old, new)] for old, new in zip(totals, sums)]
                boundary_totals = [None if old is None else old + new for old, new in zip(boundary_totals, boundary)]
            if keep:
                kept.append([(d0, u) for d0, u, _, _ in results])
            else:
                self._store(batch, [(d0, u) for d0, u, _, _ in results])
            del back_projection, results
            self.timer.mark('prior')

        # Step 2: the value c_k of each slice.
        offsets = [torch.zeros(stop - start, device=device) if self.damping is None
                   else ((1.0 - self.damping[i].double()) * total[0][1] / total[0][0]).float()
                   for i, (device, (start, stop), total) in enumerate(zip(self.devices, self.bands, totals))]

        alpha, statistics = self._project_and_step(subset, batches, kept if keep else None, totals, boundary_totals, offsets)
        self.updates = model._submit(lambda i: model.copiers[i].add_rows(
            self.recon[:, self.bands[i][0]:self.bands[i][1]], subset,
            self.stored_d[:len(subset), self.bands[i][0]:self.bands[i][1]], alpha))
        statistics = [values.cpu().numpy() for values in statistics]
        return (alpha, alpha * sum(float(values[0].sum()) for values in statistics),
                alpha ** 2 * np.concatenate([values[1] for values in statistics]))

    def _weight_error(self):
        """Compute the weighted error sinogram."""
        if self.weights is not None:
            self.model._on_devices(lambda i, device: torch.mul(self.weights.tensors[i], self.error.tensors[i],
                                                               out=self.work.tensors[i]))

    def _back_project(self, pixels):
        """Back project the weighted error sinogram to a batch of pixels."""
        weighted_error = self.error if self.weights is None else self.work
        return self.model.sparse_back_project(weighted_error, pixels.to(self.devices[0]), kernel_order=self.order)

    def _directions(self, batches, kept, offsets):
        """Yield, for each batch, the direction on each device and the futures that store it in host memory.

        ``kept`` holds d0 and u of each batch, or None if they are in host memory.
        """
        model = self.model
        for k, batch in enumerate(batches):
            parts = self._restore(batch, (self.stored_d, self.stored_u)) if kept is None else kept[k]
            if kept is not None:
                kept[k] = None
            direction = [d0.addcmul_(u, offset[None, :]) for (d0, u), offset in zip(parts, offsets)]
            del parts
            ready = [model._event(device) for device in self.devices]

            def store(i, batch=batch, direction=direction, ready=ready):
                model.copiers[i].wait_for(ready[i])
                model.copiers[i].download(direction[i], self.stored_d[batch, self.bands[i][0]:self.bands[i][1]])
            yield batch, direction, model._submit(store)

    @staticmethod
    def _slice_statistics(direction):
        """Return, for each device, the sums of |d| and of d^2 in each slice."""
        return [torch.stack((torch.sum(torch.abs(d), dim=0, dtype=torch.float64), torch.sum(d * d, dim=0, dtype=torch.float64)))
                for d in direction]

    def _project_and_step(self, subset, batches, kept, totals, boundary_totals, offsets):
        """Compute the direction and the step size, and update the error sinogram.

        Returns:
            The step size, and the statistics of the direction for each device.  ``stored_d`` holds the direction.
        """
        # Step 3: the projection of the direction.
        for tensor in self.work.tensors:
            tensor.zero_()
        statistics = [0] * len(self.devices)
        for batch, direction, storing in self._directions(batches, kept, offsets):
            statistics = [a + b for a, b in zip(statistics, self._slice_statistics(direction))]
            self.model.sparse_forward_project(_sharding.Shards(direction, self.model.recon_placement),
                                              subset[batch].to(self.devices[0]), kernel_order=self.order,
                                              accumulate_into=self.work)
            self.timer.mark('forward projection')
            for future in storing:
                future.result()
            del direction

        # Step 4: the line search and the updates.
        def sums(i, device):
            weights = () if self.weights is None else (self.weights.tensors[i],)
            linear, quadratic = self.line_sums[i](self.error.tensors[i], self.work.tensors[i], *weights, self.fm_constant[i])
            return float(linear), float(quadratic)
        linear, quadratic = (sum(values) for values in zip(*self.model._on_devices(sums)))
        alpha = self._step_size(linear, quadratic, *self._prior_sums(totals, boundary_totals, offsets))
        for error, projection in zip(self.error.tensors, self.work.tensors):
            error.add_(projection, alpha=-alpha)
        self.timer.mark('line search and update of the error sinogram')
        return alpha, statistics

    def _store(self, batch, parts):
        """Copy d0 and u of one batch to host memory."""
        ready = [self.model._event(device) for device in self.devices]

        def store(i):
            copier, band = self.model.copiers[i], slice(*self.bands[i])
            copier.wait_for(ready[i])
            copier.download(parts[i][0], self.stored_d[batch, band])
            copier.download(parts[i][1], self.stored_u[batch, band])
        for future in self.model._submit(store):
            future.result()

    def _restore(self, batch, arrays):
        """Copy the rows of one batch from host arrays, such as the stored d0 and u, to the devices."""
        rows = torch.arange(batch.start, batch.stop)
        parts = [tuple(torch.empty((len(rows), stop - start), device=device) for _ in arrays)
                 for device, (start, stop) in zip(self.devices, self.bands)]
        ready = [self.model._event(device) for device in self.devices]

        def load(i):
            copier, band = self.model.copiers[i], slice(*self.bands[i])
            copier.wait_for(ready[i])      # the memory of ``parts`` can still be in use by earlier work
            for array, part in zip(arrays, parts[i]):
                copier.upload(array[:, band], rows, part)
        self.model._after_copies(self.model._submit(load))
        return parts

    def _step_size(self, linear, quadratic, prior_linear, prior_quadratic):
        """Return the step size that minimizes the loss along the direction."""
        return min(max((linear + prior_linear) / (quadratic + prior_quadratic + _F32_EPS), _F32_EPS), self.max_alpha)

    def _prior_sums(self, totals, boundary_totals, offsets):
        """Return the linear and the quadratic term of the prior along the direction."""
        linear = quadratic = 0.0
        for i, (table, slice_sums, pairs) in enumerate(totals):
            c = offsets[i].double()
            linear -= float(torch.sum(table[2] + c * table[3]))
            quadratic += float(torch.sum(table[4] - pairs[0] + c * (2 * table[5] - pairs[1]) + c * c * (table[6] - pairs[2])))
            quadratic -= float(_qggmrf.qggmrf_slice_pair_sum(slice_sums, offsets[i]))
            if boundary_totals[i] is not None:
                a, b = float(offsets[i][-1]), float(offsets[i + 1][0])
                one, with_b, with_a, with_both = boundary_totals[i].tolist()
                quadratic -= one + b * with_b + a * with_a + a * b * with_both
        return linear, quadratic


class TwoSinogramUpdater(SubsetUpdater):
    """Update the reconstruction while the GPUs hold only two whole sinograms, the error and the weights.

    ``SubsetUpdater`` needs a third sinogram for the weighted error and for the projection of the direction A d.  Here the
    weighted error is computed for one block of views at a time.  The projection of the direction is kept for a part of the
    views only.  For the other views, the GPUs add -alpha A d to the error sinogram directly.  The step size alpha must then be
    known before this projection:

    - Its linear term comes from the back projection, because <A d, W e> = <d, A^T W e>.
    - Its quadratic term <A d, W A d> is measured in the kept views, and it is multiplied by a ratio.  The ratio is a running
      mean over the previous subsets.  After each subset, the decrease of the loss gives the exact term for all views.

    The projection work is the same as in ``recon``.
    """

    def __init__(self, *args):
        super().__init__(*args)
        self.ratio = 1.0 / self.part_kept
        self.loss = self._data_loss()
        self.step_errors = []       # the estimated quadratic term divided by the measured one, for each subset

    def _work_arrays(self):
        """Choose the views of each device whose projection is kept, and return an array for them."""
        self.blocks, self.kept_views, self.other_views, tensors = [], [], [], []
        for device, (_, (first, last)) in zip(self.devices, self.model.sino_placement.shard_ranges()):
            count = last - first
            size = max(1, math.ceil(count * VIEWS_KEPT / VIEW_GROUPS))
            starts = [min(int((k + 0.5) * count / VIEW_GROUPS), count - size) for k in range(VIEW_GROUPS)]
            kept = [(start, start + size) for start in sorted(set(starts))]
            others = list(zip([0] + [stop for _, stop in kept], [start for start, _ in kept] + [count]))
            self.kept_views.append(kept)
            self.other_views.append([(start, stop) for start, stop in others if stop > start])
            total = size * len(kept)
            self.blocks.append([(start, min(start + total, count)) for start in range(0, count, total)])
            tensors.append(torch.empty((total, *self.error.tensors[len(tensors)].shape[1:]), device=device))
        self.part_kept = sum(len(t) for t in tensors) / self.model.get_params('sinogram_shape')[0]
        return _sharding.Shards(tensors, self.model.sino_placement)

    def _weight_error(self):
        """Do nothing, because ``_back_project`` computes the weighted error."""

    def _back_project(self, pixels):
        """Back project the weighted error sinogram to a batch of pixels."""
        return self.model.sparse_back_project(self.error, pixels.to(self.devices[0]), kernel_order=self.order,
                                              weights=self.weights, blocks=self.blocks, work=self.work)

    def _data_loss(self):
        """Return <e, W e> / sigma_y^2, summed in double precision."""
        def worker(i, device):
            total = 0.0
            for start, stop in self.blocks[i]:
                error = self.error.tensors[i][start:stop]
                product = torch.mul(error, error, out=self.work.tensors[i][:stop - start])
                if self.weights is not None:
                    product.mul_(self.weights.tensors[i][start:stop])
                total = total + torch.sum(product, dtype=torch.float64)
            return float(total) * float(self.fm_constant[i])
        return sum(self.model._on_devices(worker))

    def _project_and_step(self, subset, batches, kept, totals, boundary_totals, offsets):
        """Compute the direction and the step size, and update the error sinogram, as in ``SubsetUpdater``."""
        model, statistics, directions = self.model, [0] * len(self.devices), []
        for tensor in self.work.tensors:
            tensor.zero_()
        kept_targets = []
        for i, views in enumerate(self.kept_views):
            size = views[0][1] - views[0][0]
            kept_targets.append([(start, self.work.tensors[i][k * size:(k + 1) * size]) for k, (start, _) in enumerate(views)])
        for batch, direction, storing in self._directions(batches, kept, offsets):
            statistics = [a + b for a, b in zip(statistics, self._slice_statistics(direction))]
            # This projection is part of the one below, so it does not count as additional projection work.
            model._add_projection(direction, subset[batch], self.order, kept_targets)
            self.timer.mark('forward projection')
            for future in storing:
                future.result()
            directions.append(direction if kept is not None else None)
            del direction

        def quadratic_term(i, device):
            total = 0.0
            for (start, target) in kept_targets[i]:
                product = target * target
                if self.weights is not None:
                    product.mul_(self.weights.tensors[i][start:start + len(target)])
                total = total + torch.sum(product, dtype=torch.float64)
            return float(total) * float(self.fm_constant[i])
        measured = sum(model._on_devices(quadratic_term))
        linear = -sum(float(torch.sum(table[7] + offset.double() * table[8])) for (table, _, _), offset in zip(totals, offsets))
        alpha = self._step_size(linear, self.ratio * measured, *self._prior_sums(totals, boundary_totals, offsets))
        for error, targets in zip(self.error.tensors, kept_targets):
            for start, target in targets:
                error[start:start + len(target)].add_(target, alpha=-alpha)
        self.timer.mark('line search')
        other_targets = [[(start, error[start:stop]) for start, stop in views]
                         for views, error in zip(self.other_views, self.error.tensors)]
        for batch, direction in zip(batches, directions):
            if direction is None:
                direction = [part for part, in self._restore(batch, (self.stored_d,))]
            model.sparse_forward_project(_sharding.Shards([d.mul_(-alpha) for d in direction], model.recon_placement),
                                         subset[batch].to(self.devices[0]), kernel_order=self.order, add_to=other_targets)
        self.timer.mark('forward projection')
        # The decrease of the loss gives the quadratic term for all views.
        loss = self._data_loss()
        quadratic = (loss - self.loss + 2 * alpha * linear) / alpha ** 2
        self.step_errors.append(self.ratio * measured / quadratic)
        self.loss = loss
        self.ratio += RATIO_UPDATE * (quadratic / measured - self.ratio)
        self.timer.mark('loss')
        return alpha, statistics
