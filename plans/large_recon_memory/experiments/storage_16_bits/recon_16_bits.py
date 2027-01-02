"""Run ``recon`` on one GPU while its large arrays are stored in 16 or 8 bits.

    with arrays_in_16_bits(model):
        recon, recon_dict = model.recon(sinogram, weights=weights)

The updates are those of ``recon``, in the same order, so the same random seed gives almost the same image.  This is a
prototype outside the package.  See recon_16_bits.md.

**How one subset is updated.**  All computations use float32.  A sinogram is converted for one block of views at a time.

1. For each block of views, the GPU reads the error sinogram and the weights, and it back projects their product.
2. For each chunk of pixels, the GPU reads the cylinders of the reconstruction and of the Hessian.  It computes the gradient
   of the prior and the two arrays of the direction d = c u - d0.  The value c of each slice depends on all pixels of the
   subset, so it is known only after the last chunk.
3. For each block of views, the GPU projects the direction, adds the terms of the line search, and stores the projection.
4. The line search gives the step size.  The GPU updates the error sinogram and the reconstruction block by block.
"""
import collections
import contextlib
import functools
import math
import time

import numpy as np
import torch

from mbirtorch import _memory_estimate, tomography_utils, vcd_utils
from mbirtorch import qggmrf as _qggmrf
from mbirtorch.projectors import maybe_compile
from mbirtorch.tomography_model import _F32_EPS

from stored_arrays import (FORMATS, InterpolatedCylinders, StoredArray, random_numbers_for_axes, thresholds_from,
                           with_full_blocks)

VIEW_BLOCK_BYTES = 2 ** 30      # largest size of a block of views in float32
PIXEL_BATCHES = 16              # the steps before the iterations divide the pixels into this many batches
ROUNDING_SEED = 0               # seed of the random numbers that round the error sinogram
# The format of each array.  'hessian_factor' is the distance between the samples of the Hessian.  With 'new_error_every', the
# error sinogram is computed again from the image after every such number of iterations.  With 'random_rounding', an update of
# the error sinogram is rounded up or down at random.
VARIANTS = {
    'float32': {'error': 'float32', 'weights': 'float32', 'projection': 'float32', 'recon': 'float32', 'hessian': 'float32'},
    'int16': {'error': 'int16', 'weights': 'int16', 'projection': 'int16', 'recon': 'int16', 'hessian': 'int16'},
    'int16_error_only': {'error': 'int16', 'weights': 'float32', 'projection': 'float32', 'recon': 'float32',
                         'hessian': 'float32'},
    'int16_new_error': {'error': 'int16', 'weights': 'int16', 'projection': 'int16', 'recon': 'int16', 'hessian': 'int16',
                        'new_error_every': 10},
    'int16_random': {'error': 'int16', 'weights': 'int16', 'projection': 'int16', 'recon': 'int16', 'hessian': 'int16',
                     'random_rounding': True},
    'int24_error': {'error': 'int24', 'weights': 'int16', 'projection': 'int16', 'recon': 'int16', 'hessian': 'int16'},
    'int16_coarse': {'error': 'int16', 'weights': 'int16', 'projection': 'int16', 'recon': 'int16', 'hessian': 'int16',
                     'hessian_factor': 2},
    'int16_log8_coarse': {'error': 'int16', 'weights': 'log8', 'projection': 'int16', 'recon': 'int16', 'hessian': 'int16',
                          'hessian_factor': 2},
}


@contextlib.contextmanager
def arrays_in_16_bits(model, variant='int16'):
    """Run the reconstructions of ``model`` inside the block with the storage of ``variant``, which is a key of VARIANTS.

    The model must use one device.  The caller chooses this device before with ``model.configure_devices``.
    """
    if model.sino_placement.n_devices != 1:
        raise NotImplementedError('This prototype uses one device.')
    model.refresh_device_bindings()
    original = type(model)
    model.__class__ = type('ArraysIn16Bits' + original.__name__, (ArraysIn16Bits, original), {'formats': VARIANTS[variant]})
    try:
        yield model
    finally:
        model.__class__ = original


# ── functions that torch compiles ─────────────────────────────────────────────────────────────────────────────────────────
# Each factory returns the same function for the same formats, so torch compiles it once.

@functools.lru_cache(maxsize=None)
def weighted_error_function(error_format, weights_format):
    read_error, read_weights = FORMATS[error_format].decode, FORMATS[weights_format].decode

    def weighted_error(error, weights):
        """Return the product of the error sinogram and the weights for one block of views."""
        return read_error(*error) * read_weights(*weights)
    return weighted_error


@functools.lru_cache(maxsize=None)
def line_search_function(error_format, weights_format, projection_format):
    read_error, read_weights = FORMATS[error_format].decode, FORMATS[weights_format].decode
    store = FORMATS[projection_format].encode

    def line_search_terms(error, weights, projection):
        """Return the sums of w e p and of w p^2 for one block of views, and the stored form of the projection p."""
        projection = with_full_blocks(projection)
        weighted = projection * read_weights(*weights)
        return torch.sum(weighted * read_error(*error)), torch.sum(weighted * projection), *store(projection)
    return line_search_terms


@functools.lru_cache(maxsize=None)
def error_update_function(error_format, projection_format):
    read_error, store = FORMATS[error_format].decode, FORMATS[error_format].encode
    read_projection = FORMATS[projection_format].decode

    def updated_error(error, projection, alpha, random_numbers):
        """Return the stored form of e - alpha p for one block of views.

        ``random_numbers`` is a result of ``random_numbers_for_axes``, or None for rounding to the nearest value.
        """
        values = read_error(*error) - alpha * read_projection(*projection)
        return store(values) if random_numbers is None else store(values, thresholds_from(random_numbers))
    return updated_error


class Cylinders:
    """Give the prior functions of mbirtorch a stored reconstruction inside a compiled function."""
    dtype = torch.float32

    def __init__(self, read, codes, exponents, num_slices):
        self.read, self.codes, self.exponents, self.num_slices = read, codes, exponents, num_slices
        self.device = codes.device

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index = index[1]
        values = self.read(self.codes[index], None if self.exponents is None else self.exponents[index])
        return values[:, :self.num_slices]


@functools.lru_cache(maxsize=None)
def direction_function(recon_format):
    read = FORMATS[recon_format].decode

    def direction_terms(recon, recon_shape, pixel_indices, qggmrf_params, forward_grad, forward_hess, valid):
        """Return d0 and u for a chunk of pixels, where the direction is d = c u - d0 with one value c for each slice.

        The function also returns a table of sums over the pixels for each slice, and the slice sums of
        ``qggmrf.qggmrf_prior_pass_at_indices``.  ``valid`` is 0 for a pixel that does not count.
        """
        cylinders = Cylinders(read, *recon, recon_shape[2])
        grad, hess, slice_sums = _qggmrf.qggmrf_prior_pass_at_indices(
            cylinders, recon_shape, pixel_indices, qggmrf_params, forward_grad, forward_hess, valid)
        u = 1.0 / (forward_hess + hess)
        d0 = (forward_grad + grad) * u

        def total(values):
            return torch.sum(values * valid, dim=0, dtype=torch.float64)
        sums = torch.stack((total(u), total(d0), total(grad * d0), total(grad * u), total(hess * d0 * d0),
                            total(hess * d0 * u), total(hess * u * u)))
        return d0, u, sums, slice_sums
    return direction_terms


@functools.lru_cache(maxsize=None)
def pair_sum_function(recon_format):
    read = FORMATS[recon_format].decode

    def pair_sum(recon, num_slices, pixel_indices, direction, pairs, valid, b_value, qggmrf_params):
        """Return the result of ``qggmrf.qggmrf_pair_sum`` for a stored reconstruction."""
        return _qggmrf.qggmrf_pair_sum(Cylinders(read, *recon, num_slices), pixel_indices, direction, pairs, valid, b_value,
                                       qggmrf_params)
    return pair_sum


class StageTimer:
    """Record how long the device works on each stage of the updates."""

    def __init__(self, device):
        self.on_gpu, self.marks = device.type == 'cuda', []

    def mark(self, stage):
        """Record the end of a stage.  The time since the last mark belongs to this stage."""
        if self.on_gpu:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
        else:
            event = time.perf_counter()
        self.marks.append((stage, event))

    def seconds(self):
        """Return the seconds of each stage since the last call."""
        if self.on_gpu:
            torch.cuda.synchronize()
        totals = collections.Counter()
        for (_, start), (stage, end) in zip(self.marks, self.marks[1:]):
            totals[stage] += start.elapsed_time(end) / 1000 if self.on_gpu else end - start
        self.marks = []
        return dict(totals)


class ArraysIn16Bits:
    """Methods that replace those of a model of mbirtorch.  ``arrays_in_16_bits`` adds them to the model."""

    # ── blocks of views and batches of pixels ─────────────────────────────────────────────────────────────────────────────
    def _order(self):
        """Return the order in which the projection kernels read a sinogram, or None for the usual order."""
        return self.projector_functions.kernel_order()

    def _stored_shape(self):
        """Return the shape of a sinogram in the order of the kernels."""
        num_views, num_rows, num_channels = self.get_params('sinogram_shape')
        order = self._order()
        return (num_views, num_rows, num_channels) if order is None else (num_views, num_channels, order.stored_rows)

    def _view_blocks(self):
        """Return the first and the last view plus one of each block of views."""
        num_views, *view_shape = self._stored_shape()
        count = math.ceil(num_views / max(1, VIEW_BLOCK_BYTES // (4 * math.prod(view_shape))))
        bounds = [num_views * k // count for k in range(count + 1)]
        return list(zip(bounds[:-1], bounds[1:]))

    def _pixel_batches(self, pixel_indices):
        size = math.ceil(self.full_index_count() / PIXEL_BATCHES)
        return [slice(start, min(start + size, len(pixel_indices))) for start in range(0, len(pixel_indices), size)]

    def _views_from_host(self, array, first, last):
        """Return a copy of a block of views on the device."""
        return torch.from_numpy(np.ascontiguousarray(array[first:last], dtype=np.float32)).to(self.torch_device, copy=True)

    def _in_kernel_order(self, views):
        """Return a block of views in the order of the kernels."""
        order = self._order()
        return views if order is None else order.stored_copy(views)

    def _compiled(self, function):
        return maybe_compile(function, self.compile_enabled, instance_key=0)

    # ── replaced methods of the model ─────────────────────────────────────────────────────────────────────────────────────
    def _apply_device_policy(self, workload='recon', **call_arrays):
        """Do nothing, because the user has chosen the device and the package's memory estimate does not apply here."""

    def _shard_sinogram(self, sinogram):
        """Leave an array in host memory where it is.  The methods below read it in blocks of views."""
        return sinogram if isinstance(sinogram, np.ndarray) else super()._shard_sinogram(sinogram)

    def _gather_recon(self, recon):
        """Return the reconstruction without a copy, because it is in host memory."""
        return recon.numpy() if torch.is_tensor(recon) and recon.device.type == 'cpu' else super()._gather_recon(recon)

    def sparse_forward_project(self, cylinders, pixel_indices, use_block=None):
        """Project voxel cylinders one block of views at a time.

        ``cylinders`` is a tensor with one row for each pixel, or a StoredArray of the whole volume.  The method calls
        ``use_block(first, last, block)`` with the projection of each block of views in the order of the kernels.
        """
        if use_block is None:
            return super().sparse_forward_project(cylinders, pixel_indices)
        stored = isinstance(cylinders, StoredArray)
        batches = self._pixel_batches(pixel_indices) if stored else [slice(0, len(pixel_indices))]
        for first, last in self._view_blocks():
            block = None
            for batch in batches:
                block = self.projector_functions.sparse_forward_project_view_range(
                    cylinders[pixel_indices[batch]] if stored else cylinders, pixel_indices[batch], (first, last),
                    accumulate_into=block, kernel_order=self._order())
            use_block(first, last, block)

    def sparse_back_project(self, sinogram, pixel_indices, coeff_power=1, **options):
        """Back project a sinogram.  ``sinogram`` can be a function that returns the views from ``first`` to ``last``."""
        if not callable(sinogram):
            return super().sparse_back_project(sinogram, pixel_indices, coeff_power=coeff_power, **options)
        total = None
        for first, last in self._view_blocks():
            part = self.projector_functions.sparse_back_project_view_range(
                sinogram(first, last), pixel_indices, (first, last), coeff_power=coeff_power, kernel_order=self._order())
            total = part if total is None else total.add_(part)
            del part
        return total

    def _apply_direct_recon_filter(self, sinogram, filter_name, filter_scale, output_sharded=False, row_weight=None,
                                   post_weight=None, filter_factor=None):
        """Filter a host sinogram one block of views at a time.  The result is on the device, in the order of the kernels."""
        num_views, _, num_channels = self.get_params('sinogram_shape')
        recon_filter = tomography_utils.generate_direct_recon_filter(num_channels, filter_name=filter_name)
        if filter_factor is not None:
            recon_filter = recon_filter * np.asarray(filter_factor, dtype=np.float32)
        recon_filter = torch.as_tensor(recon_filter * np.float32(filter_scale * (np.pi / num_views)), device=self.torch_device)
        filtered = torch.empty(self._stored_shape(), device=self.torch_device)
        for first, last in self._view_blocks():
            views = tomography_utils.apply_row_filter(self._views_from_host(sinogram, first, last), recon_filter,
                                                      row_weight=row_weight)
            filtered[first:last] = self._in_kernel_order(views if post_weight is None else views.mul_(post_weight))
        return filtered

    def recon_direct(self, sinogram, filter_name='ramp', output_sharded=False):
        """Compute the direct reconstruction as a StoredArray with the shape (pixels, slices)."""
        filtered = self.direct_filter(sinogram, filter_name=filter_name, output_sharded=True)
        num_rows, num_cols, num_slices = self.get_params('recon_shape')
        recon = StoredArray((num_rows * num_cols, num_slices), self.formats['recon'], self.torch_device)
        pixels = self.full_indices_device()
        for batch in self._pixel_batches(pixels):
            recon[pixels[batch]] = self.sparse_back_project(lambda first, last: filtered[first:last], pixels[batch])
        return recon

    def _stored_weights(self, weights):
        """Copy the weights from host memory to the device."""
        stored = StoredArray(self._stored_shape(), self.formats['weights'], self.torch_device)
        for first, last in self._view_blocks():
            stored[first:last] = self._in_kernel_order(self._views_from_host(weights, first, last))
        return stored

    def compute_hessian_diagonal(self, weights=None, output_sharded=False, indices=None):
        """Compute the Hessian diagonal from stored weights.

        The result has the shape (pixels, slices).  It is a StoredArray, or an InterpolatedCylinders on a coarser grid.
        """
        recon_shape, factor = self.get_params('recon_shape'), self.formats.get('hessian_factor')
        if factor is None:
            hessian = StoredArray((recon_shape[0] * recon_shape[1], recon_shape[2]), self.formats['hessian'],
                                  self.torch_device)
            pixels = self.full_indices_device()
        else:
            hessian = InterpolatedCylinders(recon_shape, factor, self.formats['hessian'], self.torch_device)
            pixels = hessian.sample_pixels()
        for batch in self._pixel_batches(pixels):
            cylinders = self.sparse_back_project(lambda first, last: weights[first:last], pixels[batch], coeff_power=2)
            if factor is None:
                hessian[pixels[batch]] = cylinders
            else:
                hessian.set_samples(batch, cylinders)
        return hessian

    def _initial_error_state(self, sinogram, recon, weights, scale_recon):
        """Return the stored error sinogram.  If ``scale_recon`` is True, first scale ``recon`` to fit the sinogram."""
        blocks, sums = [], np.zeros(2)
        pixels = self.full_indices_device()

        def use_block(first, last, block):
            values = self._in_kernel_order(self._views_from_host(sinogram, first, last))
            block_weights = weights[first:last]
            sums[0] += float(_memory_estimate.weighted_square_sum(block, block_weights))
            sums[1] += float(_memory_estimate.weighted_dot(block, values, block_weights))
            blocks.append(block)
        self.sparse_forward_project(recon, pixels, use_block=use_block)
        alpha = sums[1] / sums[0] if scale_recon and sums[0] > 0 else 1.0
        if scale_recon:
            for batch in self._pixel_batches(pixels):
                recon[pixels[batch]] = recon[pixels[batch]].mul_(alpha)
        error = StoredArray(self._stored_shape(), self.formats['error'], self.torch_device)
        for first, last in self._view_blocks():
            values = self._in_kernel_order(self._views_from_host(sinogram, first, last))
            error[first:last] = values.sub_(blocks.pop(0), alpha=alpha)
        return error

    def _compute_error_again(self, sinogram, recon, error):
        """Replace the stored error sinogram by the sinogram minus the projection of the stored reconstruction."""
        def use_block(first, last, block):
            error[first:last] = self._in_kernel_order(self._views_from_host(sinogram, first, last)).sub_(block)
        self.sparse_forward_project(recon, self.full_indices_device(), use_block=use_block)

    def _iteration_stats(self, error, recon, sigma_y, weights):
        """Return the forward model loss, the L1 norm of the reconstruction, and the RMSE of the error sinogram."""
        weighted = weight_sum = square = norm = 0.0
        for first, last in self._view_blocks():
            values, block_weights = error[first:last], weights[first:last]
            weighted += float(_memory_estimate.weighted_square_sum(values, block_weights))
            square += float(_memory_estimate.weighted_square_sum(values))
            weight_sum += float(torch.sum(block_weights))
        pixels = self.full_indices_device()
        for batch in self._pixel_batches(pixels):
            norm += float(torch.sum(torch.sum(recon[pixels[batch]].abs_(), dim=1).double()))
        return ((weighted / weight_sum) ** 0.5 / sigma_y, norm,
                (square / math.prod(self.get_params('sinogram_shape'))) ** 0.5)

    def _vcd_recon(self, sinogram, partitions, partition_sequence, stop_threshold_change_pct, weights=None, init_recon=None,
                   first_iteration=0, rng=None):
        """Run the iterations of ``recon``.  The arguments and results are those of the package's method."""
        recon_shape, sigma_y, positivity = self.get_params(['recon_shape', 'sigma_y', 'positivity_flag'])
        if positivity or weights is None:
            raise NotImplementedError('This prototype needs weights, and it does not support positivity_flag.')
        if init_recon is None:
            recon = self.recon_direct(sinogram)
        else:
            recon = StoredArray((recon_shape[0] * recon_shape[1], recon_shape[2]), self.formats['recon'], self.torch_device)
            recon[:] = torch.as_tensor(init_recon, dtype=torch.float32, device=self.torch_device).reshape(recon.shape)
        weights = self._stored_weights(weights)
        error = self._initial_error_state(sinogram, recon, weights, init_recon is None)
        hessian = self.compute_hessian_diagonal(weights)

        num_iterations = partition_sequence.size
        fm_rmse, nmae, alphas = np.zeros(num_iterations), np.zeros(num_iterations), np.zeros(num_iterations)
        norm_per_slice = np.zeros((num_iterations, recon_shape[2]))
        pair_lists, draw = {}, np.random if rng is None else rng
        updater = SubsetUpdater(self, recon, hessian, error, weights)
        self.stage_seconds = []          # seconds of each stage of the updates, for each iteration
        new_error_every = self.formats.get('new_error_every')
        for iteration in range(num_iterations):
            if new_error_every and iteration and iteration % new_error_every == 0:
                self._compute_error_again(sinogram, recon, error)
            number = partition_sequence[iteration]
            partition = partitions[number]
            if number not in pair_lists:
                pair_lists[number] = [(torch.as_tensor(pairs).to(self.torch_device), counts) for pairs, counts in
                                      vcd_utils.gen_neighbor_pair_lists(partition, recon_shape)]
            repeats = bool((partition[:, 1:] == partition[:, :-1]).any())
            change = squares = total_alpha = 0
            for index in draw.permutation(partition.shape[0]):
                # Without this copy, torch.compile compiles again for a subset that starts inside the partition.
                alpha, subset_change, subset_squares = updater.update(
                    partition[index].clone(), [(pairs[index], int(counts[index])) for pairs, counts in pair_lists[number]],
                    repeats)
                change, squares, total_alpha = change + subset_change, squares + subset_squares, total_alpha + alpha
            alphas[iteration] = float(total_alpha) / partition.shape[0]
            self.stage_seconds.append(updater.timer.seconds())
            fm_rmse[iteration], recon_l1, _ = self._iteration_stats(error, recon, sigma_y, weights)
            nmae[iteration] = float(change) / recon_l1 if recon_l1 > 0 else 0.0
            norm_per_slice[iteration] = np.sqrt(squares.cpu().numpy())
            if nmae[iteration] < stop_threshold_change_pct / 100:
                break
        done = iteration + 1
        del error, weights, hessian, updater
        volume = torch.empty(recon.shape)
        size = math.ceil(len(volume) / PIXEL_BATCHES)
        for start in range(0, len(volume), size):
            volume[start:start + size] = recon[start:start + size].cpu()
        return volume.reshape(tuple(recon_shape)), (fm_rmse[:done], np.zeros(done), nmae[:done], alphas[:done],
                                                    norm_per_slice[:done])


class SubsetUpdater:
    """Update the stored reconstruction and the stored error sinogram for one subset at a time.

    Args:
        model: The model with the methods of ``ArraysIn16Bits``.
        recon (StoredArray), hessian (StoredArray or InterpolatedCylinders): Volumes with the shape (pixels, slices).
        error, weights (StoredArray): Sinograms in the order of the kernels.
    """

    def __init__(self, model, recon, hessian, error, weights):
        self.model, self.recon, self.hessian, self.error, self.weights = model, recon, hessian, error, weights
        self.recon_shape = tuple(model.get_params('recon_shape'))
        self.projection = StoredArray(error.shape, model.formats['projection'], error.device)
        self.fm_constant, self.params = model._loss_constants(model.torch_device)
        self.max_alpha = model.get_params('max_alpha')
        damping = model._dc_damping_slice_profile() if hasattr(model, '_dc_damping_slice_profile') else None
        self.damping = None if damping is None else damping[0][0]
        names = model.formats
        self.weighted_error = model._compiled(weighted_error_function(names['error'], names['weights']))
        self.line_search_terms = model._compiled(line_search_function(names['error'], names['weights'], names['projection']))
        self.updated_error = model._compiled(error_update_function(names['error'], names['projection']))
        self.generator = None
        if names.get('random_rounding'):
            self.generator = torch.Generator(model.torch_device).manual_seed(ROUNDING_SEED)
        self.direction_terms = model._compiled(direction_function(names['recon']))
        self.pair_sum = model._compiled(pair_sum_function(names['recon']))
        # The temporary arrays of one chunk of pixels use a limited number of bytes.
        self.chunk = max(1, _memory_estimate.PRIOR_CHUNK_BYTES // (
            4 * self.recon_shape[2] * _memory_estimate.PRIOR_PASS_CYLINDERS_EAGER))
        self.timer = StageTimer(model.torch_device)

    def update(self, subset, pair_lists, repeats):
        """Update one subset.

        Args:
            subset (tensor): The pixel indices of the subset in increasing order.
            pair_lists (list): For neighbors in the next row and in the next column, the positions in ``subset`` of the two
                pixels of each pair, and the number of pairs.
            repeats (bool): True if a subset of this partition can hold the same pixel twice.

        Returns:
            The step size, the sum of |change|, and the sum of the squared change in each slice, as tensors.
        """
        self.timer.mark('start of a subset')

        def weighted_error(first, last):
            views = slice(first, last)
            return self.error.without_fill(self.weighted_error(self.error.parts(views), self.weights.parts(views)))
        direction = self.model.sparse_back_project(weighted_error, subset)
        self.timer.mark('back projection')
        direction, prior_linear, prior_quadratic = self._direction(direction.mul_(-self.fm_constant), subset, pair_lists)
        self.timer.mark('prior')

        linear, quadratic = [], []

        def use_block(first, last, block):
            views = slice(first, last)
            *terms, codes, exponents = self.line_search_terms(self.error.parts(views), self.weights.parts(views), block)
            self.projection.set_parts(views, codes, exponents)
            for total, term in zip((linear, quadratic), terms):
                total.append(term.double())
        self.model.sparse_forward_project(direction, subset, use_block=use_block)
        self.timer.mark('forward projection and line search')

        alpha = ((self.fm_constant * sum(linear) - prior_linear)
                 / (self.fm_constant * sum(quadratic) + prior_quadratic + _F32_EPS)).clamp(_F32_EPS, self.max_alpha).float()
        for first, last in self.model._view_blocks():
            views = slice(first, last)
            numbers = None
            if self.generator is not None:
                numbers = random_numbers_for_axes(self.error.codes[views].shape, self.generator)
            self.error.set_parts(views, *self.updated_error(self.error.parts(views), self.projection.parts(views), alpha,
                                                            numbers))
        self.timer.mark('update of the error sinogram')
        change = squares = 0
        for start in range(0, len(subset), self.chunk):
            pixels, step = subset[start:start + self.chunk], direction[start:start + self.chunk].mul_(alpha)
            change = change + torch.sum(torch.sum(step.abs(), dim=1).double())
            squares = squares + torch.sum(step * step, dim=0, dtype=torch.float64)
            self._add(pixels, step, repeats)
        self.timer.mark('update of the reconstruction')
        return alpha, change, squares

    def _add(self, pixels, step, repeats):
        """Add a step to cylinders of the reconstruction."""
        if repeats:
            # A pixel can occur twice.  Its second step must be added to the result of the first one.
            second = torch.zeros(len(pixels), dtype=torch.bool, device=pixels.device)
            second[1:] = pixels[1:] == pixels[:-1]
            self.recon[pixels[~second]] = self.recon[pixels[~second]].add_(step[~second])
            pixels, step = pixels[second], step[second]
        if len(pixels):
            self.recon[pixels] = self.recon[pixels].add_(step)

    def _direction(self, forward_grad, subset, pair_lists):
        """Return the direction, and the linear and the quadratic term of the prior along the direction.

        The direction overwrites ``forward_grad``.
        """
        recon, count = (self.recon.codes, self.recon.exponents), len(subset)
        d0, u = forward_grad, torch.empty_like(forward_grad)
        sums = slice_sums = 0
        # The last chunk is padded, so that every chunk has the same shape, and torch compiles the function once.
        chunk = min(count, self.chunk)
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            pixels, grad = subset[start:stop], d0[start:stop]
            valid = torch.ones((chunk, 1), device=subset.device)
            if stop - start < chunk:
                missing = chunk - (stop - start)
                pixels = torch.cat((pixels, pixels[-1:].expand(missing)))
                grad = torch.cat((grad, grad[-1:].expand(missing, -1)))
                valid[stop - start:] = 0
            hessian = self.hessian[pixels].mul_(self.fm_constant)
            d0_chunk, u_chunk, chunk_sums, chunk_slice_sums = self.direction_terms(
                recon, self.recon_shape, pixels, self.params, grad, hessian, valid)
            d0[start:stop], u[start:stop] = d0_chunk[:stop - start], u_chunk[:stop - start]
            sums, slice_sums = sums + chunk_sums, slice_sums + chunk_slice_sums
        c = torch.zeros_like(sums[0]) if self.damping is None else (1.0 - self.damping) * sums[1] / sums[0]
        direction = d0.neg_().addcmul_(u, c.float()[None, :])
        del u
        linear = torch.sum(c * sums[3] - sums[2])
        quadratic = (torch.sum(sums[4] - 2 * c * sums[5] + c * c * sums[6])
                     - _qggmrf.qggmrf_slice_pair_sum(slice_sums, c))
        for start in range(0, count, chunk):
            rows = slice(start, start + chunk)
            quadratic = quadratic - _qggmrf.qggmrf_edge_term(direction[rows], subset[rows], self.recon_shape, self.params,
                                                             True, True)
        b = self.params[0]
        for (pairs, num_pairs), b_value in zip(pair_lists, (b[0] + b[1], b[2] + b[3])):
            quadratic = quadratic - _qggmrf.qggmrf_pair_sum_in_chunks(
                self.recon, subset, direction, pairs, num_pairs, b_value, self.params,
                chunk_function=lambda _, *arguments: self.pair_sum(recon, self.recon_shape[2], *arguments))
        return direction, linear, quadratic
