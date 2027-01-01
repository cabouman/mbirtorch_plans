"""Make a starting image for ``recon`` from reconstructions on coarser grids.

A coarse reconstruction uses detector pixels and voxels that are larger by a whole factor, and it uses all views.  With a
factor of 2, one iteration needs 1/8 of the projection work of an iteration on the full grid.

    start = coarse_start(model, sinogram, weights, factors=(4, 2))
    recon, _ = model.recon(sinogram, weights=weights, init_recon=start)
"""
import numpy as np
import torch

import mbirtorch

VIEWS_PER_BATCH = 32      # views whose pixels are averaged at a time
ROWS_PER_BATCH = 8        # image rows that are interpolated at a time
# A schedule gives the partitions of the first iterations, and then the partitions that the later iterations repeat in turn.
# Each number is the position of a partition in the package's list, in which position k has 2**k subsets up to position 7,
# and positions 7 to 10 hold four random partitions with 128 subsets.
SCHEDULES = {
    'default': ((2, 4, 6), (7, 8, 9, 10)),        # 4, 16, and 64 subsets, and then 128, as in today's recon
    'from_16': ((4, 6), (7, 8, 9, 10)),           # 16 and 64 subsets, and then 128
    'only_128': ((), (7, 8, 9, 10)),
    'few_subsets': ((), (3, 4, 5, 6)),            # 8, 16, 32, and 64 subsets, which take less time on a small grid
}


def partition_sequence(schedule, num_iterations):
    """Return the position of the partition of each iteration in the package's list of partitions."""
    first, repeated = SCHEDULES[schedule]
    return list((first + repeated * (num_iterations // len(repeated) + 1))[:num_iterations])


def padded_length(length, factor):
    """Return the smallest multiple of ``factor`` that is at least ``length``."""
    return -(-length // factor) * factor


def bin_detector(sinogram, weights, factor, device):
    """Average blocks of ``factor`` x ``factor`` detector pixels, and return the new sinogram and the new weights.

    The new sinogram value is the weighted mean of the block, and the new weight is the mean weight.  If all rays of a block
    had the same projection, the data term would then change only by a constant and by the factor 1 / factor**2.  Rows and
    channels that are missing in the last block count with weight zero.
    """
    num_views, num_rows, num_channels = sinogram.shape
    padding = (0, padded_length(num_channels, factor) - num_channels, 0, padded_length(num_rows, factor) - num_rows)
    new_shape = (num_views, (num_rows + padding[3]) // factor, (num_channels + padding[1]) // factor)
    new_sinogram, new_weights = (np.empty(new_shape, dtype=np.float32) for _ in range(2))
    for view in range(0, num_views, VIEWS_PER_BATCH):
        views = slice(view, view + VIEWS_PER_BATCH)
        values, weight = (torch.nn.functional.pad(torch.as_tensor(np.asarray(array[views])).to(device), padding)
                          for array in (sinogram, weights))
        weight_mean = torch.nn.functional.avg_pool2d(weight, factor)
        value_mean = torch.nn.functional.avg_pool2d(values * weight, factor)
        new_sinogram[views] = (value_mean / weight_mean.clamp(min=torch.finfo(torch.float32).tiny)).cpu().numpy()
        new_weights[views] = weight_mean.cpu().numpy()
    return new_sinogram, new_weights


def coarse_model(model, factor, sigma_x_factor=1.0):
    """Return a cone-beam or parallel-beam model with detector pixels and voxels that are ``factor`` times as large.

    The coarse volume has the same center as the volume of ``model``, and it covers at least the same region.  The
    regularization is that of ``model``, except that sigma_x is multiplied by ``sigma_x_factor``.
    """
    num_rows, num_channels = (int(n) for n in model.get_params('sinogram_shape')[1:])
    rows, channels = padded_length(num_rows, factor), padded_length(num_channels, factor)
    row_pitch, channel_pitch, row_offset, channel_offset, voxel = (float(value) for value in model.get_params(
        ['delta_det_row', 'delta_det_channel', 'det_row_offset', 'det_channel_offset', 'delta_voxel']))
    coarse = mbirtorch.utilities.copy_ct_model(model, new_num_det_rows=rows // factor, new_num_det_cols=channels // factor,
                                               no_warning=True)
    # Pixels are added at one end of the detector only, which moves the center of the detector by half of their number.
    settings = dict(delta_det_row=factor * row_pitch, delta_det_channel=factor * channel_pitch,
                    det_row_offset=row_offset - 0.5 * (rows - num_rows) * row_pitch,
                    det_channel_offset=channel_offset - 0.5 * (channels - num_channels) * channel_pitch,
                    delta_voxel=factor * voxel,
                    recon_shape=tuple(-(-int(n) // factor) for n in model.get_params('recon_shape')))
    if isinstance(model, mbirtorch.ConeBeamModel):
        settings['recon_slice_offset'] = float(model.get_params('recon_slice_offset'))
    coarse.set_params(no_warning=True, **settings)
    regularization = dict(zip(('sigma_y', 'sigma_x'), model.get_params(['sigma_y', 'sigma_x'])))
    regularization['sigma_x'] *= sigma_x_factor
    coarse.set_params(no_warning=True, auto_regularize_flag=False, verbose=0, **regularization)
    return coarse


def _neighbors(new_length, old_length, ratio, interpolation, device):
    """Return, for each new index along one axis, its two old neighbors and the weight of the second one.

    Both grids have the same center.  ``ratio`` is the old voxel size divided by the new one.
    """
    position = (torch.arange(new_length, dtype=torch.float64) - (new_length - 1) / 2) / ratio + (old_length - 1) / 2
    position = position.clamp(0, old_length - 1)
    if interpolation == 'nearest':
        position = torch.floor(position + 0.5)
    first = position.floor().long().clamp(max=max(old_length - 2, 0))
    second = (first + 1).clamp(max=old_length - 1)
    return first.to(device), second.to(device), (position - first).float().to(device)


def interpolate_volume(volume, new_shape, ratio, interpolation='linear', device='cpu'):
    """Return the volume on a finer grid of the shape ``new_shape`` with voxels that are ``ratio`` times as small.

    ``interpolation`` is 'linear' or 'nearest'.  Both grids have the same center.
    """
    axes = [_neighbors(new, old, ratio, interpolation, device) for new, old in zip(new_shape, volume.shape)]
    (row_a, row_b, row_w), (col_a, col_b, col_w), (slice_a, slice_b, slice_w) = axes
    result = np.empty(new_shape, dtype=np.float32)
    for row in range(0, new_shape[0], ROWS_PER_BATCH):
        rows = slice(row, row + ROWS_PER_BATCH)
        lowest = int(row_a[rows].min())
        block = torch.from_numpy(np.array(volume[lowest:int(row_b[rows].max()) + 1])).to(device)
        part = torch.lerp(block[row_a[rows] - lowest], block[row_b[rows] - lowest], row_w[rows, None, None])
        part = torch.lerp(part[:, col_a], part[:, col_b], col_w[None, :, None])
        part = torch.lerp(part[:, :, slice_a], part[:, :, slice_b], slice_w[None, None, :])
        result[rows] = part.cpu().numpy()
    return result


def average_blocks(volume, factor, new_shape, device='cpu'):
    """Return the means of the volume over blocks of ``factor`` voxels in each direction.

    The new grid has the shape ``new_shape`` and the same center.  If it is larger than the volume, the missing voxels are zero.
    """
    missing = [factor * new - old for new, old in zip(new_shape, volume.shape)]
    if any(number % 2 for number in missing):
        raise ValueError(f'The blocks do not line up: the shapes are {volume.shape} and {new_shape}, the factor is {factor}.')
    before = [number // 2 for number in missing]
    result = np.empty(new_shape, dtype=np.float32)
    for row in range(new_shape[0]):
        block = torch.zeros((factor, factor * new_shape[1], factor * new_shape[2]), device=device)
        first = factor * row - before[0]
        rows = range(max(first, 0), min(first + factor, volume.shape[0]))
        block[rows.start - first:rows.stop - first, before[1]:before[1] + volume.shape[1],
              before[2]:before[2] + volume.shape[2]] = torch.from_numpy(np.array(volume[rows.start:rows.stop])).to(device)
        result[row] = torch.nn.functional.avg_pool3d(block[None, None], factor)[0, 0, 0].cpu().numpy()
    return result


def coarse_start(model, sinogram, weights, factors=(2,), num_iterations=15, sigma_x_factor=1.0, interpolation='linear',
                 detail_from_direct=False, schedule=None, seed=0, watch=None):
    """Return a starting image for ``model.recon`` from one or more coarse reconstructions.

    Args:
        model: The model of the full grid.  Its regularization must be set already.
        sinogram, weights (array): The data of the full grid.
        factors (tuple of int): The factor of each coarse grid, from the coarsest grid to the finest one.  The first
            reconstruction starts from the direct reconstruction on its grid, and each later one from the one before it.
        num_iterations (int or tuple of int): The number of iterations on each coarse grid.
        sigma_x_factor (float): Factor between sigma_x of a grid and sigma_x of a grid with voxels half as large.
        interpolation (str): 'linear' or 'nearest'.
        detail_from_direct (bool): If True, the result is the direct reconstruction on the full grid plus a smooth
            correction.  The correction is the difference between the last coarse reconstruction and the block means of the
            direct reconstruction.  The fine detail then comes from the direct reconstruction.
        schedule (str, optional): The schedule of subset counts on the coarse grids, a name in SCHEDULES.  The default is the
            schedule of ``model``.
        seed (int): The seed of the random subsets.
        watch (callable, optional): A function that is called with each coarse model before its reconstruction.
    """
    device = model.torch_device
    iterations = (num_iterations,) * len(factors) if isinstance(num_iterations, int) else num_iterations
    image = previous_factor = None
    for factor, count in zip(factors, iterations):
        coarse = coarse_model(model, factor, sigma_x_factor ** np.log2(factor))
        if schedule is not None:
            coarse.set_params(no_warning=True, partition_sequence=partition_sequence(schedule, count))
        if watch is not None:
            watch(coarse)
        if image is not None:
            image = interpolate_volume(image, coarse.get_params('recon_shape'), previous_factor / factor, interpolation, device)
        coarse_sinogram, coarse_weights = bin_detector(sinogram, weights, factor, device)
        image, _ = coarse.recon(coarse_sinogram, weights=coarse_weights, init_recon=image, max_iterations=count,
                                stop_threshold_change_pct=0, rng=np.random.default_rng(seed), logfile_path=None,
                                print_logs=False)
        previous_factor = factor
    shape = model.get_params('recon_shape')
    if not detail_from_direct:
        return interpolate_volume(image, shape, previous_factor, interpolation, device)
    direct = model.recon_direct(sinogram)
    correction = image - average_blocks(direct, previous_factor, image.shape, device)
    return direct + interpolate_volume(correction, shape, previous_factor, interpolation, device)
