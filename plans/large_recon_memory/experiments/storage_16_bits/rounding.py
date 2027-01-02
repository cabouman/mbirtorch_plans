"""Round the large arrays of ``recon`` to the values that a 16-bit format can store.

The arrays stay in float32, so these functions show the effect of a format on the result but save no memory.

    with RoundedStorage(model, {'error': int16, 'recon': int16}):
        recon, _ = model.recon(sinogram, weights=weights)

Every format works on blocks.  A block is one view of a sinogram or one voxel cylinder of a volume.  A format with the name
ending in '_short' uses blocks of 32 neighboring values along the last axis instead.
"""
import functools

import torch

FLOAT16_LARGEST_EXPONENT = 15   # a block is scaled so that its largest value is at most 2 ** 15, which float16 can hold
LOG8_OCTAVES = 12               # a code of 8 bits for positive values covers this many factors of 2 below the largest value
BLOCKS_AT_A_TIME = {2: 65536, 3: 32}     # cylinders (2 axes) or views (3 axes) that are rounded at a time
SHORT_BLOCK = 32                # number of values in a short block
MODES = 8                       # number of low-frequency cosine modes along each axis that stay in float32


def block_scale(blocks):
    """Return the smallest power of two that is at least the largest absolute value of each block.

    The blocks are the first axis.  With a power of two, a value that is already rounded does not change when it is rounded
    again, unless the block needs a larger scale.
    """
    largest = blocks.abs().flatten(1).amax(dim=1).clamp_min(torch.finfo(torch.float32).tiny)
    return torch.exp2(torch.ceil(torch.log2(largest))).reshape((-1,) + (1,) * (blocks.ndim - 1))


def integer(blocks, bits, random=False):
    """Round to integers of ``bits`` bits with one scale for each block.

    If ``random`` is True, a value is rounded up or down at random, so that the mean of the result is the value.
    """
    top = 2 ** (bits - 1)
    steps = blocks / block_scale(blocks) * top
    if random:
        below = torch.floor(steps)
        steps = below + (torch.rand_like(steps) < steps - below)
    else:
        steps = torch.round(steps)
    return steps.clamp_(-top, top - 1) * block_scale(blocks) / top


def float16(blocks):
    """Round to float16 with one scale for each block."""
    scale = block_scale(blocks) / 2 ** FLOAT16_LARGEST_EXPONENT
    return (blocks / scale).to(torch.float16).to(torch.float32) * scale


def log8(blocks):
    """Round positive values to 8 bits with a constant relative step of about 3%.  Zero stays zero.

    The code is the logarithm of the value relative to the scale of its block.  Smaller values than the code covers are
    rounded up to its smallest value.
    """
    steps_per_octave = 254 / LOG8_OCTAVES
    scale = block_scale(blocks)
    code = torch.round(torch.log2(blocks / scale) * steps_per_octave).clamp_min(-254)
    return torch.where(blocks > 0, torch.exp2(code / steps_per_octave) * scale, 0)


def in_short_blocks(rounding, blocks):
    """Apply the function ``rounding`` with one scale for every SHORT_BLOCK neighboring values along the last axis."""
    length = blocks.shape[-1]
    padded = torch.nn.functional.pad(blocks, (0, -length % SHORT_BLOCK))
    return rounding(padded.reshape(-1, SHORT_BLOCK)).reshape(padded.shape)[..., :length]


def cosine_modes(length, count, device):
    """Return the first ``count`` orthonormal cosine modes of a line with ``length`` samples, as the rows of a matrix."""
    samples = (torch.arange(length, device=device, dtype=torch.float64) + 0.5) * torch.pi / length
    modes = torch.cos(torch.arange(count, device=device, dtype=torch.float64)[:, None] * samples)
    return (modes / modes.norm(dim=1, keepdim=True)).to(torch.float32)


def low_frequencies(blocks):
    """Return the part of each block that its low-frequency cosine modes describe."""
    for axis in range(1, blocks.ndim):
        modes = cosine_modes(blocks.shape[axis], min(MODES, blocks.shape[axis]), blocks.device)
        blocks = torch.movedim(torch.movedim(blocks, axis, -1) @ modes.T @ modes, -1, axis)
    return blocks


def after_modes(rounding, blocks):
    """Keep the low-frequency modes of each block in float32, and round only the rest with the function ``rounding``."""
    low = low_frequencies(blocks)
    return low + rounding(blocks - low)


FORMATS = {
    'float16': float16,
    'int16': functools.partial(integer, bits=16),
    'int16_random': functools.partial(integer, bits=16, random=True),
    'int16_short': functools.partial(in_short_blocks, functools.partial(integer, bits=16)),
    'int16_short_random': functools.partial(in_short_blocks, functools.partial(integer, bits=16, random=True)),
    'int12_short': functools.partial(in_short_blocks, functools.partial(integer, bits=12)),
    'int12_short_random': functools.partial(in_short_blocks, functools.partial(integer, bits=12, random=True)),
    'int24_short': functools.partial(in_short_blocks, functools.partial(integer, bits=24)),
    'int8': functools.partial(integer, bits=8),
    'log8': log8,
    'modes_float16': functools.partial(after_modes, float16),
    'modes_int16': functools.partial(after_modes, functools.partial(integer, bits=16)),
}


def coarse_positions(length, factor):
    """Return about ``length / factor`` sample positions that include both ends of a line with ``length`` samples."""
    return torch.linspace(0, length - 1, -(-(length - 1) // factor) + 1).round().long().unique()


def interpolate(values, positions, length, axis):
    """Interpolate linearly along one axis from the samples at ``positions`` to all ``length`` samples."""
    target = torch.arange(length)
    upper = torch.searchsorted(positions, target).clamp(1, len(positions) - 1)
    fraction = (target - positions[upper - 1]) / (positions[upper] - positions[upper - 1])
    shape = [1] * values.ndim
    shape[axis] = length
    fraction, upper = fraction.to(values).reshape(shape), upper.to(values.device)
    return torch.lerp(values.index_select(axis, upper - 1), values.index_select(axis, upper), fraction)


def write_coarse_hessian(hessian, model, weights, factor, kernel_order=None):
    """Compute the Hessian diagonal at every ``factor``-th voxel along each axis, and interpolate it into ``hessian``.

    ``hessian`` has the shape (pixels, slices).  ``weights`` is the weights tensor on the device of the model, and
    ``kernel_order`` is the order in which it is stored.
    """
    num_rows, num_cols, num_slices = model.get_params('recon_shape')
    rows, cols, slices = (coarse_positions(n, factor) for n in (num_rows, num_cols, num_slices))
    pixels = (rows[:, None] * num_cols + cols).flatten().to(weights.device)
    values = model.sparse_back_project(weights, pixels, coeff_power=2, kernel_order=kernel_order)
    values = values[:, slices.to(weights.device)].reshape(len(rows), len(cols), len(slices))
    values = interpolate(interpolate(values, rows, num_rows, 0), cols, num_cols, 1).reshape(len(hessian), len(slices))
    for into, coarse in zip(hessian.split(BLOCKS_AT_A_TIME[2]), values.split(BLOCKS_AT_A_TIME[2])):
        into.copy_(interpolate(coarse, slices, num_slices, 1))


class RoundedStorage:
    """Round arrays of ``recon`` at every point where the loop would write them to storage.

    Args:
        model: An mbirtorch model that uses one device.
        formats (dict): The rounding function of each array.  The keys are 'weights', 'hessian', 'error' (the error
            sinogram), 'recon', and 'projected_update' (the projection of the update of one subset).  For 'hessian', an
            integer is also allowed.  It gives the factor of a coarser grid.

    The weights and the Hessian are rounded once.  The error sinogram is rounded after every subset.  The reconstruction is
    rounded after every subset at the cylinders of this subset.
    """

    def __init__(self, model, formats):
        self.model = model
        self.formats = formats
        self.in_update = False
        self.error = None      # the stored error sinogram

    def __enter__(self):
        for name in ('_vcd_recon', 'create_vcd_subset_updater', 'sparse_forward_project'):
            original = getattr(self.model, name)
            run = functools.partial(getattr(self, 'run_' + name.strip('_')), original)
            setattr(self.model, name, functools.wraps(original)(run))
        return self

    def __exit__(self, *exception):
        for name in ('_vcd_recon', 'create_vcd_subset_updater', 'sparse_forward_project'):
            self.model.__dict__.pop(name, None)

    def rounded(self, name, array):
        """Return the array with rounded values.  It uses little temporary memory besides the result."""
        rounding = self.formats.get(name)
        if rounding is None:
            return array
        result = torch.empty_like(array)
        self.write(result, array, rounding)
        return result

    def round_in_place(self, name, array):
        rounding = self.formats.get(name)
        if rounding is not None:
            self.write(array, array, rounding)

    @staticmethod
    def write(target, source, rounding):
        for into, blocks in zip(*(array.split(BLOCKS_AT_A_TIME[array.ndim]) for array in (target, source))):
            into.copy_(rounding(blocks))

    def run_vcd_recon(self, original, sinogram, *args, weights=None, **kwargs):
        if weights is not None:
            weights = self.rounded('weights', torch.as_tensor(weights))
        return original(sinogram, *args, weights=weights, **kwargs)

    def run_create_vcd_subset_updater(self, original, fm_hessian, weights, *args, **kwargs):
        fm_hessian = self.model._as_shards(fm_hessian, self.model.recon_placement)
        rounding, order = self.formats.get('hessian'), kwargs.get('kernel_order')
        if isinstance(rounding, int):
            weights_tensor = self.model._as_shards(weights, self.model.sino_placement).tensors[0]
            write_coarse_hessian(fm_hessian.tensors[0], self.model, weights_tensor, rounding, order)
        else:
            self.round_in_place('hessian', fm_hessian.tensors[0])
        update = original(fm_hessian, weights, *args, **kwargs)
        started = False

        @functools.wraps(update)     # this also copies the function attributes stage_halos and stage_pair_lists
        def rounded_update(flat_recon, error_sinogram, pixel_indices, **options):
            nonlocal started
            recon, error = flat_recon.tensors[0], error_sinogram.tensors[0]
            if not started:
                self.round_in_place('recon', recon)
                self.round_in_place('error', error)
                started = True
                self.error = error if order is None else order.usual_view(error)
            self.in_update = True
            result = update(flat_recon, error_sinogram, pixel_indices, **options)
            self.in_update = False
            if 'recon' in self.formats:
                pixels = torch.as_tensor(pixel_indices, dtype=torch.int64, device=recon.device)
                # A subset can hold a pixel twice.  Both copies get the same value.
                recon[pixels] = self.rounded('recon', recon[pixels])
            self.round_in_place('error', error)
            return result
        return rounded_update

    def run_sparse_forward_project(self, original, *args, **kwargs):
        projection = original(*args, **kwargs)
        if self.in_update:
            self.round_in_place('projected_update', projection.tensors[0])
        return projection
