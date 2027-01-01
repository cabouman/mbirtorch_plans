"""Keep large arrays in 16 or 8 bits, and return parts of them in float32.

    error = StoredArray((num_views, num_channels, num_rows), 'int16', device)
    error[first:last] = values            # float32 values are rounded and stored
    values = error[first:last]            # the stored values come back in float32

Every 32 neighboring values along the last axis share one scale, which is a power of two.  The scale is stored as an 8-bit
exponent, so it adds 1/64 to the memory of a 16-bit array.
"""
import collections

import torch

BLOCK = 32                   # number of neighboring values that share one scale
LARGEST_INT16 = 2 ** 15 - 1
LOG8_OCTAVES = 12            # the 8-bit code of a positive value covers this many factors of 2 below the scale
LARGEST_LOG8 = 255           # the code of a value that equals the scale; the code 0 stands for the value 0
SMALLEST_EXPONENT = -111     # the scale of a block is at least 2 ** -111, so that all factors below are normal float32 numbers
FLOAT32_BIAS = 127           # a float32 number stores its exponent plus this number ...
FLOAT32_FRACTION_BITS = 23   # ... above this many bits of the fraction


def power_of_two(exponents):
    """Return 2 ** exponents exactly, as float32, for an int32 tensor."""
    return torch.bitwise_left_shift(exponents + FLOAT32_BIAS, FLOAT32_FRACTION_BITS).view(torch.float32)


def with_full_blocks(values):
    """Add zeros at the end of the last axis, so that its length is a multiple of BLOCK."""
    missing = -values.shape[-1] % BLOCK
    return torch.nn.functional.pad(values, (0, missing)) if missing else values


def in_blocks(values):
    """Divide the last axis into blocks.  Zeros fill the last block."""
    return with_full_blocks(values).unflatten(-1, (-1, BLOCK))


def block_exponents(blocks):
    """Return, for each block, the smallest exponent whose power of two exceeds all absolute values."""
    bits = blocks.abs().amax(dim=-1).view(torch.int32)
    return (torch.bitwise_right_shift(bits, FLOAT32_FRACTION_BITS) - FLOAT32_BIAS + 1).clamp(min=SMALLEST_EXPONENT)


def encode_int16(values):
    """Return the 16-bit integers and the exponents of float32 values."""
    blocks = in_blocks(values)
    exponents = block_exponents(blocks)
    codes = torch.round(blocks * power_of_two(15 - exponents)[..., None]).clamp(-LARGEST_INT16, LARGEST_INT16)
    return codes.to(torch.int16).flatten(-2), exponents.to(torch.int8)


def decode_int16(codes, exponents):
    """Return the stored values in float32, including the zeros that fill the last block."""
    blocks = codes.unflatten(-1, (-1, BLOCK)).to(torch.float32)
    return (blocks * power_of_two(exponents.to(torch.int32) - 15)[..., None]).flatten(-2)


def encode_log8(values):
    """Return 8-bit codes and exponents of values that are not negative.

    The code is the logarithm of the value, so the relative error is at most 1.7%.  A positive value that is smaller than the
    code covers is rounded up to the smallest value of the code.
    """
    blocks = in_blocks(values)
    exponents = block_exponents(blocks)
    steps_per_octave = (LARGEST_LOG8 - 1) / LOG8_OCTAVES
    relative = (blocks * power_of_two(-exponents)[..., None]).clamp(min=torch.finfo(torch.float32).tiny)
    codes = torch.round(LARGEST_LOG8 + torch.log2(relative) * steps_per_octave).clamp(1, LARGEST_LOG8)
    return torch.where(blocks > 0, codes, 0).to(torch.uint8).flatten(-2), exponents.to(torch.int8)


def decode_log8(codes, exponents):
    """Return the stored values in float32, including the zeros that fill the last block."""
    steps_per_octave = (LARGEST_LOG8 - 1) / LOG8_OCTAVES
    blocks = codes.unflatten(-1, (-1, BLOCK)).to(torch.float32)
    values = torch.where(blocks > 0, torch.exp2((blocks - LARGEST_LOG8) / steps_per_octave), 0.0)
    return (values * power_of_two(exponents.to(torch.int32))[..., None]).flatten(-2)


def keep_float32(values):
    """Return the values themselves, with zeros that fill the last block, and no exponents."""
    return with_full_blocks(values), None


def read_float32(values, exponents):
    """Return the values themselves."""
    return values


Format = collections.namedtuple('Format', ['encode', 'decode', 'dtype'])
FORMATS = {
    'int16': Format(encode_int16, decode_int16, torch.int16),
    'log8': Format(encode_log8, decode_log8, torch.uint8),
    'float32': Format(keep_float32, read_float32, torch.float32),
}


class StoredArray:
    """An array whose values are stored in one of FORMATS.  The first index selects views or voxel cylinders.

    The class offers the attributes of a float32 tensor that the prior functions of mbirtorch use.

    Args:
        shape (tuple): The shape of the array.
        name (str): A key of FORMATS.
        device: The device of the stored values.  All values are zero at the start.
    """
    dtype = torch.float32

    def __init__(self, shape, name, device):
        self.shape, self.format, self.device = tuple(shape), FORMATS[name], torch.device(device)
        num_blocks = -(-self.shape[-1] // BLOCK)
        self.codes = torch.zeros((*self.shape[:-1], num_blocks * BLOCK), dtype=self.format.dtype, device=device)
        self.exponents = None
        if self.format.dtype != torch.float32:
            self.exponents = torch.zeros((*self.shape[:-1], num_blocks), dtype=torch.int8, device=device)

    @staticmethod
    def element_size():
        """Return the number of bytes of a value that is read."""
        return 4

    def parts(self, index):
        """Return the codes and the exponents at the index ``index`` of the first axis."""
        return self.codes[index], None if self.exponents is None else self.exponents[index]

    def set_parts(self, index, codes, exponents):
        """Store codes and exponents that the function ``format.encode`` returned."""
        self.codes[index] = codes
        if exponents is not None:
            self.exponents[index] = exponents

    def without_fill(self, values):
        """Remove the zeros that fill the last block."""
        return values[..., :self.shape[-1]].contiguous()

    def __getitem__(self, index):
        """Return values in float32.  The index is a slice, a tensor of positions, or (..., positions, :)."""
        if isinstance(index, tuple):
            index = index[1]
        return self.without_fill(self.format.decode(*self.parts(index)))

    def __setitem__(self, index, values):
        self.set_parts(index, *self.format.encode(values))


def coarse_positions(length, factor):
    """Return about ``length / factor`` sample positions that include both ends of a line with ``length`` samples."""
    return torch.linspace(0, length - 1, -(-(length - 1) // factor) + 1).round().long().unique()


class InterpolatedCylinders:
    """Keep a smooth volume at every n-th voxel along each axis, and return voxel cylinders by linear interpolation.

    Args:
        recon_shape (tuple): The shape (rows, columns, slices) of the full volume.
        factor (int): The distance between two samples, in voxels.
        name (str): The format of the samples, which is a key of FORMATS.
        device: The device of the samples.
    """

    def __init__(self, recon_shape, factor, name, device):
        self.recon_shape = tuple(recon_shape)
        self.positions = [coarse_positions(length, factor) for length in recon_shape]
        self.neighbors = [self._neighbors(positions, length, device)
                          for positions, length in zip(self.positions, recon_shape)]
        self.device = device
        rows, cols, slices = self.positions
        self.samples = StoredArray((len(rows) * len(cols), len(slices)), name, device)

    @staticmethod
    def _neighbors(positions, length, device):
        """Return, for each voxel on a line, the number of the sample after it and the weight of this sample."""
        target = torch.arange(length)
        after = torch.searchsorted(positions, target).clamp(1, len(positions) - 1)
        weight = (target - positions[after - 1]) / (positions[after] - positions[after - 1])
        return after.to(device), weight.to(device, torch.float32)

    def sample_pixels(self):
        """Return the pixel indices of the cylinders that hold samples."""
        rows, cols, _ = self.positions
        return (rows[:, None] * self.recon_shape[1] + cols).flatten().to(self.device)

    def set_samples(self, index, cylinders):
        """Store the samples of the cylinders at the positions ``index`` of ``sample_pixels``."""
        self.samples[index] = cylinders[:, self.positions[2].to(self.device)]

    def __getitem__(self, pixel_indices):
        (row_after, row_weight), (col_after, col_weight), (slice_after, slice_weight) = self.neighbors
        row, col = pixel_indices // self.recon_shape[1], pixel_indices % self.recon_shape[1]
        num_cols = len(self.positions[1])

        def between_columns(sample_row):
            first = sample_row * num_cols + col_after[col] - 1
            return torch.lerp(self.samples[first], self.samples[first + 1], col_weight[col][:, None])
        values = torch.lerp(between_columns(row_after[row] - 1), between_columns(row_after[row]), row_weight[row][:, None])
        return torch.lerp(values[:, slice_after - 1], values[:, slice_after], slice_weight)
