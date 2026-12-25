"""This module makes mbirtorch run a test back kernel in place of its own cone beam back kernel.

Every kernel runs inside mbirtorch's own back projection.  All kernels therefore use the same geometry
arrays, the same batches of views, and the same output array.  Call ``use_kernel`` to choose the kernel of
a model.
"""
import collections
import contextlib
import functools
import os
import types

import torch
from torch.utils import cpp_extension

import mbirtorch.triton_cone as triton_cone
from mbirtorch.cone_beam import _cone_horizontal_data, _cone_vertical_affine

from triton_kernels import buffer_back_kernel, short_formulas_back_kernel

# The test kernels in Triton use the same number of warps and pipeline stages as today's kernel.
TRITON_OPTIONS = dict(num_warps=triton_cone.CONE_BACK_NUM_WARPS, num_stages=triton_cone.CONE_BACK_NUM_STAGES)
# The sinogram copy of the short-formula kernel has this many rows of zeros on both sides.
ROW_MARGIN = 4
# One launch of the buffer kernel uses a buffer of at most this many bytes, or the buffer of one block of slices.
BUFFER_LIMIT_BYTES = 400 * 10**6
# These two numbers must equal the constants with the same names in shared_memory_kernel.cu.
THREADS_PER_PIXEL = 8
ROWS_PER_LOAD = 4
CUDA_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shared_memory_kernel.cu')
# These options let the compiler use the short forms of the square root and the multiply-add, as Triton does.
CUDA_OPTIONS = ('-std=c++17', '-ftz=true', '-prec-sqrt=false', '-prec-div=false', '-fmad=true')

# Each entry gives the block size of one kernel.  shared_memory_kernel.cu explains the four numbers.
KERNELS = {
    'today': dict(BLOCK_P=triton_cone.CONE_BACK_BLOCK_P, BLOCK_L=triton_cone.CONE_BACK_BLOCK_L),
    'short_formulas': dict(BLOCK_P=16, BLOCK_L=64),
    'buffer': dict(BLOCK_P=16, BLOCK_L=64, BLOCK_W=128, ROW_ALIGN=32),
    'shared_16x64': dict(BLOCK_P=16, BLOCK_L=64, BLOCK_W=96, ROW_ALIGN=16),
    'shared_8x128': dict(BLOCK_P=8, BLOCK_L=128, BLOCK_W=160, ROW_ALIGN=8),
    'shared_8x256': dict(BLOCK_P=8, BLOCK_L=256, BLOCK_W=320, ROW_ALIGN=16),
}


class GpuTimer:
    """This class adds up the GPU time of named parts of a program.

    It records a CUDA event before and after each part, so it does not make the program wait for the GPU.  A part can
    contain other parts.  The name of an inner part starts with the name of the outer part, as in 'back/kernel'.
    """

    def __init__(self):
        self.open_parts, self.events = [], []

    @contextlib.contextmanager
    def part(self, name):
        """This context manager measures the GPU work that starts inside its ``with`` block."""
        if not torch.cuda.is_available():
            yield
            return
        self.open_parts.append(name)
        full_name = '/'.join(self.open_parts)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        yield
        end.record()
        self.open_parts.pop()
        self.events.append((full_name, start, end))

    def wrap(self, name, function):
        """This method returns a function that runs ``function`` as the part ``name``."""
        def timed(*args, **kwargs):
            with self.part(name):
                return function(*args, **kwargs)
        return timed

    def seconds(self):
        """This method returns a dictionary with the total time of each part since the last call of this method."""
        if self.events:
            torch.cuda.synchronize()
        totals = collections.defaultdict(float)
        for name, start, end in self.events:
            totals[name] += start.elapsed_time(end) / 1000.0
        self.events = []
        return dict(totals)


class _TimedTritonKernel:
    """This class wraps a Triton kernel so that a GpuTimer measures every launch as the part 'kernel'."""

    def __init__(self, kernel, timer):
        self.kernel, self.timer = kernel, timer

    def __getitem__(self, grid):
        return self.timer.wrap('kernel', self.kernel[grid])


def time_projections(model, timer):
    """This function makes ``timer`` measure every projection of ``model`` and its parts.

    The parts are 'back' and 'forward'.  Each of them contains 'geometry' for the geometry arrays and 'kernel' for the
    kernel.  The part 'back/copy' is the copy of the sinogram.  mbirtorch 0.2.1 has no function for this copy, so the
    part is missing there.
    """
    model.sparse_back_project = timer.wrap('back', model.sparse_back_project)
    model.sparse_forward_project = timer.wrap('forward', model.sparse_forward_project)
    for name, part in (('_cone_horizontal_data', 'geometry'), ('_cone_vertical_affine', 'geometry'),
                       ('_channels_first_copy', 'copy')):
        if hasattr(triton_cone, name):
            setattr(triton_cone, name, timer.wrap(part, getattr(triton_cone, name)))
    for name in ('_cone_back_kernel', '_cone_forward_kernel'):
        setattr(triton_cone, name, _TimedTritonKernel(getattr(triton_cone, name), timer))


def use_kernel(model, name, timer):
    """This function makes ``model`` use the back kernel ``name`` for every later back projection.

    ``name`` is a key of KERNELS.  Any other name stands for the kernel of the mbirtorch in use.  ``timer`` is a
    GpuTimer that measures the parts of a test kernel's back projection.
    """
    own = name == 'today' or name not in KERNELS
    back_function = triton_cone._cone_back_view_batch_triton if own else _back_function(name, timer)
    forward_function = type(model)._view_batch_bodies(model)[0]
    model._view_batch_bodies = lambda: (forward_function, back_function)
    model.create_projectors()


def _back_function(name, timer):
    """This function returns a function that back projects one batch of views with the test kernel ``name``.

    The returned function has the arguments and the output of ``_cone_back_view_batch_triton``.
    """
    launch = {'short_formulas': _launch_short_formulas, 'buffer': _launch_buffer}.get(name, _launch_shared_memory)

    def back_view_batch(sino_batch, pixel_indices, view_params_batch, coeff_power=1, slice_start=0,
                        band_slices=None, plan=None, accumulate_into=None, **a):
        assert coeff_power == 1, 'The test kernels do not compute squared weights.'
        assert (a['det_channel_radius'], a['det_row_radius']) == (1, 1), 'The test kernels need tap radius 1.'
        with timer.part('geometry'):
            geometry = _geometry_arrays(pixel_indices, view_params_batch, a)
        batch = types.SimpleNamespace(
            sino=sino_batch, geometry=geometry,
            num_views=len(view_params_batch), num_pixels=len(pixel_indices),
            num_rows=int(a['num_rows_r']), num_channels=int(a['num_channels']),
            band_len=int(a['num_slices'] if band_slices is None else band_slices), slice_start=int(slice_start),
            scalars=(float(a['delta_voxel_slice']), (int(a['num_slices']) - 1) / 2.0,
                     1.0 / float(a['source_detector_dist'])),
            accumulate=accumulate_into is not None, out=accumulate_into)
        if batch.out is None:
            batch.out = torch.empty((batch.num_pixels, batch.band_len), dtype=torch.float32, device=sino_batch.device)
        launch(batch, KERNELS[name], timer)
        return batch.out

    # mbirtorch reads these attributes.  They give the test kernels the same batches of views as today's kernel.
    today = triton_cone._cone_back_view_batch_triton
    for attribute in ('_mbirtorch_no_compile', '_adds_into_output', '_view_batch_cost', '_view_peak_bytes'):
        setattr(back_view_batch, attribute, getattr(today, attribute))
    return back_view_batch


def _geometry_arrays(pixel_indices, view_params, a):
    """This function returns the eight geometry arrays that every back kernel reads."""
    n_p, centers, w_p_c, weight_scale, pixel_mag, elevation_mag = _cone_horizontal_data(
        pixel_indices, view_params[:, 0], a['num_recon_rows'], a['num_recon_cols'], a['num_channels'],
        a['delta_voxel'], a['delta_voxel_row'], a['delta_det_channel'], a['det_channel_offset'],
        a['magnification'], a['source_detector_dist'], a['use_curved_detector'])
    m0, w_p_r, z_offset = _cone_vertical_affine(
        pixel_mag, view_params[:, 1], a['num_slices'], a['delta_voxel_slice'], a['delta_det_row'],
        a['det_row_offset'], a['recon_slice_offset'], a['num_rows_r'])
    return [t.contiguous() for t in (n_p, centers, w_p_c, weight_scale, m0, w_p_r, elevation_mag, z_offset)]


def _channels_first_copy(sino, row_stride, margin=0):
    """This function returns a copy of the views with shape (views, channels, row_stride).

    Detector row 0 is at index ``margin`` of the last axis.  The entries outside the detector are zero.
    """
    num_views, num_rows, num_channels = sino.shape
    copy = torch.empty((num_views, num_channels, row_stride), dtype=sino.dtype, device=sino.device)
    copy[:, :, :margin] = 0
    copy[:, :, margin + num_rows:] = 0
    copy[:, :, margin:margin + num_rows] = sino.permute(0, 2, 1)
    return copy


def _blocks(extent, block):
    """This function returns the number of blocks that cover ``extent``."""
    return -(-extent // block)


def _launch_short_formulas(b, tile, timer):
    row_stride = b.num_rows + 2 * ROW_MARGIN
    with timer.part('copy'):
        copy = _channels_first_copy(b.sino, row_stride, ROW_MARGIN)
    grid = (_blocks(b.num_pixels, tile['BLOCK_P']), _blocks(b.band_len, tile['BLOCK_L']))
    with timer.part('kernel'):
        short_formulas_back_kernel[grid](
            *b.geometry, copy.view(-1)[ROW_MARGIN:], b.out, b.num_views, b.num_pixels, b.num_channels,
            float(b.num_rows), row_stride, b.band_len, b.slice_start, b.num_channels * row_stride, *b.scalars,
            ACCUMULATE=b.accumulate, ROW_MARGIN=ROW_MARGIN, **tile, **TRITON_OPTIONS)


def _launch_buffer(b, tile, timer):
    row_stride = tile['ROW_ALIGN'] * _blocks(b.num_rows, tile['ROW_ALIGN'])
    with timer.part('copy'):
        copy = _channels_first_copy(b.sino, row_stride)
    p_blocks, l_blocks = _blocks(b.num_pixels, tile['BLOCK_P']), _blocks(b.band_len, tile['BLOCK_L'])
    block_values = p_blocks * tile['BLOCK_P'] * tile['BLOCK_W']          # the buffer size for one block of slices
    step = min(l_blocks, max(1, BUFFER_LIMIT_BYTES // (4 * block_values)))
    buffer = torch.empty(step * block_values, dtype=torch.float32, device=b.sino.device)
    for first in range(0, l_blocks, step):
        with timer.part('kernel'):
            buffer_back_kernel[(p_blocks, min(step, l_blocks - first))](
                *b.geometry, copy, b.out, buffer, b.num_views, b.num_pixels, b.num_channels, b.num_rows, row_stride,
                b.band_len, b.slice_start, first, b.num_channels * row_stride, *b.scalars,
                ACCUMULATE=b.accumulate, **tile, **TRITON_OPTIONS)


def _launch_shared_memory(b, tile, timer):
    row_stride = ROWS_PER_LOAD * _blocks(b.num_rows, ROWS_PER_LOAD)
    with timer.part('copy'):
        copy = _channels_first_copy(b.sino, row_stride)
    kernel = compile_shared_memory_kernel(tuple(tile.items()))
    grid = (_blocks(b.num_pixels, tile['BLOCK_P']), _blocks(b.band_len, tile['BLOCK_L']), 1)
    with timer.part('kernel'):
        kernel(grid=grid, block=(tile['BLOCK_P'] * THREADS_PER_PIXEL, 1, 1),
               args=[*b.geometry, copy, b.out, b.num_views, b.num_pixels, b.num_channels, row_stride, b.band_len,
                     b.slice_start, *b.scalars, int(b.accumulate)])


@functools.lru_cache(maxsize=None)
def compile_shared_memory_kernel(tile):
    """This function compiles shared_memory_kernel.cu for the current GPU with the compiler inside PyTorch.

    ``tile`` holds the (name, value) pairs of one entry of KERNELS.  The result launches the kernel.
    """
    source, options = shared_memory_source(tile)
    return torch.cuda._compile_kernel(source, 'shared_memory_back', nvcc_options=options)


def shared_memory_source(tile):
    """This function returns the source of the shared-memory kernel and the compiler options for one block size."""
    # PyTorch adds the header folder of a CUDA installation to the compile command, and it raises an error if it
    # finds no installation.  The kernel includes no header, so any folder satisfies PyTorch.
    if cpp_extension.CUDA_HOME is None:
        cpp_extension.CUDA_HOME = os.path.dirname(CUDA_SOURCE)
    with open(CUDA_SOURCE) as f:
        source = f.read()
    return source, [*CUDA_OPTIONS, *(f'-D{name}={value}' for name, value in tile)]
