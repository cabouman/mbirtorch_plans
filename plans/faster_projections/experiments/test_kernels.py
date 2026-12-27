"""This module makes mbirtorch run a test kernel in place of one of its own kernels.

Most test kernels are for cone beam.  The kernels in PARALLEL_BACK_KERNELS and PARALLEL_FORWARD_KERNELS are for
ordinary parallel beam.

Every kernel runs inside mbirtorch's own projection.  All kernels of one direction therefore use the same geometry
arrays and the same batches of views.  Call ``use_kernel`` to choose the kernel of a model.
"""
import collections
import contextlib
import functools
import os
import re
import textwrap
import types

import torch
from torch.utils import cpp_extension

import mbirtorch.triton_cone as triton_cone
import mbirtorch.triton_multiaxis as triton_multiaxis
import mbirtorch.triton_parallel as triton_parallel
from mbirtorch.cone_beam import _cone_horizontal_data, _cone_vertical_affine

import triton_kernels
from triton_kernels import (adjacent_slices_back_kernel, buffer_back_kernel, short_formulas_back_kernel,
                            short_index_forward_kernel)

# The test kernels in Triton use the same number of warps and pipeline stages as today's kernels.
TRITON_OPTIONS = dict(num_warps=triton_cone.CONE_BACK_NUM_WARPS, num_stages=triton_cone.CONE_BACK_NUM_STAGES)
TRITON_FORWARD_OPTIONS = dict(num_warps=triton_cone.CONE_FWD_NUM_WARPS, num_stages=triton_cone.CONE_FWD_NUM_STAGES)
# The sinogram copy of the short-formula kernel has this many rows of zeros on both sides.
ROW_MARGIN = 4
# One launch of the buffer kernel uses a buffer of at most this many bytes, or the buffer of one block of slices.
BUFFER_LIMIT_BYTES = 400 * 10**6
# These numbers must equal the constants with the same names in shared_memory_back.cu and shared_memory_forward.cu.  An
# entry of BACK_KERNELS can give another value of THREADS_PER_PIXEL.
THREADS_PER_PIXEL = 8
ROWS_PER_LOAD = 4
SLICES_PER_LOAD = 4
FOLDER = os.path.dirname(os.path.abspath(__file__))
# These options let the compiler use the short forms of the square root and the multiply-add, as Triton does.
# HIP_OPTIONS are the options with the same meaning of the compiler for AMD GPUs.
CUDA_OPTIONS = ('-std=c++17', '-ftz=true', '-prec-sqrt=false', '-prec-div=false', '-fmad=true')
HIP_OPTIONS = ('-std=c++17', '-fgpu-flush-denormals-to-zero', '-fno-hip-fp32-correctly-rounded-divide-sqrt',
               '-ffp-contract=fast')

# Each entry gives the block size of one back kernel.  shared_memory_back.cu explains the numbers.  The entry 'today' is
# mbirtorch's own kernel.
BACK_KERNELS = {
    'today': dict(BLOCK_P=16, BLOCK_L=64),
    'short_formulas': dict(BLOCK_P=16, BLOCK_L=64),
    'buffer': dict(BLOCK_P=16, BLOCK_L=64, BLOCK_W=128, ROW_ALIGN=32),
    'shared_16x64': dict(BLOCK_P=16, BLOCK_L=64, BLOCK_W=96, ROW_ALIGN=16),
    'shared_8x128': dict(BLOCK_P=8, BLOCK_L=128, BLOCK_W=160, ROW_ALIGN=8),
    'shared_8x256': dict(BLOCK_P=8, BLOCK_L=256, BLOCK_W=320, ROW_ALIGN=16),
    # These three kernels use the same shared memory for more threads.  An AMD GPU can then keep more threads ready.
    'shared_16x64_more_threads': dict(BLOCK_P=16, BLOCK_L=64, BLOCK_W=128, ROW_ALIGN=16, THREADS_PER_PIXEL=16),
    'shared_8x128_more_threads': dict(BLOCK_P=8, BLOCK_L=128, BLOCK_W=192, ROW_ALIGN=16, THREADS_PER_PIXEL=16),
    'shared_8x256_more_threads': dict(BLOCK_P=8, BLOCK_L=256, BLOCK_W=384, ROW_ALIGN=16, THREADS_PER_PIXEL=32),
}
# Each entry gives the settings of one forward kernel.  triton_kernels.py and shared_memory_forward.cu explain them.
# The values of BLOCK_K are large enough if a slice covers at least 0.888 detector rows, as in the nightly case.
SHORT_INDEX_FORWARD = dict(BLOCK_P=triton_cone.CONE_FWD_BLOCK_P, BLOCK_R=triton_cone.CONE_FWD_BLOCK_R,
                           PROGRAM_ROWS=1024, VIEW_GROUP=4)
SHARED_FORWARD = dict(BLOCK_P=32, GROUP=4, BLOCK_R=1024, BLOCK_K=1160, THREADS=128, VIEW_GROUP=4, KEEP_SUMS=1, SORTED=0)
FORWARD_KERNELS = {
    'today': dict(BLOCK_P=triton_cone.CONE_FWD_BLOCK_P, BLOCK_R=triton_cone.CONE_FWD_BLOCK_R),
    'triton_128_rows': {**SHORT_INDEX_FORWARD, 'PROGRAM_ROWS': triton_cone.CONE_FWD_BLOCK_R, 'VIEW_GROUP': 1},
    'triton_all_rows': {**SHORT_INDEX_FORWARD, 'VIEW_GROUP': 1},
    'triton_2_views': {**SHORT_INDEX_FORWARD, 'VIEW_GROUP': 2},
    'triton_4_views': SHORT_INDEX_FORWARD,
    'triton_8_views': {**SHORT_INDEX_FORWARD, 'VIEW_GROUP': 8},
    'triton_16_views': {**SHORT_INDEX_FORWARD, 'VIEW_GROUP': 16},
    'cuda': SHARED_FORWARD,
    'cuda_512_rows': {**SHARED_FORWARD, 'BLOCK_R': 512, 'BLOCK_K': 592},
    'cuda_1_view': {**SHARED_FORWARD, 'VIEW_GROUP': 1},
    'cuda_no_sums': {**SHARED_FORWARD, 'KEEP_SUMS': 0},
    'cuda_sorted': {**SHARED_FORWARD, 'SORTED': 1},
    # These three kernels use less shared memory for each thread, for the same reason as the last three back kernels.
    'cuda_sorted_more_threads': {**SHARED_FORWARD, 'SORTED': 1, 'THREADS': 256},
    'cuda_sorted_2_columns': {**SHARED_FORWARD, 'SORTED': 1, 'GROUP': 2},
    'cuda_sorted_512_rows': {**SHARED_FORWARD, 'SORTED': 1, 'BLOCK_R': 512, 'BLOCK_K': 592},
}
# Each entry gives the settings of one kernel for ordinary parallel beam.  The C++ kernels are in the files
# shared_memory_parallel_forward.cu and shared_memory_parallel_back.cu, which explain the settings and the method.  The
# kernels in Triton use the same method.  VIEWS is the number of views that share one order of the pixel columns.  WARPS
# is the number of warps of a program.
SUMS_CUDA = dict(VIEWS=2, BLOCK_P=64, THREADS=128, COLUMNS=1, KEEP_SUMS=1)
GROUP_TRITON = dict(VIEWS=2, BLOCK_P=64, WARPS=2)
# The kernels whose names start with "stores" use another method.  parallel_forward_store_kernel of triton_kernels.py
# explains it.
STORES_TRITON = dict(VIEW_GROUP=8, BLOCK_C=16, BLOCK_R=256, WARPS=1)
PARALLEL_FORWARD_KERNELS = {
    'sums_cuda_1_view': {**SUMS_CUDA, 'VIEWS': 1},
    'sums_cuda_2_views': SUMS_CUDA,
    'sums_cuda_4_views': {**SUMS_CUDA, 'VIEWS': 4},
    'sums_cuda_2_views_32_columns': {**SUMS_CUDA, 'BLOCK_P': 32},
    'sums_cuda_2_views_128_columns': {**SUMS_CUDA, 'BLOCK_P': 128},
    'sums_cuda_2_views_read_ahead': {**SUMS_CUDA, 'COLUMNS': 2},
    'sums_cuda_2_views_more_threads': {**SUMS_CUDA, 'THREADS': 256},
    'sums_cuda_4_views_more_threads': {**SUMS_CUDA, 'VIEWS': 4, 'THREADS': 256},
    'sums_triton_1_view': {**GROUP_TRITON, 'VIEWS': 1},
    'sums_triton_2_views': GROUP_TRITON,
    'sums_triton_4_views': {**GROUP_TRITON, 'VIEWS': 4},
    'sums_triton_2_views_4_warps': {**GROUP_TRITON, 'WARPS': 4},
    'sums_triton_4_views_4_warps': {**GROUP_TRITON, 'VIEWS': 4, 'WARPS': 4},
    'stores_triton': STORES_TRITON,
    'stores_triton_1_view': {**STORES_TRITON, 'VIEW_GROUP': 1},
    'stores_triton_8_channels': {**STORES_TRITON, 'BLOCK_C': 8},
    'stores_triton_32_channels': {**STORES_TRITON, 'BLOCK_C': 32},
    'stores_triton_128_rows': {**STORES_TRITON, 'BLOCK_R': 128},
    'stores_triton_512_rows': {**STORES_TRITON, 'BLOCK_R': 512},
    'stores_triton_1024_rows': {**STORES_TRITON, 'BLOCK_R': 1024, 'WARPS': 2},
    # These entries use the first kernel for projections with at most MOST_COLUMNS pixel columns, and the second kernel
    # for projections with more pixel columns.  Of the partitions with 4, 16, 64, and 128 subsets, the last two have at
    # most 20,000 pixel columns in each subset in the nightly case.
    'stores_or_sums_triton': dict(MOST_COLUMNS=20000, KERNELS=('stores_triton', 'sums_triton_2_views')),
    'stores_or_sums_cuda': dict(MOST_COLUMNS=20000, KERNELS=('stores_triton', 'sums_cuda_4_views')),
}
CHANNELS_CUDA = dict(VIEWS=4, BLOCK_P=64, THREADS=128)
PARALLEL_BACK_KERNELS = {
    'channels_cuda_2_views': {**CHANNELS_CUDA, 'VIEWS': 2},
    'channels_cuda_4_views': CHANNELS_CUDA,
    'channels_cuda_4_views_more_threads': {**CHANNELS_CUDA, 'THREADS': 256},
    'channels_triton_2_views': GROUP_TRITON,
    'channels_triton_4_views': {**GROUP_TRITON, 'VIEWS': 4},
    'channels_triton_4_views_4_warps': {**GROUP_TRITON, 'VIEWS': 4, 'WARPS': 4},
}
# One block of these kernels computes at most this many detector rows.
PARALLEL_BLOCK_ROWS = 1024
# The sort key of a pixel column is a 16-bit integer, because such integers are the fastest to sort.
SORT_KEYS = 2**16
# Two pixel columns with the same channel are sorted by the shift from the first to the last view of the group.  Shifts
# that differ by less than one channel divided by this number count as equal.
SHIFT_STEPS = 8
# Each entry gives a back kernel and a forward kernel that a reconstruction uses together.  The version
# branch_shared_memory uses the fastest kernels on each GPU.  The last seven entries are for ordinary parallel beam.
FASTEST_ON_H100 = ('shared_8x128', 'cuda_sorted')
FASTEST_ON_MI210 = ('shared_8x256_more_threads', 'cuda_sorted_2_columns')
KERNEL_PAIRS = {'final_shared_memory': FASTEST_ON_H100,
                'branch_shared_memory': FASTEST_ON_H100 if torch.version.hip is None else FASTEST_ON_MI210,
                **{f'both_{name}': (f'channels_{name}', f'sums_{name}')
                   for name in ('cuda_2_views', 'cuda_4_views', 'triton_2_views', 'triton_4_views')},
                'both_triton_stores': ('channels_triton_4_views', 'stores_triton'),
                'both_triton_stores_or_sums': ('channels_triton_4_views', 'stores_or_sums_triton'),
                'both_cuda_stores_or_sums': ('channels_cuda_4_views', 'stores_or_sums_cuda')}


# These are the functions of mbirtorch that compute the geometry arrays, and the kernels in Triton.
GEOMETRY_FUNCTIONS = {
    triton_cone: ('_cone_horizontal_data', '_cone_vertical_affine'),
    triton_multiaxis: ('_multiaxis_horizontal_data', '_multiaxis_vertical_terms'),
    triton_parallel: ('_parallel_hfan_math',),
}
KERNELS = {
    triton_cone: ('_cone_back_kernel', '_cone_forward_kernel'),
    triton_multiaxis: ('_multiaxis_back_kernel', '_multiaxis_forward_kernel'),
    triton_parallel: ('_parallel_back_kernel', '_parallel_forward_kernel', '_parallel_forward_sorted_kernel'),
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
        # With wraps, the new function has the signature of ``function``.  mbirtorch reads the signatures of the
        # projection methods, in order to find out whether they accept the order of the kernels.
        @functools.wraps(function)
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
    part is missing there.  The parts 'back/order' and 'forward/order' are the sorting of the pixels by some of the test
    kernels.  mbirtorch's own forward kernel for ordinary parallel beam also sorts the pixels.  Its versions before
    new_kernels have no function for this, so the part is missing for them.
    """
    model.sparse_back_project = timer.wrap('back', model.sparse_back_project)
    model.sparse_forward_project = timer.wrap('forward', model.sparse_forward_project)
    for module, names in GEOMETRY_FUNCTIONS.items():
        for name in names:
            setattr(module, name, timer.wrap('geometry', getattr(module, name)))
    for module, names in KERNELS.items():
        for name in names:
            setattr(module, name, _TimedTritonKernel(getattr(module, name), timer))
    if hasattr(triton_cone, '_channels_first_copy'):
        triton_cone._channels_first_copy = timer.wrap('copy', triton_cone._channels_first_copy)
    if hasattr(triton_parallel, '_pixels_by_channel'):
        triton_parallel._pixels_by_channel = timer.wrap('order', triton_parallel._pixels_by_channel)


def use_kernel(model, name, timer):
    """This function makes ``model`` use the kernel ``name`` for every later projection.

    ``name`` is a key of BACK_KERNELS or FORWARD_KERNELS for cone beam, a key of PARALLEL_BACK_KERNELS or
    PARALLEL_FORWARD_KERNELS for ordinary parallel beam, or a key of KERNEL_PAIRS.  Except with a key of KERNEL_PAIRS,
    the projections in the other direction use mbirtorch's own kernel.  For any other name, and for 'today', both
    directions use mbirtorch's own kernels.  ``timer`` is a GpuTimer that measures the parts of a projection with a test
    kernel.
    """
    forward_function, back_function = type(model)._view_batch_bodies(model)
    back_name, forward_name = KERNEL_PAIRS.get(name, (name, name))
    if back_name != 'today' and back_name in BACK_KERNELS:
        back_function = _back_function(back_name, timer)
    if forward_name != 'today' and forward_name in FORWARD_KERNELS:
        forward_function = _forward_function(forward_name, timer)
    if back_name in PARALLEL_BACK_KERNELS:
        back_function = _parallel_back_function(back_name, timer)
    if forward_name in PARALLEL_FORWARD_KERNELS:
        forward_function = _parallel_forward_function(forward_name, timer)
    if forward_name.startswith('stores'):
        triton_parallel.KernelOrder.zeros = _sinogram_without_values
    model._view_batch_bodies = lambda: (forward_function, back_function)
    model.create_projectors()


def _sinogram_without_values(order, num_views, device):
    """This function replaces KernelOrder.zeros for a forward kernel that writes every value of the detector rows.

    Only the other rows of the sinogram hold zeros.  The replacement works for one GPU.
    """
    stored = torch.empty((int(num_views), order.num_channels, order.stored_rows), dtype=torch.float32, device=device)
    for rows in order.rows_of_zeros(stored):
        rows.zero_()
    return stored


def use_rows_of_zeros(first_row, multiple):
    """This function changes the number of rows of zeros that mbirtorch stores around the detector rows of a sinogram.

    Each channel then has ``first_row`` rows of zeros before the first detector row.  The number of rows that it stores
    is a multiple of ``multiple``.  The function needs the version of mbirtorch with stage 5.
    """
    from mbirtorch.projectors import KernelOrder
    from mbirtorch._utils import padded_kernel_width

    class OtherOrder(KernelOrder):
        def __init__(self, num_rows, num_channels, row_margin):
            super().__init__(num_rows, num_channels, row_margin)
            # The forward kernel computes a multiple of 16 rows.  The back kernel reads row_margin rows after the last
            # detector row.
            needed_rows = first_row + max(padded_kernel_width(num_rows), num_rows + row_margin)
            self.first_row, self.stored_rows = first_row, -(-needed_rows // multiple) * multiple

    triton_cone.KernelOrder = OtherOrder


def use_back_blocks(columns, slices, warps):
    """This function changes how mbirtorch's back kernel for cone beam divides its work.

    Each program then computes ``slices`` slices of ``columns`` pixel columns with ``warps`` warps.
    """
    triton_cone.CONE_BACK_BLOCK_P, triton_cone.CONE_BACK_BLOCK_L = columns, slices
    triton_cone.CONE_BACK_NUM_WARPS = warps
    triton_cone.CONE_BACK_MIN_TILE = min(columns, slices, triton_cone.CONE_BACK_MIN_TILE)


def use_adjacent_slices(columns, slices, warps, rows_together=False):
    """This function makes mbirtorch use ``adjacent_slices_back_kernel`` for every back projection in cone beam.

    Each program then computes ``slices`` slices of ``columns`` pixel columns with ``warps`` warps.  The kernel's
    docstring describes ``rows_together``.  The function needs the version of mbirtorch with stage 5.
    """
    threads_per_warp = 32 if torch.version.hip is None else 64

    class Launcher:
        def __getitem__(self, grid):
            def launch(*args, BLOCK_L, **constants):
                group_slices = min(threads_per_warp, BLOCK_L)
                adjacent_slices_back_kernel[grid](*args, GROUPS=BLOCK_L // group_slices, GROUP_SLICES=group_slices,
                                                  ROWS_TOGETHER=rows_together, **constants)
            return launch

    use_back_blocks(columns, slices, warps)
    triton_cone._cone_back_kernel = Launcher()


def use_smaller_blocks(slices):
    """This function limits the number of slices that one program of mbirtorch's back kernels computes.

    The kernels for cone beam and multi-axis parallel beam then compute at most ``slices`` slices of a pixel column in
    one program.  Each program computes more pixel columns instead.  The number of slices per thread stays the same.
    The function needs the version adjacent_slices of time_kernels.py or a later one.
    """
    block_sizes = triton_cone._back_block_sizes
    for module in (triton_cone, triton_multiaxis):
        module._back_block_sizes = lambda num_slices, num_warps: block_sizes(min(num_slices, slices), num_warps)


def read_rows_together():
    """This function changes the order of the reads in the back kernels for cone beam and multi-axis parallel beam.

    The reads for the row taps of one channel are in nearly the same cache lines.  After this change, these reads follow
    each other, so the L1 cache can serve more of them.  The sums stay the same except for rounding.  The function needs
    the version adjacent_slices of time_kernels.py or a later one.
    """
    loops = re.compile(r'(?P<row_loop> {8}for tr in .*\n)(?P<row_weight>(?:.*\n)+?)(?P<zeros> {12}row_vals = .*\n)'
                       r'(?P<channel_loop> {12}for tc in .*\n)(?P<channel_weight>(?:.*\n)+?)'
                       r'(?P<read> {16}vals = .*\n) {16}row_vals = .*\n {12}acc = .*\n')

    def exchange(match):
        part = match.groupdict()
        outer = re.sub('^ {4}', '', part['channel_loop'] + part['channel_weight'], flags=re.MULTILINE)
        inner = textwrap.indent(part['row_loop'] + part['row_weight'], 4 * ' ')
        return (f"{outer}{part['zeros']}{inner}{part['read']}"
                '                row_vals = row_vals + w_row * vals\n'
                '            acc = acc + w_chan[None, :, None] * row_vals\n')

    for kernel in (triton_cone._cone_back_kernel, triton_multiaxis._multiaxis_back_kernel):
        source, changes = loops.subn(exchange, kernel.src)
        assert changes == 1, 'The kernel has another form than expected.'
        kernel._unsafe_update_src(source)


def use_64_bit_view_offsets():
    """This function makes the back kernels for cone beam and multi-axis parallel beam use 64-bit offsets of the views.

    The kernels add the offset of a view to the address of the sinogram, so they read the same values as before.  But
    the compiler for an AMD GPU arranges these reads in another way.  The function needs the version branch of
    time_kernels.py.
    """
    for kernel in (triton_cone._cone_back_kernel, triton_multiaxis._multiaxis_back_kernel):
        source, changes = re.subn(r'sino_ptr \+ v \* sino_view_stride', 'sino_ptr + v.to(tl.int64) * sino_view_stride',
                                  kernel.src)
        assert changes == 1, 'The kernel has another form than expected.'
        kernel._unsafe_update_src(source)


def avoid_channels_without_weight(skip):
    """This function makes the back kernels for cone beam and multi-axis parallel beam load fewer detector channels.

    The kernels read 3 channels for each pixel column and view, and the weight of some of them is zero.  If ``skip`` is
    True, a mask prevents the reads of these channels.  If ``skip`` is False, the kernels read the center channel in
    place of such a channel.  They need the center channel anyway, so its values are usually in the L1 cache.  The
    result stays the same in both cases.  The function needs the version branch of time_kernels.py.
    """
    if skip:
        exchanges = {'(FIRST_ROW + tr))\n': '(FIRST_ROW + tr), mask=(w_chan > 0.0)[None, :, None], other=0.0)\n'}
    else:
        view = '        sino_view_ptr = sino_ptr + v * sino_view_stride\n'
        clamped = 'tl.minimum(tl.maximum({}, 0), num_channels - 1)\n'
        exchanges = {view: view + '        center_chan = ' + clamped.format('centers'),
                     'n_chan = ' + clamped.format('n_tap'): 'n_chan = tl.where(w_chan > 0.0, n_tap, center_chan)\n'}
    for kernel in (triton_cone._cone_back_kernel, triton_multiaxis._multiaxis_back_kernel):
        source = kernel.src
        for old, new in exchanges.items():
            assert source.count(old) == 1, 'The kernel has another form than expected.'
            source = source.replace(old, new)
        kernel._unsafe_update_src(source)


class _KernelWithOptions:
    """This class starts a Triton kernel with more options for the compiler."""

    def __init__(self, kernel, **options):
        self.kernel, self.options = kernel, options

    def __getitem__(self, grid):
        return functools.partial(self.kernel[grid], **self.options)


def use_more_registers(warps):
    """This function lets the compiler for an AMD GPU use more registers in the back kernels.

    A compute unit of the GPU has four SIMD units.  The warps that run on a SIMD unit at the same time share its
    registers, so the compiler tries to use few registers.  Some kernels therefore wait for almost every value that they
    load.  This function limits the number of these warps to ``warps``.  The compiler can then use more registers, and
    it can start more loads before the kernel waits.  The function changes the back kernels for cone beam and multi-axis
    parallel beam.  Triton does not accept this limit for an NVIDIA GPU.  Call this function after all functions that
    change the source of these kernels.
    """
    triton_cone._cone_back_kernel = _KernelWithOptions(triton_cone._cone_back_kernel, waves_per_eu=warps)
    triton_multiaxis._multiaxis_back_kernel = _KernelWithOptions(triton_multiaxis._multiaxis_back_kernel,
                                                                 waves_per_eu=warps)


def use_back_programs(slices, more_registers):
    """This function changes the programs of mbirtorch's back kernels in the version last_kernels of time_kernels.py.

    A program then computes at most ``slices`` slices.  In cone beam, this version lets the compiler for an AMD GPU use
    more registers.  If ``more_registers`` is False, the compiler decides by itself.
    """
    triton_cone.BACK_BLOCK_SLICES = slices
    if not more_registers:
        triton_cone.CONE_BACK_MI200_WAVES_PER_EU = 0            # This is Triton's default.


def read_several_pixels(pixels):
    """This function makes the forward kernel for ordinary parallel beam read ``pixels`` pixel columns in each step.

    A program of the kernel goes through the pixel columns one after the other.  With few detector rows, a pixel column
    has fewer values than the program has threads, and the GPU mostly waits for the next one.  With this change, a
    program reads several pixel columns that follow each other in the sorted order, and it needs fewer steps.  Call this
    function before the first projection.  It needs the version new_kernels of time_kernels.py.
    """
    exchanges = {
        '_parallel_forward_sorted_kernel': {
            'for position in range(tl.load(first_view_ptr + center),':
                'end = tl.load(first_view_ptr + center + 1)\n'
                '        for position in range(tl.load(first_view_ptr + center), end,',
            'tl.load(first_view_ptr + center + 1)):\n': f'{pixels}):\n',
            'p = tl.load(order_view_ptr + position)':
                f'positions = position + tl.arange(0, {pixels})\n'
                '            p_mask = positions < end\n'
                '            p = tl.load(order_view_ptr + positions, mask=p_mask, other=0)',
            'p.to(tl.int64) * num_cols + r_offs, mask=r_mask,':
                'p.to(tl.int64)[:, None] * num_cols + r_offs[None, :],\n'
                '                           mask=p_mask[:, None] & r_mask[None, :],'},
        '_add_to_channels': {
            'tl.minimum(w_chan, clip) * vals': 'tl.sum(tl.minimum(w_chan, clip)[:, None] * vals, axis=0)'}}
    for name, changes in exchanges.items():
        kernel = getattr(triton_parallel, name)
        source = kernel.src
        for old, new in changes.items():
            assert source.count(old) == 1, 'The kernel has another form than expected.'
            source = source.replace(old, new)
        kernel._unsafe_update_src(source)


def remove_load_masks():
    """This function makes the back kernels for cone beam and multi-axis parallel beam read the sinogram without a mask.

    The mask excludes the pixel columns and slices of a block that are not in the output.  A read does not need it,
    because the kernels limit the channel and the row of every tap to the memory of the sinogram.  The mask that the
    kernels use when they write the output stays.  Call this function before the first projection and before
    ``use_adjacent_slices``.  It needs the version of mbirtorch with stage 6.
    """
    for kernel in (triton_cone._cone_back_kernel, triton_multiaxis._multiaxis_back_kernel, adjacent_slices_back_kernel):
        source, changes = re.subn(r'(FIRST_ROW \+ tr[\w -]*\)),\s*mask=tile_mask, other=0\.0\)', r'\1)', kernel.src)
        assert changes == 1, 'The kernel has another form than expected.'
        kernel._unsafe_update_src(source)


def use_add_instruction():
    """This function makes Triton compile an atomic addition to one instruction for an MI210 or an MI250X.

    These GPUs have such an instruction, but it gives wrong results in memory that the GPU and the CPU can use at the
    same time.  Triton does not know the kind of memory, so it uses a loop.  PyTorch stores the arrays in ordinary GPU
    memory, where the instruction gives the right result.  This function therefore marks every atomic addition as valid.
    Call it before the first kernel is compiled.
    """
    from triton.backends.amd.compiler import HIPBackend
    make_assembly, key = HIPBackend.make_amdgcn, HIPBackend.hash

    def make_assembly_with_marks(source, metadata, options):
        marks = r', !amdgpu.no.fine.grained.memory !99999, !amdgpu.ignore.denormal.mode !99999'
        source = re.sub('^.* = atomicrmw fadd .*$', r'\g<0>' + marks, source, flags=re.MULTILINE)
        return make_assembly(source + '\n!99999 = !{}\n', metadata, options)

    HIPBackend.make_amdgcn = staticmethod(make_assembly_with_marks)
    # Triton stores the compiled kernels on disk under a key.  It does not notice this change, so the marked kernels
    # need another key.
    HIPBackend.hash = lambda backend: f'{key(backend)}, add instruction'


def use_add_assembly(add):
    """This function makes mbirtorch's forward kernels use the function ``add`` for their atomic additions.

    ``add`` is ``add_in_one_instruction`` or ``add_or_skip`` of triton_kernels.py.

    The kernels then use the same instruction as with ``use_add_instruction``.  This function changes only mbirtorch's
    kernels, and it does not change Triton.  Call it before the first projection.

    With this instruction, every thread of a program adds its value to the output.  mbirtorch uses small blocks for a
    small detector.  Such a block has fewer values than threads, so several threads would add the same value.  This
    function therefore gives every program the full block.  The kernels skip the rows outside the detector.
    """
    for module, names in KERNELS.items():
        module.add_with_assembly = add
        module._tile_size = lambda block, length, smallest: block
        for kernel in (getattr(module, name) for name in names if 'forward' in name):
            kernel._unsafe_update_src(kernel.src.replace('tl.atomic_add(', 'add_with_assembly('))


def _back_function(name, timer):
    """This function returns a function that back projects one batch of views with the test kernel ``name``.

    The returned function has the arguments and the output of ``_cone_back_view_batch_triton``.  The test kernels do
    not compute squared weights, so mbirtorch's own kernel computes them.
    """
    launch = {'short_formulas': _launch_short_formulas, 'buffer': _launch_buffer}.get(name, _launch_shared_memory_back)

    def back_view_batch(sino_batch, pixel_indices, view_params_batch, coeff_power=1, slice_start=0,
                        band_slices=None, plan=None, accumulate_into=None, kernel_order=None, **a):
        if coeff_power != 1:
            order = {} if kernel_order is None else {'kernel_order': kernel_order}
            return triton_cone._cone_back_view_batch_triton(
                sino_batch, pixel_indices, view_params_batch, coeff_power=coeff_power, slice_start=slice_start,
                band_slices=band_slices, plan=plan, accumulate_into=accumulate_into, **order, **a)
        assert kernel_order is None or name.startswith('shared'), 'This test kernel needs the usual order.'
        assert (a['det_channel_radius'], a['det_row_radius']) == (1, 1), 'The test kernels need tap radius 1.'
        band_len = int(a['num_slices'] if band_slices is None else band_slices)
        batch = _batch(pixel_indices, view_params_batch, band_len, slice_start, a, timer)
        batch.kernel_order = kernel_order
        batch.sino, batch.out, batch.accumulate = sino_batch, accumulate_into, accumulate_into is not None
        if batch.out is None:
            batch.out = torch.empty((batch.num_pixels, batch.band_len), dtype=torch.float32, device=sino_batch.device)
        launch(batch, BACK_KERNELS[name], timer)
        return batch.out

    return _with_attributes_of(triton_cone._cone_back_view_batch_triton, back_view_batch)


def _forward_function(name, timer):
    """This function returns a function that forward projects one batch of views with the test kernel ``name``.

    The returned function has the arguments and the output of ``_cone_forward_view_batch_triton``.
    """
    launch = _launch_shared_memory_forward if name.startswith('cuda') else _launch_short_index_forward

    def forward_view_batch(values, pixel_indices, view_params_batch, slice_start=0, plan=None, accumulate_into=None,
                           kernel_order=None, **a):
        assert kernel_order is None or name.startswith('cuda'), 'This test kernel needs the usual order.'
        assert (a['det_channel_radius'], a['vox_slice_radius']) == (1, 1), 'The test kernels need tap radius 1.'
        batch = _batch(pixel_indices, view_params_batch, values.shape[1], slice_start, a, timer)
        batch.values, batch.out, batch.kernel_order = values.contiguous(), accumulate_into, kernel_order
        out = launch(batch, FORWARD_KERNELS[name], timer)           # The shape is (views, channels, rows).
        return out if kernel_order is not None else out[:, :, :batch.num_rows].permute(0, 2, 1)

    return _with_attributes_of(triton_cone._cone_forward_view_batch_triton, forward_view_batch)


def _with_attributes_of(today, function):
    """This function gives ``function`` the attributes of today's function that mbirtorch reads.

    mbirtorch then uses the same batches of views for the test kernel as for today's kernel.
    """
    for attribute in ('_mbirtorch_no_compile', '_adds_into_output', '_kernel_order', '_view_batch_cost',
                      '_view_peak_bytes'):
        if hasattr(today, attribute):
            setattr(function, attribute, getattr(today, attribute))
    return function


def _batch(pixel_indices, view_params, band_len, slice_start, a, timer):
    """This function returns an object with the arguments that every kernel needs for one batch of views."""
    with timer.part('geometry'):
        geometry = _geometry_arrays(pixel_indices, view_params, a)
    return types.SimpleNamespace(
        geometry=geometry, num_views=len(view_params), num_pixels=len(pixel_indices), num_rows=int(a['num_rows_r']),
        num_channels=int(a['num_channels']), band_len=band_len, slice_start=int(slice_start),
        scalars=(float(a['delta_voxel_slice']), (int(a['num_slices']) - 1) / 2.0,
                 1.0 / float(a['source_detector_dist'])))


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


def _launch_shared_memory_back(b, tile, timer):
    if b.kernel_order is None:
        row_stride = ROWS_PER_LOAD * _blocks(b.num_rows, ROWS_PER_LOAD)
        with timer.part('copy'):
            sino = _channels_first_copy(b.sino, row_stride)
    else:
        # The kernel handles every stored row like a detector row.  The fifth geometry array, m0, holds a row position,
        # so the first detector row must be added to it.
        sino, row_stride = b.sino, b.kernel_order.stored_rows
        b.geometry[4] = b.geometry[4] + b.kernel_order.first_row
    kernel = compile_shared_memory_kernel('shared_memory_back', tuple(tile.items()))
    grid = (_blocks(b.num_pixels, tile['BLOCK_P']), _blocks(b.band_len, tile['BLOCK_L']), 1)
    with timer.part('kernel'):
        kernel(grid=grid, block=(tile['BLOCK_P'] * tile.get('THREADS_PER_PIXEL', THREADS_PER_PIXEL), 1, 1),
               args=[*b.geometry, sino, b.out, b.num_views, b.num_pixels, b.num_channels, row_stride, b.band_len,
                     b.slice_start, *b.scalars, int(b.accumulate)])


def _forward_grid(b, tile, block_rows):
    """This function returns the grid of a forward kernel.  The blocks of VIEW_GROUP views are next to each other."""
    group = tile['VIEW_GROUP']
    return _blocks(b.num_pixels, tile['BLOCK_P']) * group, _blocks(b.num_rows, block_rows), _blocks(b.num_views, group)


def _launch_short_index_forward(b, tile, timer):
    out = torch.zeros((b.num_views, b.num_channels, b.num_rows), dtype=torch.float32, device=b.values.device)
    # At these center slices, every slice of a footprint is outside the range of slices.
    lowest, highest = b.slice_start - 2.0, b.slice_start + b.band_len + 1.0
    with timer.part('kernel'):
        short_index_forward_kernel[_forward_grid(b, tile, tile['PROGRAM_ROWS'])](
            *b.geometry, b.values, out, b.num_views, b.num_pixels, b.num_channels, b.num_rows, b.band_len,
            b.slice_start, b.num_channels * b.num_rows, *b.scalars, lowest, highest, DET_CHANNEL_RADIUS=1,
            VOX_SLICE_RADIUS=1, **tile, **TRITON_FORWARD_OPTIONS)
    return out


def _launch_shared_memory_forward(b, tile, timer):
    # The kernel reads SLICES_PER_LOAD slices at once, so the number of slices must be a multiple of it.
    band_len = SLICES_PER_LOAD * _blocks(b.band_len, SLICES_PER_LOAD)
    values = torch.nn.functional.pad(b.values, (0, band_len - b.band_len)) if band_len > b.band_len else b.values
    grid = _forward_grid(b, tile, tile['BLOCK_R'])
    computed_rows = row_stride = grid[1] * tile['BLOCK_R']
    if b.kernel_order is None:
        out = torch.zeros((b.num_views, b.num_channels, row_stride), dtype=torch.float32, device=values.device)
    else:
        out, row_stride = b.out[:, :, b.kernel_order.first_row:], b.kernel_order.stored_rows
        assert computed_rows <= out.shape[2], 'The kernel computes more rows than the kernel order stores.'
    order = centers = b.geometry[1]                         # The kernel ignores the order if SORTED is 0.
    if tile['SORTED']:
        with timer.part('order'):                           # 16-bit integers are faster to sort than 32-bit integers.
            order = torch.argsort(centers.short(), dim=1).int()
    kernel = compile_shared_memory_kernel('shared_memory_forward', tuple(tile.items()))
    with timer.part('kernel'):
        kernel(grid=grid, block=(tile['THREADS'], 1, 1),
               args=[*b.geometry, order, values, out, b.num_views, b.num_pixels, b.num_channels, row_stride, band_len,
                     b.slice_start, *b.scalars])
    if b.kernel_order is not None:
        out[:, :, b.num_rows:computed_rows] = 0             # These rows must hold zeros in the kernel order.
    return out


def _parallel_back_function(name, timer):
    """This function returns a function that back projects one batch of views of ordinary parallel beam.

    ``name`` is a key of PARALLEL_BACK_KERNELS.  The returned function has the arguments and the output of
    ``_parallel_back_view_batch_triton``.  The test kernels do not compute squared weights, so mbirtorch's own kernel
    computes them.
    """
    def back_view_batch(sino_batch, pixel_indices, view_params_batch, coeff_power=1, slice_start=0, band_slices=None,
                        plan=None, accumulate_into=None, kernel_order=None, **a):
        if coeff_power != 1:
            return triton_parallel._parallel_back_view_batch_triton(
                sino_batch, pixel_indices, view_params_batch, coeff_power=coeff_power, slice_start=slice_start,
                band_slices=band_slices, plan=plan, accumulate_into=accumulate_into, kernel_order=kernel_order, **a)
        if kernel_order is None:
            kernel_order = triton_parallel._parallel_kernel_order(sino_batch.shape[1], a['num_channels'],
                                                                  a['det_row_radius'])
            with timer.part('copy'):
                sino_batch = kernel_order.stored_copy(sino_batch)
        num_slices = kernel_order.num_rows if band_slices is None else int(band_slices)
        sino, out = sino_batch[:, :, kernel_order.first_row + int(slice_start):], accumulate_into
        if out is None:
            out = torch.zeros((len(pixel_indices), num_slices), dtype=torch.float32, device=sino.device)
        _launch_parallel('back', _parallel_geometry(pixel_indices, view_params_batch, a), sino, out, num_slices,
                         a['num_channels'], PARALLEL_BACK_KERNELS[name], timer)
        return out

    return _with_attributes_of(triton_parallel._parallel_back_view_batch_triton, back_view_batch)


def _parallel_forward_function(name, timer):
    """This function returns a function that forward projects one batch of views of ordinary parallel beam.

    ``name`` is a key of PARALLEL_FORWARD_KERNELS.  The returned function has the arguments and the output of
    ``_parallel_forward_view_batch_triton``.  The kernels whose names start with "stores" replace the values in
    ``accumulate_into``.  The others add to them.
    """
    tile = PARALLEL_FORWARD_KERNELS[name]

    def forward_view_batch(values, pixel_indices, view_params_batch, slice_start=0, plan=None, accumulate_into=None,
                           kernel_order=None, **a):
        num_rows, out = values.shape[1], accumulate_into
        if out is None:
            shape = len(view_params_batch), a['num_channels'], num_rows
            out = torch.zeros(shape, dtype=torch.float32, device=values.device)
        settings = tile
        if 'KERNELS' in tile:
            settings = PARALLEL_FORWARD_KERNELS[tile['KERNELS'][len(values) > tile['MOST_COLUMNS']]]
            if 'VIEWS' in settings:
                out[:, :, :num_rows].zero_()    # use_kernel removes the zeros that mbirtorch writes.
        launch = functools.partial(_launch_parallel, 'forward') if 'VIEWS' in settings else _launch_stores
        launch(_parallel_geometry(pixel_indices, view_params_batch, a), values, out, num_rows, a['num_channels'],
               settings, timer)
        return out.permute(0, 2, 1) if accumulate_into is None else out

    return _with_attributes_of(triton_parallel._parallel_forward_view_batch_triton, forward_view_batch)


def _parallel_geometry(pixel_indices, view_params, a):
    """This function returns the geometry arrays of one batch of views of ordinary parallel beam."""
    assert a['det_channel_radius'] == 1, 'The test kernels need tap radius 1.'
    names = ('num_rows', 'num_cols', 'num_channels', 'delta_det_channel', 'det_channel_offset', 'delta_voxel',
             'delta_voxel_row')
    return [t.contiguous() for t in triton_parallel._parallel_hfan_math(pixel_indices, view_params,
                                                                        *(a[name] for name in names))]


def pixel_orders(n_p, views, num_channels):
    """This function returns one order of the pixel columns for each group of ``views`` neighboring views.

    ``n_p`` has the shape (views, pixel columns), and it holds the position of each pixel column in units of channels.
    The result has the shape (groups, pixel columns).  Pixel columns with the same channel in the middle of the group
    follow each other.  They are sorted by the shift of n_p from the first to the last view of the group.  This shift is
    proportional to the position of the pixel column along the ray.  Successive pixel columns therefore project to the
    same channels or to neighboring ones in every view of the group.
    """
    last_views = torch.arange(views - 1, len(n_p) + views - 1, views, device=n_p.device).clamp_(max=len(n_p) - 1)
    first, last = n_p[::views], n_p[last_views]
    channel = torch.round((first + last) / 2)
    keys_per_channel = SORT_KEYS // num_channels
    # The shifts increase in the even channels and decrease in the odd channels.  The pixel columns at the end of one
    # channel and at the start of the next channel then have nearly the same shift.
    shift = SHIFT_STEPS * (last - first) * (1 - 2 * torch.remainder(channel, 2))
    limit = (keys_per_channel - 1) // 2
    key = channel * keys_per_channel + shift.clamp_(-limit, limit) + (keys_per_channel - SORT_KEYS) // 2
    return torch.argsort(key.short(), dim=1).int()


def _launch_parallel(direction, geometry, source, target, num_rows, num_channels, tile, timer):
    """This function sorts the pixel columns, and it launches a test kernel for ordinary parallel beam.

    ``direction`` is 'back' or 'forward'.  A forward kernel reads the pixel columns in ``source`` and adds to the
    sinogram in ``target``.  A back kernel reads the sinogram in ``source`` and adds to the pixel columns in ``target``.
    The last axis of both arrays holds the rows, and the kernel computes ``num_rows`` of them.
    """
    n_p, centers, w_p_c, weight_scale = geometry
    with timer.part('order'):
        order = pixel_orders(n_p, tile['VIEWS'], num_channels)
    assert source.stride(-1) == target.stride(-1) == 1
    sizes = *n_p.shape, num_channels, num_rows, source.stride(-2), target.stride(-2)
    grid = _blocks(n_p.shape[1], tile['BLOCK_P']), _blocks(num_rows, PARALLEL_BLOCK_ROWS), len(order)
    if 'WARPS' in tile:
        kernel = getattr(triton_kernels, f'parallel_{direction}_group_kernel')
        with timer.part('kernel'):
            kernel[grid](n_p, w_p_c, weight_scale, order, source, target, *sizes, VIEWS=tile['VIEWS'],
                         BLOCK_P=tile['BLOCK_P'], BLOCK_R=PARALLEL_BLOCK_ROWS,
                         ADD_ASSEMBLY=torch.version.hip is not None, num_warps=tile['WARPS'], num_stages=1)
        return
    assert grid[1] == 1, 'The C++ kernels compute all rows in one block.'
    tile = {**tile, 'BLOCK_R': tile['THREADS'] * _blocks(num_rows, tile['THREADS'])}
    kernel = compile_shared_memory_kernel(f'shared_memory_parallel_{direction}', tuple(tile.items()))
    with timer.part('kernel'):
        kernel(grid=grid, block=(tile['THREADS'], 1, 1),
               args=[n_p, centers, w_p_c, weight_scale, order, source, target, *sizes])


def channel_orders(centers, num_channels):
    """This function sorts the pixel columns of each view by their nearest channel.

    ``centers`` holds the nearest channel of each pixel column, with the shape (views, pixel columns).  The first result
    has the same shape and holds the order.  The second result has the shape (views, ``num_channels + 3``).  Its entry
    c + 1 is the position of the first pixel column whose nearest channel is at least c.
    """
    nearest, order = torch.sort(centers.clamp(-2, num_channels + 1).short(), dim=1, stable=True)
    channels = torch.arange(-1, num_channels + 2, dtype=nearest.dtype, device=centers.device)
    first = torch.searchsorted(nearest, channels.expand(len(centers), -1).contiguous(), out_int32=True)
    return order.int(), first


def _launch_stores(geometry, values, out, num_rows, num_channels, tile, timer):
    """This function sorts the pixel columns, and it launches ``parallel_forward_store_kernel``."""
    n_p, centers, w_p_c, weight_scale = geometry
    with timer.part('order'):
        order, first = channel_orders(centers, num_channels)
    grid = (tile['VIEW_GROUP'] * _blocks(num_channels, tile['BLOCK_C']), _blocks(len(n_p), tile['VIEW_GROUP']),
            _blocks(num_rows, tile['BLOCK_R']))
    with timer.part('kernel'):
        triton_kernels.parallel_forward_store_kernel[grid](
            n_p, w_p_c, weight_scale, order, first, values, out, *n_p.shape, num_channels, num_rows, values.stride(0),
            out.stride(1), VIEW_GROUP=tile['VIEW_GROUP'], BLOCK_C=tile['BLOCK_C'], BLOCK_R=tile['BLOCK_R'],
            num_warps=tile['WARPS'], num_stages=1)


@functools.lru_cache(maxsize=None)
def compile_shared_memory_kernel(name, tile):
    """This function compiles a CUDA C++ kernel for the current GPU with the compiler inside PyTorch.

    ``name`` is the name of the kernel, which is also the name of its source file.  ``tile`` holds the (name, value)
    pairs of the numbers that the compile command sets.  The result launches the kernel.
    """
    source, options = shared_memory_source(name, tile)
    return torch.cuda._compile_kernel(source, name, nvcc_options=options)


def shared_memory_source(name, tile):
    """This function returns the source of a CUDA C++ kernel and the compiler options for its settings.

    The same source is HIP for AMD GPUs, but the compiler for them has other options.
    """
    # PyTorch adds the header folder of a CUDA installation to the compile command, and it raises an error if it
    # finds no installation.  The kernels include no header of CUDA, so any folder satisfies PyTorch.
    if cpp_extension.CUDA_HOME is None:
        cpp_extension.CUDA_HOME = FOLDER
    with open(cuda_source_path(name)) as f:
        source = f.read()
    options = CUDA_OPTIONS if torch.version.hip is None else HIP_OPTIONS
    return source, [*options, f'-I{FOLDER}', *(f'-D{key}={value}' for key, value in tile)]


def cuda_source_path(name):
    """This function returns the path of the source file of a CUDA C++ kernel."""
    return os.path.join(FOLDER, f'{name}.cu')
