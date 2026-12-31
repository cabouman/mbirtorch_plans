"""This script counts the machine instructions of the test kernels for an H100.  It needs no GPU.

It compiles each back kernel of test_kernels.py for the nightly case.  It then counts the instructions that one warp
executes for one view.  A warp is a group of 32 threads that execute the same instructions together.
A second table lists mbirtorch's own back kernel for larger footprints and for squared weights.
A third table lists the forward kernels in Triton, and a fourth table lists mbirtorch's own forward kernel for larger
footprints.  With the version of mbirtorch that has stage 5, a fifth table lists the forward kernel for several numbers
of rows of zeros.
predicted_times.md describes the method and lists the results.  time_stages.md lists the results of the fifth table.

Usage: python count_instructions.py
"""
import collections
import math
import os
import re
import subprocess
import tempfile

import torch
import triton
from torch.cuda._utils import _nvrtc_compile
from triton._utils import find_paths_if, get_iterable_path
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile, make_backend
from triton.runtime.jit import create_function_from_signature

import mbirtorch.triton_cone as triton_cone
from nightly_case import CHANNELS, ROWS, SLICES, SOURCE_DETECTOR_DIST, VIEWS, all_pixels
from time_kernels import ROWS_OF_ZEROS
from test_kernels import (BACK_KERNELS, FORWARD_KERNELS, ROW_MARGIN, THREADS_PER_PIXEL, TRITON_FORWARD_OPTIONS,
                          TRITON_OPTIONS, shared_memory_source, use_rows_of_zeros)
from triton_kernels import buffer_back_kernel, short_formulas_back_kernel, short_index_forward_kernel

ARCHITECTURE = 90                       # The H100 has the architecture sm_90.
THREADS_PER_WARP = 32
# An H100 has 132 SMs, which are its processors.  Each SM starts at most 4 instructions per clock, one for each of
# 4 warps.  The clock is the one that the nightly measured.
SMS, INSTRUCTIONS_PER_CLOCK, CLOCK_HZ = 132, 4, 1.98e9
VIEWS_PER_LAUNCH = 52                   # This is mbirtorch's batch of views for the nightly case.
ARITHMETIC = ('FFMA', 'FMUL', 'FADD')   # These instructions multiply, add, or do both.
# The second table uses these pairs of a tap radius and a power of the weights.  A tap radius of r covers 2 r + 1
# channels and 2 r + 1 rows.  The fourth table uses the radii.
OTHER_LAUNCHES = ((1, 1), (1, 2), (2, 1), (3, 1))
FORWARD_RADII = (1, 2, 3)
STAGE_5 = hasattr(triton_cone, '_cone_kernel_order')        # True if mbirtorch has the kernels of stage 5.
# This is True if a program of mbirtorch's back kernel computes groups of adjacent slices (commit d8ed270 and later).
ADJACENT_SLICES = hasattr(triton_cone, 'CONE_BACK_MAX_GROUPS')
INSTRUCTION = re.compile(r'\s*/\*[0-9a-f]+\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_\.]*)(.*);')
LABEL = re.compile(r'^\s*(\.L_x_\d+):\s*$')


def common_arguments():
    """This function returns stand-ins for the arguments that all Triton kernels share: an array of float32 values, the
    geometry arrays, the counts of views, pixels, and channels, and three numbers that describe the slices."""
    floats, integers = torch.zeros(1024), torch.zeros(1024, dtype=torch.int32)
    return (floats, [floats, integers] + 6 * [floats], [VIEWS_PER_LAUNCH, len(all_pixels()), CHANNELS],
            [0.5, (SLICES - 1) / 2.0, 1.0 / SOURCE_DETECTOR_DIST])


def back_launches(radius=1, power=1):
    """This function returns the kernel, the arguments, and the compile-time constants of each back kernel in Triton.

    ``radius`` and ``power`` are the tap radius and the power of the weights for mbirtorch's own kernel, ``today``.
    """
    floats, geometry, counts, scalars = common_arguments()
    today_constants, today_stride = dict(DET_CHANNEL_RADIUS=radius, DET_ROW_RADIUS=radius, COEFF_POWER=power), ROWS
    if hasattr(triton_cone, '_row_margin'):     # The changed back kernel reads zeros outside the detector.
        today_constants['ROW_MARGIN'] = triton_cone._row_margin(radius)
        today_stride += 2 * today_constants['ROW_MARGIN']
    if STAGE_5:                                 # So does the back kernel of stage 5.
        order = triton_cone._cone_kernel_order(ROWS, CHANNELS, radius)
        today_constants['FIRST_ROW'], today_stride = order.first_row, order.stored_rows
    first_slice = [0] if ADJACENT_SLICES else []        # This argument is the first slice that a launch computes.
    margin_stride = ROWS + 2 * ROW_MARGIN
    align = BACK_KERNELS['buffer']['ROW_ALIGN']
    buffer_stride = align * math.ceil(ROWS / align)
    return {
        'today': (triton_cone._cone_back_kernel,
                  [*geometry, floats, floats, *counts, today_stride, SLICES, 0, *first_slice, CHANNELS * today_stride,
                   *scalars, float(ROWS)],
                  today_constants),
        'short_formulas': (short_formulas_back_kernel,
                           [*geometry, floats, floats, *counts, float(ROWS), margin_stride, SLICES, 0,
                            CHANNELS * margin_stride, *scalars],
                           dict(ROW_MARGIN=ROW_MARGIN)),
        'buffer': (buffer_back_kernel,
                   [*geometry, floats, floats, floats, *counts, ROWS, buffer_stride, SLICES, 0, 1,
                    CHANNELS * buffer_stride, *scalars],
                   {}),
    }


def back_tile(name):
    """This function returns the block size of a back kernel, as compile-time constants, and its number of slices."""
    if name != 'today' or not ADJACENT_SLICES:
        return BACK_KERNELS[name], BACK_KERNELS[name]['BLOCK_L']
    # Each warp computes one pixel.  Its threads compute adjacent slices, which form one group.
    groups = min(triton_cone.CONE_BACK_MAX_GROUPS, triton_cone.BACK_BLOCK_SLICES // THREADS_PER_WARP)
    return (dict(BLOCK_P=TRITON_OPTIONS['num_warps'], GROUPS=groups, GROUP_SLICES=THREADS_PER_WARP),
            groups * THREADS_PER_WARP)


def forward_launches(radius=1, order=None):
    """This function returns the kernel, the arguments, and the compile-time constants of each forward Triton kernel.

    ``radius`` is the tap radius.  ``order`` is None, or the KernelOrder in which stage 5 stores the output.
    """
    floats, geometry, counts, scalars = common_arguments()
    arrays, sizes = [*geometry, floats, floats], [ROWS, SLICES, 0, CHANNELS * ROWS]
    limits = [-1.0 - radius, SLICES + float(radius)]
    constants = dict(DET_CHANNEL_RADIUS=radius, VOX_SLICE_RADIUS=radius)
    test_kernel = short_index_forward_kernel, [*arrays, *counts, *sizes, *scalars, *limits], constants
    today = triton_cone._cone_forward_kernel, [*arrays, *counts[1:], *sizes, *scalars, *limits], constants
    if hasattr(triton_cone, 'CONE_FWD_VIEW_GROUP'):         # The changed forward kernel also needs these arguments.
        today = today[0], test_kernel[1], {**constants, 'VIEW_GROUP': triton_cone.CONE_FWD_VIEW_GROUP}
    if STAGE_5:                                 # The forward kernel of stage 5 has one more argument, the row stride.
        first_row, stride = (0, ROWS) if order is None else (order.first_row, order.stored_rows)
        today = today[0], [*geometry, floats, floats[first_row:], *counts, ROWS, stride, SLICES, 0, CHANNELS * stride,
                           *scalars, *limits], today[2]
    if hasattr(triton_cone, '_use_add_assembly'):           # Only the MI200 series of AMD uses this assembly code.
        today = today[0], today[1], {**today[2], 'ADD_ASSEMBLY': False}
    return {name: today if name == 'today' else test_kernel for name in FORWARD_KERNELS if not name.startswith('cuda')}


def compile_kernel(kernel, args, constants, options, target):
    """This function compiles a Triton kernel for the GPU ``target`` as a launch with these arguments would.

    It returns a dictionary with the results of the compiler.
    """
    backend = make_backend(target)
    bound, specialization, _ = create_function_from_signature(kernel.signature, kernel.params, backend)(
        *args, **constants)
    kinds = [kind for kind, _ in specialization]
    hints = ['' if kind == 'constexpr' else hint for kind, hint in specialization]
    source = ASTSource(
        kernel, dict(zip([p.name for p in kernel.params], kinds)),
        {path: get_iterable_path(list(bound.values()), path)
         for path in find_paths_if(kinds, lambda _, kind: kind == 'constexpr')},
        {path: backend.parse_attr(get_iterable_path(hints, path))
         for path in find_paths_if(hints, lambda _, hint: isinstance(hint, str))})
    return triton_compile(source, target=target, options=options).asm


def compile_triton_kernel(kernel, args, constants, options=TRITON_OPTIONS):
    """This function compiles a Triton kernel for an H100.  It returns the cubin file."""
    target = GPUTarget('cuda', ARCHITECTURE, THREADS_PER_WARP)
    return compile_kernel(kernel, args, constants, options, target)['cubin']


def compile_shared_memory_kernel(tile):
    """This function compiles shared_memory_back.cu for one block size.  It returns the cubin file."""
    source, options = shared_memory_source('shared_memory_back', tuple(tile.items()))
    return _nvrtc_compile(source, 'shared_memory_back', compute_capability=str(ARCHITECTURE), nvcc_options=options)[0]


def instructions(cubin):
    """This function returns the names of all instructions in a cubin file, and the names of those in the longest loop.

    In the back kernels, the longest loop is the loop over views.  In the forward kernels, it is the loop over blocks of
    detector rows.  It has no inner loop and no branch that skips a large part of it.  A program without a loop ends
    with a branch to itself, which counts as a loop with one instruction.
    """
    disassembler = os.path.join(os.path.dirname(triton.__file__), 'backends/nvidia/bin/nvdisasm')
    with tempfile.NamedTemporaryFile(suffix='.cubin') as f:
        f.write(cubin)
        f.flush()
        lines = subprocess.run([disassembler, '-c', '-ndf', f.name], capture_output=True, text=True,
                               check=True).stdout.splitlines()
    names = [match.group(2) if (match := INSTRUCTION.match(line)) else None for line in lines]
    labels = {match.group(1): i for i, line in enumerate(lines) if (match := LABEL.match(line))}
    longest = []
    for i, line in enumerate(lines):
        target = re.search(r'`\((\.L_x_\d+)\)', line) if names[i] == 'BRA' else None
        start = labels.get(target.group(1), i) if target else i
        body = [name for name in names[start:i + 1] if name]
        if start < i and len(body) > len(longest):
            longest = body
    last = max(i for i, name in enumerate(names) if name == 'EXIT')        # Only padding follows the last EXIT.
    return [name for name in names[:last + 1] if name], longest


def seconds(programs, warps, count):
    """This function returns the time that all instructions of one projection take at the maximum instruction rate.

    Each view needs ``programs`` programs with ``warps`` warps, and each warp executes ``count`` instructions.
    """
    return programs * warps * VIEWS * count / (SMS * INSTRUCTIONS_PER_CLOCK * CLOCK_HZ)


def print_back_kernels():
    """This function prints a table of the back kernels, and a table of mbirtorch's own back kernel."""
    launches = back_launches()
    pixels = len(all_pixels())
    print('| Kernel | Instructions per warp and view | Per voxel and view | Share that adds or multiplies '
          '| Time for all instructions |\n|---|---|---|---|---|')
    for name in BACK_KERNELS:
        tile, slices = back_tile(name)
        if name in launches:
            kernel, args, constants = launches[name]
            cubin = compile_triton_kernel(kernel, args, dict(ACCUMULATE=True, **constants, **tile))
            warps = TRITON_OPTIONS['num_warps']
        else:
            cubin = compile_shared_memory_kernel(tile)
            warps = tile['BLOCK_P'] * tile.get('THREADS_PER_PIXEL', THREADS_PER_PIXEL) // THREADS_PER_WARP
        loop = instructions(cubin)[1]
        kinds = collections.Counter(instruction.split('.')[0] for instruction in loop)
        share = sum(kinds[kind] for kind in ARITHMETIC) / len(loop)
        per_voxel = len(loop) * warps * THREADS_PER_WARP / (tile['BLOCK_P'] * slices)
        blocks = math.ceil(pixels / tile['BLOCK_P']) * math.ceil(SLICES / slices)
        print(f'| `{name}` | {len(loop)} | {per_voxel:.1f} | {share:.0%} | {seconds(blocks, warps, len(loop)):.2f} s |',
              flush=True)

    print("\nmbirtorch's own kernel:\n\n| Footprint | Weights | Instructions per voxel and view |\n|---|---|---|")
    tile, slices = back_tile('today')
    for radius, power in OTHER_LAUNCHES:
        kernel, args, constants = back_launches(radius, power)['today']
        loop = instructions(compile_triton_kernel(kernel, args, dict(ACCUMULATE=True, **constants, **tile)))[1]
        per_voxel = len(loop) * TRITON_OPTIONS['num_warps'] * THREADS_PER_WARP / (tile['BLOCK_P'] * slices)
        taps = 2 * radius + 1
        print(f'| {taps} channels x {taps} rows | {"squared" if power == 2 else "not squared"} | {per_voxel:.1f} |',
              flush=True)


def count_forward_kernel(name, radius=1):
    """This function returns the instructions of a forward Triton kernel, for one warp and program and for each value.

    A value is a combination of a pixel, a detector row, and a view.  The function also returns the number of rows that
    a program computes.
    """
    kernel, args, constants = forward_launches(radius)[name]
    tile = FORWARD_KERNELS[name]
    program, loop = instructions(compile_triton_kernel(kernel, args, {**constants, **tile}, TRITON_FORWARD_OPTIONS))
    # Today's kernel has no loop.  A program of mbirtorch's changed kernel computes all rows in a loop.
    rows = tile.get('PROGRAM_ROWS', ROWS if len(loop) > 1 else tile['BLOCK_R'])
    count = len(program) + (math.ceil(rows / tile['BLOCK_R']) - 1) * len(loop)
    threads = TRITON_FORWARD_OPTIONS['num_warps'] * THREADS_PER_WARP
    return count, count * threads / (tile['BLOCK_P'] * min(rows, ROWS)), rows


def print_forward_kernels():
    """This function prints a table of the forward kernels in Triton, and a table of mbirtorch's own forward kernel.

    The count has no exact value for the kernels in CUDA C++, because their branches depend on the data.
    """
    print('| Kernel | Instructions per warp and program | Per pixel, row, and view | Time for all instructions |\n'
          '|---|---|---|---|')
    for name in forward_launches():
        count, per_value, rows = count_forward_kernel(name)
        programs = math.ceil(len(all_pixels()) / FORWARD_KERNELS[name]['BLOCK_P']) * math.ceil(ROWS / rows)
        print(f'| `{name}` | {count} | {per_value:.1f} '
              f'| {seconds(programs, TRITON_FORWARD_OPTIONS["num_warps"], count):.2f} s |', flush=True)

    print("\nmbirtorch's own forward kernel:\n\n| Footprint | Instructions per pixel, row, and view |\n|---|---|")
    for radius in FORWARD_RADII:
        taps = 2 * radius + 1
        print(f'| {taps} channels x {taps} slices | {count_forward_kernel("today", radius)[1]:.1f} |', flush=True)


def print_rows_of_zeros():
    """This function prints a table of the forward kernel of stage 5 for several numbers of rows of zeros."""
    orders = {'stage_5': triton_cone.KernelOrder}
    for name, arguments in ROWS_OF_ZEROS.items():
        use_rows_of_zeros(*arguments)
        orders[name] = triton_cone.KernelOrder
    triton_cone.KernelOrder = orders['stage_5']
    print('| Version | Rows of zeros before the detector rows | Stored rows | Instructions in the loop over rows |\n'
          '|---|---|---|---|')
    for name, kind in orders.items():
        order = kind(ROWS, CHANNELS, row_margin=3)
        kernel, args, constants = forward_launches(order=order)['today']
        cubin = compile_triton_kernel(kernel, args, {**constants, **FORWARD_KERNELS['today']}, TRITON_FORWARD_OPTIONS)
        print(f'| `{name}` | {order.first_row} | {order.stored_rows} | {len(instructions(cubin)[1])} |', flush=True)


if __name__ == '__main__':
    print_back_kernels()
    print()
    print_forward_kernels()
    if STAGE_5:
        print()
        print_rows_of_zeros()
