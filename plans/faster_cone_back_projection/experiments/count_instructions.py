"""This script counts the machine instructions of the back kernels for an H100.  It needs no GPU.

It compiles each kernel of back_kernels.py for the nightly case.  It then counts the instructions that one warp
executes for one view.  A warp is a group of 32 threads that execute the same instructions together.
A second table lists mbirtorch's own kernel for larger footprints and for squared weights.
predicted_times.md describes the method and lists the results.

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
from back_kernels import KERNELS, ROW_MARGIN, THREADS_PER_PIXEL, TRITON_OPTIONS, shared_memory_source
from nightly_case import CHANNELS, ROWS, SLICES, SOURCE_DETECTOR_DIST, VIEWS, all_pixels
from triton_kernels import buffer_back_kernel, short_formulas_back_kernel

ARCHITECTURE = 90                       # The H100 has the architecture sm_90.
THREADS_PER_WARP = 32
# An H100 has 132 SMs, which are its processors.  Each SM starts at most 4 instructions per clock, one for each of
# 4 warps.  The clock is the one that the nightly measured.
SMS, INSTRUCTIONS_PER_CLOCK, CLOCK_HZ = 132, 4, 1.98e9
VIEWS_PER_LAUNCH = 52                   # This is mbirtorch's batch of views for the nightly case.
ARITHMETIC = ('FFMA', 'FMUL', 'FADD')   # These instructions multiply, add, or do both.
# The second table uses these pairs of a tap radius and a power of the weights.  A tap radius of r covers 2 r + 1
# channels and 2 r + 1 rows.
OTHER_LAUNCHES = ((1, 1), (1, 2), (2, 1), (3, 1))
INSTRUCTION = re.compile(r'\s*/\*[0-9a-f]+\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_\.]*)(.*);')
LABEL = re.compile(r'^\s*(\.L_x_\d+):\s*$')


def triton_launches(radius=1, power=1):
    """This function returns the kernel, the arguments, and the compile-time constants of each Triton kernel.

    ``radius`` and ``power`` are the tap radius and the power of the weights for mbirtorch's own kernel, ``today``.
    """
    floats, integers = torch.zeros(1024), torch.zeros(1024, dtype=torch.int32)
    geometry = [floats, integers] + 6 * [floats]
    counts = [VIEWS_PER_LAUNCH, len(all_pixels()), CHANNELS]
    scalars = [0.5, (SLICES - 1) / 2.0, 1.0 / SOURCE_DETECTOR_DIST]
    today_constants, today_stride = dict(DET_CHANNEL_RADIUS=radius, DET_ROW_RADIUS=radius, COEFF_POWER=power), ROWS
    if hasattr(triton_cone, '_row_margin'):     # The kernel of proposed_change.patch reads zeros outside the detector.
        today_constants['ROW_MARGIN'] = triton_cone._row_margin(radius)
        today_stride += 2 * today_constants['ROW_MARGIN']
    margin_stride = ROWS + 2 * ROW_MARGIN
    align = KERNELS['buffer']['ROW_ALIGN']
    buffer_stride = align * math.ceil(ROWS / align)
    return {
        'today': (triton_cone._cone_back_kernel,
                  [*geometry, floats, floats, *counts, today_stride, SLICES, 0, CHANNELS * today_stride, *scalars,
                   float(ROWS)],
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


def compile_triton_kernel(kernel, args, constants):
    """This function compiles a Triton kernel as a launch with these arguments would.  It returns the cubin file."""
    target = GPUTarget('cuda', ARCHITECTURE, THREADS_PER_WARP)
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
    return triton_compile(source, target=target, options=TRITON_OPTIONS).asm['cubin']


def compile_shared_memory_kernel(tile):
    """This function compiles shared_memory_kernel.cu for one block size.  It returns the cubin file."""
    source, options = shared_memory_source(tuple(tile.items()))
    return _nvrtc_compile(source, 'shared_memory_back', compute_capability=str(ARCHITECTURE), nvcc_options=options)[0]


def view_loop(cubin):
    """This function returns the names of the instructions in the longest loop of a cubin file.

    The longest loop is the loop over views.  It has no inner loop and no branch that skips a large part of it.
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
    return longest


def main():
    launches = triton_launches()
    pixels = len(all_pixels())
    print('| Kernel | Instructions per warp and view | Per voxel and view | Share that adds or multiplies '
          '| Time for all instructions |\n|---|---|---|---|---|')
    for name, tile in KERNELS.items():
        if name in launches:
            kernel, args, constants = launches[name]
            cubin = compile_triton_kernel(kernel, args, dict(ACCUMULATE=True, **constants, **tile))
            warps = TRITON_OPTIONS['num_warps']
        else:
            cubin = compile_shared_memory_kernel(tile)
            warps = tile['BLOCK_P'] * THREADS_PER_PIXEL // THREADS_PER_WARP
        loop = view_loop(cubin)
        kinds = collections.Counter(instruction.split('.')[0] for instruction in loop)
        share = sum(kinds[kind] for kind in ARITHMETIC) / len(loop)
        per_voxel = len(loop) * warps * THREADS_PER_WARP / (tile['BLOCK_P'] * tile['BLOCK_L'])
        blocks = math.ceil(pixels / tile['BLOCK_P']) * math.ceil(SLICES / tile['BLOCK_L'])
        seconds = blocks * warps * VIEWS * len(loop) / (SMS * INSTRUCTIONS_PER_CLOCK * CLOCK_HZ)
        print(f'| `{name}` | {len(loop)} | {per_voxel:.1f} | {share:.0%} | {seconds:.2f} s |', flush=True)

    print("\nmbirtorch's own kernel:\n\n| Footprint | Weights | Instructions per voxel and view |\n|---|---|---|")
    tile = KERNELS['today']
    for radius, power in OTHER_LAUNCHES:
        kernel, args, constants = triton_launches(radius, power)['today']
        loop = view_loop(compile_triton_kernel(kernel, args, dict(ACCUMULATE=True, **constants, **tile)))
        per_voxel = len(loop) * TRITON_OPTIONS['num_warps'] * THREADS_PER_WARP / (tile['BLOCK_P'] * tile['BLOCK_L'])
        taps = 2 * radius + 1
        print(f'| {taps} channels x {taps} rows | {"squared" if power == 2 else "not squared"} | {per_voxel:.1f} |',
              flush=True)


if __name__ == '__main__':
    main()
