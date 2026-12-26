"""This script analyzes the compiled code of mbirtorch's projection kernels for an H100.  It needs no GPU.

It counts the machine instructions of the parallel beam kernels and of the back kernel of cone beam.  For each back
kernel, it also counts how often one pass of the loop over the views waits for memory.
The script calls the functions of mbirtorch that launch the kernels, for one VCD subset of the nightly's largest size.
A recorder takes the place of each kernel.  It stores the arguments of the launch, and the script then compiles the
kernel for these arguments.
count_parallel_kernels.md describes the method and lists the results.

Usage: PYTHONPATH=<mbirtorch clone> python count_parallel_kernels.py
"""
import contextlib
import math
import os
import re
import subprocess
import tempfile

import torch
import triton

import mbirtorch.triton_cone as triton_cone
import mbirtorch.triton_multiaxis as triton_multiaxis
import mbirtorch.triton_parallel as triton_parallel
import nightly_case
from count_instructions import THREADS_PER_WARP, VIEWS_PER_LAUNCH, compile_triton_kernel, instructions

# Each 128-bit machine instruction holds information about its schedule, which starts at this bit.
SCHEDULE_BIT = 105
# A read can set one of six markers.  Another instruction can wait until the GPU has cleared a marker, which happens
# when the values have arrived.
MARKERS = 6
READ_CYCLES = (1000, 2000)      # The script compares the times for these two durations of a read, in clock cycles.
OTHER_CYCLES = 30               # The duration of all other instructions that set a marker.  It has no influence.
PASSES = 6                      # The number of passes of the loop.  The last pass gives the time.


class LaunchRecorder:
    """This class takes the place of a Triton kernel.  It stores the arguments of a launch and runs nothing."""

    def __getitem__(self, grid):
        return self.store

    def store(self, *args, **options):
        self.args, self.options = args, options


def recorded_launch(module, kernel_name, launch):
    """This function calls ``launch`` and returns the kernel, its arguments, and its options from that call."""
    kernel, recorder = getattr(module, kernel_name), LaunchRecorder()
    setattr(module, kernel_name, recorder)
    try:
        launch()
    finally:
        setattr(module, kernel_name, kernel)
    return kernel, recorder.args, recorder.options


def longest_loop_with_schedule(cubin):
    """This function returns the instructions of the longest loop in a cubin file.

    Each instruction is a tuple with its name, the number of clock cycles until the next instruction can start, the
    marker for its result, the marker for its inputs, and the set of markers for which it waits.  NVIDIA does not
    document these fields.
    """
    disassembler = os.path.join(os.path.dirname(triton.__file__), 'backends/nvidia/bin/nvdisasm')
    with tempfile.NamedTemporaryFile(suffix='.cubin') as f:
        f.write(cubin)
        f.flush()
        lines = subprocess.run([disassembler, '-c', '-hex', '-ndf', f.name], capture_output=True, text=True,
                               check=True).stdout.splitlines()
    program, labels, longest = [], {}, []
    for line, next_line in zip(lines, lines[1:]):
        if match := re.match(r'^\s*(\.L_x_\d+):', line):
            labels[match.group(1)] = len(program)
        if match := re.match(r'\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;?\s*/\*\s*(0x[0-9a-f]{16})\s*\*/', line):
            text, low_half = match.groups()
            high_half = re.match(r'\s*/\*\s*(0x[0-9a-f]{16})\s*\*/', next_line).group(1)
            schedule = (int(high_half, 16) << 64 | int(low_half, 16)) >> SCHEDULE_BIT
            waits = {marker for marker in range(MARKERS) if schedule >> 11 + marker & 1}
            program.append((text, schedule & 15, schedule >> 5 & 7, schedule >> 8 & 7, waits))
            target = re.search(r'BRA.*`\((\.L_x_\d+)\)', text)
            start = labels.get(target.group(1), len(program)) if target else len(program)
            if len(program) - start > len(longest):
                longest = program[start:]
    return longest


def cycles_of_a_pass(loop, read_cycles):
    """This function returns the clock cycles of one pass of ``loop`` in one warp.  Each read of GPU memory takes
    ``read_cycles``."""
    time, cleared, ends = 0, MARKERS * [0], []
    for _ in range(PASSES):
        for text, cycles, result_marker, input_marker, waits in loop:
            time = max([time] + [cleared[marker] for marker in waits])
            if result_marker < MARKERS:
                cleared[result_marker] = time + (read_cycles if 'LDG' in text else OTHER_CYCLES)
            if input_marker < MARKERS:
                cleared[input_marker] = time + OTHER_CYCLES
            time += max(1, cycles)
        ends.append(time)
    return ends[-1] - ends[-2]


def waits_for_memory(cubin):
    """This function returns how often one pass of the longest loop waits for memory, one wait after another."""
    loop = longest_loop_with_schedule(cubin)
    short, long = (cycles_of_a_pass(loop, cycles) for cycles in READ_CYCLES)
    return (long - short) / (READ_CYCLES[1] - READ_CYCLES[0])


def print_count(label, kernel, args, options):
    """This function prints the instructions of one kernel for each value, and the waits of a back kernel.

    A value of a back kernel is a combination of a voxel and a view.  A value of a forward kernel is a combination of a
    pixel, a detector row, and a view.
    """
    warps = {name: options.pop(name) for name in ('num_warps', 'num_stages')}
    waits = '-'
    if 'ACCUMULATE' in options:             # The longest loop of a back kernel is the loop over the views.
        options['ACCUMULATE'] = True        # Most batches of views add to the result of an earlier batch.
        cubin = compile_triton_kernel(kernel, args, options, warps)
        count, rows = len(instructions(cubin)[1]), options['BLOCK_L' if 'BLOCK_L' in options else 'BLOCK_R']
        waits = f'{waits_for_memory(cubin):.0f}'
    else:                                   # A forward kernel can have a loop over blocks of detector rows.
        program, loop = instructions(compile_triton_kernel(kernel, args, options, warps))
        rows = nightly_case.ROWS if len(loop) > 1 else options['BLOCK_R']
        count = len(program) + (math.ceil(rows / options['BLOCK_R']) - 1) * len(loop)
    per_value = count * warps['num_warps'] * THREADS_PER_WARP / (options['BLOCK_P'] * rows)
    print(f'| {label} | {per_value:.1f} | {waits} |', flush=True)


def main():
    """This function prints one table with the results of four kernels."""
    torch.cuda.device = lambda device: contextlib.nullcontext()     # The launch functions select a CUDA device.
    rows, channels, slices = nightly_case.ROWS, nightly_case.CHANNELS, nightly_case.SLICES
    nightly_case.use_size(VIEWS_PER_LAUNCH, rows, channels)
    pixels = nightly_case.vcd_subsets()[0]
    sinogram, voxels = torch.zeros((VIEWS_PER_LAUNCH, rows, channels)), torch.zeros((len(pixels), slices))
    print('| Kernel | Instructions for each value | Waits for memory in one pass |\n|---|---|---|')
    for label, geometry, module, name, values in (
            ('Multi-axis parallel beam, back', 'multiaxis_parallel', triton_multiaxis, '_multiaxis_back', sinogram),
            ('Multi-axis parallel beam, forward', 'multiaxis_parallel', triton_multiaxis, '_multiaxis_forward',
             voxels),
            ('Ordinary parallel beam, back', 'parallel', triton_parallel, '_parallel_back', sinogram),
            ('Cone beam, back', 'cone', triton_cone, '_cone_back', sinogram)):
        model = nightly_case.nightly_model(geometry)
        project = getattr(module, f'{name}_view_batch_triton')
        view_params, view_batch_args = model.projector_functions._view_params_per_dev[0], model._view_batch_args()
        print_count(label, *recorded_launch(module, f'{name}_kernel',
                                            lambda: project(values, pixels, view_params, **view_batch_args)))


if __name__ == '__main__':
    main()
