"""This script counts the machine instructions of mbirtorch's parallel beam kernels for an H100.  It needs no GPU.

It calls the functions of mbirtorch that launch the kernels, for one VCD subset of the nightly's largest size.  A
recorder takes the place of each kernel.  It stores the arguments of the launch, and the script then compiles the
kernel for these arguments.
count_parallel_kernels.md describes the method and lists the results.

Usage: PYTHONPATH=<mbirtorch clone> python count_parallel_kernels.py
"""
import contextlib
import math

import numpy as np
import torch

import mbirtorch
import mbirtorch.triton_multiaxis as triton_multiaxis
import mbirtorch.triton_parallel as triton_parallel
from count_instructions import THREADS_PER_WARP, VIEWS_PER_LAUNCH, compile_triton_kernel, instructions
from nightly_case import CHANNELS, RECON_SHAPE, ROWS, SLICES, vcd_subsets

ELEVATION_DEGREES = 25.0        # The nightly uses this elevation in every view of multi-axis parallel beam.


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


def print_count(label, kernel, args, options):
    """This function prints the instructions of one kernel for each value.

    A value of a back kernel is a combination of a voxel and a view.  A value of a forward kernel is a combination of a
    pixel, a detector row, and a view.
    """
    warps = {name: options.pop(name) for name in ('num_warps', 'num_stages')}
    program, loop = instructions(compile_triton_kernel(kernel, args, options, warps))
    if 'ACCUMULATE' in options:             # The longest loop of a back kernel is the loop over the views.
        count, rows = len(loop), options['BLOCK_L' if 'BLOCK_L' in options else 'BLOCK_R']
    else:                                   # A forward kernel can have a loop over blocks of detector rows.
        rows = ROWS if len(loop) > 1 else options['BLOCK_R']
        count = len(program) + (math.ceil(rows / options['BLOCK_R']) - 1) * len(loop)
    per_value = count * warps['num_warps'] * THREADS_PER_WARP / (options['BLOCK_P'] * rows)
    print(f'| {label} | {per_value:.1f} |', flush=True)


def main():
    """This function prints one table with the counts of three kernels."""
    torch.cuda.device = lambda device: contextlib.nullcontext()     # The launch functions select a CUDA device.
    shape, azimuth = (VIEWS_PER_LAUNCH, ROWS, CHANNELS), np.linspace(0, np.pi, VIEWS_PER_LAUNCH, endpoint=False)
    elevation = np.full(VIEWS_PER_LAUNCH, np.deg2rad(ELEVATION_DEGREES))
    parallel = mbirtorch.ParallelBeamModel(shape, azimuth)
    multiaxis = mbirtorch.MultiAxisParallelModel(shape, np.stack([azimuth, elevation], axis=1))
    pixels = vcd_subsets()[0]
    sinogram, voxels = torch.zeros(shape), torch.zeros((len(pixels), SLICES))
    print('| Kernel | Instructions for each value |\n|---|---|')
    for label, model, module, name, values in (
            ('Multi-axis parallel beam, back', multiaxis, triton_multiaxis, '_multiaxis_back', sinogram),
            ('Multi-axis parallel beam, forward', multiaxis, triton_multiaxis, '_multiaxis_forward', voxels),
            ('Ordinary parallel beam, back', parallel, triton_parallel, '_parallel_back', sinogram)):
        model.set_params(recon_shape=RECON_SHAPE, verbose=0, no_warning=True)
        project = getattr(module, f'{name}_view_batch_triton')
        view_params, view_batch_args = model.projector_functions._view_params_per_dev[0], model._view_batch_args()
        print_count(label, *recorded_launch(module, f'{name}_kernel',
                                            lambda: project(values, pixels, view_params, **view_batch_args)))


if __name__ == '__main__':
    main()
