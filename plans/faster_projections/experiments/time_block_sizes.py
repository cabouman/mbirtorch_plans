"""This script times the back kernels for cone beam and multi-axis parallel beam with several block sizes.

Usage: python time_block_sizes.py <geometry> <mbirtorch clone> <output folder>

In the version adjacent_slices of time_kernels.py, a program of these kernels computes GROUPS groups of GROUP_SLICES
adjacent slices for BLOCK_P pixel columns.  Each thread computes GROUPS slices of one pixel column.  The script measures
one launch of the kernel for ranges of 16 to 1008 slices.  A launch projects one batch of views of the nightly case onto
one VCD subset, or onto all pixel columns.  For comparison, the script also measures the version final, which has other
blocks, and the version adjacent_rows_together.  It writes results.csv.
"""
import csv
import os
import subprocess
import sys

VERSIONS = ('final', 'adjacent_slices', 'adjacent_rows_together')
SLICE_COUNTS = (16, 32, 64, 128, 256, 512, 1008)
LARGEST_BLOCK = 512             # A block has at most this many slices of a pixel column.
SMALLEST_BLOCK = 128            # The largest range of slices is also measured with smaller blocks, down to this size.
MOST_SLICES_PER_THREAD = 16     # The number of registers limits this number.
VIEWS_IN_BATCH = 128
REPEATS = 10                    # The number of timed launches, after one launch that compiles the kernel.
COLUMNS = ('version', 'pixels', 'slices', 'groups', 'group_slices', 'ms', 'ms_max')


def block_sizes(num_slices, threads_per_warp):
    """This function returns the numbers of groups and of slices per group that the script tests for ``num_slices``."""
    largest = min(LARGEST_BLOCK, 1 << (num_slices - 1).bit_length())
    smallest = SMALLEST_BLOCK if num_slices == max(SLICE_COUNTS) else largest
    sizes, block_slices = [], largest
    while block_slices >= smallest:
        groups = MOST_SLICES_PER_THREAD
        while groups >= 1:
            if groups <= block_slices <= groups * threads_per_warp:
                sizes.append((groups, block_slices // groups))
            groups //= 2
        block_slices //= 2
    return sizes


def measure(version, geometry, path):
    """This function measures the version of mbirtorch in the current process and writes its rows to ``path``."""
    import torch
    from mbirtorch import triton_cone, triton_multiaxis
    from nightly_case import CHANNELS, ROWS, SEED, SLICES, all_pixels, nightly_model, vcd_subsets
    from test_kernels import GpuTimer, time_projections
    from time_kernels import change_mbirtorch

    change_mbirtorch(version)
    module, order, back, warps = {
        'cone': (triton_cone, triton_cone._cone_kernel_order, triton_cone._cone_back_view_batch_triton,
                 triton_cone.CONE_BACK_NUM_WARPS),
        'multiaxis_parallel': (triton_multiaxis, triton_multiaxis._multiaxis_kernel_order,
                               triton_multiaxis._multiaxis_back_view_batch_triton,
                               triton_multiaxis.MULTIAXIS_BACK_NUM_WARPS)}[geometry]
    model, timer = nightly_model(geometry), GpuTimer()
    model.configure_devices(num_devices=1)
    time_projections(model, timer)
    arguments = model._view_batch_args()
    view_params = model.projector_functions._view_params_per_dev[0][:VIEWS_IN_BATCH]
    kernel_order = order(ROWS, CHANNELS, arguments['det_row_radius'])
    sino = kernel_order.stored_copy(torch.rand((VIEWS_IN_BATCH, ROWS, CHANNELS), device='cuda',
                                               generator=torch.Generator('cuda').manual_seed(SEED)))
    threads_per_warp = 32 if torch.version.hip is None else 64
    pixel_sets = {'one subset': vcd_subsets('cuda')[0], 'all': torch.as_tensor(all_pixels(), device='cuda')}
    rows = []
    for name, pixels in pixel_sets.items():
        for slices in SLICE_COUNTS:
            for groups, group_slices in block_sizes(slices, threads_per_warp) if version != 'final' else [(None, None)]:
                if groups is not None:
                    sizes = warps * threads_per_warp // group_slices, groups, group_slices
                    module._back_block_sizes = lambda num_slices, num_warps: sizes
                out = torch.zeros((len(pixels), slices), dtype=torch.float32, device='cuda')
                times = []
                for _ in range(REPEATS + 1):
                    back(sino, pixels, view_params, **arguments, slice_start=(SLICES - slices) // 2, band_slices=slices,
                         accumulate_into=out, kernel_order=kernel_order)
                    times.append(1000 * timer.seconds()['kernel'])
                rows.append(dict(zip(COLUMNS, (version, name, slices, groups, group_slices, min(times[1:]),
                                               max(times[1:])))))
                print(rows[-1], flush=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(geometry, clone, folder):
    from time_kernels import environment, source_folder
    folder = os.path.abspath(folder)
    os.makedirs(folder)
    with open(os.path.join(folder, 'environment.txt'), 'w') as f:
        f.write(environment(clone))
    rows = []
    for version in VERSIONS:
        path = os.path.join(folder, f'{version}.csv')
        command = [sys.executable, '-u', os.path.abspath(__file__), version, geometry, path, 'measure']
        subprocess.run(command, env={**os.environ, 'PYTHONPATH': source_folder(version, clone, folder)}, check=True)
        with open(path) as f:
            rows += list(csv.DictReader(f))
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv) == 5:
        measure(*sys.argv[1:4])
    else:
        main(*sys.argv[1:])
