"""This script times the back kernels for cone beam and multi-axis parallel beam for several numbers of slices.

Usage: python time_block_sizes.py <test> <geometry> <mbirtorch clone> <output folder>

The script measures the back projection of one batch of views of the nightly case onto one VCD subset, or onto all pixel
columns.  There are seven tests:

- block_sizes compares block sizes.  In the version adjacent_slices of time_kernels.py, a program of the kernel computes
  GROUPS groups of GROUP_SLICES adjacent slices for BLOCK_P pixel columns.  Each thread computes GROUPS slices of one
  pixel column.  The test runs all possible sizes of these groups.
- slice_counts compares versions of mbirtorch, which choose their own block sizes.
- sinogram_sizes compares versions of mbirtorch for two sinograms.  The GPU stores either only the views of this batch,
  which have 0.5 GB, or all 1024 views, which have 4 GB.  The projection uses the same views in both cases.  But Triton
  compiles the kernel for an AMD GPU in another way if an array has less than 2 GB.
- weighted_channels compares versions of the kernel that do not load the channels with zero weight.  It uses the same
  two sinograms.
- more_registers compares versions of the kernel for which the compiler can use more registers.  It uses the same two
  sinograms, and it needs an AMD GPU.
- warp_limits compares other values of the option that gives the compiler more registers.  It uses the same two
  sinograms, and it needs an AMD GPU.
- voxel_sizes compares versions of the kernel for voxels that are larger than the default.  A voxel then projects to
  more channels and rows, so the kernel needs more registers.  The test uses all slices of the volume and the same two
  sinograms.

The script writes results.csv.  Two versions computed the same volume if their rows have the same checksum.
"""
import csv
import os
import subprocess
import sys

# Each entry gives the versions and the numbers of slices of a test.
POWERS_OF_TWO = (16, 32, 64, 128, 256, 512, 1008)
TESTS = {'block_sizes': (('final', 'adjacent_slices', 'adjacent_rows_together'), POWERS_OF_TWO),
         'slice_counts': (('final', 'branch'), (16, *range(32, 1008, 32), 1008)),
         'sinogram_sizes': (('final', 'adjacent_slices', 'branch', 'branch_64_bit_views'), POWERS_OF_TWO),
         'weighted_channels': (('branch', 'branch_center_channels', 'branch_skipped_channels', 'branch_64_bit_views',
                                'branch_center_channels_64_bit_views'), POWERS_OF_TWO),
         'more_registers': (('branch', 'branch_more_registers', 'branch_center_channels_more_registers'),
                            POWERS_OF_TWO),
         'warp_limits': (('branch_center_channels', 'branch_center_channels_64_bit_views',
                          'branch_center_channels_4_warps', 'branch_center_channels_3_warps',
                          'branch_center_channels_2_warps'), POWERS_OF_TWO),
         'voxel_sizes': (('final', 'last_kernels', 'last_kernels_no_limit', 'last_kernels_256_slices',
                          'last_kernels_256_slices_no_limit'), None)}
TESTS_WITH_TWO_SINOGRAMS = ('sinogram_sizes', 'weighted_channels', 'more_registers', 'warp_limits', 'voxel_sizes')
# These are the sizes of the voxels in the test voxel_sizes.  nightly_case.use_voxels explains the two numbers.
VOXELS = ((1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (1.0, 2.0), (1.0, 4.0), (2.0, 2.0), (8.0, 1.0))
LARGEST_BLOCK = 512             # A block has at most this many slices of a pixel column.
SMALLEST_BLOCK = 128            # All 1008 slices are also measured with smaller blocks, down to this size.
MOST_SLICES_PER_THREAD = 16     # The number of registers limits this number.
VIEWS_IN_BATCH = 128
REPEATS = 10                    # The number of timed back projections, after one that compiles the kernel.
MS_DIGITS = 4                   # results.csv has this many digits after the decimal point of a time in milliseconds.
CHECKSUMS = 10**6               # A checksum is smaller than this number, which keeps results.csv short.
COLUMNS = ('version', 'voxel_size', 'slice_thickness', 'channel_radius', 'row_radius', 'stored_views', 'pixels',
           'slices', 'groups', 'group_slices', 'ms', 'ms_max', 'checksum')


def block_sizes(num_slices, threads_per_warp):
    """This function returns the numbers of groups and of slices per group that the test runs for ``num_slices``."""
    largest = min(LARGEST_BLOCK, 1 << (num_slices - 1).bit_length())
    smallest = SMALLEST_BLOCK if num_slices > LARGEST_BLOCK else largest
    sizes, block_slices = [], largest
    while block_slices >= smallest:
        groups = MOST_SLICES_PER_THREAD
        while groups >= 1:
            if groups <= block_slices <= groups * threads_per_warp:
                sizes.append((groups, block_slices // groups))
            groups //= 2
        block_slices //= 2
    return sizes


def measure(test, version, geometry, path):
    """This function measures the version of mbirtorch in the current process and writes its rows to ``path``."""
    from nightly_case import nightly_model
    from test_kernels import GpuTimer, time_projections
    from time_kernels import change_mbirtorch

    change_mbirtorch(version)
    timer, rows = GpuTimer(), []
    time_projections(nightly_model(geometry), timer)            # The timer then measures the kernels for every model.
    for voxels in VOXELS if test == 'voxel_sizes' else VOXELS[:1]:
        rows += measure_voxels(test, version, geometry, voxels, timer)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def measure_voxels(test, version, geometry, voxels, timer):
    """This function measures the version for one size of the voxels.  It returns the rows of the table.

    ``voxels`` holds the arguments of nightly_case.use_voxels.  ``timer`` is a GpuTimer.
    """
    import nightly_case
    import torch
    from mbirtorch import triton_cone, triton_multiaxis
    from nightly_case import CHANNELS, ROWS, SEED, VIEWS, all_pixels, nightly_model, vcd_subsets

    nightly_case.use_voxels(*voxels)
    module, order, back, warps = {
        'cone': (triton_cone, triton_cone._cone_kernel_order, triton_cone._cone_back_view_batch_triton,
                 triton_cone.CONE_BACK_NUM_WARPS),
        'multiaxis_parallel': (triton_multiaxis, triton_multiaxis._multiaxis_kernel_order,
                               triton_multiaxis._multiaxis_back_view_batch_triton,
                               triton_multiaxis.MULTIAXIS_BACK_NUM_WARPS)}[geometry]
    model = nightly_model(geometry)
    model.configure_devices(num_devices=1)
    arguments = model._view_batch_args()
    radii = arguments['det_channel_radius'], arguments['det_row_radius']
    view_params = model.projector_functions._view_params_per_dev[0][:VIEWS_IN_BATCH]
    kernel_order = order(ROWS, CHANNELS, arguments['det_row_radius'])
    batch = kernel_order.stored_copy(torch.rand((VIEWS_IN_BATCH, ROWS, CHANNELS), device='cuda',
                                                generator=torch.Generator('cuda').manual_seed(SEED)))
    sinograms = {VIEWS_IN_BATCH: batch}
    if test in TESTS_WITH_TWO_SINOGRAMS:
        all_views = torch.zeros((VIEWS, *batch.shape[1:]), device='cuda')
        all_views[:VIEWS_IN_BATCH] = batch
        sinograms[VIEWS] = all_views[:VIEWS_IN_BATCH]
    threads_per_warp = 32 if torch.version.hip is None else 64
    pixel_sets = {'one subset': vcd_subsets('cuda')[0], 'all': torch.as_tensor(all_pixels(), device='cuda')}
    rows = []
    for name, pixels in pixel_sets.items():
        for slices in TESTS[test][1] or (nightly_case.SLICES,):
            own_sizes = test != 'block_sizes' or version == 'final'
            for groups, group_slices in [(None, None)] if own_sizes else block_sizes(slices, threads_per_warp):
                if not own_sizes:
                    sizes = warps * threads_per_warp // group_slices, groups, group_slices
                    module._back_block_sizes = lambda num_slices, num_warps: sizes
                out = torch.zeros((len(pixels), slices), dtype=torch.float32, device='cuda')
                for stored_views, sino in sinograms.items():
                    times = []
                    for _ in range(REPEATS + 1):
                        back(sino, pixels, view_params, **arguments,
                             slice_start=(nightly_case.SLICES - slices) // 2, band_slices=slices, accumulate_into=out,
                             kernel_order=kernel_order)
                        times.append(1000 * timer.seconds()['kernel'])
                    shortest, longest = (round(f(times[1:]), MS_DIGITS) for f in (min, max))
                    checksum = int(out.view(torch.int32).sum(dtype=torch.int64)) % CHECKSUMS     # It uses all bits.
                    rows.append(dict(zip(COLUMNS, (version, *voxels, *radii, stored_views, name, slices, groups,
                                                   group_slices, shortest, longest, checksum))))
                    print(rows[-1], flush=True)
    return rows


def main(test, geometry, clone, folder):
    from time_kernels import environment, source_folder
    folder = os.path.abspath(folder)
    os.makedirs(folder)
    with open(os.path.join(folder, 'environment.txt'), 'w') as f:
        f.write(environment(clone))
    rows = []
    for version in TESTS[test][0]:
        path = os.path.join(folder, f'{version}.csv')
        command = [sys.executable, '-u', os.path.abspath(__file__), test, version, geometry, path, 'measure']
        subprocess.run(command, env={**os.environ, 'PYTHONPATH': source_folder(version, clone, folder)}, check=True)
        with open(path) as f:
            rows += list(csv.DictReader(f))
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv) == 6:
        measure(*sys.argv[1:5])
    else:
        main(*sys.argv[1:])
