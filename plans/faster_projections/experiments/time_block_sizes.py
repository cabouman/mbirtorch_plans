"""This script times the back kernels for cone beam and multi-axis parallel beam for several numbers of slices.

Usage: python time_block_sizes.py <test> <geometry> <mbirtorch clone> <output folder>

The script measures the back projection of one batch of views of the nightly case onto one VCD subset, or onto all pixel
columns.  There are eleven tests:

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
- pixel_counts projects fewer pixel columns than one VCD subset of the nightly case has, as in smaller scans.  mbirtorch
  launches the kernel for a large part of the slices first, and then for the rest.  The version one_launch computes all
  slices in one launch instead, and the test runs all possible sizes of its programs.
- program_sizes compares the sizes of the programs for the voxels of the test voxel_sizes.  It uses the version
  one_launch and all slices of the volume.  On an AMD GPU, the version one_launch_3_warps also gives the compiler more
  registers.  The GPU stores all 1024 views.
- chosen_sizes compares versions of mbirtorch, which choose their own block sizes.  Its inputs are those of
  program_sizes.
- few_voxels compares the same versions.  Its inputs are those of pixel_counts.

The script writes results.csv.  Two versions computed the same volume if their rows have the same checksum.  If a
version runs several sizes, the column difference compares their volumes.  It has the largest difference from the volume
of the first size, relative to the largest value of that volume.  In the tests chosen_sizes and few_voxels, each version
runs only one size, so the column largest_difference of table.csv is always 0 there.

The last four tests have many rows, so the script also writes table.csv, which has the times of all versions in one row.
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
                          'last_kernels_256_slices_no_limit'), None),
         'pixel_counts': (('final', 'corrected', 'one_launch'), (112, 208, 336, 448, 720, 1008)),
         'program_sizes': (('final', 'corrected', 'one_launch', 'one_launch_3_warps'), None),
         'chosen_sizes': (('final', 'corrected', 'best_sizes'), None),
         'few_voxels': (('final', 'corrected', 'best_sizes'), (112, 208, 336, 448, 720, 1008))}
TESTS_WITH_FEW_PIXELS = ('pixel_counts', 'few_voxels')
TESTS_WITH_LARGE_VOXELS = ('program_sizes', 'chosen_sizes')
TESTS_WITH_A_TABLE = TESTS_WITH_FEW_PIXELS + TESTS_WITH_LARGE_VOXELS
VERSIONS_IN_ONE_LAUNCH = ('one_launch', 'one_launch_3_warps')
VERSIONS_FOR_AMD = ('one_launch_3_warps',)
PIXEL_COUNTS = (400, 900, 1800, 3600)
BLOCKS_IN_ONE_LAUNCH = (32, 64, 128, 256, 512)
SMALLEST_GROUP = 16             # In the version one_launch, the threads of a warp compute at least this many slices.
TESTS_WITH_TWO_SINOGRAMS = ('sinogram_sizes', 'weighted_channels', 'more_registers', 'warp_limits', 'voxel_sizes')
# These are the sizes of the voxels in the test voxel_sizes.  nightly_case.use_voxels explains the two numbers.
VOXELS = ((1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (1.0, 2.0), (1.0, 4.0), (2.0, 2.0), (8.0, 1.0))
# The tests that are not in this table use only the first size.
VOXELS_OF_TESTS = {'voxel_sizes': VOXELS, **dict.fromkeys(TESTS_WITH_LARGE_VOXELS, VOXELS),
                   **dict.fromkeys(TESTS_WITH_FEW_PIXELS, VOXELS[:2])}
LARGEST_BLOCK = 512             # A block has at most this many slices of a pixel column.
SMALLEST_BLOCK = 128            # All 1008 slices are also measured with smaller blocks, down to this size.
MOST_SLICES_PER_THREAD = 16     # The number of registers limits this number.
VIEWS_IN_BATCH = 128
REPEATS = 10                    # The number of timed back projections, after one that compiles the kernel.
FEW_REPEATS = 3                 # The tests with larger voxels use this number for all pixel columns.
MS_DIGITS = 4                   # results.csv has this many digits after the decimal point of a time in milliseconds.
CHECKSUMS = 10**6               # A checksum is smaller than this number, which keeps results.csv short.
COLUMNS = ('version', 'voxel_size', 'slice_thickness', 'channel_radius', 'row_radius', 'stored_views', 'pixels',
           'slices', 'groups', 'group_slices', 'ms', 'ms_max', 'checksum', 'difference')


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


def sizes_in_one_launch(smallest_group, threads_per_warp):
    """This function returns the numbers of groups and of slices per group that the version one_launch runs.

    A group has at least ``smallest_group`` slices.
    """
    return [(groups, block_slices // groups) for block_slices in BLOCKS_IN_ONE_LAUNCH for groups in (16, 8, 4, 2, 1)
            if smallest_group <= block_slices // groups <= threads_per_warp]


def one_launch(groups, group_slices):
    """This function returns a replacement for mbirtorch's function _back_slice_ranges.  It uses one launch."""
    def ranges(num_slices, num_warps, max_groups):
        from mbirtorch import triton_cone
        threads = num_warps * triton_cone.triton.runtime.driver.active.get_current_target().warp_size
        sizes = {'BLOCK_P': threads // group_slices, 'GROUPS': groups, 'GROUP_SLICES': group_slices}
        return [(0, -(-num_slices // (groups * group_slices)), sizes)]
    return ranges


def measure(test, version, geometry, path):
    """This function measures the version of mbirtorch in the current process and writes its rows to ``path``."""
    from nightly_case import nightly_model
    from test_kernels import GpuTimer, time_projections
    from time_kernels import change_mbirtorch

    change_mbirtorch(version)
    timer, rows = GpuTimer(), []
    time_projections(nightly_model(geometry), timer)            # The timer then measures the kernels for every model.
    for voxels in VOXELS_OF_TESTS.get(test, VOXELS[:1]):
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
    if test in TESTS_WITH_TWO_SINOGRAMS + TESTS_WITH_LARGE_VOXELS:
        all_views = torch.zeros((VIEWS, *batch.shape[1:]), device='cuda')
        all_views[:VIEWS_IN_BATCH] = batch
        sinograms[VIEWS] = all_views[:VIEWS_IN_BATCH]
    if test in TESTS_WITH_LARGE_VOXELS:
        del sinograms[VIEWS_IN_BATCH]
    threads_per_warp = 32 if torch.version.hip is None else 64
    pixel_sets = {'one subset': vcd_subsets('cuda')[0], 'all': torch.as_tensor(all_pixels(), device='cuda')}
    if test in TESTS_WITH_FEW_PIXELS:
        # The pixel columns of a set are far apart in the volume, like those of a VCD subset.
        pixels = pixel_sets['all']
        pixel_sets = {count: pixels[::len(pixels) // count][:count] for count in PIXEL_COUNTS}
    rows = []
    for name, pixels in pixel_sets.items():
        repeats = FEW_REPEATS if test in TESTS_WITH_LARGE_VOXELS and name == 'all' else REPEATS
        for slices in TESTS[test][1] or (nightly_case.SLICES,):
            if slices > nightly_case.SLICES:
                continue
            chosen_sizes = [(None, None)]                       # mbirtorch chooses the sizes.
            if test == 'block_sizes' and version != 'final':
                chosen_sizes = block_sizes(slices, threads_per_warp)
            elif version in VERSIONS_IN_ONE_LAUNCH:
                smallest_group = SMALLEST_GROUP if test == 'pixel_counts' else threads_per_warp
                chosen_sizes = sizes_in_one_launch(smallest_group, threads_per_warp)
            reference = None
            for groups, group_slices in chosen_sizes:
                if version in VERSIONS_IN_ONE_LAUNCH:
                    module._back_slice_ranges = one_launch(groups, group_slices)
                elif groups:
                    sizes = warps * threads_per_warp // group_slices, groups, group_slices
                    module._back_block_sizes = lambda num_slices, num_warps: sizes
                out = torch.zeros((len(pixels), slices), dtype=torch.float32, device='cuda')
                for stored_views, sino in sinograms.items():
                    times = []
                    for _ in range(repeats + 1):
                        back(sino, pixels, view_params, **arguments,
                             slice_start=(nightly_case.SLICES - slices) // 2, band_slices=slices, accumulate_into=out,
                             kernel_order=kernel_order)
                        times.append(1000 * timer.seconds()['kernel'])
                    shortest, longest = (round(f(times[1:]), MS_DIGITS) for f in (min, max))
                    checksum = int(out.view(torch.int32).sum(dtype=torch.int64)) % CHECKSUMS     # It uses all bits.
                    reference = out.clone() if reference is None else reference
                    difference = f'{float((out - reference).abs().max() / reference.abs().max()):.1e}'
                    rows.append(dict(zip(COLUMNS, (version, *voxels, *radii, stored_views, name, slices, groups,
                                                   group_slices, shortest, longest, checksum, difference))))
                    print(rows[-1], flush=True)
    return rows


def write_table(rows, path):
    """This function writes one row for each input to ``path``.  Each version and size has a column with its time."""
    names = ('voxel_size', 'slice_thickness', 'channel_radius', 'row_radius', 'pixels', 'slices')
    table, checksums, differences = {}, {}, {}
    for row in rows:
        key = tuple(row[name] for name in names)
        column = row['version']
        if row['groups']:
            column = f"{row['groups']}x{row['group_slices']}" + column.removeprefix('one_launch')
        table.setdefault(key, dict(zip(names, key)))[column] = f"{float(row['ms']):.3f}"
        checksums.setdefault(key, set()).add(row['checksum'])
        differences.setdefault(key, []).append(float(row['difference']))
    for key, row in table.items():
        row['same_volume'] = len(checksums[key]) == 1
        row['largest_difference'] = max(differences[key])
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(name for row in table.values() for name in row)))
        writer.writeheader()
        writer.writerows(table.values())


def main(test, geometry, clone, folder):
    from time_kernels import environment, on_amd_gpu, source_folder
    folder = os.path.abspath(folder)
    os.makedirs(folder)
    with open(os.path.join(folder, 'environment.txt'), 'w') as f:
        f.write(environment(clone))
    rows = []
    for version in TESTS[test][0]:
        if version in VERSIONS_FOR_AMD and not on_amd_gpu():
            continue
        path = os.path.join(folder, f'{version}.csv')
        command = [sys.executable, '-u', os.path.abspath(__file__), test, version, geometry, path, 'measure']
        subprocess.run(command, env={**os.environ, 'PYTHONPATH': source_folder(version, clone, folder)}, check=True)
        with open(path) as f:
            rows += list(csv.DictReader(f))
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if test in TESTS_WITH_A_TABLE:
        write_table(rows, os.path.join(folder, 'table.csv'))


if __name__ == '__main__':
    if len(sys.argv) == 6:
        measure(*sys.argv[1:5])
    else:
        main(*sys.argv[1:])
