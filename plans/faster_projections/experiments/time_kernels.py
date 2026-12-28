"""This script times projections and reconstructions of the nightly case on one or two GPUs.

Usage: python time_kernels.py <experiment> <mbirtorch clone> <output folder>

An experiment is a list of runs, and EXPERIMENTS holds the lists.  Each run times one kernel in one workload, in its
own process and inside mbirtorch's own code.  nightly_case.py describes the workloads.  The script writes results.csv
and prints it as a table.  time_back_kernels.md, time_changed_kernel.md, time_forward_kernels.md,
time_changed_forward_kernel.md, time_stages.md, time_parallel_beam.md, time_final_version.md, time_on_amd.md,
time_back_kernel_loads.md, and time_parallel_kernels.md describe the experiments.
"""
import csv
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time

# The kernels are the test kernels of test_kernels.py, or mbirtorch's own kernels at one of these commits.  The test
# kernels run in the version that holds today's kernels, which is mbirtorch 0.2.1.  The commits that change the forward
# kernel also contain the three changes of the back kernel.  In the commit forward_with_stop, the programs that have no
# view stop at once.  The stages are commits of another branch, which also starts from 0.2.1.  Stages 1 to 3 change VCD
# and keep today's kernels.  The commit equal_batches follows stage 3 and reduces its memory at small sizes.  Stage 5
# follows equal_batches and has the changed kernels.  Stage 4 follows stage 5 and changes VCD for parallel beam.  Stage
# 6 follows stage 4 and changes the kernels of parallel beam.  It starts with the back kernel and the forward kernel of
# multi-axis parallel beam.  Then follows the back kernel of ordinary parallel beam.  In its last two commits, the back
# kernels of cone beam and of multi-axis parallel beam skip the channels with zero weight.  The commits after stage 6
# undo these two changes and change 2 of the back kernel of ordinary parallel beam.  They also contain change 3 of this
# kernel, which a later commit undoes, and the corrections from the reviews of the code.  The version final is the last
# of them.  Four commits follow the tests on an MI210.  The first, adjacent_slices, changes the back kernels for cone
# beam and multi-axis parallel beam again.  The second, both_changes, changes all forward kernels for this GPU.  The
# third corrects the block sizes of the first.  The fourth, branch, undoes the second in ordinary parallel beam.
# Three more commits follow the tests of other kernels on both GPUs.  They contain a new forward kernel for ordinary
# parallel beam and smaller changes of the back kernels for multi-axis parallel beam and cone beam.  The version
# new_kernels is the last of them.  The last three commits change the forward kernels for detectors with few rows.  In
# the commit smaller_programs, the kernels for cone beam and multi-axis parallel beam use smaller programs on an MI210.
# The other two commits change the new forward kernel for ordinary parallel beam, which now reads several pixel columns
# at once.  The version last_kernels is the last of the three.  The version corrected has the corrections of the second
# review.  The version best_sizes follows it, and its back kernels use smaller programs for larger voxels and for
# launches with few voxels.
BACK_CHANGES = {'change_1': 'cac0b11', 'changes_1_2': '793f2d3', 'changes_1_2_3': '1fc1051'}
FORWARD_CHANGES = {'forward_change_1': '8ff9e4e', 'forward_changes_1_2': '22106f0', 'forward_changes_1_to_3': 'c4907fe',
                   'forward_changes_1_to_4': '25ccb46'}
STAGES = {'stage_1': 'cc14468', 'stage_2': '25552b2', 'stage_3': '33ce9c1'}
STAGE_5 = 'fa8992f'
# Stage 5 stores rows of zeros on both sides of the detector rows.  These versions of stage 5 store another number of
# them.  Each entry gives the arguments of test_kernels.use_rows_of_zeros.
ROWS_OF_ZEROS = {'stage_5_3_rows': (3, 1), 'stage_5_8_rows': (8, 16), 'stage_5_32_rows': (32, 32)}
MULTIAXIS_BACK_CHANGES = {'multiaxis_back_change_1': '3e0acab', 'multiaxis_back_changes_1_2': '2f2e2c8',
                          'multiaxis_back_changes_1_to_3': '8e61ef6'}
MULTIAXIS_FORWARD_CHANGES = {'multiaxis_forward_change_1': 'e4af896', 'multiaxis_forward_changes_1_2': '5ce772d',
                             'multiaxis_forward_changes_1_to_3': '778d8f3',
                             'multiaxis_forward_changes_1_to_4': 'b9c14fb',
                             'multiaxis_forward_changes_1_to_5': 'b6c47bb'}
PARALLEL_BACK_CHANGES = {'parallel_back_change_1': 'df5f66f', 'parallel_back_changes_1_2': '64d09a3'}
PARALLEL_BACK_CHANGES_1_3 = {'parallel_back_changes_1_3': '62cdead'}
# On an MI210, these versions add to the output of forward projection with one instruction instead of a loop.
# test_kernels.use_add_instruction explains this.
ADD_INSTRUCTION = {'today_add_instruction': 'ae82c8f', 'final_add_instruction': '80f6144'}
# In these versions, mbirtorch's forward kernels contain the same instruction as assembly code.  Each entry gives the
# function of triton_kernels.py with this code.  test_kernels.use_add_assembly explains this.
ADD_ASSEMBLY = {'final_add_assembly': 'add_in_one_instruction', 'final_add_or_skip': 'add_or_skip'}
# These versions divide the work of the final back kernel in another way.  Each entry gives the numbers of pixel
# columns, slices, and warps of a program.  The final version uses (16, 64, 4).  The versions in BACK_BLOCKS use the
# final kernel.  Those in ADJACENT_SLICES use adjacent_slices_back_kernel of triton_kernels.py.  If the name of a
# version ends with NO_MASKS, its kernel reads the sinogram without a mask.
NO_MASKS = '_no_masks'
BACK_BLOCKS = {'final_no_masks': (16, 64, 4), 'back_8x64_4_warps': (8, 64, 4), 'back_8x64_8_warps': (8, 64, 8)}
ADJACENT_SLICES = {'adjacent_8x256_8_warps': (8, 256, 8), 'adjacent_8x256_8_warps_no_masks': (8, 256, 8),
                   'adjacent_4x256_4_warps_no_masks': (4, 256, 4), 'adjacent_8x256_4_warps_no_masks': (8, 256, 4),
                   'adjacent_4x512_4_warps_no_masks': (4, 512, 4), 'adjacent_8x512_8_warps_no_masks': (8, 512, 8)}
# The versions in ROWS_TOGETHER differ from those in ADJACENT_SLICES in the order of the reads.
ROWS_TOGETHER = {'rows_together_8x256_8_warps': (8, 256, 8), 'rows_together_8x256_8_warps_no_masks': (8, 256, 8),
                 'rows_together_8x256_4_warps': (8, 256, 4), 'rows_together_4x512_4_warps': (4, 512, 4),
                 'rows_together_4x512_4_warps_no_masks': (4, 512, 4), 'rows_together_8x512_8_warps': (8, 512, 8)}
# These versions combine a back kernel of the two lists above with the add instruction in forward projection.
COMBINATIONS = {f'{name}_add_instruction': (name, 'final_add_instruction')
                for name in (*ADJACENT_SLICES, *ROWS_TOGETHER)}
# In the version adjacent_slices, a program of the back kernels for cone beam and multi-axis parallel beam computes up
# to 512 slices.  In these versions, it computes at most this many.  test_kernels.use_smaller_blocks explains this.
SLICES_PER_BLOCK = {'adjacent_256_slices': 256, 'adjacent_128_slices': 128, 'adjacent_64_slices': 64,
                    'adjacent_32_slices': 32}
# In this version, the back kernels read the rows of one channel together.  test_kernels.read_rows_together explains it.
ADJACENT_ROWS_TOGETHER = 'adjacent_rows_together'
# In these versions, the back kernels compute the address of a view with a 64-bit number.
# test_kernels.use_64_bit_view_offsets explains it.
VIEWS_64_BIT = ('branch_64_bit_views', 'branch_center_channels_64_bit_views')
# In these versions, the back kernels do not load the channels with zero weight.  Each entry gives the argument of
# test_kernels.avoid_channels_without_weight.
CHANNELS_WITH_WEIGHT = {'branch_center_channels': False, 'branch_skipped_channels': True,
                        'branch_center_channels_64_bit_views': False, 'branch_center_channels_more_registers': False,
                        **{f'branch_center_channels_{warps}_warps': False for warps in (2, 3, 4)}}
# In these versions, the compiler for an AMD GPU can use more registers.  Each entry gives the number of warps that can
# run on a SIMD unit at the same time.  test_kernels.use_more_registers explains it.
MORE_REGISTERS = {'branch_more_registers': 1, 'branch_center_channels_more_registers': 1, 'branch_3_warps': 3,
                  **{f'branch_center_channels_{warps}_warps': warps for warps in (2, 3, 4)}, 'one_launch_3_warps': 3}
# These kernels for ordinary parallel beam run in the version branch.  test_kernels.PARALLEL_FORWARD_KERNELS and
# test_kernels.PARALLEL_BACK_KERNELS give their settings.
SUMS_CUDA_KERNELS = ('sums_cuda_1_view', 'sums_cuda_2_views', 'sums_cuda_4_views', 'sums_cuda_2_views_32_columns',
                     'sums_cuda_2_views_128_columns', 'sums_cuda_2_views_read_ahead', 'sums_cuda_2_views_more_threads',
                     'sums_cuda_4_views_more_threads')
SUMS_TRITON_KERNELS = ('sums_triton_1_view', 'sums_triton_2_views', 'sums_triton_4_views',
                       'sums_triton_2_views_4_warps', 'sums_triton_4_views_4_warps')
STORES_KERNELS = ('stores_triton', 'stores_triton_1_view', 'stores_triton_8_channels', 'stores_triton_32_channels',
                  'stores_triton_128_rows', 'stores_triton_512_rows', 'stores_triton_1024_rows')
# These versions choose the forward kernel by the number of pixel columns.
STORES_OR_SUMS_KERNELS = ('stores_or_sums_triton', 'stores_or_sums_cuda')
CHANNELS_KERNELS = ('channels_cuda_2_views', 'channels_cuda_4_views', 'channels_cuda_4_views_more_threads',
                    'channels_triton_2_views', 'channels_triton_4_views', 'channels_triton_4_views_4_warps')
# In these versions, the kernels of both directions are test kernels.  test_kernels.KERNEL_PAIRS gives their names.
BOTH_KERNELS = ('both_cuda_2_views', 'both_cuda_4_views', 'both_triton_2_views', 'both_triton_4_views',
                'both_triton_stores')
BOTH_STORES_OR_SUMS_KERNELS = ('both_triton_stores_or_sums', 'both_cuda_stores_or_sums')
# These versions project a sinogram with few detector rows in other ways in ordinary parallel beam.  The versions in
# WITHOUT_SORTING use the older forward kernel of mbirtorch, which needs no sorting of the pixel columns.  Each entry
# gives the number of warps of a program.  The versions in PIXELS_PER_STEP use the new forward kernel.  Each entry gives
# the argument of test_kernels.read_several_pixels.
WITHOUT_SORTING = {'new_kernels_without_sorting': 8, 'new_kernels_without_sorting_2_warps': 2}
PIXELS_PER_STEP = {f'new_kernels_{pixels}_pixels': pixels for pixels in (2, 4, 8, 16)}
# These versions change the programs of the back kernels in the version last_kernels.  Each entry gives the arguments of
# test_kernels.use_back_programs.  The version last_kernels uses (512, True).
BACK_PROGRAMS = {'last_kernels_no_limit': (512, False), 'last_kernels_256_slices': (256, True),
                 'last_kernels_256_slices_no_limit': (256, False)}
COMMITS = {'today': 'ae82c8f', **BACK_CHANGES, **FORWARD_CHANGES, 'forward_with_stop': '3a0cc02', **STAGES,
           'equal_batches': '0ae2da5', 'stage_5': STAGE_5, **{name: STAGE_5 for name in ROWS_OF_ZEROS},
           'stage_4': '5d3ec9c', **MULTIAXIS_BACK_CHANGES, **MULTIAXIS_FORWARD_CHANGES, **PARALLEL_BACK_CHANGES,
           'stage_6': 'c34050b', **PARALLEL_BACK_CHANGES_1_3, 'final': '80f6144', **ADD_INSTRUCTION,
           **{name: '80f6144' for name in (*ADD_ASSEMBLY, *BACK_BLOCKS, *ADJACENT_SLICES, *ROWS_TOGETHER,
                                           *COMBINATIONS, 'final_shared_memory')},
           **{name: 'd8ed270' for name in ('adjacent_slices', *SLICES_PER_BLOCK, ADJACENT_ROWS_TOGETHER)},
           'both_changes': 'bf8740e',
           **{name: '05c5302' for name in ('new_kernels', *WITHOUT_SORTING, *PIXELS_PER_STEP)},
           'smaller_programs': 'd18f4a7', **{name: '862ba8c' for name in ('last_kernels', *BACK_PROGRAMS)},
           **{name: '83730f1' for name in ('branch', 'branch_shared_memory', *VIEWS_64_BIT, *CHANNELS_WITH_WEIGHT,
                                           *MORE_REGISTERS, *SUMS_CUDA_KERNELS, *SUMS_TRITON_KERNELS,
                                           *STORES_KERNELS, *STORES_OR_SUMS_KERNELS, *CHANNELS_KERNELS,
                                           *BOTH_KERNELS, *BOTH_STORES_OR_SUMS_KERNELS)},
           **{name: 'ec4f780' for name in ('corrected', 'one_launch', 'one_launch_3_warps')}, 'best_sizes': '6310a78'}
# This back kernel in Triton is the fastest one on an MI210.
FASTEST_BACK = 'adjacent_4x512_4_warps_no_masks'
BACK_TEST_KERNELS = ('short_formulas', 'buffer', 'shared_16x64', 'shared_8x128', 'shared_8x256')
FORWARD_TEST_KERNELS = ('triton_128_rows', 'triton_all_rows', 'triton_4_views', 'cuda', 'cuda_512_rows', 'cuda_1_view',
                        'cuda_no_sums', 'cuda_sorted')
VIEW_GROUP_KERNELS = ('triton_2_views', 'triton_4_views', 'triton_8_views', 'triton_16_views')
SHARED_BACK_KERNELS = ('shared_16x64', 'shared_8x128', 'shared_8x256')
SHARED_FORWARD_KERNELS = ('cuda', 'cuda_sorted')
# These lists also hold the kernels with other settings for an AMD GPU.
AMD_BACK_KERNELS = ('shared_16x64', 'shared_8x128', 'shared_16x64_more_threads', 'shared_8x128_more_threads',
                    'shared_8x256_more_threads')
AMD_FORWARD_KERNELS = ('cuda_sorted', 'cuda_sorted_more_threads', 'cuda_sorted_2_columns', 'cuda_sorted_512_rows')
VERSIONS_IN_VCD = ('today', 'equal_batches', 'stage_5')
# Stage 5 is the version before stage 4.  Its kernels for parallel beam are today's kernels.
STAGE_4_RUNS = [*((kernel, workload) for workload in ('iteration', 'recon')
                  for kernel in ('today', 'stage_5', 'stage_4', 'today')),
                *((kernel, 'recon_unweighted') for kernel in ('today', 'stage_4'))]
STAGE_6_RUNS = [*((kernel, workload) for workload in ('iteration', 'recon')
                  for kernel in ('today', 'stage_4', 'stage_6')),
                *((kernel, 'recon_unweighted') for kernel in ('today', 'stage_6'))]
FINAL_RUNS = [(kernel, workload) for workload in ('iteration', 'recon', 'recon_unweighted')
              for kernel in ('today', 'final', 'branch')]
BOTH_CHANGES_RUNS = [(kernel, workload) for workload in ('iteration', 'recon')
                     for kernel in ('today', 'final', 'both_changes')]
# With 16 detector rows, VCD keeps the usual order of the sinogram in cone beam and in multi-axis parallel beam.
FEW_ROWS_RUNS = [(kernel, workload) for workload in ('back_all', 'forward_all', 'iteration', 'recon')
                 for kernel in ('today', 'branch', 'today')]
# These workloads are the workload recon with other rounding errors.  Their volumes are compared with the volume of
# recon.
RECONS_WITH_OTHER_ROUNDING = ('recon_of_next_float', 'recon_in_batches_of_13')
# The commit forward_with_stop is the first version of the changed kernels.  In the nightly's own test, stage 5 was
# slower at two middle sizes.  Each version runs in three processes there, because the time can change from process to
# process.
MIDDLE_SIZE_RUNS = 3 * ('forward_with_stop', 'stage_5', 'stage_5_3_rows', 'stage_5_8_rows')
# A workload with this ending in its name runs on two GPUs.  Every other workload runs on one GPU.
TWO_GPUS = '_on_two_gpus'
TWO_GPUS_RUNS = [(kernel, 'recon' + TWO_GPUS) for kernel in ('today', 'branch')]
# Today's kernel runs first and last.  A difference between the two runs shows how much the GPU drifts.  The other runs
# of a workload compare their output with the output of the first run.
EXPERIMENTS = {
    'test_kernels': [(kernel, workload) for workload in ('back_all', 'back_vcd')
                     for kernel in ('today', *BACK_TEST_KERNELS, 'today')],
    'changed_kernel': [*((kernel, workload) for workload in ('back_all', 'back_vcd')
                         for kernel in ('today', *BACK_CHANGES, 'today')),
                       ('today', 'forward_all'), ('today', 'forward_vcd'),
                       ('today', 'recon'), ('changes_1_2_3', 'recon')],
    'forward_kernels': [(kernel, workload) for workload in ('forward_all', 'forward_vcd')
                        for kernel in ('today', *FORWARD_TEST_KERNELS, 'today')],
    'shared_memory_kernels': [*((kernel, workload) for workload in ('back_vcd', 'back_all')
                                for kernel in ('today', *SHARED_BACK_KERNELS)),
                              *((kernel, workload) for workload in ('forward_vcd', 'forward_all')
                                for kernel in ('today', *SHARED_FORWARD_KERNELS))],
    'shared_memory_on_amd': [*((kernel, workload) for workload in ('back_vcd', 'back_all')
                               for kernel in AMD_BACK_KERNELS),
                             *((kernel, workload) for workload in ('forward_vcd', 'forward_all')
                               for kernel in AMD_FORWARD_KERNELS)],
    'changed_forward_kernel': [*((kernel, workload) for workload in ('forward_all', 'forward_vcd')
                                 for kernel in ('today', *FORWARD_CHANGES, 'today')),
                               *((kernel, 'forward_all') for kernel in VIEW_GROUP_KERNELS),
                               *((kernel, 'recon') for kernel in ('today', 'changes_1_2_3', 'forward_changes_1_to_4'))],
    'forward_programs_without_view': [(kernel, workload)
                                      for workload in ('forward_single', 'forward_all', 'forward_vcd')
                                      for kernel in ('today', 'forward_changes_1_to_4', 'forward_with_stop')],
    'stages': [*((kernel, workload) for workload in ('iteration', 'recon') for kernel in ('today', *STAGES, 'today')),
               *((kernel, 'recon_unweighted') for kernel in ('today', 'stage_1', 'stage_3'))],
    'stages_on_two_gpus': [(kernel, workload + TWO_GPUS) for workload in ('recon', 'recon_unweighted')
                           for kernel in ('today', *STAGES)],
    'changed_kernels_in_vcd': [*((kernel, 'iteration')
                                 for kernel in (*VERSIONS_IN_VCD, *ROWS_OF_ZEROS, 'stage_5', 'today')),
                               *((kernel, 'recon') for kernel in (*VERSIONS_IN_VCD, 'today')),
                               *((kernel, 'recon_unweighted') for kernel in ('today', 'stage_5'))],
    'changed_kernels_in_vcd_on_two_gpus': [(kernel, workload + TWO_GPUS) for workload in ('recon', 'recon_unweighted')
                                           for kernel in VERSIONS_IN_VCD],
    'stage_4_parallel': STAGE_4_RUNS,
    'stage_4_multiaxis_parallel': STAGE_4_RUNS,
    'stage_6_multiaxis_kernels': [
        *((kernel, workload) for workload in ('back_all', 'back_vcd')
          for kernel in ('stage_4', *MULTIAXIS_BACK_CHANGES, 'stage_6', 'stage_4')),
        *((kernel, workload) for workload in ('forward_all', 'forward_vcd')
          for kernel in ('stage_4', *MULTIAXIS_FORWARD_CHANGES, 'stage_4'))],
    'stage_6_parallel_back_kernel': [(kernel, workload) for workload in ('back_all', 'back_vcd')
                                     for kernel in ('stage_4', *PARALLEL_BACK_CHANGES, 'stage_4')],
    'stage_6_cone_back_kernel': [(kernel, workload) for workload in ('back_all', 'back_vcd')
                                 for kernel in ('stage_5', 'stage_6', 'stage_5')],
    'stage_6_parallel': STAGE_6_RUNS,
    'stage_6_multiaxis_parallel': STAGE_6_RUNS,
    'stage_6_cone': [(kernel, workload) for workload in ('iteration', 'recon') for kernel in ('stage_5', 'stage_6')],
    'final_parallel_back_kernel': [(kernel, workload) for workload in ('back_all', 'back_vcd')
                                   for kernel in ('stage_4', 'parallel_back_change_1', *PARALLEL_BACK_CHANGES_1_3,
                                                  'stage_4')],
    'final_cone': FINAL_RUNS,
    'final_cone_projections': [(kernel, workload) for workload in ('back_all', 'back_vcd', 'forward_all', 'forward_vcd')
                               for kernel in ('today', 'final', 'branch')],
    'final_multiaxis_projections': [(kernel, workload)
                                    for workload in ('back_all', 'back_vcd', 'forward_all', 'forward_vcd')
                                    for kernel in ('today', 'final', 'branch')],
    'final_cone_add_instruction': [*((kernel, workload) for workload in ('forward_all', 'forward_vcd')
                                     for kernel in ('today', *ADD_INSTRUCTION, 'final')),
                                   *((kernel, 'recon') for kernel in ('final', 'final_add_instruction'))],
    'final_cone_add_assembly': [(kernel, workload) for workload in ('forward_vcd', 'forward_all')
                                for kernel in ('final', 'final_add_instruction', *ADD_ASSEMBLY)],
    'final_cone_back_blocks': [(kernel, workload) for workload in ('back_vcd', 'back_all')
                               for kernel in ('final', *BACK_BLOCKS, *ADJACENT_SLICES, 'final')],
    'final_cone_back_row_order': [(kernel, 'back_vcd')
                                  for kernel in ('final', 'adjacent_8x256_8_warps', *ROWS_TOGETHER)],
    # In the version final_shared_memory, both kernels are the C++ kernels of test_kernels.KERNEL_PAIRS.
    'final_cone_changed_kernels': [
        *((kernel, workload) for workload in ('iteration', 'recon')
          for kernel in ('final', FASTEST_BACK, f'{FASTEST_BACK}_add_instruction', 'final_shared_memory')),
        *((kernel, 'recon_unweighted') for kernel in (f'{FASTEST_BACK}_add_instruction', 'final_shared_memory'))],
    # In the version branch_shared_memory, both kernels are the C++ kernels that are the fastest on the GPU of the job.
    'shared_memory_in_vcd': [(kernel, workload) for workload in ('iteration', 'recon', 'recon_unweighted')
                             for kernel in ('branch', 'branch_shared_memory')],
    'smaller_blocks_cone': [(kernel, workload) for workload in ('back_vcd', 'back_all')
                            for kernel in ('final', 'adjacent_slices', *SLICES_PER_BLOCK)],
    'final_multiaxis_back_masks': [(kernel, workload) for workload in ('back_vcd', 'back_all')
                                   for kernel in ('final', 'final_no_masks', 'final')],
    'both_changes_cone': BOTH_CHANGES_RUNS,
    'both_changes_parallel': BOTH_CHANGES_RUNS,
    'both_changes_multiaxis_parallel': BOTH_CHANGES_RUNS,
    'vcd_weighted_channels_cone': [(kernel, workload) for workload in ('iteration', 'recon')
                                   for kernel in ('branch', 'branch_center_channels')],
    'vcd_weighted_channels_cone_on_amd': [(kernel, workload) for workload in ('iteration', 'recon')
                                          for kernel in ('branch', 'branch_center_channels',
                                                         'branch_center_channels_64_bit_views',
                                                         'branch_center_channels_3_warps')],
    'vcd_three_warps_cone_on_amd': [('branch_3_warps', workload) for workload in ('iteration', 'recon')],
    'vcd_weighted_channels_multiaxis_parallel': [(kernel, workload) for workload in ('iteration', 'recon')
                                                 for kernel in ('branch', 'branch_center_channels',
                                                                'branch_skipped_channels')],
    'parallel_forward_kernels': [(kernel, workload) for workload in ('forward_vcd', 'forward_all')
                                 for kernel in ('branch', *SUMS_CUDA_KERNELS, *SUMS_TRITON_KERNELS)],
    'parallel_forward_stores': [(kernel, workload) for workload in ('forward_vcd', 'forward_all')
                                for kernel in ('branch', *STORES_KERNELS)],
    # The nightly's VCD test has iterations with 4, 16, and 64 subsets.
    'parallel_forward_subsets': [(kernel, workload) for workload in ('forward_4', 'forward_16', 'forward_64')
                                 for kernel in ('branch', 'sums_cuda_4_views', 'sums_triton_2_views',
                                                'stores_triton')],
    'parallel_back_kernels': [(kernel, workload) for workload in ('back_vcd', 'back_all')
                              for kernel in ('branch', *CHANNELS_KERNELS)],
    'parallel_forward_kernels_in_vcd': [(kernel, workload) for workload in ('iteration', 'recon')
                                        for kernel in ('branch', 'sums_cuda_2_views', 'sums_cuda_4_views',
                                                       'sums_triton_2_views', 'sums_triton_4_views')],
    'parallel_kernels_in_vcd': [(kernel, workload) for workload in ('iteration', 'recon')
                                for kernel in ('branch', *BOTH_KERNELS)],
    'parallel_forward_stores_in_vcd': [(kernel, workload) for workload in ('iteration', 'recon')
                                       for kernel in ('branch', 'stores_triton', *STORES_OR_SUMS_KERNELS)],
    'parallel_kernels_in_vcd_on_amd': [(kernel, workload) for workload in ('iteration', 'recon')
                                       for kernel in ('branch', *STORES_OR_SUMS_KERNELS,
                                                      *BOTH_STORES_OR_SUMS_KERNELS)],
    'parallel_one_kernel_in_vcd_on_amd': [(kernel, workload) for workload in ('recon', 'iteration')
                                          for kernel in ('branch', 'stores_triton', 'stores_triton_8_channels')],
    'final_parallel': FINAL_RUNS,
    'final_multiaxis_parallel': FINAL_RUNS,
    # These experiments run on two MI210s.  nightly_cells.py gives the times on two H100s.
    'two_gpus_cone': TWO_GPUS_RUNS,
    'two_gpus_parallel': TWO_GPUS_RUNS,
    'middle_size_back': [(kernel, 'back_all') for kernel in MIDDLE_SIZE_RUNS],
    'middle_size_forward': [(kernel, 'forward_all') for kernel in MIDDLE_SIZE_RUNS],
    'few_rows_cone': FEW_ROWS_RUNS,
    'few_rows_parallel': FEW_ROWS_RUNS,
    'few_rows_multiaxis_parallel': FEW_ROWS_RUNS,
    'few_rows_rounding': [*(('today', name) for name in ('recon', 'recon', *RECONS_WITH_OTHER_ROUNDING)),
                          *(('branch', name) for name in ('recon', *RECONS_WITH_OTHER_ROUNDING))],
}
# The other experiments use cone beam and the nightly's largest size.  A size gives the numbers of views, detector rows,
# and detector channels.
GEOMETRIES = {'stage_4_parallel': 'parallel', 'stage_4_multiaxis_parallel': 'multiaxis_parallel',
              'stage_6_parallel': 'parallel', 'stage_6_multiaxis_parallel': 'multiaxis_parallel',
              'stage_6_parallel_back_kernel': 'parallel', 'stage_6_multiaxis_kernels': 'multiaxis_parallel',
              'final_parallel': 'parallel', 'final_multiaxis_parallel': 'multiaxis_parallel',
              'final_multiaxis_back_masks': 'multiaxis_parallel', 'final_multiaxis_projections': 'multiaxis_parallel',
              'both_changes_parallel': 'parallel', 'both_changes_multiaxis_parallel': 'multiaxis_parallel',
              'vcd_weighted_channels_multiaxis_parallel': 'multiaxis_parallel',
              'final_parallel_back_kernel': 'parallel', 'parallel_forward_kernels': 'parallel',
              'parallel_forward_stores': 'parallel', 'parallel_back_kernels': 'parallel',
              'parallel_forward_kernels_in_vcd': 'parallel', 'parallel_kernels_in_vcd': 'parallel',
              'parallel_forward_subsets': 'parallel', 'parallel_forward_stores_in_vcd': 'parallel',
              'parallel_kernels_in_vcd_on_amd': 'parallel', 'parallel_one_kernel_in_vcd_on_amd': 'parallel',
              'two_gpus_parallel': 'parallel', 'few_rows_parallel': 'parallel',
              'few_rows_multiaxis_parallel': 'multiaxis_parallel'}
FEW_ROWS = (1024, 16, 992)
SIZES = {'middle_size_back': (512, 448, 384), 'middle_size_forward': (513, 449, 385), 'few_rows_cone': FEW_ROWS,
         'few_rows_parallel': FEW_ROWS, 'few_rows_multiaxis_parallel': FEW_ROWS, 'few_rows_rounding': FEW_ROWS}
# These experiments compare the version new_kernels with the two versions before it.  With the names that end in
# "projections", the first run of a workload uses the version branch.  The column difference_from_today then shows what
# the three commits after this version change.
NEW_KERNELS = ('today', 'branch', 'new_kernels')
OTHER_SIZES = {'512_views': (512, 448, 384), '200_views': (200, 208, 160), '16_rows': FEW_ROWS}
for geometry in ('cone', 'multiaxis_parallel', 'parallel'):
    name = f'new_kernels_{geometry}'
    EXPERIMENTS[name] = [(kernel, workload) for workload in ('iteration', 'recon') for kernel in NEW_KERNELS]
    EXPERIMENTS[f'{name}_unweighted'] = [(kernel, 'recon_unweighted') for kernel in NEW_KERNELS]
    EXPERIMENTS[f'{name}_on_two_gpus'] = [(kernel, 'recon' + TWO_GPUS) for kernel in NEW_KERNELS]
    EXPERIMENTS[f'{name}_projections'] = [(kernel, workload)
                                          for workload in ('back_vcd', 'back_all', 'forward_vcd', 'forward_all')
                                          for kernel in ('branch', 'new_kernels')]
    for size_name, size in OTHER_SIZES.items():
        EXPERIMENTS[f'{name}_{size_name}'] = [(kernel, workload)
                                              for workload in ('back_all', 'forward_all', 'iteration', 'recon')
                                              for kernel in NEW_KERNELS]
        SIZES[f'{name}_{size_name}'] = size
    GEOMETRIES.update({key: geometry for key in EXPERIMENTS if key.startswith(name)})
# These experiments look for the fastest forward projection of ordinary parallel beam with few detector rows.  A step of
# a program reads at most this many values.
VALUES_PER_STEP = 1024
for rows in (16, 32, 64, 128, 256):
    name = f'forward_with_{rows}_rows'
    versions = (*NEW_KERNELS, *WITHOUT_SORTING,
                *(version for version, pixels in PIXELS_PER_STEP.items() if pixels * rows <= VALUES_PER_STEP))
    EXPERIMENTS[name] = [(kernel, workload) for workload in ('iteration', 'recon') for kernel in versions]
    GEOMETRIES[name], SIZES[name] = 'parallel', (1024, rows, 992)
# This experiment compares the numbers of pixel columns in a step at the nightly's largest size.
EXPERIMENTS['forward_with_1008_rows'] = [(kernel, workload) for workload in ('iteration', 'recon')
                                         for kernel in ('new_kernels', *PIXELS_PER_STEP)]
GEOMETRIES['forward_with_1008_rows'] = 'parallel'
# In the version last_kernels, the forward kernel for ordinary parallel beam reads several pixel columns at once if the
# detector has at most 128 rows.  These experiments compare this version with the version new_kernels and with today's.
LAST_KERNELS = ('today', 'new_kernels', 'last_kernels')
for rows in (1008, 128, 64, 32, 16):
    name = f'last_kernels_{rows}_rows'
    works = ('iteration', 'recon') if rows == 1008 else ('forward_all', 'iteration', 'recon')
    EXPERIMENTS[name] = [(kernel, workload) for workload in works for kernel in LAST_KERNELS]
    GEOMETRIES[name] = 'parallel'
    if rows != 1008:
        SIZES[name] = (1024, rows, 992)
# These experiments compare the version smaller_programs with the version new_kernels and with today's.
for geometry in ('cone', 'multiaxis_parallel'):
    for rows in (64, 32, 16):
        name = f'smaller_programs_{geometry}_{rows}_rows'
        EXPERIMENTS[name] = [(kernel, workload) for workload in ('forward_all', 'iteration', 'recon')
                             for kernel in ('today', 'new_kernels', 'smaller_programs')]
        GEOMETRIES[name], SIZES[name] = geometry, (1024, rows, 992)
# These experiments use voxels that are larger than the default.  Each entry gives the arguments of
# nightly_case.use_voxels.  A voxel then projects to more detector channels and rows.
VOXELS = {'larger_voxels_cone': (2.0, 1.0), 'larger_voxels_multiaxis_parallel': (3.0, 1.0)}
for name in VOXELS:
    EXPERIMENTS[name] = [(kernel, workload) for workload in ('iteration', 'recon')
                         for kernel in ('today', 'last_kernels')]
# These experiments project a wide volume in one view.  HIP, the library that starts kernels on an AMD GPU, does not
# support 2**32 or more threads in one dimension of a launch.  The forward kernels of the version last_kernels need more
# threads for these volumes.
MANY_PIXELS = {'many_pixels_cone': (1, 64, 4640), 'many_pixels_multiaxis_parallel': (1, 64, 6560)}
EXPERIMENTS.update({name: [(kernel, 'forward_all') for kernel in ('today', 'last_kernels', 'corrected', 'best_sizes')]
                    for name in MANY_PIXELS})
SIZES.update(MANY_PIXELS)
GEOMETRIES.update(larger_voxels_multiaxis_parallel='multiaxis_parallel',
                  many_pixels_multiaxis_parallel='multiaxis_parallel')
# On an AMD GPU, the compiler has other options for the cone back kernel of the version corrected for some volumes.  Two
# versions run twice, because the time can change from process to process.
CORRECTED = ('today', 'last_kernels', 'corrected', 'last_kernels', 'corrected')
for name, size in (('corrected_cone', None), ('corrected_cone_32_rows', (1024, 32, 992)),
                   ('corrected_cone_16_rows', (1024, 16, 992))):
    EXPERIMENTS[name] = [(kernel, workload) for workload in ('iteration', 'recon') for kernel in CORRECTED]
    if size:
        SIZES[name] = size
# These experiments compare the last version of the branch, best_sizes, with today's version.  With larger voxels, they
# also run the version corrected, which has other sizes of the back programs.
for geometry in ('cone', 'multiaxis_parallel', 'parallel'):
    name = f'best_sizes_{geometry}'
    EXPERIMENTS[name] = [(kernel, workload) for workload in ('iteration', 'recon', 'recon_unweighted')
                         for kernel in ('today', 'best_sizes')]
    EXPERIMENTS[f'{name}_on_two_gpus'] = [(kernel, 'recon' + TWO_GPUS) for kernel in ('today', 'best_sizes')]
    for rows in (64, 32, 16):
        EXPERIMENTS[f'{name}_{rows}_rows'] = [(kernel, workload)
                                              for workload in ('back_all', 'forward_all', 'iteration', 'recon')
                                              for kernel in ('today', 'best_sizes')]
        SIZES[f'{name}_{rows}_rows'] = (1024, rows, 992)
    if f'larger_voxels_{geometry}' in VOXELS:
        EXPERIMENTS[f'{name}_larger_voxels'] = [(kernel, workload) for workload in ('iteration', 'recon')
                                                for kernel in ('today', 'corrected', 'best_sizes')]
        VOXELS[f'{name}_larger_voxels'] = VOXELS[f'larger_voxels_{geometry}']
    GEOMETRIES.update({key: geometry for key in EXPERIMENTS if key.startswith(name)})
# This experiment does the same as few_rows_rounding for multi-axis parallel beam and the version best_sizes.
name = 'few_rows_rounding_multiaxis_parallel'
EXPERIMENTS[name] = [*(('today', workload) for workload in ('recon', 'recon', 'recon', *RECONS_WITH_OTHER_ROUNDING)),
                     *(('best_sizes', workload) for workload in ('recon', 'recon', *RECONS_WITH_OTHER_ROUNDING))]
GEOMETRIES[name], SIZES[name] = 'multiaxis_parallel', FEW_ROWS
REPEATS = 5                     # The number of timed runs of a projection, after one run that compiles the kernel.
RECON_REPEATS = 2               # The same number for a reconstruction.
SMALLER_SIZE_REPEATS = 10       # The same number for every workload at one of the sizes in SIZES.
CLOCK_SAMPLE_MS = 100           # The script reads the clock and the power this often during the timed runs.
COUNTER_SECONDS = 8             # A separate run of this length reads the GPU's activity counters, once per second.
# These are the numbers of the counters in NVIDIA's management library (nvmlGpmMetricId_t).
COUNTERS = {'sm_active_pct': 2, 'warps_in_use_pct': 3, 'integer_pct': 4, 'dram_pct': 10, 'fp32_pct': 12}
# The script measures these parts of a run.  test_kernels.time_projections describes them.
PARTS = ('back', 'back/geometry', 'back/copy', 'back/order', 'back/kernel', 'forward', 'forward/geometry',
         'forward/order', 'forward/kernel')
REFERENCE_BYTES = 2**28         # The script stores about this much of the output of the first run.
MB = 2**20
# This shell command reads the same values of an AMD GPU as nvidia-smi does for an NVIDIA GPU, except for the throttle
# reasons.  The driver writes them to files as Hz, microwatts, and thousandths of a degree Celsius.  The arguments are
# the folder of the GPU and the seconds between two readings.
READ_AMD_GPU = """cd "$0"/hwmon/hwmon* && while sleep "$1"; do
    read clock < freq1_input; read power < power1_average; read temperature < temp2_input
    echo "$((clock / 10**6)), $((power / 10**6)), $((temperature / 10**3)), -"
done"""


def as_number(text):
    """This function converts a reading of the GPU to a float.  The result is NaN if the reading is not a number."""
    try:
        return float(text)
    except ValueError:
        return float('nan')


class ClockMonitor:
    """This class reads the clock, the power, and the temperature of the GPU while a ``with`` block runs.

    ``gpu`` holds the properties of the GPU, as torch.cuda.get_device_properties returns them.
    """

    def __init__(self, gpu):
        if on_amd_gpu():
            folder = f'/sys/bus/pci/devices/{gpu.pci_domain_id:04x}:{gpu.pci_bus_id:02x}:{gpu.pci_device_id:02x}.0'
            self.command = ['bash', '-c', READ_AMD_GPU, folder, str(CLOCK_SAMPLE_MS / 1000)]
        else:
            self.command = ['nvidia-smi', '-i', f'GPU-{gpu.uuid}', '--format=csv,noheader,nounits',
                            f'--loop-ms={CLOCK_SAMPLE_MS}',
                            '--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active']

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True)
        # The timed runs begin after the first reading.  This reading is not used, because an idle GPU has a low clock.
        self.process.stdout.readline()
        return self

    def __exit__(self, *exception):
        self.process.terminate()
        rows = [line.split(', ') for line in self.process.communicate()[0].splitlines()]
        clocks, powers, temperatures = ([as_number(row[i]) for row in rows if len(row) == 4] for i in range(3))
        self.summary = {'clock_min_mhz': min(clocks, default=None), 'power_max_w': max(powers, default=None),
                        'temperature_max_c': max(temperatures, default=None),
                        'throttle_reasons': ' '.join(sorted({row[3] for row in rows if len(row) == 4}))}


def read_counters(project, gpu, path):
    """This function repeats ``project`` while nvidia-smi reads the activity counters of the GPU.

    It writes the readings to ``path`` and returns the median of each counter.  Each value is a percentage.  The
    values are NaN or missing if the driver does not allow the readings.  ``gpu`` holds the properties of the GPU.
    """
    command = ['nvidia-smi', 'dmon', '-i', f'GPU-{gpu.uuid}', '-s', 'p', '-d', '1', '-c', str(COUNTER_SECONDS),
               '--gpm-metrics=' + ','.join(str(number) for number in COUNTERS.values()), '--format', 'csv,nounit']
    with open(path, 'w') as f:
        process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        while process.poll() is None:
            project()
    with open(path) as f:
        rows = [line.split(',')[-len(COUNTERS):] for line in f if line.strip() and not line.startswith('#')]
    # The first and the last reading can include time without work.
    rows = [[as_number(value) for value in row] for row in rows[1:-1] if len(row) == len(COUNTERS)]
    return {name: statistics.median(column) for name, column in zip(COUNTERS, zip(*rows))}


def difference_from_first_run(output, path):
    """This function compares a part of ``output`` with the file at ``path``, which the first run of a workload writes.

    It returns the largest difference, relative to the largest value.
    """
    import torch
    output = output.tensors[0] if hasattr(output, 'tensors') else output
    output = output[::math.ceil(output.numel() * output.element_size() / REFERENCE_BYTES)].contiguous()
    if not os.path.exists(path):
        torch.save(output.cpu(), path)
    reference = torch.load(path).to(output.device)
    return float((output - reference).abs().max() / reference.abs().max())


def measure(experiment, kernel, workload_name, folder, label):
    """This function measures one kernel in one workload in the current process, and it writes a JSON file."""
    import torch
    import mbirtorch
    from nightly_case import nightly_model, use_size, use_voxels, workload
    from test_kernels import GpuTimer, time_projections, use_kernel

    assert torch.cuda.is_available(), 'NOT ON GPU'
    assert mbirtorch.__file__.startswith(os.environ['PYTHONPATH']), f'wrong mbirtorch: {mbirtorch.__file__}'
    print('library under test:', mbirtorch.__file__, flush=True)
    for version in COMBINATIONS.get(kernel, (kernel,)):
        change_mbirtorch(version)
    first_gpu = torch.cuda.get_device_properties(0)
    if experiment in SIZES:
        use_size(*SIZES[experiment])
    if experiment in VOXELS:
        use_voxels(*VOXELS[experiment])
    geometry, timer = GEOMETRIES.get(experiment, 'cone'), GpuTimer()
    model = nightly_model(geometry)
    gpus = range(2 if workload_name.endswith(TWO_GPUS) else 1)
    model.configure_devices(num_devices=len(gpus))
    check_triton_kernels(model, geometry)
    use_kernel(model, kernel, timer)
    if len(gpus) == 1:                          # The timer cannot separate the parts of work on two GPUs.
        time_projections(model, timer)
    run_once = workload(model, workload_name.removesuffix(TWO_GPUS))

    def run():
        output = run_once()
        for gpu in gpus:
            torch.cuda.synchronize(gpu)
        return output

    run()
    timer.seconds()
    runs, peaks, new_blocks, output = [], [], [], None
    repeats = RECON_REPEATS if workload_name.startswith('recon') else REPEATS
    if experiment in SIZES:
        repeats = SMALLER_SIZE_REPEATS
    with ClockMonitor(first_gpu) as clock:
        for _ in range(repeats):
            output = None
            gc.collect()
            for gpu in gpus:
                torch.cuda.reset_peak_memory_stats(gpu)
            blocks = torch.cuda.memory_stats()['num_device_alloc']
            start = time.perf_counter()
            output = run()
            runs.append((time.perf_counter() - start, timer.seconds()))
            new_blocks.append(torch.cuda.memory_stats()['num_device_alloc'] - blocks)
            peaks.extend(torch.cuda.max_memory_allocated(gpu) / MB for gpu in gpus)
    reference_name = 'recon' if workload_name in RECONS_WITH_OTHER_ROUNDING else workload_name
    difference = difference_from_first_run(output, os.path.join(folder, f'reference_{reference_name}.pt'))
    output = None
    details = {}
    if experiment in SIZES:
        # These columns show where the additional time of a slow run occurs.  The last column counts the memory blocks
        # that PyTorch requested from the driver of the first GPU.
        kernels = [sum(parts.get(name, 0) for name in ('back/kernel', 'forward/kernel')) for _, parts in runs]
        details = {'all_runs_ms': ' '.join(f'{1000 * total:.1f}' for total, _ in runs),
                   'all_kernels_ms': ' '.join(f'{1000 * total:.1f}' for total in kernels),
                   'all_new_blocks': ' '.join(str(number) for number in new_blocks)}
    elif not (workload_name.startswith('recon') or on_amd_gpu()):
        details = read_counters(run, first_gpu, os.path.join(folder, f'counters_{label}.txt'))

    seconds, parts = min(runs, key=lambda pair: pair[0])        # The parts are those of the shortest run.
    record = {'kernel': kernel, 'workload': workload_name, 'seconds': seconds,
              'seconds_max': max(total for total, _ in runs),
              **{name: parts.get(name) for name in PARTS}, 'peak_mb': max(peaks), 'difference_from_today': difference,
              **clock.summary, **details}
    with open(os.path.join(folder, f'record_{label}.json'), 'w') as f:
        json.dump(record, f)


def change_mbirtorch(version):
    """This function changes mbirtorch in the current process if ``version`` is a changed form of a commit."""
    import triton_kernels
    from mbirtorch import triton_parallel
    from test_kernels import (avoid_channels_without_weight, read_rows_together, read_several_pixels,
                              remove_load_masks, use_add_assembly, use_add_instruction, use_adjacent_slices,
                              use_back_blocks, use_back_programs, use_more_registers, use_rows_of_zeros,
                              use_smaller_blocks, use_64_bit_view_offsets)
    if version in ROWS_OF_ZEROS:
        use_rows_of_zeros(*ROWS_OF_ZEROS[version])
    if version in ADD_INSTRUCTION:
        use_add_instruction()
    if version in ADD_ASSEMBLY:
        use_add_assembly(getattr(triton_kernels, ADD_ASSEMBLY[version]))
    if version.endswith(NO_MASKS):
        remove_load_masks()
    if version in BACK_BLOCKS:
        use_back_blocks(*BACK_BLOCKS[version])
    if version in ADJACENT_SLICES:
        use_adjacent_slices(*ADJACENT_SLICES[version])
    if version in ROWS_TOGETHER:
        use_adjacent_slices(*ROWS_TOGETHER[version], rows_together=True)
    if version in SLICES_PER_BLOCK:
        use_smaller_blocks(SLICES_PER_BLOCK[version])
    if version == ADJACENT_ROWS_TOGETHER:
        read_rows_together()
    if version in CHANNELS_WITH_WEIGHT:
        avoid_channels_without_weight(CHANNELS_WITH_WEIGHT[version])
    if version in VIEWS_64_BIT:
        use_64_bit_view_offsets()
    if version in MORE_REGISTERS:
        use_more_registers(MORE_REGISTERS[version])
    if version in WITHOUT_SORTING:
        os.environ['MBIRTORCH_SORTED_FORWARD'] = '0'
        triton_parallel.PARALLEL_FWD_NUM_WARPS = WITHOUT_SORTING[version]
    if version in PIXELS_PER_STEP:
        read_several_pixels(PIXELS_PER_STEP[version])
    if version in BACK_PROGRAMS:
        use_back_programs(*BACK_PROGRAMS[version])


def check_triton_kernels(model, geometry):
    """This function raises an error if mbirtorch does not use its Triton kernels for ``model``.

    mbirtorch checks each kernel before the first projection.  If a kernel does not compile, or if its values are
    wrong, mbirtorch uses its slower torch code and gives no message.
    """
    from mbirtorch import kernel_availability
    for direction in ('back', 'forward'):
        check = getattr(kernel_availability, f'{geometry.removesuffix("_parallel")}_{direction}_kernel_usable')
        usable, reason = check(model)
        print(reason, flush=True)
        assert usable, reason


def on_amd_gpu():
    """This function tells whether PyTorch was built for AMD GPUs."""
    import torch
    return torch.version.hip is not None


def gpu_and_driver():
    """This function returns the name of the GPU and the version of its driver."""
    import torch
    if on_amd_gpu():
        with open('/sys/module/amdgpu/version') as f:
            return f'{torch.cuda.get_device_name(0)}, {f.read().strip()}'
    return subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip()


def environment(clone):
    """This function returns the versions that the results depend on, as lines of text."""
    import torch
    import triton
    commits = ', '.join(f'{name} {git(clone, "rev-parse", commit)}' for name, commit in COMMITS.items())
    platform = f'HIP {torch.version.hip}' if on_amd_gpu() else f'CUDA {torch.version.cuda}'
    return (f'mbirtorch commits: {commits}\n'
            f'torch {torch.__version__}, {platform}, triton {triton.__version__}\n'
            f'GPU and driver: {gpu_and_driver()}\n')


def git(clone, *arguments):
    """This function runs a git command in ``clone`` and returns its output."""
    return subprocess.run(['git', '-C', clone, *arguments], capture_output=True, text=True, check=True).stdout.strip()


def source_folder(kernel, clone, folder):
    """This function returns a folder with the mbirtorch package that ``kernel`` needs.  It makes the folder once."""
    commit = COMMITS.get(kernel, COMMITS['today'])
    source = os.path.join(folder, f'mbirtorch_{commit}')
    if not os.path.exists(source):
        os.makedirs(source)
        archive = os.path.join(folder, 'mbirtorch.tar')
        git(clone, 'archive', f'--output={archive}', commit, 'mbirtorch')
        subprocess.run(['tar', '-xf', archive, '-C', source], check=True)
        os.remove(archive)
    return source


def table(records):
    """This function returns the results as a Markdown table."""
    columns = {'kernel': '{}', 'workload': '{}', 'seconds': '{:.3f}', 'seconds_max': '{:.3f}',
               **{name: '{:.3f}' for name in PARTS}, 'peak_mb': '{:.1f}', 'difference_from_today': '{:.1e}',
               'clock_min_mhz': '{}', 'power_max_w': '{}', 'throttle_reasons': '{}',
               **{name: '{}' for name in COUNTERS}}
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for record in records:
        cells = [form.format(record[name]) if record.get(name) is not None else '-' for name, form in columns.items()]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main(experiment, clone, folder):
    folder = os.path.abspath(folder)
    os.makedirs(folder)
    with open(os.path.join(folder, 'environment.txt'), 'w') as f:
        f.write(environment(clone))
    records, failures = [], []
    for position, (kernel, workload_name) in enumerate(EXPERIMENTS[experiment]):
        label = f'{position}_{workload_name}_{kernel}'
        start = time.perf_counter()
        command = [sys.executable, '-u', os.path.abspath(__file__), experiment, kernel, workload_name, folder, label]
        if subprocess.run(command, env={**os.environ, 'PYTHONPATH': source_folder(kernel, clone, folder)}).returncode:
            failures.append(label)
            continue
        with open(os.path.join(folder, f'record_{label}.json')) as f:
            records.append(json.load(f))
        print(f'{label}: {records[-1]["seconds"]:.3f} s; the process took {time.perf_counter() - start:.0f} s',
              flush=True)
    for workload_name in {name for _, name in EXPERIMENTS[experiment]}:
        path = os.path.join(folder, f'reference_{workload_name}.pt')
        if os.path.exists(path):
            os.remove(path)
    names = list(dict.fromkeys(name for record in records for name in record))
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(records)
    with open(os.path.join(folder, 'environment.txt')) as f:
        print(f.read())
    print(table(records))
    print('failed:', ', '.join(failures) or 'none')
    return len(failures)


if __name__ == '__main__':
    if len(sys.argv) == 4:
        sys.exit(main(*sys.argv[1:]))
    measure(*sys.argv[1:])
