# New kernels for ordinary parallel beam

Status: run on 2026-12-26 and 2026-12-27 on H100s of gautschi and MI210s of Purdue's cluster Negishi.  The branch does
not contain these kernels.

## Question

Ordinary parallel beam gains less from the branch than the other geometries.  The nightly's VCD test still takes 81% of
today's time on an H100 and 78% on an MI210.  Kernels in C++ help in cone beam, as `time_on_amd.md` shows.  Would they
also make ordinary parallel beam faster?

- **Yes, but most of the gain does not need C++.**  A new forward kernel in Triton brings it.  One iteration with 128
  subsets then takes 3.12 s instead of 4.27 s on an H100, and 10.93 s instead of 13.49 s on an MI210.  The nightly's VCD
  test takes 9.55 s instead of 12.11 s, and 37.53 s instead of 49.80 s.
- **C++ is much faster only for partitions with few subsets.**  With a second forward kernel for these partitions, the
  VCD test takes 7.88 s in C++ and 8.70 s in Triton on an H100.  On an MI210, it takes 30.13 s and 32.00 s.
- **New back kernels bring less.**  On an H100, they make reconstructions slower.  On an MI210, they save 3% of the time
  for 15 iterations in Triton and 6% in C++.

## The kernels

**Memory limits these kernels, not arithmetic.**  In ordinary parallel beam, detector row r sees only slice r.  A pixel
column projects to at most three channels of a view, and all its slices have the same weights.  A kernel therefore does
little more than move whole pixel columns to and from memory.  The new kernels move them less often or in a cheaper way.

**The forward kernel on the branch** sorts the pixel columns of each view by their channel.  Each program projects 16
successive pixel columns onto one view.  It reads the voxels again for each view, and it adds 0.34 values to the
sinogram for each voxel and view.  These additions must be atomic, because several programs can add to the same channel.

**The kernel without atomic additions** also sorts the pixel columns of each view by their channel.  Each program
computes 16 neighboring channels of one view.  It goes through the pixel columns that project to these channels, and it
writes each channel when its sum is complete.  No other program writes these channels, so the result does not depend on
the order in which the programs run.  The programs read some pixel columns twice, because a pixel column at the edge of
a block also belongs to the next block.  This kernel exists only in Triton.  Section 7 of the plan calls it the first
new kernel.

**The kernels with sums** read a voxel only once for several views.  We wrote them in C++ and in Triton, and Section 7
of the plan calls them the second new kernel.  Their method has two parts:

1. **One order of the pixel columns serves a group of 2 or 4 neighboring views.**  The angle changes little within a
   group.  Pixel columns that follow each other in this order therefore project to the same channel or to neighboring
   channels in every view of the group.  The kernel reads each voxel only once for the whole group.
2. **Each program keeps sums in registers.**  It goes through 64 pixel columns one after the other, and it holds the
   sums of three channels for each view.  It adds a sum to the sinogram only when the next pixel column needs another
   channel.  With 2 views in a group and 128 subsets, this gives 0.21 atomic additions for each voxel and view.

**The new back kernels** use the same order and do the reverse.  Each program holds the detector rows of three channels
for each view of the group.  It reads a channel only when the next pixel column needs one that it does not hold.  It
then adds the sum over the group of views to the volume once.  We wrote these kernels in C++ and in Triton.

The kernels are in the files `shared_memory_parallel_forward.cu`, `shared_memory_parallel_back.cu`, and
`triton_kernels.py`.  The C++ source compiles for both GPUs.

## How we measured

The case is the nightly's largest one: 1024 views, 1008 detector rows, and 992 channels.  All kernels run inside commit
83730f1, the last version of the branch.  Each time is the shortest of 5 runs of a projection or 2 runs of a
reconstruction.  `check_on_cpu.py` compares every kernel with mbirtorch's torch code, and the relative differences are
at most 1.3e-6.

| Job | GPU | Tests |
|---|---|---|
| 21479309 | H100 | Forward kernels, and reconstructions with four of them |
| 21479891 | H100 | Back kernels |
| 21482210 | H100 | Forward kernels without atomic additions, and reconstructions with new kernels in both directions |
| 21484287 | H100 | Forward kernels with 4, 16, and 64 subsets, and reconstructions with the kernels without atomic additions |
| 48448228 | MI210 | Forward kernels for all pixels at once |
| 48448360 | MI210 | Back kernels for all pixels at once |
| 48449214 | MI210 | All kernels |
| 48450224 | MI210 | Forward kernels with 4, 16, and 64 subsets, and reconstructions with two forward kernels |
| 48451104 | MI210 | Reconstructions with the kernel without atomic additions alone |

The files are in `results/`.  Each file name starts with the GPU and the number of the job.

## Forward kernels

These are the times in seconds for all views.  They do not contain the sorting of the pixel columns.  The numbers in
parentheses are relative to the branch.  The names in the table have these meanings:

- "C++" and "Triton" are the kernels with sums.  "Views" is the number of views in a group.  One program goes through 64
  pixel columns, unless the name gives another number.  It has 128 threads in C++ and 2 warps in Triton.  A warp is a
  group of 32 threads on an H100 and of 64 threads on an MI210.
- "Reads ahead" means that a thread reads two pixel columns before it uses them.
- "Triton without atomic additions" computes 16 channels and 256 detector rows in one program, unless the name gives
  another number.
- "Views apart" changes the order of the programs.  Programs with successive numbers then compute different channels of
  one view.  Otherwise, they compute the same channels of 8 neighboring views.

| Kernel | H100, 128 subsets | H100, all pixels | MI210, 128 subsets | MI210, all pixels |
|---|---|---|---|---|
| Triton, the branch | 1.41 | 1.67 | 4.51 | 9.02 |
| C++, 1 view | 0.77 (55%) | 1.17 (70%) | 4.46 (99%) | 3.23 (36%) |
| C++, 2 views | 0.79 (56%) | 0.62 (37%) | 3.28 (73%) | 1.86 (21%) |
| C++, 4 views | 1.12 (79%) | 0.41 (24%) | 3.57 (79%) | 0.86 (9%) |
| C++, 2 views, 32 columns | 0.84 (60%) | 0.61 (37%) | 3.56 (79%) | 1.63 (18%) |
| C++, 2 views, 128 columns | 0.73 (52%) | 0.62 (37%) | 2.98 (66%) | 1.87 (21%) |
| C++, 2 views, reads ahead | 0.77 (55%) | 0.59 (35%) | 3.19 (71%) | 1.80 (20%) |
| C++, 2 views, 256 threads | 0.79 (56%) | 0.63 (38%) | 3.14 (70%) | 1.67 (19%) |
| C++, 4 views, 256 threads | 1.05 (75%) | 0.47 (28%) | 3.65 (81%) | 0.84 (9%) |
| Triton, 1 view | 0.74 (53%) | 1.09 (65%) | 4.23 (94%) | 2.59 (29%) |
| Triton, 2 views | 0.76 (54%) | 0.65 (39%) | 3.36 (75%) | 1.51 (17%) |
| Triton, 4 views | 1.08 (76%) | 0.70 (42%) | 4.12 (91%) | 1.80 (20%) |
| Triton, 2 views, 4 warps | 0.78 (55%) | 0.69 (41%) | 3.28 (73%) | 1.76 (20%) |
| Triton, 4 views, 4 warps | 1.07 (76%) | 0.83 (50%) | 4.09 (91%) | 1.82 (20%) |
| Triton without atomic additions | 0.46 (33%) | 1.15 (69%) | 2.24 (50%) | 3.47 (38%) |
| Triton without atomic additions, views apart | 0.48 (35%) | 1.24 (74%) | 2.17 (48%) | 3.68 (41%) |
| Triton without atomic additions, 8 channels | 0.51 (36%) | 1.20 (72%) | 2.02 (45%) | 3.50 (39%) |
| Triton without atomic additions, 32 channels | 0.46 (33%) | 1.11 (67%) | 2.33 (52%) | 3.56 (39%) |
| Triton without atomic additions, 128 rows | 0.47 (34%) | 1.23 (74%) | 2.21 (49%) | 6.26 (69%) |
| Triton without atomic additions, 512 rows | 0.51 (37%) | 1.25 (75%) | 2.77 (62%) | 3.08 (34%) |
| Triton without atomic additions, 1024 rows | 0.56 (40%) | 1.18 (71%) | 3.48 (78%) | 3.14 (35%) |

- **For 128 subsets, the kernel without atomic additions is the fastest one on both GPUs.**
- **For all pixels at once, the kernels with sums are the fastest ones.**  They read a voxel only once for a group of
  views.  The kernel without atomic additions reads the volume again for each view, and the L2 cache cannot hold it.
- **C++ is much faster than Triton only for all pixels at once.**  With groups of 4 views, the C++ kernel then takes
  about 60% of the time of the fastest kernel in Triton.  For 128 subsets, the same method takes about the same time in
  both languages.
- **Groups of 4 views need many pixel columns.**  With few pixel columns, the channel changes more often from one pixel
  column to the next, so the kernel makes more atomic additions.

This table gives the number of atomic additions for each voxel and view.  The script `count_parallel_additions.py`
counted them in a sample of views and pixel columns.

| Subsets | Kernel on the branch | Sums, 1 view | Sums, 2 views | Sums, 4 views |
|---|---|---|---|---|
| 128 | 0.34 | 0.20 | 0.21 | 0.33 |
| 64 | 0.27 | 0.12 | 0.13 | 0.21 |
| 16 | 0.21 | 0.07 | 0.07 | 0.09 |
| 4 | 0.19 | 0.05 | 0.05 | 0.06 |
| 1 (all pixels) | 0.19 | 0.05 | 0.05 | 0.05 |

These are the times in seconds for partitions with other numbers of subsets.  They contain the sorting for the new
kernels, but not for the kernel on the branch.

**H100**

| Kernel | All pixels at once | 4 subsets | 16 subsets | 64 subsets | 128 subsets |
|---|---|---|---|---|---|
| Triton, the branch | 1.67 | 1.42 | 1.42 | 1.38 | 1.41 |
| C++, 4 views | 0.43 | 0.45 | 0.52 | 0.81 | 1.25 |
| Triton, 2 views | 0.69 | 0.73 | 0.79 | 0.79 | 0.90 |
| Triton without atomic additions | 1.19 | 1.12 | 0.78 | 0.52 | 0.54 |

**MI210**

| Kernel | All pixels at once | 4 subsets | 16 subsets | 64 subsets | 128 subsets |
|---|---|---|---|---|---|
| Triton, the branch | 9.02 | 5.61 | 4.54 | 3.93 | 4.51 |
| C++, 4 views | 0.91 | 1.32 | 1.70 | 2.85 | 3.86 |
| Triton, 2 views | 1.61 | 1.76 | 2.42 | 3.09 | 3.74 |
| Triton without atomic additions | 3.58 | 3.27 | 3.38 | 3.34 | 2.69 |

- **No kernel is the fastest one for all partitions.**  The kernel without atomic additions is the fastest one for 128
  subsets.  On an H100, it is also the fastest one for 64 subsets.  In the other cases, the kernels with sums are the
  fastest ones.
- **The L2 cache probably explains this.**  The kernel without atomic additions reads the voxels again for each view,
  and this is fast only if the cache holds them.  The programs that run at about the same time read the same 256 slices.
  For one subset, these voxels need 6 MB with 128 subsets, 12 MB with 64 subsets, and 49 MB with 16 subsets.  The L2
  cache has 50 MB on an H100 and 8 MB on an MI210.

We therefore tested reconstructions that choose the kernel by the number of pixel columns.  They use the kernel without
atomic additions for subsets with at most 20,000 pixel columns, which are the partitions with 64 and 128 subsets.  For
larger subsets, they use a kernel with sums, either in Triton with 2 views or in C++ with 4 views.  The next tables call
these versions "two kernels".  On an MI210, a smaller limit would be slightly better.

## Back kernels

These are the times in seconds for all views, without the sorting of the pixel columns.  The names have the same
meanings as in the first table.

| Kernel | H100, 128 subsets | H100, all pixels | MI210, 128 subsets | MI210, all pixels |
|---|---|---|---|---|
| Triton, the branch | 0.76 | 0.59 | 3.75 | 2.88 |
| C++, 2 views | 0.76 (100%) | 1.70 (287%) | 4.29 (114%) | 4.25 (148%) |
| C++, 4 views | 0.68 (89%) | 0.84 (142%) | 3.18 (85%) | 2.07 (72%) |
| C++, 4 views, 256 threads | 0.69 (91%) | 0.84 (141%) | 3.21 (86%) | 1.99 (69%) |
| Triton, 2 views | 0.75 (98%) | 1.54 (260%) | 4.83 (129%) | 4.79 (166%) |
| Triton, 4 views | 0.90 (117%) | 0.77 (130%) | 3.38 (90%) | 2.48 (86%) |
| Triton, 4 views, 4 warps | 0.99 (129%) | 0.80 (135%) | 3.43 (91%) | 2.57 (89%) |

- **On an H100, the kernel on the branch is the best choice.**  For 128 subsets, a new kernel saves at most 0.08 s, and
  the sorting of the pixel columns takes 0.13 s.  For all pixels at once, the new kernels take at least 30% longer.
- **On an MI210, the new kernels with 4 views save time.**  For 128 subsets, the sorting takes 0.29 s, which is most of
  what these kernels save.  For all pixels at once, the sorting takes only 0.05 s.
- **Groups of 2 views are too small.**  A new kernel adds to the volume once for each voxel and group.  With 2 views in
  a group, it therefore needs twice as many atomic additions as with 4 views.

## Whole reconstructions

One iteration has 128 subsets.  The nightly's VCD test has three iterations with 4, 16, and 64 subsets.  "Today" means
mbirtorch 0.2.1.  "Two kernels" means the choice by the number of pixel columns that Section "Forward kernels"
describes.  The percentages relative to the branch use its time in the same job.

**H100**

| Forward kernel | Back kernel | One iteration, 128 subsets | Relative to the branch | Relative to today | VCD test | Relative to the branch | Relative to today |
|---|---|---|---|---|---|---|---|
| The branch | The branch | 4.27 s | 100% | 63% | 12.11 s | 100% | 81% |
| C++, 2 views | The branch | 3.67 s | 86% | 54% | 8.83 s | 73% | 59% |
| C++, 4 views | The branch | 3.98 s | 93% | 59% | 8.26 s | 68% | 55% |
| Triton, 2 views | The branch | 3.66 s | 85% | 54% | 9.07 s | 75% | 61% |
| Triton, 4 views | The branch | 3.95 s | 92% | 58% | 9.30 s | 77% | 62% |
| Triton without atomic additions | The branch | 3.12 s | 73% | 46% | 9.55 s | 79% | 64% |
| Two kernels, sums in Triton | The branch | 3.12 s | 73% | 46% | 8.70 s | 72% | 58% |
| Two kernels, sums in C++ | The branch | 3.12 s | 73% | 46% | 7.88 s | 65% | 53% |
| C++, 2 views | C++, 2 views | 3.80 s | 89% | 56% | 12.73 s | 105% | 85% |
| C++, 4 views | C++, 4 views | 4.03 s | 94% | 59% | 9.10 s | 75% | 61% |
| Triton, 2 views | Triton, 2 views | 3.78 s | 88% | 56% | 12.32 s | 102% | 83% |
| Triton, 4 views | Triton, 4 views | 4.23 s | 99% | 62% | 10.00 s | 82% | 67% |
| Triton without atomic additions | Triton, 4 views | 3.40 s | 80% | 50% | 10.31 s | 85% | 69% |

**MI210**

| Forward kernel | Back kernel | One iteration, 128 subsets | Relative to the branch | Relative to today | VCD test | Relative to the branch | Relative to today |
|---|---|---|---|---|---|---|---|
| The branch | The branch | 13.49 s | 100% | 61% | 49.80 s | 100% | 84% |
| Triton without atomic additions | The branch | 10.93 s | 81% | 49% | 37.53 s | 75% | 63% |
| Triton without atomic additions, 8 channels | The branch | 10.78 s | 80% | 49% | 37.25 s | 75% | 63% |
| Two kernels, sums in Triton | The branch | 10.94 s | 81% | 49% | 32.00 s | 67% | 54% |
| Two kernels, sums in C++ | The branch | 10.93 s | 81% | 49% | 30.13 s | 63% | 51% |
| Two kernels, sums in Triton | Triton, 4 views | 10.75 s | 80% | 49% | 28.67 s | 60% | 48% |
| Two kernels, sums in C++ | C++, 4 views | 10.54 s | 78% | 48% | 25.45 s | 53% | 43% |

- **The kernel without atomic additions brings most of the gain.**  An iteration on an H100 then consists of 0.87 s for
  back projection, 0.64 s for forward projection, and 1.61 s for the other steps of VCD.  On an MI210, these parts take
  4.06, 2.96, and 3.91 s.
- **A second forward kernel helps only in the first three iterations.**  All later iterations have 128 subsets.  In a
  reconstruction with 15 iterations, the second kernel saves 0.8 s in Triton and 1.6 s in C++ on an H100.  On an MI210,
  it saves 5.4 s and 7.4 s.
- **Programs with 8 channels are slightly faster on an MI210.**  One iteration then takes 10.78 s instead of 10.93 s.
  On an H100, the projections take longer with 8 channels, so we use 16 channels on both GPUs.
- **New back kernels bring less.**  On an H100, they make the reconstructions slower.  On an MI210, they save 5.6 s of
  163 s in 15 iterations in Triton, and 9.4 s of 161 s in C++.
- **Differences of a few percent are uncertain on the MI210.**  The VCD test of the branch took 46.4 s, 47.8 s, and
  49.8 s in three jobs.

## A crash with AMD's profiler library

**On the MI210, the tests with 128 subsets crashed at first.**  The errors were in host memory, and they differed from
run to run.  The script `find_crash_on_amd.py` repeats the parts of a projection and changes one thing at a time.  Its
tests show that the crash needs three things:

- PyTorch has loaded ROCm's profiler library.  It does this in every program, even if no profiler runs.
- The program records CUDA events.  Our tests use them to measure the time of each kernel.
- The program starts other work while a kernel still runs.

The new kernels are not the cause.  The back kernel on the branch crashed in the same way.

**The environment variable `ROCPROFILER_REGISTER_ENABLED=0` prevents the crash.**  PyTorch then does not load this
library.  From job 48449214 on, all our jobs on the MI210 set this variable.  The sorting of the pixel columns is also
faster without the library, so the times of these jobs can be slightly shorter than those of earlier jobs.

**mbirtorch itself did not crash.**  It records such events when a reconstruction runs on several GPUs.  We therefore
ran mbirtorch's tests and the nightly's VCD test on two MI210s with the library (jobs 48449216 and 48449598), and all of
them finished.  If a user reports such a crash, we recommend trying the variable first.

## How to run it

The pages `time_back_kernels.md` and `time_on_amd.md` show how to create the folders on the clusters.  Run these
commands in those folders:

```bash
E=mbirtorch_plans/plans/faster_projections/experiments
PROJECTIONS="parallel_forward_kernels parallel_forward_stores parallel_forward_subsets parallel_back_kernels"
sbatch $E/run_on_gautschi.sh $PROJECTIONS
sbatch $E/run_on_gautschi.sh parallel_forward_kernels_in_vcd parallel_kernels_in_vcd parallel_forward_stores_in_vcd
sbatch $E/run_on_negishi.sh $PROJECTIONS
sbatch $E/run_on_negishi.sh parallel_kernels_in_vcd_on_amd parallel_one_kernel_in_vcd_on_amd
```
