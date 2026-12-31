# New kernels for ordinary parallel beam

Status: run on 2026-12-26 and 2026-12-27 on H100s of gautschi and MI210s of Purdue's cluster Negishi.

## Question

Ordinary parallel beam gained less from the branch than the other geometries.  At commit 83730f1, the nightly's VCD test
still took 81% of today's time on an H100 and 78% on an MI210.  Kernels in C++ help in cone beam, as `time_on_amd.md`
shows.  Would they also make ordinary parallel beam faster?

- **Yes, but most of the gain does not need C++.**  A new forward kernel in Triton brings most of it.  One iteration
  with 128 subsets then takes 3.12 s instead of 4.27 s on an H100, and 10.93 s instead of 13.49 s on an MI210.  The
  nightly's VCD test takes 9.55 s instead of 12.11 s, and 37.53 s instead of 49.80 s.
- **C++ is much faster only for partitions with few subsets.**  With a second forward kernel for these partitions, the
  VCD test takes 7.88 s in C++ and 8.70 s in Triton on an H100.  On an MI210, it takes 30.13 s and 32.00 s.
- **New back kernels save less time.**  On an H100, they make reconstructions slower.  On an MI210, they save 3% of the
  time for 15 iterations in Triton and 6% in C++.
- **For detectors with few rows, the new forward kernel needed one more change.**  With at most 128 rows, it now reads 8
  or 16 pixel columns at once.
- **On an H100, detectors with at most 64 rows gain nothing from the new kernel.**  mbirtorch also has a kernel that
  does not sort the pixel columns.  It would be faster there, but it is much slower on an MI210.

## The kernels

**The time of these kernels depends mainly on the memory, and not on the arithmetic.**  In ordinary parallel beam, each
slice projects only to its own detector row.  A pixel column projects to at most three channels of a view, and all its
slices have the same footprint weights.  A kernel therefore does little more than copy whole pixel columns from the
memory and to the memory.  The new kernels read and write the memory less often, or they need no atomic additions.

**The kernel of commit 83730f1** sorts the pixel columns of each view by their channel, as today's kernel does.  Each
program projects 16 successive pixel columns onto one view.  It reads the voxels again for each view.  On average, it
makes 0.34 atomic additions for each voxel and view.  These additions must be atomic, because several programs can add
to the same channel.

**The kernel without atomic additions** also sorts the pixel columns of each view by their channel.  Each program
computes 16 neighboring channels of one view.  It goes through the pixel columns that project to these channels, and it
writes a channel when no later pixel column projects to it.  No other program writes these channels, so the result does
not depend on the order in which the programs run.  The programs read some pixel columns twice, because a pixel column
at the edge of a block also belongs to the next block.  This kernel exists only in Triton.  The branch now contains it.

**The kernels for groups of views** read a voxel only once for 2 or 4 views.  We wrote them in C++ and in Triton.  Their
method has two parts:

1. **One order of the pixel columns serves a group of 2 or 4 neighboring views.**  The angle changes little within a
   group.  Pixel columns that follow each other in this order therefore project to the same channel or to neighboring
   channels in every view of the group.  The kernel reads each voxel only once for the whole group.
2. **Each program keeps sums in registers.**  It goes through 64 pixel columns one after the other, and it holds the
   sums of three channels for each view.  It adds a sum to the sinogram only when the next pixel column needs another
   channel.  With 2 views in a group and 128 subsets, this gives 0.21 atomic additions for each voxel and view.

**The new back kernels** use the same order of the pixel columns.  They read from the sinogram and add to the volume.
Each program holds the detector rows of three channels for each view of the group.  It reads a channel only when the
next pixel column needs one that it does not hold.  It then adds the sum over the group of views to the volume once.  We
wrote these kernels in C++ and in Triton.

The kernels are in the files `shared_memory_parallel_forward.cu`, `shared_memory_parallel_back.cu`, and
`triton_kernels.py`.  The C++ source compiles for both GPUs.

## Method

The case is the nightly's largest one: 1024 views, 1008 detector rows, and 992 channels.  All kernels run inside
commit 83730f1, so only the kernels differ.  Each time is the shortest of 5 runs of a projection or 2 runs of a
reconstruction.  `check_on_cpu.py` compares every kernel with mbirtorch's torch code, and the relative differences are
at most 1.3e-6.  The last section lists the jobs.

## Forward kernels

These are the times in seconds for all views.  They do not contain the sorting of the pixel columns.  The numbers in
parentheses are relative to the kernel of commit 83730f1.  The names in the table have these meanings:

- "C++" and "Triton" are the kernels for groups of views.  "Views" is the number of views in a group.  One program goes
  through 64 pixel columns, unless the name gives another number.  It has 128 threads in C++ and 2 warps in Triton.  A
  warp is a group of 32 threads on an H100 and of 64 threads on an MI210.
- "Reads ahead" means that a thread reads two pixel columns before it uses them.
- "Triton without atomic additions" computes 16 channels and 256 detector rows in one program, unless the name gives
  another number.
- "Views apart" changes the order of the programs.  Programs with successive numbers then compute different channels of
  one view.  Otherwise, they compute the same channels of 8 neighboring views.

| Kernel | H100, 128 subsets | H100, all pixels | MI210, 128 subsets | MI210, all pixels |
|---|---|---|---|---|
| Commit 83730f1 | 1.41 | 1.67 | 4.51 | 9.02 |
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
- **For all pixels at once, the kernels for groups of views are the fastest ones.**  They read a voxel only once for a
  group of views.  The kernel without atomic additions reads the volume again for each view, and the L2 cache cannot
  hold it.
- **C++ is much faster than Triton only for all pixels at once.**  With groups of 4 views, the C++ kernel then takes
  about 60% of the time of the fastest kernel in Triton.  For 128 subsets, the same method takes about the same time in
  both languages.
- **Groups of 4 views need many pixel columns.**  With few pixel columns, the channel changes more often from one pixel
  column to the next, so the kernel makes more atomic additions.

This table gives the number of atomic additions for each voxel and view.  The script `count_parallel_additions.py`
counted them in a sample of views and pixel columns.

| Subsets | Commit 83730f1 | 1 view in a group | 2 views in a group | 4 views in a group |
|---|---|---|---|---|
| 128 | 0.34 | 0.20 | 0.21 | 0.33 |
| 64 | 0.27 | 0.12 | 0.13 | 0.21 |
| 16 | 0.21 | 0.07 | 0.07 | 0.09 |
| 4 | 0.19 | 0.05 | 0.05 | 0.06 |
| 1 (all pixels) | 0.19 | 0.05 | 0.05 | 0.05 |

These are the times in seconds for partitions with other numbers of subsets.  They contain the sorting for the new
kernels, but not for the kernel of commit 83730f1.

**H100**

| Kernel | All pixels at once | 4 subsets | 16 subsets | 64 subsets | 128 subsets |
|---|---|---|---|---|---|
| Commit 83730f1 | 1.67 | 1.42 | 1.42 | 1.38 | 1.41 |
| C++, 4 views | 0.43 | 0.45 | 0.52 | 0.81 | 1.25 |
| Triton, 2 views | 0.69 | 0.73 | 0.79 | 0.79 | 0.90 |
| Triton without atomic additions | 1.19 | 1.12 | 0.78 | 0.52 | 0.54 |

**MI210**

| Kernel | All pixels at once | 4 subsets | 16 subsets | 64 subsets | 128 subsets |
|---|---|---|---|---|---|
| Commit 83730f1 | 9.02 | 5.61 | 4.54 | 3.93 | 4.51 |
| C++, 4 views | 0.91 | 1.32 | 1.70 | 2.85 | 3.86 |
| Triton, 2 views | 1.61 | 1.76 | 2.42 | 3.09 | 3.74 |
| Triton without atomic additions | 3.58 | 3.27 | 3.38 | 3.34 | 2.69 |

- **No kernel is the fastest one for all partitions.**  The kernel without atomic additions is the fastest one for 128
  subsets.  On an H100, it is also the fastest one for 64 subsets.  In the other cases, the kernels for groups of views
  are the fastest ones.
- **The L2 cache probably explains this.**  The kernel without atomic additions reads the voxels again for each view,
  and this is fast only if the cache holds them.  The programs that run at about the same time read the same 256
  slices.  For one subset, these voxels need 6 MB with 128 subsets, 12 MB with 64 subsets, and 49 MB with 16 subsets.
  The L2 cache has 50 MB on an H100 and 8 MB on an MI210.

We therefore tested reconstructions that choose the kernel by the number of pixel columns.  They use the kernel without
atomic additions for subsets with at most 20,000 pixel columns, which are the partitions with 64 and 128 subsets.  For
larger subsets, they use a kernel for groups of views, either in Triton with 2 views or in C++ with 4 views.  The next
tables call these versions "two kernels".  On an MI210, a smaller limit would be slightly better.

## Back kernels

These are the times in seconds for all views, without the sorting of the pixel columns.  The names have the same
meanings as in the first table.

| Kernel | H100, 128 subsets | H100, all pixels | MI210, 128 subsets | MI210, all pixels |
|---|---|---|---|---|
| Commit 83730f1 | 0.76 | 0.59 | 3.75 | 2.88 |
| C++, 2 views | 0.76 (100%) | 1.70 (287%) | 4.29 (114%) | 4.25 (148%) |
| C++, 4 views | 0.68 (89%) | 0.84 (142%) | 3.18 (85%) | 2.07 (72%) |
| C++, 4 views, 256 threads | 0.69 (91%) | 0.84 (141%) | 3.21 (86%) | 1.99 (69%) |
| Triton, 2 views | 0.75 (98%) | 1.54 (260%) | 4.83 (129%) | 4.79 (166%) |
| Triton, 4 views | 0.90 (117%) | 0.77 (130%) | 3.38 (90%) | 2.48 (86%) |
| Triton, 4 views, 4 warps | 0.99 (129%) | 0.80 (135%) | 3.43 (91%) | 2.57 (89%) |

- **On an H100, the kernel of commit 83730f1 is the best choice.**  For 128 subsets, a new kernel saves at most 0.08 s,
  and the sorting of the pixel columns takes 0.13 s.  For all pixels at once, the new kernels take at least 30% longer.
- **On an MI210, the new kernels with 4 views save time.**  For 128 subsets, the sorting takes 0.29 s, which is most of
  what these kernels save.  For all pixels at once, the sorting takes only 0.05 s.
- **Groups of 2 views are too small.**  A new kernel adds to the volume once for each voxel and group.  With 2 views in
  a group, it therefore needs twice as many atomic additions as with 4 views.

## Whole reconstructions

One iteration has 128 subsets.  The nightly's VCD test has three iterations with 4, 16, and 64 subsets.  "Today" means
mbirtorch 0.2.1.  "Two kernels" means the choice by the number of pixel columns that Section "Forward kernels"
describes.  The percentages relative to commit 83730f1 use the time of this commit in the same job.

**H100**

| Forward kernel | Back kernel | One iteration, 128 subsets | Relative to commit 83730f1 | Relative to today | VCD test | Relative to commit 83730f1 | Relative to today |
|---|---|---|---|---|---|---|---|
| Commit 83730f1 | Commit 83730f1 | 4.27 s | 100% | 63% | 12.11 s | 100% | 81% |
| C++, 2 views | Commit 83730f1 | 3.67 s | 86% | 54% | 8.83 s | 73% | 59% |
| C++, 4 views | Commit 83730f1 | 3.98 s | 93% | 59% | 8.26 s | 68% | 55% |
| Triton, 2 views | Commit 83730f1 | 3.66 s | 85% | 54% | 9.07 s | 75% | 61% |
| Triton, 4 views | Commit 83730f1 | 3.95 s | 92% | 58% | 9.30 s | 77% | 62% |
| Triton without atomic additions | Commit 83730f1 | 3.12 s | 73% | 46% | 9.55 s | 79% | 64% |
| Two kernels in Triton | Commit 83730f1 | 3.12 s | 73% | 46% | 8.70 s | 72% | 58% |
| Two kernels, the second one in C++ | Commit 83730f1 | 3.12 s | 73% | 46% | 7.88 s | 65% | 53% |
| C++, 2 views | C++, 2 views | 3.80 s | 89% | 56% | 12.73 s | 105% | 85% |
| C++, 4 views | C++, 4 views | 4.03 s | 94% | 59% | 9.10 s | 75% | 61% |
| Triton, 2 views | Triton, 2 views | 3.78 s | 88% | 56% | 12.32 s | 102% | 83% |
| Triton, 4 views | Triton, 4 views | 4.23 s | 99% | 62% | 10.00 s | 82% | 67% |
| Triton without atomic additions | Triton, 4 views | 3.40 s | 80% | 50% | 10.31 s | 85% | 69% |

**MI210**

| Forward kernel | Back kernel | One iteration, 128 subsets | Relative to commit 83730f1 | Relative to today | VCD test | Relative to commit 83730f1 | Relative to today |
|---|---|---|---|---|---|---|---|
| Commit 83730f1 | Commit 83730f1 | 13.49 s | 100% | 61% | 49.80 s | 100% | 84% |
| Triton without atomic additions | Commit 83730f1 | 10.93 s | 81% | 49% | 37.53 s | 75% | 63% |
| Triton without atomic additions, 8 channels | Commit 83730f1 | 10.78 s | 80% | 49% | 37.25 s | 75% | 63% |
| Two kernels in Triton | Commit 83730f1 | 10.94 s | 81% | 49% | 32.00 s | 67% | 54% |
| Two kernels, the second one in C++ | Commit 83730f1 | 10.93 s | 81% | 49% | 30.13 s | 63% | 51% |
| Two kernels in Triton | Triton, 4 views | 10.75 s | 80% | 49% | 28.67 s | 60% | 48% |
| Two kernels, the second one in C++ | C++, 4 views | 10.54 s | 78% | 48% | 25.45 s | 53% | 43% |

- **The kernel without atomic additions brings most of the gain.**  An iteration on an H100 then consists of 0.87 s for
  back projection, 0.64 s for forward projection, and 1.61 s for the other steps of VCD.  On an MI210, these parts take
  4.06, 2.96, and 3.91 s.
- **A second forward kernel helps only in the first three iterations.**  All later iterations have 128 subsets.  In a
  reconstruction with 15 iterations, the second kernel saves 0.8 s in Triton and 1.6 s in C++ on an H100.  On an MI210,
  it saves 5.4 s and 7.4 s.
- **Programs with 8 channels are slightly faster on an MI210.**  One iteration then takes 10.78 s instead of 10.93 s.
  On an H100, the projections take longer with 8 channels, so we use 16 channels on both GPUs.
- **New back kernels save less time.**  On an H100, they make the reconstructions slower.  On an MI210, they save 5.6 s
  of 163 s in 15 iterations in Triton, and 9.4 s of 161 s in C++.
- **Differences of a few percent are uncertain on the MI210.**  The VCD test with commit 83730f1 took 46.4 s, 47.8 s,
  and 49.8 s in three jobs.

## The kernel on the branch

**Commit 04f6ff8 added the kernel without atomic additions to the branch.**  Each program computes 16 channels and 256
detector rows, as in these tests.  One iteration with 128 subsets takes 3.1 s on an H100 and 11.0 s on an MI210.  The
test kernel took 3.12 s and 10.93 s.  `time_final_version.md` and `time_on_amd.md` give more times of this version.

**The other kernels are not on the branch.**  The kernels for groups of views help only in the first iterations, and the
new back kernels save little time.  The files of the test kernels stay in this folder.

## Detectors with few rows

**With few detector rows, the kernel of commit 05c5302 was slower than the kernel of commit 83730f1.**  With 16 rows,
the forward kernel took 330 ms in the nightly's VCD test on an H100 instead of 181 ms.  On an MI210, it took 757 ms
instead of 550 ms.  These times do not contain the sorting of the pixel columns.

**The threads of a program had too little work.**  A program goes through its pixel columns one after the other.  For
each of them, it reads the position and computes the footprint weights before it adds the voxels.  With 256 rows, each
of the 32 threads on an H100 adds 8 voxels of a pixel column.  With 16 rows, half of the threads have no voxel to add.

We tested two other kernels for this case.  The sinogram had 1024 views, 992 channels, and 16 to 1008 rows.

1. **The new kernel with several pixel columns at once.**  Each step of a program reads 2, 4, 8, or 16 pixel columns.
   Its threads then compute the positions and footprint weights of these pixel columns at the same time.
2. **The kernel without sorting.**  mbirtorch also has a forward kernel that does not sort the pixel columns.  It needs
   more atomic additions than the kernel of commit 83730f1.  We tested it with 8 warps and with 2 warps in each program.

The tables give the times in seconds.  The first time in each cell is that of one iteration with 128 subsets.  The
second one is that of the nightly's VCD test.  With 1008 rows, we tested only the new kernel.

**H100**

| Version | 16 rows | 32 rows | 64 rows | 128 rows | 256 rows | 1008 rows |
|---|---|---|---|---|---|---|
| Today's version | 1.15 / 1.51 | 1.14 / 1.59 | 1.13 / 1.75 | 1.19 / 2.61 | 2.00 / 4.36 |  |
| Commit 83730f1 | 1.09 / 1.45 | 1.10 / 1.55 | 1.12 / 1.68 | 1.12 / 2.28 | 1.37 / 3.71 |  |
| The new kernel, 1 pixel column at once | 1.15 / 1.49 | 1.17 / 1.44 | 1.16 / 1.49 | 1.17 / 1.86 | 1.18 / 2.89 | 3.14 / 9.55 |
| The new kernel, 2 pixel columns at once | 1.16 / 1.61 | 1.16 / 1.49 | 1.15 / 1.60 | 1.13 / 1.87 | 1.12 / 2.90 | 3.12 / 9.52 |
| The new kernel, 4 pixel columns at once | 1.17 / 1.47 | 1.15 / 1.42 | 1.13 / 1.51 | 1.14 / 1.87 | 1.14 / 2.85 | 3.18 / 9.44 |
| The new kernel, 8 pixel columns at once | 1.17 / 1.43 | 1.16 / 1.38 | 1.17 / 1.48 | 1.15 / 1.87 |  | 3.33 / 9.45 |
| The new kernel, 16 pixel columns at once | 1.21 / 1.35 | 1.22 / 1.34 | 1.15 / 1.48 |  |  | 3.81 / 9.56 |
| The kernel without sorting, 8 warps | 1.00 / 1.40 | 1.02 / 1.50 | 1.01 / 1.92 | 1.01 / 3.08 | 1.67 / 5.49 |  |
| The kernel without sorting, 2 warps | 1.01 / 1.30 | 1.00 / 1.45 | 1.03 / 1.89 | 1.00 / 3.03 | 1.68 / 5.47 |  |

**MI210**

| Version | 16 rows | 32 rows | 64 rows | 128 rows | 256 rows | 1008 rows |
|---|---|---|---|---|---|---|
| Today's version | 1.46 / 3.50 | 1.55 / 3.96 | 2.02 / 5.12 | 3.02 / 7.75 | 5.46 / 14.61 |  |
| Commit 83730f1 | 1.34 / 3.33 | 1.40 / 3.71 | 1.65 / 4.74 | 2.18 / 6.67 | 3.62 / 11.94 |  |
| The new kernel, 1 pixel column at once | 1.34 / 3.08 | 1.40 / 3.33 | 1.56 / 3.98 | 1.95 / 5.49 | 3.05 / 9.36 | 10.94 / 36.12 |
| The new kernel, 2 pixel columns at once | 1.33 / 3.28 | 1.39 / 3.41 | 1.58 / 4.25 | 1.95 / 5.32 | 3.05 / 9.33 | 10.93 / 36.08 |
| The new kernel, 4 pixel columns at once | 1.28 / 2.96 | 1.38 / 3.29 | 1.67 / 4.07 | 1.90 / 5.13 | 3.02 / 9.32 | 10.93 / 35.97 |
| The new kernel, 8 pixel columns at once | 1.27 / 2.85 | 1.41 / 3.20 | 1.57 / 3.82 | 1.90 / 5.11 |  | 10.88 / 35.83 |
| The new kernel, 16 pixel columns at once | 1.32 / 2.87 | 1.38 / 3.06 | 1.56 / 3.77 |  |  | 11.16 / 35.59 |
| The kernel without sorting, 8 warps | 1.32 / 8.39 | 1.70 / 10.40 | 2.63 / 13.69 | 3.76 / 17.50 | 7.23 / 35.47 |  |
| The kernel without sorting, 2 warps | 1.19 / 8.17 | 1.47 / 8.99 | 2.15 / 11.33 | 3.31 / 15.73 | 6.32 / 31.57 |  |

**With few rows, the new kernel is faster if it reads several pixel columns at once.**  The next table gives its time
relative to the time with one pixel column at once.

| Rows | Pixel columns at once | H100, VCD test | H100, one iteration | MI210, VCD test | MI210, one iteration |
|---|---|---|---|---|---|
| 16 | 16 | 90% | 105% | 93% | 99% |
| 32 | 16 | 94% | 104% | 92% | 99% |
| 64 | 16 | 99% | 99% | 95% | 100% |
| 128 | 8 | 100% | 98% | 93% | 98% |
| 256 | 4 | 99% | 97% | 100% | 99% |
| 1008 | 4 | 99% | 101% | 100% | 100% |

- **With 16 to 64 rows, the kernel should read 16 pixel columns at once.**  No other number makes the VCD test more than
  1% faster.
- **With 128 rows, it should read 8 pixel columns at once.**  This saves 7% of the VCD test on an MI210, and it does not
  change this time on an H100.
- **With 256 and 1008 rows, it can still read one pixel column at a time.**  Several pixel columns at once change most
  of the times by 1% or less.
- **In one iteration with 128 subsets, the number hardly matters for few rows.**  The CPU then needs more time to start
  the kernels than the GPU needs to run them.  The times of one kernel differ by 2% to 4% from process to process.

**The branch uses these numbers.**  With at most 64 rows, a program reads 16 pixel columns at once (commit f68c32a), and
with 65 to 128 rows it reads 8 (commit 862ba8c).  The next table compares commit 862ba8c with commit 05c5302 and with
today's version.  The times are in milliseconds.

| GPU | Rows | Test | Today | Commit 05c5302 | Commit 862ba8c | Relative to today | Relative to commit 05c5302 |
|---|---|---|---|---|---|---|---|
| H100 | 16 | Forward projection of all pixels | 174 | 242 | 155 | 89% | 64% |
| H100 | 16 | One iteration with 128 subsets | 1,110 | 1,166 | 1,151 | 104% | 99% |
| H100 | 16 | The nightly's VCD test | 1,475 | 1,485 | 1,328 | 90% | 89% |
| H100 | 32 | Forward projection of all pixels | 172 | 166 | 129 | 75% | 77% |
| H100 | 32 | One iteration with 128 subsets | 1,128 | 1,190 | 1,184 | 105% | 100% |
| H100 | 32 | The nightly's VCD test | 1,567 | 1,409 | 1,333 | 85% | 95% |
| H100 | 64 | Forward projection of all pixels | 199 | 151 | 152 | 76% | 101% |
| H100 | 64 | One iteration with 128 subsets | 1,137 | 1,123 | 1,172 | 103% | 104% |
| H100 | 64 | The nightly's VCD test | 1,725 | 1,463 | 1,467 | 85% | 100% |
| H100 | 128 | Forward projection of all pixels | 299 | 225 | 217 | 73% | 96% |
| H100 | 128 | One iteration with 128 subsets | 1,169 | 1,123 | 1,137 | 97% | 101% |
| H100 | 128 | The nightly's VCD test | 2,595 | 1,834 | 1,848 | 71% | 101% |
| H100 | 1008 | One iteration with 128 subsets | 6,719 | 3,102 | 3,084 | 46% | 99% |
| H100 | 1008 | The nightly's VCD test | 14,892 | 9,431 | 9,391 | 63% | 100% |
| MI210 | 16 | Forward projection of all pixels | 567 | 469 | 377 | 67% | 80% |
| MI210 | 16 | One iteration with 128 subsets | 1,421 | 1,417 | 1,316 | 93% | 93% |
| MI210 | 16 | The nightly's VCD test | 3,490 | 3,083 | 2,880 | 83% | 93% |
| MI210 | 32 | Forward projection of all pixels | 576 | 502 | 334 | 58% | 67% |
| MI210 | 32 | One iteration with 128 subsets | 1,542 | 1,395 | 1,379 | 89% | 99% |
| MI210 | 32 | The nightly's VCD test | 3,959 | 3,321 | 3,054 | 77% | 92% |
| MI210 | 64 | Forward projection of all pixels | 722 | 522 | 402 | 56% | 77% |
| MI210 | 64 | One iteration with 128 subsets | 2,031 | 1,564 | 1,567 | 77% | 100% |
| MI210 | 64 | The nightly's VCD test | 5,111 | 3,966 | 3,766 | 74% | 95% |
| MI210 | 128 | Forward projection of all pixels | 1,184 | 801 | 581 | 49% | 72% |
| MI210 | 128 | One iteration with 128 subsets | 3,018 | 1,940 | 1,899 | 63% | 98% |
| MI210 | 128 | The nightly's VCD test | 7,727 | 5,472 | 5,117 | 66% | 94% |
| MI210 | 1008 | One iteration with 128 subsets | 22,149 | 10,940 | 10,936 | 49% | 100% |
| MI210 | 1008 | The nightly's VCD test | 59,504 | 36,180 | 37,274 | 63% | 103% |

- **The nightly's VCD test takes less time than today in all these cases.**  It takes 63% to 90% of today's time on an
  H100, and 63% to 83% on an MI210.  The gain is largest for many rows.
- **One iteration with 128 subsets gains less, because the kernels take a smaller part of its time.**  With 16 to
  128 rows on an H100, the kernels run for about a quarter of the iteration or less.  The iteration takes 97% to 105% of
  today's time there.  On an MI210, it takes 63% to 93%.
- **With 1008 rows, commit 862ba8c is as fast as commit 05c5302.**  On an H100, the times differ by less than 1%.  On an
  MI210, the VCD test took 3% longer.  The unchanged back kernel also took 3% longer in this run, so the difference does
  not come from the last commits.

### The kernel without sorting on an H100

**On an MI210, the kernel without sorting is no alternative.**  Its atomic additions are slow there, and the VCD test
takes more than twice as long as today.

**On an H100 with at most 128 rows, it would be the faster kernel.**  The table gives the time of 15 iterations with
sinogram weights, which we calculated as the time of the VCD test plus 12 iterations with 128 subsets.  The last column
gives the time of the kernel without sorting relative to the kernel on the branch.

| Rows | Today | Commit 83730f1 | Relative to today | Kernel on the branch | Relative to today | Without sorting | Relative to today | Relative to the kernel on the branch |
|---|---|---|---|---|---|---|---|---|
| 16 | 15.27 s | 14.56 s | 95% | 15.88 s | 104% | 13.45 s | 88% | 85% |
| 32 | 15.24 s | 14.79 s | 97% | 15.93 s | 105% | 13.46 s | 88% | 84% |
| 64 | 15.27 s | 15.13 s | 99% | 15.23 s | 100% | 14.10 s | 92% | 93% |
| 128 | 16.88 s | 15.67 s | 93% | 15.65 s | 93% | 15.04 s | 89% | 96% |

- **With 16 and 32 rows, 15 iterations take 8% to 9% longer than with commit 83730f1.**  The new kernel saves time in
  the first iterations, but it takes longer in the iterations with 128 subsets.
- **The kernel without sorting would save 4% to 16% of this time, which is 0.6 to 2.5 s.**  mbirtorch uses it already if
  a user sets the environment variable `MBIRTORCH_SORTED_FORWARD=0`.
- **The branch uses one kernel for both GPUs.**  A second choice for detectors with few rows on NVIDIA GPUs is possible,
  but it saves little time, and the times differ by 2% to 4% from process to process.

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
ROWS="forward_with_16_rows forward_with_32_rows forward_with_64_rows forward_with_128_rows forward_with_256_rows"
sbatch $E/run_on_gautschi.sh $ROWS forward_with_1008_rows
sbatch --time=04:00:00 $E/run_on_negishi.sh $ROWS forward_with_1008_rows
```

`time_final_version.md` and `time_on_amd.md` give the commands for the reconstructions with the branch.  These jobs ran
the tests:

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
| 21525844 | H100 | Forward kernels for 16 to 256 detector rows, in commit 05c5302 |
| 21532596 | H100 | The new kernel for 1008 detector rows, with several pixel columns at once |
| 48468240 | MI210 | Forward kernels for 16 to 256 detector rows, in commit 05c5302 |
| 48470253 | MI210 | The new kernel for 1008 detector rows, with several pixel columns at once |
| 21536064 | H100 | Commit 862ba8c with 16 to 1008 detector rows |
| 48471178 | MI210 | Commit 862ba8c with 16 to 1008 detector rows |

The files are in `results/`.  Each file name starts with the GPU and the number of the job.
