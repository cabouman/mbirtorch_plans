# Sizes of the programs in the back kernels

Status: run on 2026-12-26 on H100s of gautschi and MI210s of Purdue's cluster Negishi.

## Question

Back change 5 of `changes.md` divides the work of the back kernels among the threads in a new way.  How many slices
should a program and a thread compute?  Does the best number depend on the GPU, the geometry, and the number of slices?

- **The threads that run together should compute at least 16 adjacent slices.**  This holds for both GPUs and both
  geometries.
- **A thread should compute at most 16 slices in cone beam and at most 8 in multi-axis parallel beam.**  With 16 slices
  in multi-axis parallel beam, the kernel is slower than before the change on an H100.
- **A program should compute at most 512 slices.**  This limit applies on the MI210, which has more threads in a warp.
- **With these rules, the change saves time for most numbers of slices.**  From 256 slices on, the kernels take 76% to
  100% of the previous time on an H100 in cone beam, and 80% to 103% in multi-axis parallel beam.  On an MI210, these
  numbers are 40% to 54% and 54% to 76%.
- **The change costs time for 192 slices on an H100.**  The kernels take 10% longer in cone beam and 20% longer in
  multi-axis parallel beam.  The section about the last version explains why.

## Method

A program of the changed back kernel computes `BLOCK_P` pixel columns and `GROUPS` groups of `GROUP_SLICES` adjacent
slices.  A warp is a group of threads that execute each instruction together.  It has 32 threads on an H100 and 64 on an
MI210.  A program has 4 warps, and each thread has its own pixel column or its own slice in a group.  Each thread
computes one slice of every group, so `GROUPS` is the number of slices of a thread.

The script `time_block_sizes.py` measures the back projection of 128 views of the nightly case.  It projects them onto
one of the 128 subsets of VCD, which has 6026 pixel columns, or onto all 771,240 pixel columns.  Each time is the
shortest of 10 runs of the kernel alone.

The GPU stored only these 128 views in the tests of this page.  In a reconstruction, it stores all 1024 views.  On an
MI210, Triton then compiles other code, and the times change.  `time_back_kernel_loads.md` compares the versions of the
branch for both cases, and the change of this page saves time in both.  We did not repeat the test of the best sizes
with all views.

- The test `block_sizes` tries all possible sizes of the groups with commit d8ed270 for 16 to 1008 slices.
- The test `slice_counts` compares two versions of mbirtorch for 33 numbers of slices.  The first is commit 80f6144, the
  last version before the change.  The second is commit 83730f1, the last version of the branch, which chooses the sizes
  itself.

| Job | GPU | Test |
|---|---|---|
| 21464920, 21466014 | H100 | `block_sizes` for both geometries |
| 48444637 | MI210 | `block_sizes` for both geometries |
| 21466539, 21466541 | H100 | `slice_counts` for both geometries |
| 48445457, 48445459 | MI210 | `slice_counts` for both geometries |

The files are in `results/`.  Each file name starts with the GPU and the number of the job.

## The best sizes

These tables give the times in ms for one subset.  The columns with numbers are the slices of a thread (`GROUPS`).  A
program computes the next power of 2 above the number of slices, but at most 512.  The bold times belong to the sizes
that the last version of the branch chooses.

**Cone beam on an H100**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.189 | **0.156** | 0.187 | 0.297 | 0.415 | 0.876 |
| 32 | 0.217 | 0.239 | **0.181** | 0.241 | 0.330 | 0.528 |
| 64 | 0.283 |  | 0.296 | **0.272** | 0.365 | 0.543 |
| 128 | 0.604 |  |  | 0.528 | **0.448** | 0.473 |
| 256 | 0.872 |  |  |  | 0.853 | **0.848** |
| 512 | 1.64 |  |  |  |  | **1.24** |
| 1008 | 3.11 |  |  |  |  | **2.46** |

**Multi-axis parallel beam on an H100**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.183 | **0.158** | 0.213 | 0.401 | 0.454 | 0.776 |
| 32 | 0.201 | 0.228 | **0.205** | 0.374 | 0.448 | 0.835 |
| 64 | 0.302 |  | 0.286 | **0.380** | 0.416 | 0.836 |
| 128 | 0.585 |  |  | 0.669 | **0.424** | 0.756 |
| 256 | 0.944 |  |  |  | **0.811** | 1.57 |
| 512 | 1.62 |  |  |  |  | 2.28 |
| 1008 | 3.18 |  |  |  |  | 3.97 |

For 512 and 1008 slices, the last version uses programs of 256 slices, and each thread computes 8 slices.  For 1008
slices, this takes 2.57 ms.

**Cone beam on an MI210**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.337 | **0.319** | 0.358 | 0.615 | 1.68 | 1.61 |
| 32 | 0.741 | 0.577 | **0.470** | 0.637 | 1.06 | 3.03 |
| 64 | 1.73 | 0.902 | 0.835 | **0.820** | 1.04 | 1.93 |
| 128 | 2.97 |  | 1.40 | 1.80 | **1.44** | 1.96 |
| 256 | 5.79 |  |  | 3.04 | **2.58** | 2.82 |
| 512 | 11.30 |  |  |  | **4.78** | 5.41 |
| 1008 | 22.19 |  |  |  | **9.31** | 10.27 |

**Multi-axis parallel beam on an MI210**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.277 | **0.276** | 0.284 | 0.335 | 1.09 | 1.33 |
| 32 | 0.604 | 0.423 | **0.413** | 0.385 | 0.587 | 2.09 |
| 64 | 1.03 | 0.644 | 0.664 | **0.562** | 0.636 | 0.971 |
| 128 | 2.02 |  | 1.09 | 0.990 | **1.08** | 1.16 |
| 256 | 3.87 |  |  | 1.81 | **1.77** | 1.96 |
| 512 | 7.82 |  |  |  | **3.45** | 3.98 |
| 1008 | 15.77 |  |  |  | **6.84** | 7.81 |

- **More slices per thread save work.**  The kernel computes the channels and their weights once for each pixel column,
  and more slices share this work.
- **Groups of fewer than 16 slices are slow.**  The threads that run together then read rows that are far apart.
- **We do not know why 16 slices per thread are slow in multi-axis parallel beam on an H100.**  We tested one
  explanation.  With many slices, the L1 cache could lose the detector rows between the reads of the three rows of a
  footprint.  The kernel should then be faster if it reads the three rows of one channel together.  It is slower.  For
  1008 slices, it takes 6.37 ms instead of 3.97 ms.
- **One bold time is much longer than the best time in its row.**  In multi-axis parallel beam on an H100, 64 slices
  take 0.380 ms with four slices per thread and 0.286 ms with two.  The test `slice_counts` gives 0.304 ms for the last
  version, the same as before the change.
- **For all pixels at once, other sizes are faster in some cases.**  For 16 slices, two slices per thread take 15% to
  37% less time than one.  For more slices, the chosen sizes take at most 10% longer than the best ones, with two
  exceptions on the MI210.  They take 40% longer for 32 slices in multi-axis parallel beam, and 31% longer for 64 slices
  in cone beam.  The branch uses the best sizes for one subset, because most projections of a reconstruction are for
  subsets.

## The last version of the branch

This table gives the times of the last version in ms for one subset.  The numbers in parentheses are relative to the
version before the change.

| Slices | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|
| 16 | 0.160 (85%) | 0.158 (86%) | 0.324 (100%) | 0.274 (98%) |
| 32 | 0.175 (78%) | 0.200 (100%) | 0.477 (65%) | 0.420 (69%) |
| 64 | 0.254 (89%) | 0.304 (100%) | 0.721 (42%) | 0.568 (55%) |
| 96 | 0.448 (85%) | 0.427 (79%) | 1.27 (47%) | 1.14 (59%) |
| 128 | 0.452 (74%) | 0.422 (72%) | 1.28 (43%) | 1.15 (57%) |
| 192 | 0.859 (110%) | 0.815 (120%) | 2.43 (55%) | 2.23 (78%) |
| 256 | 0.858 (98%) | 0.813 (85%) | 2.44 (43%) | 2.26 (58%) |
| 384 | 1.26 (94%) | 1.22 (94%) | 4.58 (54%) | 4.45 (76%) |
| 512 | 1.27 (76%) | 1.52 (93%) | 4.59 (41%) | 4.46 (57%) |
| 768 | 2.08 (86%) | 1.99 (81%) | 6.99 (41%) | 6.65 (56%) |
| 1008 | 2.49 (79%) | 2.57 (80%) | 8.93 (40%) | 8.81 (56%) |

This table gives the times for all pixels at once.

| Slices | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|
| 16 | 8.59 (130%) | 8.34 (133%) | 61.03 (101%) | 33.88 (100%) |
| 32 | 11.81 (78%) | 10.84 (82%) | 80.90 (75%) | 52.56 (74%) |
| 64 | 19.46 (76%) | 17.56 (83%) | 99.44 (50%) | 59.57 (51%) |
| 96 | 43.21 (93%) | 34.37 (87%) | 144.6 (42%) | 120.7 (52%) |
| 128 | 43.06 (86%) | 34.34 (81%) | 144.9 (39%) | 120.9 (51%) |
| 192 | 72.87 (96%) | 74.84 (118%) | 282.2 (48%) | 237.4 (67%) |
| 256 | 73.01 (73%) | 74.95 (89%) | 282.9 (37%) | 237.6 (50%) |
| 384 | 142.8 (95%) | 109.3 (86%) | 583.7 (51%) | 469.3 (66%) |
| 512 | 143.0 (71%) | 149.9 (89%) | 585.3 (38%) | 469.9 (49%) |
| 768 | 215.7 (72%) | 224.7 (89%) | 868.3 (38%) | 710.0 (50%) |
| 1008 | 284.9 (72%) | 295.2 (86%) | 1136.2 (37%) | 929.1 (47%) |

- **For 192 slices, one program is too large.**  The branch starts one program with 256 slices if at most a quarter of
  its slices are empty.  192 slices fill exactly three quarters of such a program.  Programs with 128 and 64 slices
  would take about 0.72 ms instead of 0.86 ms in cone beam, if their measured times add up.  A limit below a quarter
  would choose them.  The same estimate gives longer times for 48, 96, 704, and 960 slices with such a limit, so we keep
  the quarter.
- **For 16 slices and all pixels at once, one slice per thread is slow.**  On an H100, the last version takes 30% longer
  than the version before the change in cone beam, and 33% longer in multi-axis parallel beam.  The tables above show
  that two slices per thread would be faster.  A reconstruction with the default settings back projects all pixels only
  twice, for its starting volume and for the diagonal of the Hessian.

## How to run it

The pages `time_back_kernels.md` and `time_on_amd.md` show how to create the folders on the clusters.  Run these
commands in those folders:

```bash
E=mbirtorch_plans/plans/faster_projections/experiments
sbatch $E/run_on_gautschi.sh block_sizes_cone block_sizes_multiaxis_parallel \
    slice_counts_cone slice_counts_multiaxis_parallel
sbatch $E/run_on_negishi.sh block_sizes_cone block_sizes_multiaxis_parallel \
    slice_counts_cone slice_counts_multiaxis_parallel
```
