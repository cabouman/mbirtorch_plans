# Sizes of the programs in the back kernels

Status: run on 2026-12-26 and 2026-12-27 on H100s of gautschi and MI210s of Purdue's cluster Negishi.

## Question

Back change 5 of `changes.md` divides the work of the back kernels among the threads in a new way.  How many slices
should a program and a thread compute?  Does the best number depend on the GPU, the geometry, the size of the volume,
and the size of the voxels?

- **The threads of a warp should compute at least 16 adjacent slices.**  This holds for both GPUs, and for cone beam and
  multi-axis parallel beam.
- **For voxels of the default size, a thread should compute at most 16 slices in cone beam and at most 8 in multi-axis
  parallel beam.**  With 16 slices in multi-axis parallel beam, the kernel is slower than before the change on an H100.
- **A program computes at most 512 slices.**  This is the largest size that we tested.  The limit matters only on the
  MI210, which has more threads in a warp.
- **For larger voxels, a thread should compute fewer slices.**  The footprint of such a voxel covers more channels and
  rows.  Up to commit ec4f780, the branch did not consider this.  In the worst case, a back projection then took 10
  times as long as with the best size.
- **If a launch computes fewer than 700,000 voxels, a thread should compute at most 2 slices.**  Small scans have such
  launches.  Up to commit ec4f780, some of them took up to 9 times as long as with the best size.
- **Since commit 76f807e, the branch follows all these rules.**  For larger voxels, the back projection of a subset now
  takes on average 39% of the time of commit ec4f780 in cone beam and 56% in multi-axis parallel beam.  For launches
  with fewer than 700,000 voxels, it takes 51% and 55%.

## Method

A program of the changed back kernel computes `BLOCK_P` pixel columns and `GROUPS` groups of `GROUP_SLICES` adjacent
slices.  A warp is a group of threads that execute each instruction together.  It has 32 threads on an H100 and 64 on an
MI210.  A program has 4 warps, and each thread has its own pixel column or its own slice in a group.  Each thread
computes one slice of every group, so `GROUPS` is the number of slices of a thread.

The script `time_block_sizes.py` measures the back projection of 128 views of the nightly case.  It projects them onto
one of the 128 subsets of VCD, which has 6026 pixel columns, or onto all 771,240 pixel columns.  Each time is the
shortest of 10 runs of the kernel alone.  With larger voxels and all pixel columns, it is the shortest of 3 runs.

The first two tests compare sizes for voxels of the default size:

- The test `block_sizes` tries all possible sizes of the groups with commit d8ed270 for 16 to 1008 slices.
- The test `slice_counts` compares two versions of mbirtorch for 33 numbers of slices.  The first is commit 80f6144, the
  last version before the change.  The second is commit 83730f1, which chooses the sizes itself.

In these two tests, the GPU stored only these 128 views.  In a reconstruction, it stores all 1024 views.  On an MI210,
Triton then compiles other code, and the times change.  `time_back_kernel_loads.md` compares the versions of the branch
for both cases, and the change of this page saves time in both.

The other tests followed from the second review of the branch:

- The test `program_sizes` tries all possible sizes with commit ec4f780 for larger voxels.  It uses all slices of the
  volume, and the GPU stores all 1024 views.
- The test `pixel_counts` does the same for 400 to 3600 pixel columns and 112 to 1008 slices.  Smaller scans have such
  launches.
- The test `voxel_sizes` compares commit 862ba8c with two versions that limit the programs to 256 slices or omit the
  option `waves_per_eu` on the MI210.  Neither of them was enough for all voxel sizes, so we made the tests
  `program_sizes` and `pixel_counts`.
- The tests `chosen_sizes` and `few_voxels` compare the last version of the branch with commits ec4f780 and 80f6144.
  Their inputs are those of `program_sizes` and `pixel_counts`.

| Job | GPU | Test |
|---|---|---|
| 21464920, 21466014 | H100 | `block_sizes` for both geometries |
| 48444637 | MI210 | `block_sizes` for both geometries |
| 48447062 | MI210 | `block_sizes` and `slice_counts` for multi-axis parallel beam, second run |
| 21466539, 21466541 | H100 | `slice_counts` for both geometries |
| 48445457, 48445459 | MI210 | `slice_counts` for both geometries |
| 21558848 | H100 | `voxel_sizes` for both geometries |
| 48481024 | MI210 | `voxel_sizes` for both geometries |
| 21560349 | H100 | `pixel_counts` for both geometries |
| 48482164 | MI210 | `pixel_counts` for both geometries |
| 21562285 | H100 | `program_sizes` for both geometries |
| 48482326 | MI210 | `program_sizes` for both geometries |
| 21563932 | H100 | `chosen_sizes` and `few_voxels` for both geometries |
| 48482721 | MI210 | `chosen_sizes` and `few_voxels` for both geometries |

The files are in `results/`.  Each file name starts with the GPU and the number of the job.

## The best sizes for voxels of the default size

These tables give the times of commit d8ed270 in ms for one subset.  The columns with numbers are the slices of a thread
(`GROUPS`).  A program computes the smallest power of 2 that is not below the number of slices, but at most 512.  The
bold times belong to the sizes that the last version of the branch chooses.

**Cone beam on an H100**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.189 | **0.156** | 0.187 | 0.297 | 0.415 | 0.876 |
| 32 | 0.217 | 0.239 | **0.181** | 0.241 | 0.330 | 0.528 |
| 64 | 0.283 |  | **0.296** | 0.272 | 0.365 | 0.543 |
| 128 | 0.604 |  |  | 0.528 | **0.448** | 0.473 |
| 256 | 0.872 |  |  |  | 0.853 | **0.848** |
| 512 | 1.64 |  |  |  |  | **1.24** |
| 1008 | 3.11 |  |  |  |  | **2.46** |

**Multi-axis parallel beam on an H100**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.183 | **0.158** | 0.213 | 0.401 | 0.454 | 0.776 |
| 32 | 0.201 | 0.228 | **0.205** | 0.374 | 0.448 | 0.835 |
| 64 | 0.302 |  | **0.286** | 0.380 | 0.416 | 0.836 |
| 128 | 0.585 |  |  | 0.669 | **0.424** | 0.756 |
| 256 | 0.944 |  |  |  | **0.811** | 1.57 |
| 512 | 1.62 |  |  |  |  | 2.28 |
| 1008 | 3.18 |  |  |  |  | 3.97 |

For 512 and 1008 slices, the branch uses programs of 256 slices, and each thread computes 8 slices.  For 1008 slices,
this takes 2.57 ms.

**Cone beam on an MI210**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.337 | **0.319** | 0.358 | 0.615 | 1.68 | 1.61 |
| 32 | 0.741 | 0.577 | **0.470** | 0.637 | 1.06 | 3.03 |
| 64 | 1.73 | 0.902 | **0.835** | 0.820 | 1.04 | 1.93 |
| 128 | 2.97 |  | 1.40 | 1.80 | **1.44** | 1.96 |
| 256 | 5.79 |  |  | 3.04 | **2.58** | 2.82 |
| 512 | 11.30 |  |  |  | **4.78** | 5.41 |
| 1008 | 22.19 |  |  |  | **9.31** | 10.27 |

**Multi-axis parallel beam on an MI210**

| Slices | Kernel before the change | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 16 | 0.277 | **0.276** | 0.284 | 0.335 | 1.09 | 1.33 |
| 32 | 0.604 | 0.423 | **0.413** | 0.385 | 0.587 | 2.09 |
| 64 | 1.03 | 0.644 | **0.664** | 0.562 | 0.636 | 0.971 |
| 128 | 2.02 |  | 1.09 | 0.990 | **1.08** | 1.16 |
| 256 | 3.87 |  |  | 1.81 | **1.77** | 1.96 |
| 512 | 7.82 |  |  |  | **3.45** | 3.98 |
| 1008 | 15.77 |  |  |  | **6.84** | 7.81 |

- **More slices per thread save work.**  The kernel computes the channels and their weights once for each pixel column,
  and more slices share this work.
- **Groups of fewer than 16 slices are slow.**  The threads of a warp then read rows that are far apart.  With groups of
  8 slices, the cone beam kernel took 33% longer for 32 slices on an H100 and 36% longer on an MI210.
- **We do not know why 16 slices per thread are slow in multi-axis parallel beam on an H100.**  We tested one
  explanation.  With many slices, the L1 cache could lose the detector rows between the reads of the three rows of a
  footprint.  The kernel should then be faster if it reads the three rows of one channel together.  It is slower.  For
  1008 slices, it takes 6.37 ms instead of 3.97 ms.
- **For one subset, the chosen sizes take at most 18% longer than the best ones.**  The largest loss is for 64 slices in
  multi-axis parallel beam on the MI210.
- **For all pixels at once, other sizes are faster in some cases.**  For 16 slices, two slices per thread take 15% to
  37% less time than one.  For more slices, the chosen sizes take at most 10% longer than the best ones, with two
  exceptions on the MI210.  They take 40% longer for 32 slices in multi-axis parallel beam, and 31% longer for 64 slices
  in cone beam.  The branch uses the best sizes for one subset, because most projections of a reconstruction are for
  subsets.

## All numbers of slices

This table gives the times of commit 83730f1 in ms for one subset.  The numbers in parentheses are relative to
commit 80f6144, the last version before the change.  The last version of the branch chooses other sizes for 32 to 112
slices, because these launches have fewer than 700,000 voxels.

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

This table gives the times for all pixels at once.  The last version of the branch chooses the same sizes.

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

- **The change saves time for most numbers of slices.**  From 256 slices on, the kernels take 76% to 100% of the
  previous time on an H100 in cone beam, and 80% to 103% in multi-axis parallel beam.  On an MI210, they take 40% to 54%
  in cone beam and 54% to 76% in multi-axis parallel beam.
- **The largest loss for a subset is for 192 slices on an H100.**  The kernels take 10% longer in cone beam and 20%
  longer in multi-axis parallel beam.  The branch starts one program with 256 slices if at most a quarter of its slices
  are empty.  192 slices fill exactly three quarters of such a program.  Programs with 128 and 64 slices would take
  about 0.72 ms instead of 0.86 ms in cone beam, if their measured times add up.  A limit below a quarter would choose
  them.  In multi-axis parallel beam, the same estimate gives longer times for 48, 96, 704, and 960 slices with such a
  limit, so we keep the quarter.
- **For 16 slices and all pixels at once, one slice per thread is slow.**  On an H100, commit 83730f1 takes 30% longer
  than the version before the change in cone beam, and 33% longer in multi-axis parallel beam.  The tables above show
  that two slices per thread would be faster.  A reconstruction with the default settings back projects all pixels only
  twice, for its starting volume and for the diagonal of the Hessian.

## Larger voxels

mbirtorch chooses the default size of the voxels so that a voxel projects to about one channel and one row.  Its
footprint then covers 3 channels and 3 rows.  A larger voxel has a larger footprint, and the kernel reads more values
for each voxel and view.  This table gives the numbers of channels and rows of the footprints for the voxels that we
tested.  The sizes are relative to the default size.

| Voxel size | Slice thickness | Cone beam | Multi-axis parallel beam |
|---|---|---|---|
| 1 | 1 | 3 x 3 | 3 x 3 |
| 2 | 1 | 5 x 5 | 3 x 3 |
| 3 | 1 | 5 x 5 | 5 x 5 |
| 4 | 1 | 7 x 7 | 5 x 5 |
| 8 | 1 | 11 x 11 | 9 x 9 |
| 1 | 2 | 3 x 5 | 3 x 3 |
| 1 | 4 | 3 x 7 | 5 x 5 |
| 2 | 2 | 5 x 7 | 5 x 5 |

**The best number of slices for each thread falls with the size of the footprint.**  This table gives the times of all
sizes for cone beam and one subset in ms.  A group has 32 slices on the H100 and 64 slices on the MI210.  The bold times
belong to the sizes that the branch chooses.

| Voxel size | Slice thickness | Footprint | H100, 1 | H100, 2 | H100, 4 | H100, 8 | H100, 16 | MI210, 1 | MI210, 2 | MI210, 4 | MI210, 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 3 x 3 | 4.36 | 3.06 | 2.68 | 3.18 | **2.49** | 13.90 | 8.79 | 6.84 | **6.26** |
| 2 | 1 | 5 x 5 | 1.03 | **0.886** | 1.19 | 1.41 | 1.62 | 2.98 | **2.60** | 2.63 | 3.58 |
| 3 | 1 | 5 x 5 | 0.437 | **0.386** | 0.713 | 1.48 | 1.06 | 1.19 | **1.03** | 1.25 | 1.81 |
| 4 | 1 | 7 x 7 | **0.423** | 0.573 | 0.898 | 1.35 | 0.754 | **0.876** | 0.861 | 0.993 | 5.27 |
| 8 | 1 | 11 x 11 | **0.453** | 0.703 | 1.64 | 1.58 | 23.81 | **0.815** | 1.38 | 3.16 | 10.34 |
| 1 | 2 | 3 x 5 | 2.66 | 2.28 | **2.21** | 2.63 | 4.18 | 9.03 | 6.54 | **6.02** | 5.98 |
| 1 | 4 | 3 x 7 | 2.13 | **1.88** | 1.97 | 2.01 | 2.93 | 5.58 | **4.68** | 5.01 | 14.58 |
| 2 | 2 | 5 x 7 | 0.881 | **0.964** | 0.877 | 1.19 | 1.15 | 1.94 | **2.03** | 3.86 | 9.40 |

**The kernels need more registers for larger footprints.**  We compiled the cone beam kernel without a GPU.  This table
gives the registers of a thread.  The numbers in parentheses are the bytes that a thread stores in GPU memory, because
there are not enough registers.

| GPU | Footprint | 1 slice per thread | 2 slices | 4 slices | 8 slices | 16 slices |
|---|---|---|---|---|---|---|
| H100 | 3 x 3 | 32 | 40 | 56 | 80 | 128 |
| H100 | 3 x 5 | 32 | 40 | 63 | 72 | 128 |
| H100 | 5 x 5 | 40 | 48 | 64 | 80 | 168 |
| H100 | 7 x 7 | 48 | 56 | 80 | 128 | 255 (8) |
| H100 | 11 x 11 | 64 | 72 | 96 | 168 | 32 (11,280) |
| MI210 | 3 x 3 | 27 | 42 | 82 | 130 | 168 (76) |
| MI210 | 3 x 5 | 37 | 62 | 110 | 168 (8) | 168 (260) |
| MI210 | 5 x 5 | 48 | 86 | 146 | 168 (32) | 168 (600) |
| MI210 | 7 x 7 | 63 | 156 | 168 (36) | 168 (32) | 168 (544) |
| MI210 | 11 x 11 | 63 | 168 (76) | 168 (68) | 168 (256) | 168 (944) |

A thread of an H100 can use at most 255 registers.  On the MI210, the option `waves_per_eu` limits a thread to 168
registers.  The reads and writes of GPU memory explain the longest times.  They do not explain all of them.  For a
footprint of 5 x 5 on the H100, 8 slices per thread need only 80 registers, but they take 59% longer than 2 slices.  We
do not know why.

**The branch limits the values that a thread reads from each view.**  With 3 channels and 3 rows, the limits are those
of the section above.  With a larger footprint, a thread computes several slices only if it reads at most 72 values from
each view.  This gives 4 slices for 15 values, 2 slices for 21 to 35 values, and 1 slice for 49 or more values.

**With this rule, large voxels take much less time.**  These two tables compare the last version of the branch with
commit ec4f780, which used the same sizes for all voxels.  The times are in ms, and the numbers in parentheses are
relative to commit ec4f780.  The first table is for one subset:

| Voxel size | Slice thickness | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|---|
| 1 | 1 | 2.49 (100%) | 2.45 (100%) | 6.25 (100%) | 5.85 (100%) |
| 2 | 1 | 0.883 (54%) | 0.516 (100%) | 2.61 (81%) | 1.32 (100%) |
| 3 | 1 | 0.394 (16%) | 0.369 (23%) | 1.04 (44%) | 1.00 (55%) |
| 4 | 1 | 0.417 (27%) | 0.354 (33%) | 0.879 (26%) | 0.579 (55%) |
| 8 | 1 | 0.454 (13%) | 0.489 (19%) | 0.809 (11%) | 0.759 (19%) |
| 1 | 2 | 2.20 (53%) | 1.59 (100%) | 6.01 (102%) | 4.08 (101%) |
| 1 | 4 | 1.85 (63%) | 1.71 (82%) | 4.67 (50%) | 5.03 (71%) |
| 2 | 2 | 0.971 (47%) | 0.664 (77%) | 2.02 (83%) | 1.67 (79%) |

The second table is for all pixels at once:

| Voxel size | Slice thickness | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|---|
| 1 | 1 | 285.0 (100%) | 283.3 (100%) | 930.5 (100%) | 732.7 (100%) |
| 2 | 1 | 95.31 (54%) | 40.35 (100%) | 372.3 (97%) | 176.5 (100%) |
| 3 | 1 | 44.26 (76%) | 29.02 (65%) | 135.5 (77%) | 121.6 (77%) |
| 4 | 1 | 29.94 (67%) | 14.03 (46%) | 111.5 (49%) | 86.06 (84%) |
| 8 | 1 | 23.65 (126%) | 15.85 (160%) | 59.05 (56%) | 54.43 (78%) |
| 1 | 2 | 225.8 (53%) | 155.3 (100%) | 885.3 (117%) | 472.5 (100%) |
| 1 | 4 | 201.3 (75%) | 204.0 (98%) | 604.8 (58%) | 630.1 (90%) |
| 2 | 2 | 82.16 (71%) | 64.75 (93%) | 246.6 (92%) | 193.0 (53%) |

- **Three cases with all pixels at once take longer than before.**  With voxels of 8 times the default size on the H100,
  the last version takes 26% longer in cone beam and 60% longer in multi-axis parallel beam.  With slices of twice the
  default thickness on the MI210, it takes 17% longer in cone beam.  The rule follows the best sizes for one subset,
  because most projections of a reconstruction are for subsets.
- **The last version is faster than the version before back change 5 in all these cases.**  For larger voxels, it takes
  on average 40% of the time of commit 80f6144 on an H100 and 19% on an MI210.

## Launches with few voxels

A GPU runs hundreds of programs at the same time.  If a launch has fewer programs, it takes about as long as one
program.  Small programs are then faster than large ones, because each of them finishes sooner.  One launch is also
faster than two.  This table gives the times for one launch in cone beam on the H100 in ms.  The columns are the sizes
of the programs, as groups x slices of a group.  The bold times belong to the sizes that the branch chooses.

| Pixel columns | Slices | Voxels | Commit ec4f780 | 2 x 16 | 1 x 32 | 4 x 16 | 2 x 32 | 8 x 16 | 4 x 32 | 16 x 16 | 8 x 32 | 16 x 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 400 | 112 | 44,800 | 0.489 | 0.167 | 0.139 | 0.224 | **0.159** | 0.486 | 0.220 | 0.430 | 0.472 | 0.414 |
| 400 | 336 | 134,400 | 0.759 | 0.176 | 0.173 | 0.240 | **0.168** | 0.481 | 0.225 | 0.429 | 0.482 | 0.415 |
| 400 | 1008 | 403,200 | 0.445 | 0.353 | 0.358 | 0.309 | **0.310** | 0.498 | 0.269 | 0.443 | 0.496 | 0.442 |
| 900 | 112 | 100,800 | 0.458 | 0.165 | 0.147 | 0.219 | **0.161** | 0.456 | 0.220 | 0.415 | 0.470 | 0.426 |
| 900 | 336 | 302,400 | 0.731 | 0.268 | 0.331 | 0.263 | **0.282** | 0.472 | 0.250 | 0.427 | 0.490 | 0.428 |
| 900 | 1008 | 907,200 | **0.476** | 0.569 | 0.718 | 0.529 | 0.543 | 0.837 | 0.509 | 0.516 | 0.860 | 0.476 |
| 1800 | 112 | 201,600 | 0.429 | 0.180 | 0.251 | 0.223 | **0.173** | 0.423 | 0.220 | 0.408 | 0.473 | 0.440 |
| 1800 | 336 | 604,800 | 0.721 | 0.405 | 0.528 | 0.466 | **0.423** | 0.458 | 0.441 | 0.473 | 0.871 | 0.457 |
| 1800 | 1008 | 1,814,400 | **0.832** | 1.02 | 1.36 | 0.915 | 0.981 | 1.20 | 0.882 | 0.865 | 1.22 | 0.830 |
| 3600 | 112 | 403,200 | 0.417 | 0.315 | 0.402 | 0.260 | **0.307** | 0.417 | 0.253 | 0.450 | 0.862 | 0.856 |
| 3600 | 336 | 1,209,600 | **0.772** | 0.712 | 0.965 | 0.714 | 0.749 | 0.809 | 0.687 | 0.866 | 1.24 | 0.845 |
| 3600 | 1008 | 3,628,800 | **1.65** | 1.94 | 2.64 | 1.66 | 1.87 | 1.95 | 1.64 | 1.70 | 2.02 | 1.66 |

- **Below about 700,000 voxels, programs with two groups are the best choice on average.**  We computed the total loss
  of the rule for all measured launches with several limits from 200,000 to 1,000,000 voxels.  The limit of 700,000 was
  the best one on both GPUs.
- **One launch is faster than several.**  Commit ec4f780 computed 336 slices in three launches with programs of 256, 64,
  and 16 slices.  For 400 pixel columns, they took 0.76 ms.  One launch takes 0.17 ms with the chosen size.

**With this rule, small launches take less time.**  These two tables compare the last version of the branch with commit
ec4f780 in the same way.  The first table is for voxels of the default size:

| Pixel columns | Slices | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|---|
| 400 | 112 | 0.159 (33%) | 0.150 (34%) | 0.199 (49%) | 0.213 (41%) |
| 400 | 336 | 0.170 (22%) | 0.160 (21%) | 0.281 (39%) | 0.282 (32%) |
| 400 | 1008 | 0.312 (71%) | 0.276 (65%) | 0.636 (110%) | 0.569 (96%) |
| 900 | 112 | 0.159 (35%) | 0.156 (36%) | 0.277 (73%) | 0.270 (55%) |
| 900 | 336 | 0.280 (38%) | 0.267 (35%) | 0.569 (66%) | 0.504 (51%) |
| 900 | 1008 | 0.479 (101%) | 0.481 (101%) | 1.11 (100%) | 1.14 (100%) |
| 1800 | 112 | 0.170 (40%) | 0.185 (43%) | 0.421 (79%) | 0.370 (61%) |
| 1800 | 336 | 0.424 (59%) | 0.414 (52%) | 1.02 (94%) | 0.928 (79%) |
| 1800 | 1008 | 0.831 (100%) | 0.837 (101%) | 1.93 (100%) | 1.89 (100%) |
| 3600 | 112 | 0.309 (74%) | 0.308 (74%) | 0.710 (103%) | 0.644 (90%) |
| 3600 | 336 | 0.770 (100%) | 0.830 (100%) | 1.62 (100%) | 1.70 (100%) |
| 3600 | 1008 | 1.65 (100%) | 1.51 (100%) | 3.75 (100%) | 3.61 (100%) |

The second table is for voxels of twice the default size:

| Pixel columns | Slices | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|---|
| 400 | 112 | 0.276 (17%) | 0.174 (35%) | 0.332 (37%) | 0.218 (41%) |
| 400 | 208 | 0.287 (17%) | 0.179 (38%) | 0.496 (55%) | 0.267 (51%) |
| 400 | 448 | 0.335 (23%) | 0.199 (42%) | 0.814 (88%) | 0.392 (76%) |
| 900 | 112 | 0.275 (21%) | 0.183 (39%) | 0.588 (67%) | 0.305 (59%) |
| 900 | 208 | 0.372 (26%) | 0.216 (44%) | 0.946 (78%) | 0.498 (81%) |
| 900 | 448 | 0.571 (40%) | 0.295 (57%) | 1.59 (84%) | 0.889 (105%) |
| 1800 | 112 | 0.318 (26%) | 0.209 (46%) | 0.942 (76%) | 0.481 (78%) |
| 1800 | 208 | 0.586 (43%) | 0.363 (74%) | 1.64 (84%) | 0.913 (113%) |
| 1800 | 448 | 0.931 (34%) | 0.530 (101%) | 2.94 (94%) | 1.74 (100%) |
| 3600 | 112 | 0.538 (49%) | 0.355 (72%) | 1.62 (81%) | 0.886 (115%) |
| 3600 | 208 | 1.01 (36%) | 0.521 (101%) | 2.82 (87%) | 1.65 (101%) |
| 3600 | 448 | 1.77 (45%) | 0.900 (100%) | 5.62 (100%) | 3.29 (99%) |

- **The launches with the fewest voxels gain most.**  With 400 pixel columns and 112 slices, the last version takes 17%
  to 35% of the time of commit ec4f780 on an H100 and 37% to 49% on an MI210.
- **On the MI210, a few launches with 370,000 to 410,000 voxels take longer than before.**  The largest loss is 15%.  On
  the H100, no launch takes more than 2% longer.

## How to run it

The pages `time_back_kernels.md` and `time_on_amd.md` show how to create the folders on the clusters.  Run these
commands in those folders:

```bash
E=mbirtorch_plans/plans/faster_projections/experiments
for test in block_sizes slice_counts voxel_sizes pixel_counts program_sizes chosen_sizes few_voxels; do
    sbatch $E/run_on_gautschi.sh ${test}_cone ${test}_multiaxis_parallel
    sbatch $E/run_on_negishi.sh ${test}_cone ${test}_multiaxis_parallel
done
```

The script `count_registers.py` lists the registers.  It needs no GPU.
