# Reads of the sinogram in the back kernels

Status: run on 2026-12-26 and 2026-12-27 on H100s of gautschi and MI210s of Purdue's cluster Negishi.

## Question

The back kernels for cone beam and multi-axis parallel beam read 9 detector values for each voxel and view.  On average,
more than a third of these values belong to channels to which the voxel does not project.  These channels have a
footprint weight of zero.  On an MI210, the compiled cone beam kernel also waits for almost every read before it starts
the next one.  Do small changes to the reads make these kernels faster?

This page starts from the kernels of commit 83730f1 of the branch.  They already compute adjacent slices in each warp
(`time_block_sizes.md`).

- **Cone beam on an MI210 gains the most.**  The nightly's VCD test takes 77.91 s instead of 91.58 s with two changes.
  The kernel no longer reads the channels with a footprint weight of zero, and the compiler may use more registers.
- **Multi-axis parallel beam gains on both GPUs if the kernel does not read these channels.**  The VCD test takes
  74.20 s instead of 82.54 s on an MI210.  On an H100, it takes 23.11 s instead of 23.64 s.
- **Cone beam on an H100 does not gain.**  The VCD test takes 2% longer there if the kernel does not read these
  channels.
- **On an MI210, the time also depends on the size of the stored sinogram.**  Triton compiles other code for arrays with
  at most 2 GB.  A test with a small sinogram can therefore give another result than a reconstruction.

The branch contains each change for the cases in which it helps.

## Method

The script `time_block_sizes.py` measures the back projection of 128 views of the nightly case.  It projects them onto
one of the 128 subsets of VCD, which has 6026 pixel columns, or onto all 771,240 pixel columns.  Each time is the
shortest of 10 runs of the kernel alone.  `test_kernels.py` changes the source of the kernels of commit 83730f1.

- The test `sinogram_sizes` stores 128 views (0.5 GB) or 1024 views (4 GB) in GPU memory.  The kernel projects the same
  128 views in both cases.
- The test `weighted_channels` compares two ways to avoid the reads for channels with a footprint weight of zero.
- The tests `more_registers` and `warp_limits` change the number of registers that the compiler may use.

The experiments `vcd_weighted_channels_...` and `vcd_three_warps_cone_on_amd` of `time_kernels.py` measure whole
reconstructions with the best versions.  The last section lists the jobs.

## The size of the stored sinogram

**Triton compiles two versions of a kernel for an AMD GPU.**  If the memory of an array has at most 2 GB, the kernel
reads it with another kind of instruction, which can test the position of each read.  Such an instruction reads one
value for each thread.  For a larger array, one instruction reads the three rows of a footprint.  The sinogram of the
nightly case has 4 GB, so reconstructions use the second version.  The tests of `time_block_sizes.md` stored only
128 views, so they used the first version.

This table gives the times in ms on an MI210 for one subset and 1008 slices.

| Version | Cone, 0.5 GB | Cone, 4 GB | Multi-axis, 0.5 GB | Multi-axis, 4 GB |
|---|---|---|---|---|
| Commit 80f6144, before the change | 22.15 | 22.72 | 15.76 | 15.98 |
| Commit d8ed270, the first with the change | 9.30 | 9.87 | 6.84 | 8.04 |
| Commit 83730f1 | 8.94 | 9.86 | 8.83 | 7.07 |
| Commit 83730f1 with 64-bit offsets of the views | 8.88 | 7.66 | 8.80 | 7.22 |

- **The main conclusion of `time_block_sizes.md` holds for both sizes.**  The kernels of commit 83730f1 take 40% to 56%
  of the time of commit 80f6144.
- **On an H100, the size has no effect.**  The times with 0.5 GB and 4 GB differ by less than 1%.
- **64-bit offsets of the views change the compiled code of the cone beam kernel.**  With 4 GB, this kernel then takes
  22% less time on an MI210.  The section about the registers explains why.  On an H100, the kernels take 30% to 74%
  longer with 64-bit offsets.

## The channels with a footprint weight of zero

**The kernel reads 3 channels for each voxel, but the voxel projects to only 1.9 of them on average.**  The kernels of
commit 83730f1 multiply the values of the other channels by zero.  We tested two ways to avoid these reads:

- **Center channel instead:** the kernel reads the center channel a second time and multiplies the values by zero.  The
  cache already holds this channel.
- **No load:** the read has a mask, so a thread does not read if its footprint weight is zero.

These tables give the times in ms for 1008 slices and a sinogram of 4 GB.  The numbers in parentheses are relative to
the kernels of commit 83730f1.

**One subset**

| Version | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|
| Commit 83730f1 | 2.50 | 2.55 | 9.85 | 7.06 |
| Center channel instead | 2.48 (99%) | 2.43 (95%) | 8.96 (91%) | 5.83 (83%) |
| No load | 2.93 (117%) | 2.23 (87%) | 7.44 (76%) | 5.76 (82%) |
| Commit 83730f1 with 64-bit offsets | 3.23 (129%) | 4.47 (175%) | 7.65 (78%) | 7.21 (102%) |
| Center channel and 64-bit offsets | 3.65 (146%) | 3.64 (143%) | 6.29 (64%) | 5.83 (83%) |

**All pixels at once**

| Version | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|
| Commit 83730f1 | 285.3 | 294.8 | 964.9 | 806.5 |
| Center channel instead | 289.5 (101%) | 283.5 (96%) | 901.0 (93%) | 729.3 (90%) |
| No load | 355.4 (125%) | 272.6 (92%) | 1041.1 (108%) | 719.3 (89%) |
| Commit 83730f1 with 64-bit offsets | 382.4 (134%) | 416.6 (141%) | 964.1 (100%) | 806.9 (100%) |
| Center channel and 64-bit offsets | 445.8 (156%) | 388.5 (132%) | 887.3 (92%) | 734.8 (91%) |

- **In multi-axis parallel beam, both ways save time on both GPUs.**
- **In cone beam, they do not help on an H100.**
- **Both ways give the same volumes as the kernels of commit 83730f1, bit for bit.**

This table gives the times of the version "Center channel instead" for one subset and other numbers of slices.

| Slices | H100, cone | H100, multi-axis | MI210, cone | MI210, multi-axis |
|---|---|---|---|---|
| 16 | 0.159 (100%) | 0.159 (100%) | 0.307 (97%) | 0.281 (100%) |
| 32 | 0.178 (101%) | 0.189 (95%) | 0.386 (97%) | 0.347 (95%) |
| 64 | 0.248 (98%) | 0.293 (96%) | 0.606 (97%) | 0.551 (104%) |
| 128 | 0.426 (94%) | 0.421 (99%) | 1.19 (99%) | 0.859 (91%) |
| 256 | 0.867 (101%) | 0.777 (96%) | 2.38 (97%) | 1.58 (87%) |
| 512 | 1.27 (101%) | 1.45 (95%) | 4.54 (93%) | 2.96 (83%) |
| 1008 | 2.48 (99%) | 2.43 (95%) | 8.96 (91%) | 5.83 (83%) |

## The registers on an MI210

**A processor of the MI210 can run up to 8 warps at the same time.**  AMD calls such a processor a SIMD unit.  The warps
share its registers.  Without the option below, the compiler plans for many warps, so it uses few registers in a warp.
The compiled cone beam kernel then has no register for the next value until the last one has arrived.  It waits for
almost every read.

**With fewer warps on a processor, the compiler can give each warp more registers.**  Triton has the option
`waves_per_eu` for this number.  With 3 warps, the compiled cone beam kernel starts all reads of a view before it
waits.  64-bit offsets have the same effect in the cone beam kernel, but only by chance.  The compiler then orders the
instructions in another way.

This table gives the times in ms for one subset and 1008 slices.

| Version | MI210, cone, 0.5 GB | MI210, cone, 4 GB | MI210, multi-axis, 0.5 GB | MI210, multi-axis, 4 GB |
|---|---|---|---|---|
| Commit 83730f1 | 8.92 | 9.85 | 8.77 | 7.06 |
| Center channel | 8.79 (99%) | 8.97 (91%) | 5.92 (68%) | 5.85 (83%) |
| Center channel, 4 warps | 6.24 (70%) | 8.59 (87%) | 5.77 (66%) | 8.35 (118%) |
| Center channel, 3 warps | 6.17 (69%) | 6.25 (63%) | 5.58 (64%) | 5.79 (82%) |
| Center channel, 2 warps | 7.07 (79%) | 7.17 (73%) | 5.87 (67%) | 7.01 (99%) |
| Center channel, 64-bit offsets | 8.84 (99%) | 6.30 (64%) | 5.92 (67%) | 5.83 (83%) |

- **3 warps are the best number.**  Cone beam then takes 31% to 37% less time than with the kernel of commit 83730f1.
- **Multi-axis parallel beam does not need this option.**  With 4 GB, the version "Center channel" is as fast without
  it.
- **One warp is too few.**  With the center channel and 4 GB, one subset takes 9.9 ms instead of 9.0 ms in cone beam,
  and 9.7 ms instead of 5.8 ms in multi-axis parallel beam.

This table gives the times of the version "Center channel, 3 warps" for other numbers of slices.

| Slices | MI210, cone | MI210, multi-axis |
|---|---|---|
| 16 | 0.343 (109%) | 0.354 (127%) |
| 32 | 0.395 (99%) | 0.401 (110%) |
| 64 | 0.562 (90%) | 0.531 (100%) |
| 128 | 0.921 (77%) | 0.854 (91%) |
| 256 | 1.72 (70%) | 1.57 (86%) |
| 512 | 3.15 (64%) | 2.93 (82%) |
| 1008 | 6.25 (63%) | 5.79 (82%) |

## Whole reconstructions

This table gives the times of the nightly case with sinogram weights on one GPU.  One iteration has 128 subsets.  The
VCD test has three iterations with 4, 16, and 64 subsets.

| GPU, geometry | Version | One iteration | Relative to commit 83730f1 | Relative to today | VCD test | Relative to commit 83730f1 | Relative to today |
|---|---|---|---|---|---|---|---|
| H100, cone | Commit 83730f1 | 7.48 s | 100% | 58% | 24.80 s | 100% | 55% |
| H100, cone | Center channel instead | 7.54 s | 101% | 58% | 25.25 s | 102% | 56% |
| H100, multi-axis | Commit 83730f1 | 7.26 s | 100% | 56% | 23.64 s | 100% | 55% |
| H100, multi-axis | Center channel instead | 7.08 s | 98% | 55% | 23.11 s | 98% | 53% |
| H100, multi-axis | No load | 6.78 s | 93% | 52% | 23.34 s | 99% | 54% |
| MI210, cone | Commit 83730f1 | 24.38 s | 100% | 43% | 91.58 s | 100% | 35% |
| MI210, cone | Center channel instead | 23.51 s | 96% | 41% | 85.64 s | 94% | 33% |
| MI210, cone | Center channel instead, 64-bit offsets | 21.06 s | 86% | 37% | 80.51 s | 88% | 31% |
| MI210, cone | Center channel instead, 3 warps | 20.97 s | 86% | 37% | 77.91 s | 85% | 30% |
| MI210, cone | 3 warps | 22.31 s | 92% | 39% | 84.78 s | 93% | 32% |
| MI210, multi-axis | Commit 83730f1 | 22.54 s | 100% | 37% | 82.54 s | 100% | 39% |
| MI210, multi-axis | Center channel instead | 21.36 s | 95% | 35% | 74.20 s | 90% | 35% |
| MI210, multi-axis | No load | 21.31 s | 95% | 35% | 77.75 s | 94% | 36% |

- **In cone beam on an MI210, the savings of the two changes add up.**  The center channel alone saves 6% of the VCD
  test, and the option alone saves 7%.  Together they save 15%.
- **On an H100, the cone beam kernel should stay as it is.**  The VCD test takes 2% longer with the center channel.
- **Small differences are uncertain.**  The time of the same version differs by up to 3% between two jobs on an H100,
  and by up to 7% on an MI210.  Today's version and the version "3 warps" ran in other jobs than the kernel of
  commit 83730f1.

**In multi-axis parallel beam, we chose the center channel, because it is better in the VCD test on both GPUs.**  A
default reconstruction has 15 iterations.  We calculated its time as the time of the VCD test plus 12 iterations with
128 subsets.  For 15 iterations on an H100, a mask would be 3% faster.

| GPU | Commit 83730f1 | Center channel instead | Relative to commit 83730f1 | No load | Relative to commit 83730f1 |
|---|---|---|---|---|---|
| H100 | 110.7 s | 108.1 s | 98% | 104.7 s | 95% |
| MI210 | 353.1 s | 330.5 s | 94% | 333.4 s | 94% |

## The kernels on the branch

**Since commit 5869e95, the multi-axis kernel of the branch reads the center channel instead of a channel with a
footprint weight of zero.**  Since commit 05c5302, the cone beam kernel for the MI200 series has both changes.  The
table compares the VCD test with commit 05c5302 to the test kernels.

| GPU, geometry | Test kernel | Commit 05c5302 |
|---|---|---|
| H100, multi-axis | 23.11 s | 23.1 s |
| MI210, multi-axis | 74.20 s | 74.6 s |
| MI210, cone | 77.91 s | 78.0 s |

`time_final_version.md` and `time_on_amd.md` give more times of this commit.  Since commit 76f807e, the kernel uses the
option `waves_per_eu` only if each thread computes at least 2 slices.  With one slice, the projection of a subset took
12% longer with the option, and the projection of all pixels took 21% less time.  The nightly's largest case still uses
the option.

## How to run it

The pages `time_back_kernels.md` and `time_on_amd.md` show how to create the folders on the clusters.  Run these
commands in those folders:

```bash
E=mbirtorch_plans/plans/faster_projections/experiments
for test in sinogram_sizes weighted_channels; do
    sbatch $E/run_on_gautschi.sh ${test}_cone ${test}_multiaxis_parallel
done
sbatch $E/run_on_gautschi.sh vcd_weighted_channels_cone vcd_weighted_channels_multiaxis_parallel
for test in sinogram_sizes weighted_channels more_registers warp_limits; do
    sbatch $E/run_on_negishi.sh ${test}_cone ${test}_multiaxis_parallel
done
sbatch $E/run_on_negishi.sh vcd_weighted_channels_cone_on_amd vcd_three_warps_cone_on_amd \
    vcd_weighted_channels_multiaxis_parallel
```

These jobs ran the tests:

| Job | GPU | Tests |
|---|---|---|
| 48447451 | MI210 | `sinogram_sizes` |
| 21475242 | H100 | `sinogram_sizes` |
| 48447739 | MI210 | `weighted_channels` |
| 21476377 | H100 | `weighted_channels` |
| 48447816 | MI210 | `more_registers` |
| 48447993, 48448398 | MI210 | `warp_limits`, reconstructions in cone beam |
| 48447994 | MI210 | reconstructions in multi-axis parallel beam |
| 21477759 | H100 | reconstructions in both geometries |

The files are in `results/`.  Each file name starts with the GPU and the number of the job.
