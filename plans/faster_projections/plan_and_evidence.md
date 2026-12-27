# Faster projections: plan and evidence

Status: ACTIVE
Updated: 2026-12-27
Code: mbirtorch branch claude/faster-projections (on main ae82c8f, merged into greg_dev, not into prerelease)
Next step: Greg reviews the branch claude/faster-projections and decides the open points at the end of Section 1.

## 1. Summary

The branch `claude/faster-projections` of mbirtorch makes reconstructions faster on an H100 and on an AMD GPU, the
MI210.  The collaborators at ORNL mostly have AMD GPUs.  The table shows the time of the nightly's VCD test at its
largest size.  The test runs three iterations on a sinogram with 1024 views, 1008 rows, and 992 channels.  "Today" means
mbirtorch 0.2.1.

| Geometry | GPUs | Today | Branch | Branch relative to today |
|---|---|---|---|---|
| Cone beam | one H100 | 45.2 s | 24.7 s | 55% |
| Cone beam | two H100s | 24.0 s | 13.4 s | 56% |
| Cone beam | one MI210 | 264 s | 78.0 s | 30% |
| Cone beam | two MI210s | 138 s | 43.2 s | 31% |
| Multi-axis parallel beam | one H100 | 43.4 s | 23.0 s | 53% |
| Multi-axis parallel beam | two H100s | 23.3 s | 12.5 s | 54% |
| Multi-axis parallel beam | one MI210 | 215 s | 74.6 s | 35% |
| Multi-axis parallel beam | two MI210s | 115 s | 38.9 s | 34% |
| Ordinary parallel beam | one H100 | 14.9 s | 9.6 s | 64% |
| Ordinary parallel beam | two H100s | 8.3 s | 5.2 s | 62% |
| Ordinary parallel beam | one MI210 | 60.0 s | 37.6 s | 63% |
| Ordinary parallel beam | two MI210s | 29.7 s | 20.2 s | 68% |

The branch contains three kinds of changes:

- **The VCD loop no longer copies its sinograms.**  The kernels need the sinogram values in another order than the rest
  of mbirtorch.  We call it the kernel order, and we call the other one the usual order.  Today, every projection copies
  the sinogram from one order into the other.  On the branch, the VCD loop keeps its sinograms in the kernel order.
  Section 8 describes this change.
- **The kernels do less work for the same result.**  They compute fewer memory indices, and three of the six kernels
  skip the detector channels with zero weight.
- **The kernels use the memory of the GPU better.**  In two of the three back kernels, the threads that run together
  read adjacent values.  The forward kernel of ordinary parallel beam no longer needs atomic additions.  On the MI210,
  the other two forward kernels add to the sinogram with one instruction instead of a loop.

Sections 5 to 7 describe the changes of the kernels.  In the cone beam test on one H100, the kernels of the back
projections take 12.3 s instead of 22.2 s.  Those of the forward projections take 8.7 s instead of 17.6 s.

`changes.md` explains all changes and shows the code.

**A longer reconstruction saves more time.**  We reconstructed a measured cone beam scan of about the same size with 15
iterations.  This takes 131 s instead of 220 s, which is 60% of today's time.

**The results agree with today's to within rounding.**  In the nightly's VCD test, the volumes differ by at most 4.2e-5
of the largest value.  The peak GPU memory of this test does not rise.

**The branch is ready for Greg's review.**  Claude agents that had not written the code reviewed it up to commit
80f6144.  The later commits have not had such a review.  mbirtorch's tests pass on one and on two GPUs of both models.

These decisions are open:

| Decision | Our recommendation | Section |
|---|---|---|
| Merge the branch into `prerelease`? | Yes, after the review by Greg and Charlie | 10 |
| Write kernels in CUDA C++ and HIP? | Decide after the merge.  With test kernels, the cone beam test takes 37% of today's time on an H100 and 22% on an MI210. | 9 |
| Correct four errors that today's version already has? | Yes, in a separate change | 10 |

## 2. The test kernels

We first wrote test kernels for cone beam, in order to find out how fast the projections can be.  This section describes
the test kernels, and Section 3 gives their times.  The test kernels themselves are not part of the branch.  For a
review of the branch, continue with Section 4.

The words in parentheses give the language and the status of each kernel:

- **Recommended** means that the branch contains a kernel of this kind.  It handles every footprint size (Sections 5
  and 6).
- **Rejected** means that we do not plan to use the kernel.
- **Deferred** means that the decision is open (Section 9).

A GPU divides the work of a kernel into programs, and many programs run at the same time.

Support for AMD GPUs matters here, because the collaborators at ORNL mostly have them.  Triton supports NVIDIA and AMD
GPUs.  The kernels in CUDA C++ also compile as HIP for AMD GPUs.  Sections 2 and 3 describe tests on an H100, and
Section 4 gives the results on an AMD GPU.

### Back projection

- **Today's kernel (Triton)** reads 9 detector values for each voxel and view: 3 channels times 3 rows.  On average, 3.7
  of them have a nonzero weight.
- **The short-formula kernel (Triton, recommended)** is today's kernel with shorter formulas for the memory indices and
  the footprint weights.  It reads the same 9 detector values.
- **The buffer kernel (Triton, rejected based on performance)** handles each view in two passes.  Pass 1 adds the
  detector channels once for each detector row, and it stores the row values in a buffer in GPU memory.  Pass 2 computes
  each voxel from 3 row values.
- **The shared-memory kernel (CUDA C++ or HIP, deferred)** has the same two passes, but it stores the row values in
  shared memory.  Shared memory is a small, fast memory on the GPU chip.  Triton gives no direct access to it, so this
  kernel is written in CUDA C++.

### Forward projection

Many pixel columns project to the same detector values.  The kernels therefore use atomic additions.  An atomic addition
is correct even if several programs add to the same value at the same time, but it is slower than a normal addition.

- **Today's kernel (Triton)** reads 3 voxels for each pixel column, detector row, and view.  It adds the result to 3
  detector channels with atomic additions.
- **The short-index kernel (Triton, recommended)** is today's kernel with shorter formulas for the memory indices.  It
  skips the channels with zero weight.  One program computes all rows of 8 pixel columns, instead of 128 rows.  In a
  second version, programs of 4 views run at about the same time.  We recommend the second version.
- **The shared-memory kernel (CUDA C++ or HIP, deferred)** copies the voxels of 4 pixel columns into shared memory and
  computes the rows from there.  For each row, it keeps the sums of 3 channels.  It adds a sum to the sinogram only when
  the next pixel column needs another channel.  In a second version, the pixels of each view are first sorted by
  channel.  VCD would need the second version (Section 3).

## 3. Times of the test kernels

Each time is the shortest of five projections on one H100 (2026-12-25).  The case has 1024 views, a detector with 1008
rows and 992 channels, and a volume of 992 x 992 x 1008 voxels.  We call it the nightly case, because it is the largest
size of mbirtorch's nightly performance test.

**We timed two cases for each kernel.**  In the first case, one projection handles all pixels at once.  In the second
case, 128 projections handle one VCD subset each, and the subsets together contain all pixels.  The times of both cases
include the geometry arrays and today's copies of the sinogram.

**The second case is more important for a reconstruction.**  By default, VCD uses 4, 16, and 64 subsets in its first
three iterations and 128 subsets in all later ones.  It projects all pixels at once only before the first iteration, for
example to compute the initial image.

Today's kernels have different limits:

- **The number of machine instructions limits the back kernel.**  Only a quarter of its instructions are additions and
  multiplications.  Many of the others compute memory indices.
- **The number of atomic additions limits the forward kernel.**  More than a third of the atomic additions add zero.

### Back projection

`experiments/time_back_kernels.md` describes this test.

| Kernel | Instructions for each voxel and view | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|
| Today's kernel | 130 | 4.50 s | 5.96 s |
| Short-formula kernel | 68 | 2.87 s | 4.62 s |
| Buffer kernel | 81 | 3.45 s | 5.35 s |
| Shared-memory kernel, blocks of 16 columns and 64 slices | 41 | 1.43 s | 3.10 s |
| Shared-memory kernel, blocks of 8 columns and 128 slices | 34 | 1.27 s | 2.84 s |
| Shared-memory kernel, blocks of 8 columns and 256 slices | 31 | 1.28 s | 2.87 s |

**Instructions are the main limit.**  The short-formula kernel shows this, because it has fewer instructions and the
same detector reads.  It has 47% fewer instructions, and the kernel takes 37% less time.  With all pixels at once,
every kernel ran at 59% to 74% of the H100's maximum instruction rate.

**The buffer kernel has no advantage.**  It is slower than the short-formula kernel in both tests, and it needs the
extra buffer.

**The peak GPU memory is nearly the same for all back kernels.**  It is 4.7 to 4.8 GB for 128 subsets and 9.0 GB for all
pixels at once.  A GB is 10^9 bytes in this document.

### Forward projection

`experiments/time_forward_kernels.md` describes this test and the other test kernels.

The table also lists the instructions and the atomic additions for each pixel, row, and view.  The second number of
atomic additions is the one for VCD subsets.

| Kernel | Instructions | Atomic additions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|---|
| Today's kernel | 125 | 3.0 / 3.0 | 4.81 s | 5.29 s |
| Short-index kernel | 69 | 1.9 / 1.9 | 2.79 s | 3.80 s |
| Short-index kernel, 4 views at about the same time | 68 | 1.9 / 1.9 | 2.36 s | 3.84 s |
| Shared-memory kernel | about 33 | 0.7 / 1.9 | 1.42 s | 4.32 s |
| Shared-memory kernel, sorted pixels | about 33 | 0.1 / 0.2 | 1.28 s | 2.82 s |

**The order of the programs matters when all pixels are projected at once.**  The version with 4 views is then faster by
0.43 s.  It reads the volume from GPU memory less often.  For 128 subsets, both versions take about the same time.

**Atomic additions limit the shared-memory kernel.**  With sorted pixels, successive pixel columns project to the same
channels, and the kernel needs far fewer atomic additions.  VCD subsets need this sorting.  Without it, the
shared-memory kernel is slower than the short-index kernel.

**Only the sorting needs additional GPU memory.**  For 128 subsets, it needs 0.02 GB, and the peak is 5.2 GB with every
kernel.  For all pixels at once, it needs 1.2 GB, and the peak rises from 9.2 GB to 10.4 GB.  Section 9 gives an
estimate for 4 subsets, which is the smallest default number.

**These results change an earlier conclusion.**  In August 2026, two tests of the forward kernel found no gain, and the
work on this kernel stopped.  One test grouped the pixels, and the other sorted them (sections 1.32 and 1.33 of
`archive/torch_port/active/multigpu_findings.md`).  The kernel with grouped pixels had fewer atomic additions, but it
needed about five times as many operations for each voxel.  The other test did not change the kernel.

## 4. Effect on a reconstruction

**The branch makes reconstructions in all three geometries faster.**  The table shows two tests at the nightly's largest
size.  The nightly's VCD test has three iterations with 4, 16, and 64 subsets.  The other test is one iteration with 128
subsets, because a longer reconstruction runs most of its iterations with this number.  The column "Kernel order" shows
the change of Section 8 alone, with today's kernels.

| Geometry | Test | GPUs | Today | Kernel order | Branch | Branch relative to today |
|---|---|---|---|---|---|---|
| Cone beam | The nightly's VCD test | 1 | 45.2 s | 43.6 s | 24.7 s | 55% |
| Cone beam | The nightly's VCD test | 2 | 24.0 s | 22.7 s | 13.4 s | 56% |
| Cone beam | One iteration with 128 subsets | 1 | 12.9 s | 11.0 s | 7.5 s | 58% |
| Multi-axis parallel beam | The nightly's VCD test | 1 | 43.4 s | 42.2 s | 23.0 s | 53% |
| Multi-axis parallel beam | The nightly's VCD test | 2 | 23.3 s | 22.0 s | 12.5 s | 54% |
| Multi-axis parallel beam | One iteration with 128 subsets | 1 | 13.0 s | 10.9 s | 7.1 s | 55% |
| Ordinary parallel beam | The nightly's VCD test | 1 | 14.9 s | 13.3 s | 9.6 s | 64% |
| Ordinary parallel beam | The nightly's VCD test | 2 | 8.3 s | 7.2 s | 5.2 s | 62% |
| Ordinary parallel beam | One iteration with 128 subsets | 1 | 6.8 s | 4.6 s | 3.1 s | 46% |

The column "Kernel order" comes from other jobs than the other two columns.  The time of the same test differs by up to
5% from job to job.  `experiments/time_final_version.md` describes the tests of the branch.

**In the nightly's VCD test, most of the saving comes from the changed kernels.**  In one iteration with 128 subsets,
the kernel order saves more than in the VCD test, because each subset needed copies.  In ordinary parallel beam, it
saves more there than the changed kernels.

**The gain is about the same with Triton 3.9.**  All other times in this document come from Triton 3.8, but PyTorch 2.15
and 2.16 use Triton 3.9.  With this version, the branch takes at most 1% longer, and today's version takes up to 4%
longer.

### Parts of one iteration

The table shows the parts of one iteration with 128 subsets for cone beam.  The geometry arrays describe where each
pixel column projects on the detector in each view.  mbirtorch computes them again for each subset, because each subset
has different pixel columns.

| Part of the iteration | Today | Branch | Branch relative to today |
|---|---|---|---|
| Kernels of the back projections | 4.55 s | 2.49 s | 55% |
| Kernels of the forward projections | 3.67 s | 2.28 s | 62% |
| Copies of the sinogram, and filling with zeros | 2.37 s | 0.33 s | 14% |
| Geometry arrays | 0.72 s | 0.70 s | 96% |
| Steps of VCD outside the projections | 1.61 s | 1.66 s | 103% |
| Total | 12.93 s | 7.46 s | 58% |

### Reconstructions of measured scans

We reconstructed two measured scans on one H100 with 15 iterations, which is mbirtorch's default.  The time includes
the initial image.  Today's version ran twice, and the table shows the shorter time.

| Geometry | Sinogram (views, rows, channels) | Volume | Today | Branch | Branch relative to today |
|---|---|---|---|---|---|
| Cone beam | 1050 x 1024 x 1024 | 1024 x 1024 x 1024 | 220 s | 131 s | 60% |
| Ordinary parallel beam | 1313 x 540 x 1280 | 1664 x 1664 x 540 | 150 s | 84 s | 56% |

### Other sizes

The nightly also tests smaller sizes.  The table shows the time of its VCD test on the branch relative to today.  A size
gives the numbers of views, detector rows, and channels.  The nightly does not test every size in every geometry.

| Size | GPUs | Cone beam | Multi-axis parallel beam | Ordinary parallel beam |
|---|---|---|---|---|
| 129 x 113 x 97 | 1 | | 104% | |
| 200 x 208 x 160 | 1 | 99% | | 107% |
| 256 x 224 x 192 | 1 | | 96% | |
| 512 x 448 x 384 | 1 | 68% | 64% | 78% |
| 512 x 448 x 384 | 2 | 82% | 87% | 98% |
| 513 x 449 x 385 | 1 | 66% | 63% | 80% |
| 513 x 449 x 385 | 2 | | 84% | |
| 1024 x 1008 x 992 | 1 | 55% | 53% | 64% |
| 1024 x 1008 x 992 | 2 | 56% | 54% | 62% |

**Small scans gain little.**  The projections take only a small part of the time there.  At the smallest size, the test
takes 15 ms or 4% longer than today in multi-axis parallel beam, and 21 ms or 7% longer in ordinary parallel beam.  In
ordinary parallel beam, a probable cause is the sorting of the pixel columns.  It consists of several small steps, and
their time does not depend on the number of rows.

**A detector with few rows gains less on an H100 than on an MI210.**  This table gives the times for 16 detector rows
relative to today.

| GPU | Test | Cone beam | Multi-axis parallel beam | Ordinary parallel beam |
|---|---|---|---|---|
| H100 | The nightly's VCD test | 85% | 94% | 90% |
| H100 | One iteration with 128 subsets | 100% | 104% | 104% |
| MI210 | The nightly's VCD test | 40% | 66% | 83% |
| MI210 | One iteration with 128 subsets | 78% | 101% | 93% |

On an H100, the kernels take only about a quarter of one iteration or less.  Faster kernels therefore hardly change its
time, and it takes up to 4% longer than today.  The pages `time_final_version.md`, `time_on_amd.md`, and
`time_parallel_kernels.md` in `experiments/` describe these tests.

**At the middle sizes, a second GPU helps less on the branch than today.**  In multi-axis parallel beam at 512 x 448 x
384, the test takes 1.22 s on one GPU and 1.39 s on two GPUs.  With today's version, it takes 1.89 s and 1.59 s, so
mbirtorch uses two GPUs by default.  The file `_min_problem_sizes.py` contains the smallest sizes for several GPUs.
They were measured in August 2026, and mbirtorch already reports that they may be out of date.  They should be measured
again after a merge.

### Peak GPU memory

The table shows the peak GPU memory of the nightly's VCD test at its largest size.  One sinogram has 4.1 GB.

| Geometry | Weights | GPUs | Today | Branch | Branch relative to today |
|---|---|---|---|---|---|
| Cone beam | yes | 1 | 22.9 GB | 22.6 GB | 99% |
| Cone beam | no | 1 | 22.9 GB | 19.5 GB | 85% |
| Cone beam | yes | 2 | 12.3 GB | 12.3 GB | 100% |
| Multi-axis parallel beam | yes | 1 | 22.5 GB | 22.3 GB | 99% |
| Multi-axis parallel beam | no | 1 | 22.5 GB | 19.5 GB | 86% |
| Multi-axis parallel beam | yes | 2 | 12.0 GB | 11.8 GB | 99% |
| Ordinary parallel beam | yes | 1 | 22.8 GB | 22.1 GB | 97% |
| Ordinary parallel beam | no | 1 | 22.8 GB | 19.3 GB | 85% |
| Ordinary parallel beam | yes | 2 | 12.0 GB | 11.5 GB | 96% |

**Without weights, the peak falls by 3.1 to 3.5 GB on one GPU.**  The branch releases an array of ones before the VCD
loop (Section 8).

**At the nightly's smallest sizes, the peak rises slightly.**  With at most 200 views, it is at most 8 MB or 3% higher
than today.  At all larger sizes of the nightly, the change of the peak lies between -11% and +1%.

### AMD GPUs

We repeated the tests on an MI210 of Purdue's cluster Negishi.  The supercomputer Frontier at ORNL uses the MI250X,
which has the same architecture.  `experiments/time_on_amd.md` describes these tests.

**mbirtorch works on the MI210.**  All its tests pass with today's version and with the branch.  Those of the branch
also pass on two MI210s.

The table shows the times on one MI210.

| Geometry | Test | Today | Branch | Branch relative to today |
|---|---|---|---|---|
| Cone beam | The nightly's VCD test | 264 s | 78.0 s | 30% |
| Cone beam | One iteration with 128 subsets | 56.8 s | 21.0 s | 37% |
| Multi-axis parallel beam | The nightly's VCD test | 215 s | 74.6 s | 35% |
| Multi-axis parallel beam | One iteration with 128 subsets | 60.5 s | 21.3 s | 35% |
| Ordinary parallel beam | The nightly's VCD test | 60.0 s | 37.6 s | 63% |
| Ordinary parallel beam | One iteration with 128 subsets | 22.2 s | 11.0 s | 50% |

On two MI210s, the nightly's VCD test takes 31% of today's time in cone beam, 34% in multi-axis parallel beam, and 68%
in ordinary parallel beam.

**Some changes save much more time on the MI210 than on an H100.**  They concern the back kernels (the last two parts of
Section 5) and the add instruction of the forward kernels (Section 6).  Without these changes, the cone beam test takes
70% of today's time on the MI210 instead of 30%.  On an H100, it takes 61% instead of 55%.

### Agreement with today's results

- **Back projections are identical to today's.**  This holds for all geometries and sizes of the nightly.
- **Forward projections change by rounding in all geometries.**  The changed kernels add the values in another order.
  The nightly compares sample values with a tolerance of 1e-5, and it reports a warning for cone beam and multi-axis
  parallel beam.  It will therefore report warnings once after a merge.
- **The volumes of the nightly's VCD test agree to within rounding.**  On one GPU, the largest difference is 4.2e-5 of
  the largest value.  This holds for both GPU models, and for Triton 3.8 and 3.9.  Two runs of today's version on an
  H100 differ by up to 1.8e-5.
- **The volumes of the measured scans differ by 6.5e-5 in cone beam and 5.8e-6 in ordinary parallel beam.**  These
  numbers are root mean squares, relative to the volume.  Two runs of today's version differ by 4.4e-5 and 1.3e-6.
  Single voxels of the cone beam scan differ by up to 1% of the largest value, also between two runs of today's version.
- **With 16 detector rows, the volumes differ more, but only by rounding.**  In cone beam, the largest difference is
  2.9e-4 of the largest value.  Two runs of today's version differ by as much if one of them uses other batches of
  views.

## 5. The changed back kernel

The changed back kernel computes the same sums as today, but it needs fewer instructions for the memory indices, and the
threads that run together read adjacent values.  Sections 1.4 and 2.5 of `changes.md` explain the changes and show the
code.  In short, the first three changes for cone beam are:

1. In the kernel order, the sinogram gets rows of zeros on both sides of the detector rows.  The kernel reads these
   zeros where a voxel projects outside the detector, so it needs no test for each row.
2. The kernel computes one index for all rows of a footprint, because these rows are adjacent in memory.
3. The indices of the views and the channels have 32 bits instead of 64 bits.

The table shows the effect of each change.  The instructions are those for each voxel and view, and we counted them in
the compiled kernels.  The times are from one H100.  `experiments/time_changed_kernel.md` describes this test.

| Version of the kernel | Instructions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|
| Today's kernel | 130 | 4.50 s | 5.98 s |
| With change 1 | 112 | 3.97 s | 5.52 s |
| With changes 1 and 2 | 84 | 3.12 s | 4.80 s |
| With changes 1, 2, and 3 | 77 | 2.86 s | 4.63 s |

**The results are identical to today's.**  The kernel still handles every footprint size and the squared weights of the
Hessian diagonal, so mbirtorch needs no second version of it.

**The short-formula kernel of Section 2 needs 8 fewer instructions, but it is not faster.**  Its formulas also hold only
for footprints of at most 3 rows.  We therefore leave its other changes out.

### Adjacent slices

The tests on an AMD GPU led to another change of the back kernels for cone beam and multi-axis parallel beam.  It also
saves time on an H100.  Section 1.4 of `changes.md` calls it back change 5.

A warp is a group of threads that execute each instruction together.  It has 64 threads on the MI210 and 32 threads on
an H100.  With changes 1 to 3 alone, each thread computes 4 adjacent slices.  The threads of a warp then read detector
rows that are far apart.  On the MI210, one load instruction needs about 20 cache lines, and this limits the kernel.
With the new change, the threads of a warp compute adjacent slices, and one load instruction needs about 5 cache lines.

One program also computes more slices of fewer pixel columns than before.  The kernel computes the channels and their
weights once for each pixel column, so more slices share this work.  On an H100, the kernel for cone beam then needs 56
instead of 77 instructions for each voxel and view.

The table shows the time of the back kernels in one iteration with 128 subsets.

| GPU | Geometry | Today | With changes 1 to 3 | Relative to today | With adjacent slices too | Relative to today |
|---|---|---|---|---|---|---|
| H100 | Cone beam | 4.55 s | 3.16 s | 69% | 2.48 s | 55% |
| H100 | Multi-axis parallel beam | 4.26 s | 3.23 s | 76% | 2.67 s | 63% |
| MI210 | Cone beam | 23.4 s | 22.4 s | 96% | 9.74 s | 42% |
| MI210 | Multi-axis parallel beam | 29.0 s | 15.9 s | 55% | 6.93 s | 24% |

**The volumes are identical to those of today's kernels.**  `experiments/time_on_amd.md` describes the tests that led to
this change.

**The best size of a program depends on the number of slices, the geometry, and the GPU.**  We timed the kernels with 16
to 1008 slices on both GPUs.  The threads of a warp should compute at least 16 adjacent slices.  In multi-axis parallel
beam on an H100, a program should compute at most 256 slices.  In the other cases, 512 slices are best.  mbirtorch
chooses the size with these rules, and it uses smaller programs for the last slices.  Nearly all numbers of slices gain
from this change.  The largest loss is for 192 slices on an H100, where the back kernel takes 10% longer in cone beam
and 20% longer in multi-axis parallel beam.  `experiments/time_block_sizes.md` describes this test.

### Faster reads of the sinogram

Greg approved two more changes of the back kernels on 2026-12-27.  Section 1.4 of `changes.md` calls them back changes 6
and 7.

- **Center channel.**  A footprint covers up to three channels, and on average one of them has zero weight.  The kernel
  reads this channel too.  With the change, it reads the center channel a second time instead, which is already in the
  cache.  This applies to multi-axis parallel beam on all GPUs, and to cone beam on the MI210.
- **More registers on an AMD GPU.**  The compiler for AMD GPUs uses few registers for each warp, so that many warps can
  run at the same time.  The cone kernel then waits for almost every value that it reads.  With the change, at most 3
  warps share a processor, and the kernel can request many values before it waits.

The table shows the times of the nightly case before and after these changes.  "Before" is the branch at commit 83730f1.

| GPU | Geometry | Test | Today | Before | After | After, relative to before | After, relative to today |
|---|---|---|---|---|---|---|---|
| H100 | Multi-axis parallel beam | The nightly's VCD test | 43.5 s | 23.6 s | 23.1 s | 98% | 53% |
| H100 | Multi-axis parallel beam | One iteration with 128 subsets | 13.0 s | 7.2 s | 7.1 s | 98% | 55% |
| MI210 | Multi-axis parallel beam | The nightly's VCD test | 215 s | 80.8 s | 74.6 s | 92% | 35% |
| MI210 | Multi-axis parallel beam | One iteration with 128 subsets | 60.5 s | 22.4 s | 21.3 s | 95% | 35% |
| MI210 | Cone beam | The nightly's VCD test | 264 s | 94.7 s | 78.0 s | 82% | 30% |
| MI210 | Cone beam | One iteration with 128 subsets | 56.8 s | 24.5 s | 21.0 s | 86% | 37% |

**The back projections are identical to those before the changes.**  In cone beam, the kernel for NVIDIA GPUs stays as
it was, because the nightly's VCD test took 2% longer with the center channel on an H100.
`experiments/time_back_kernel_loads.md` describes the tests that led to these changes.

## 6. The changed forward kernel

The changed forward kernel needs fewer atomic additions and fewer instructions.  Sections 1.5 and 2.5 of `changes.md`
explain the changes and show the code.  In short, there are four changes for cone beam:

1. The kernel computes one index for all slices that it reads, and one comparison tests the range of the slices.
2. The kernel makes no atomic additions for channels with zero weight.
3. One program computes all detector rows, so it reads the geometry arrays only once.
4. Programs of 4 views run at about the same time, so the L2 cache can serve many of their reads.

The table shows the effect of each change.  The instructions and the atomic additions are those for each pixel, row, and
view.  `experiments/time_changed_forward_kernel.md` describes this test.

| Version of the kernel | Instructions | Atomic additions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|---|
| Today's kernel | 125 | 3.0 | 4.80 s | 5.28 s |
| With change 1 | 90 | 3.0 | 4.80 s | 5.14 s |
| With changes 1 and 2 | 91 | 1.9 | 3.44 s | 4.27 s |
| With changes 1, 2, and 3 | 66 | 1.9 | 2.77 s | 3.81 s |
| With changes 1, 2, 3, and 4 | 66 | 1.9 | 2.31 s | 3.85 s |

**The atomic additions are the main limit of today's kernel.**  Change 1 removes 28% of the instructions, but it saves
almost no time.  Change 2 removes 37% of the atomic additions, and it saves the most time.

**With fewer atomic additions, the instructions matter too.**  Change 3 removes another 27% of the instructions, and it
makes both projections faster.

**Change 4 helps if the L2 cache cannot hold the voxels that one projection reads.**  For all pixels at once, these
voxels need 3.1 GB, and the projection takes 17% less time with change 4.  For 128 subsets, the voxels of one subset
need only 24 MB, and the L2 cache of the H100 (50 MB) can already hold them.  The projections then take 1% longer with
change 4.  With 4 subsets, which is the smallest default number, the voxels of one subset need 0.8 GB.  We therefore
expect a gain there, but we have not measured it alone.

**We use groups of 4 views.**  With groups of 2, 4, 8, and 16 views, a projection of all pixels at once takes 2.50 s,
2.32 s, 2.38 s, and 3.16 s.

**The results agree with today's to within rounding.**  They cannot be identical, because the order of the atomic
additions changes from run to run.  The kernel still handles every footprint size.

### The add instruction of AMD GPUs

This change makes the forward kernels for cone beam and multi-axis parallel beam faster on the MI210, the MI250, and the
MI250X.  It changes nothing on an H100.  Section 1.5 of `changes.md` calls it forward change 6.

Triton compiles an atomic addition to a loop for these GPUs.  The loop reads the value, adds to it, and writes the sum
only if no other program has changed the value.  The GPUs also have an instruction that adds in one step.  Triton does
not use it, because it gives wrong results in memory that the GPU and the CPU can use at the same time.  PyTorch stores
its tensors in the GPU's own memory, and the instruction gives the right result there.

The kernels now contain the instruction as assembly code.  Triton has a documented function for this purpose,
`tl.inline_asm_elementwise`.  We also tested a change of the code that Triton generates.  It gives a similar time, but
it needs parts of Triton that are not documented.

The table shows the time of the forward kernels on the MI210 in one iteration with 128 subsets.

| Geometry | Today | Without the instruction | Relative to today | With the instruction | Relative to today |
|---|---|---|---|---|---|
| Cone beam | 21.4 s | 13.6 s | 63% | 9.19 s | 43% |
| Multi-axis parallel beam | 19.9 s | 14.7 s | 74% | 10.3 s | 52% |

**The results agree with today's to within rounding.**

**The assembly code needs one precaution.**  Every thread adds its value, also if several threads hold the same value.
This happens if a program has more threads than values.  The small programs for detectors with few rows therefore get
fewer warps.  mbirtorch compares each kernel with its torch code before the first use, and this check finds such an
error.

## 7. Parallel beam

Greg asked on 2026-12-25 whether the changes also apply to parallel beam.  All of them apply to multi-axis parallel
beam.  Ordinary parallel beam gets the kernel order of Section 8, one change of its back kernel, and a new forward
kernel.  `experiments/time_parallel_beam.md` describes the first tests of this section.

### Multi-axis parallel beam

**The kernels have the same structure as those of cone beam, so they get the same changes.**  The back kernel gets the
changes of Section 5, and the forward kernel gets the changes of Section 6.

The forward kernel also gets a fifth change: it reads fewer slices for each detector row.  In the nightly case, it reads
5 slices today, but at most 3 of them have a nonzero weight.  The other 2 slices are a margin against rounding errors,
and Section 1.5 of `changes.md` explains why this margin is not needed.

| Version of the back kernel | Instructions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|
| Today's kernel | 125 | 4.15 s | 5.46 s |
| With change 1 | 109 | 3.65 s | 5.06 s |
| With changes 1 and 2 | 79 | 2.65 s | 4.57 s |
| With changes 1 to 3 | 72 | 2.61 s | 4.51 s |

| Version of the forward kernel | Instructions | Atomic additions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|---|
| Today's kernel | 140 | 3.0 | 4.82 s | 5.84 s |
| With change 1 | 99 | 3.0 | 4.70 s | 5.00 s |
| With changes 1 and 2 | 99 | 1.9 | 3.45 s | 4.45 s |
| With changes 1 to 3 | 83 | 1.9 | 2.82 s | 3.94 s |
| With changes 1 to 4 | 83 | 1.9 | 2.59 s | 3.95 s |
| With changes 1 to 5 | 53 | 1.9 | 2.23 s | 3.70 s |

**The gains are similar to those of cone beam.**  For 128 subsets, back projection takes 17% less time, and forward
projection takes 37% less time.  For all pixels at once, these numbers are 37% and 54%.  These tests ran before the
back kernel got the change for adjacent slices.

### Ordinary parallel beam

**The back kernel skips the channels with zero weight.**  The projections of 128 subsets then take 1.92 s instead of
2.30 s.  A projection of all pixels at once takes 0.63 s instead of 0.75 s.  The first two changes of Section 5 are not
needed, because each detector row belongs to one slice here.

### A new forward kernel for ordinary parallel beam

**The new kernel needs no atomic additions.**  In today's kernel, several programs add to the same detector channel, so
these additions must be atomic.  With the new kernel, each program computes 16 neighboring channels of one view, and no
other program writes these channels.  The program goes through the pixel columns that project to its channels, and it
writes a channel when its sum is complete.  Section 1.5 of `changes.md` calls this forward change 7.

**With at most 128 detector rows, a program reads 8 or 16 pixel columns at once.**  With so few rows, a single pixel
column gives the threads of a program too little work.

**The kernel follows from a question of Greg.**  He asked on 2026-12-27 whether kernels in C++ would help ordinary
parallel beam.  We wrote new kernels in C++ and in Triton, and we timed them on both GPUs.  The new kernel is the best
one of them for partitions with many subsets, and it is written in Triton.  `experiments/time_parallel_kernels.md`
describes these tests.

The table shows the times of the nightly case on one GPU.  "Before" is the branch at commit 83730f1.  The percentages
are relative to today.  A reconstruction with 15 iterations consists of the nightly's VCD test and 12 more iterations
with 128 subsets, and we calculated its times from these two parts.

| GPU | Test | Today | Before | With the new kernel |
|---|---|---|---|---|
| H100 | One iteration with 128 subsets | 6.8 s | 4.3 s (63%) | 3.1 s (46%) |
| H100 | The nightly's VCD test | 14.9 s | 12.2 s (82%) | 9.6 s (64%) |
| H100 | 15 iterations | 96.0 s | 63.3 s (66%) | 47.2 s (49%) |
| MI210 | One iteration with 128 subsets | 22.2 s | 13.5 s (61%) | 11.0 s (50%) |
| MI210 | The nightly's VCD test | 60.0 s | 49.0 s (82%) | 37.6 s (63%) |
| MI210 | 15 iterations | 326 s | 211 s (65%) | 169 s (52%) |

**A second new kernel and C++ would add little.**  Another method reads each voxel once for a group of 2 or 4
neighboring views, so it reads less from the GPU memory.  It is faster for partitions with few subsets, which VCD uses
only in the first iterations.  With both methods, and with the second one in C++, 15 iterations took 4% less time on an
H100 and 4% less on an MI210.

**New back kernels would bring little too.**  On an H100, they made reconstructions slower.  On an MI210, they saved 3%
of the time for 15 iterations in Triton and 6% in C++.

### Changes that we tested and removed

Four changes of the back kernels reduced the number of instructions, but they saved too little time or none.  Two of
them skipped the channels with zero weight in cone beam and in multi-axis parallel beam.  The other two used 32-bit
indices in ordinary parallel beam.  We removed all four.  We also removed the add instruction of AMD GPUs from ordinary
parallel beam, because it saved no time there.

## 8. Copies of the sinogram

The VCD loop needs no copies if it keeps its sinograms in the kernel order.  Greg asked on 2026-12-25 how to reduce the
time of the copies.  This section describes the copies of today, the new approach, and its effects.  `changes.md`
explains the kernel order in more detail and shows the code.

### The copies of today

mbirtorch usually stores a sinogram with the shape (views, rows, channels), which is the usual order.  The kernels need
the shape (views, channels, rows), which is the kernel order.  This order suits them, because a pixel column projects to
many rows of only a few channels.  Every projection therefore makes a copy in GPU memory:

- **A back projection** copies the sinogram into the kernel order.
- **A forward projection** computes its result in the kernel order and copies it into the usual order.

VCD makes one back projection and one forward projection for each subset.  Each of them uses all views, so each copy
handles the whole sinogram, which has 4.1 GB in the nightly case.  VCD cannot use a copy twice, because each subset
changes the error sinogram.  With 128 subsets, the copies and the filling of arrays with zeros take 2.4 s of the 13.0 s
of one iteration.

### The new approach

On the branch, the VCD loop keeps its sinograms in the kernel order.  The kernels read and write these sinograms
directly, so the loop needs no copies.  Each forward projection still fills its output array with zeros.  This takes
about 0.25 s for 128 subsets.  The new forward kernel of ordinary parallel beam does not need these zeros (Section 7).

We also considered three other approaches:

- **Do each copy in a step that VCD needs anyway.**  For example, VCD multiplies the error sinogram by the weights
  before each back projection.  This step could write its result in the kernel order.  We expect nearly the same saving,
  but this approach needs up to three new kernels.
- **Copy faster.**  PyTorch's copy uses only about 30% of the bandwidth of the GPU memory.  We estimate that a new
  kernel for the copy would save a little more than 1 s of each iteration.  This is about half of what the new approach
  saves.
- **Copy during a projection.**  The GPU could copy the next batch of views while it projects the current batch.
  However, our kernels occupy all processors of the GPU, so the gain is uncertain.  It cannot be larger than that of the
  new approach.

### The parameter `kernel_order`

The projection functions have a new optional parameter, `kernel_order`.  It states how the sinogram is stored:

| `kernel_order` | Back projection | Forward projection |
|---|---|---|
| None (the default) | It takes a sinogram in the usual order and copies it for the kernel. | It returns a sinogram in the usual order. |
| A `KernelOrder` | It takes a sinogram in the kernel order, and the kernel reads it without a copy. | It returns a sinogram in the kernel order, without a copy. |

`KernelOrder` is a small new class that describes the kernel order of a geometry.  It holds the number of stored rows
and the position of the first detector row.  The same kernels run in both cases, so mbirtorch has no second version of a
kernel.

**Users do not need this parameter.**  The arguments of `recon` and `prox_map` stay the same.  VCD asks the geometry for
its kernel order and passes it to the projections.  Translation geometry has no kernel order, and no geometry has one on
a computer without Triton.  VCD then works as today.

### When VCD keeps the usual order

VCD keeps the usual order in three cases.  The result is the same in both orders, and only the time and the GPU memory
differ.

- **The detector has few rows.**  The rows of zeros would then need much memory and time.  VCD uses the kernel order
  only if it adds at most 25% to the detector rows.  In cone beam with a footprint of 3 rows, this rule excludes every
  detector with fewer than 77 rows, and it excludes no detector with at least 128 rows.
- **The GPUs have too little memory for the kernel order.**  mbirtorch still chooses the number of GPUs with the
  estimate for the usual order.  A reconstruction that has enough memory only with the usual order therefore still runs.
- **A method that VCD calls is replaced.**  For example, a user can write a subclass with its own projection method.  If
  this method does not have the parameter `kernel_order`, it expects sinograms in the usual order.

### What the kernel order enables for the kernels

The kernel order has three advantages for the kernels.

**In cone beam and multi-axis parallel beam, rows of zeros surround the detector rows.**  A back kernel reads these
zeros where a voxel projects outside the detector rows.  It therefore needs no test for each row, and it computes one
index for all rows of a footprint.  Section 5 shows how much time this saves.  The rows of zeros cost little, because
they are only 3% of the stored rows in the nightly case.  Ordinary parallel beam needs no such rows, because each slice
projects only to its own detector row.

**The first detector row and the number of stored rows are multiples of 16.**  Triton then generates shorter code for
the forward kernel.  With only 3 rows of zeros before the first detector row, the loop over the detector rows would have
311 instead of 243 machine instructions.  One iteration with 128 subsets would take 9.6 s instead of 8.1 s.  mbirtorch
already uses multiples of 16 for the same reason (section 1.51 of `archive/torch_port/active/multigpu_findings.md`).

**A forward projection needs fewer arrays.**  Its kernel adds all batches of views to one array, so mbirtorch needs no
new array for each batch.

**The changed kernels also work with the usual order.**  The copy in each back projection then adds the rows of zeros.
This is the case in `back_project`, for example.  The two kinds of changes could therefore be merged one after the
other.

### Effect on other parts of the code

- **The VCD loop** keeps four arrays in the kernel order: the weights, the error sinogram, the product of these two, and
  the projection of the update.  Apart from the projections, the loop only multiplies and adds their values, so the
  order does not matter there.
- **The other steps of a reconstruction** see the usual shape.  PyTorch can describe the same memory with another shape,
  and this needs no copy.  Every sinogram that mbirtorch returns has the usual shape.
- **MACE** calls `prepare_sino_for_devices` once.  This function places the weights on the GPUs in the usual order, as
  today.  Each call of `prox_map` copies them into the kernel order once.  The part "Memory" below explains this choice.
- **A restart** can use a saved error sinogram, as before.  If an earlier run made it on the same GPU, VCD continues
  with the same memory.
- **The two back projections before the loop** still use the usual order.  They compute the initial image and the
  diagonal of the Hessian, and each of them copies its sinogram once.
- **Direct reconstructions**, `forward_project`, and `back_project` still use the usual order.
- **Several GPUs** each store the views that they own.  In ordinary parallel beam, one back projection then computes
  only some of the slices, so it needs only some of the detector rows.  Today, mbirtorch selects these rows before the
  copy.  On the branch, the function that launches the kernel selects them in the kernel order.
- **The batches of views** of a forward projection in the kernel order have equal size.  The whole output exists before
  the first batch there, and equal batches limit the memory that is needed at the same time.
- **The estimate of the GPU memory** counts the stored rows, which include the rows of zeros.

### Time

The column "Kernel order" of the first table in Section 4 shows the effect of this change alone.  The pages
`experiments/time_stages.md` and `experiments/time_parallel_beam.md` describe these tests.

**The saving depends on the number of subsets.**  Today, VCD makes the copies for each subset, so the kernel order saves
16 ms for each subset in the nightly case.  The three iterations of the nightly's test have 4, 16, and 64 subsets, which
is 84 subsets in total.  The test therefore saves only 1.3 to 1.6 s on one GPU.

**A longer reconstruction saves more.**  From the fourth iteration on, VCD uses 128 subsets by default.  A
reconstruction with 15 iterations has 1,620 subsets, so it saves about 26 s.

### Memory

**The kernel order needs no additional memory in the nightly case.**  The arrays in the kernel order replace the arrays
in the usual order.  For cone beam with weights and with today's kernels, the peak falls from 22.9 GB to 22.2 GB,
because the projections no longer copy batches of views.  The changed kernels need the rows of zeros.  A sinogram then
has 1040 rows instead of 1008, so it needs 0.13 GB more.  With all changes, the peak is 22.6 GB.

**Without weights, the peak falls by 3.1 to 3.5 GB on one GPU.**  A reconstruction without weights makes an array of
ones, which is as large as the sinogram.  It needs this array only for the diagonal of the Hessian, but today it keeps
the array until the end of the VCD loop.  The branch releases the array before the loop.

**Two kinds of reconstructions need more memory than today.**  VCD uses the kernel order for them only if this memory is
free.

- **There are few views on each GPU.**  If a GPU has at most 128 views, all of them are in one batch, and the kernel
  order saves no memory.  For example, a cone beam scan with 100 views, 208 rows, and 160 channels has a peak of 162 MB
  instead of 145 MB.  An MB is 2^20 bytes here, as in the nightly.  We calculated these numbers on a CPU.
- **The weights are already on the GPU.**  This is the case for weights from `prepare_sino_for_devices`.  VCD copies
  them into the kernel order once, and both copies are in GPU memory until the reconstruction ends.

**mbirtorch's estimate of the peak is still higher than the measured peak.**  For cone beam with weights, the estimate
is 23.9 GB on one GPU, and the measured peak is 22.6 GB.  The estimate still counts the copies of a batch of views in
the VCD loop.

**The function `prepare_sino_for_devices` stores the weights in the usual order.**  This function places the weights on
the GPUs before the first reconstruction.  An earlier version of the branch stored them in the kernel order, as we
proposed on 2026-12-25.  The review of the code then showed a disadvantage.  In the kernel order, the weights need
memory for the rows of zeros, because VCD multiplies them by the error sinogram value by value.  This memory stays in
use even if a later reconstruction must use the usual order.  Greg therefore chose the usual order on 2026-12-26.  The
table compares the two ways to store the weights:

| | In the usual order (branch) | In the kernel order (earlier version) |
|---|---|---|
| Copies | One copy in each call of `recon` or `prox_map`, which takes about 9 ms in the nightly case | None |
| Memory of the weights | As today | For cone beam, 3% more than today with 1008 detector rows, and 25% more with 128 rows |
| Additional memory during a call | One copy of the weights.  If this memory is not free, VCD keeps the usual order | None |
| A run that fits in the memory today | It still fits | It can fail if the weights of several scans fill a GPU, for example in MACE with several time frames on one GPU |

The copy takes almost no time.  The usual order also follows Greg's rule that everything that runs today must still run
after a change.

### The number of rows of zeros

A footprint of 3 rows needs 3 rows of zeros on each side, but the branch stores 16 rows before the first detector row.
We tested 3, 8, 16, and 32 rows (`experiments/time_stages.md`).

- **In the nightly case, 8, 16, and 32 rows give the same time.**  One iteration with 128 subsets takes 8.12 to 8.14 s.
  With 3 rows, it takes 9.6 s, because the forward kernel is slower.
- **At the middle sizes of the nightly, more rows of zeros make the back kernel slower.**  At 512 x 448 x 384, a back
  projection of all pixels takes 99.3 ms with 3 rows, 101.4 ms with 8 rows, and 104.6 ms with 16 rows.  Today's kernel
  needs 153 ms.

We keep 16 rows.  This number is also the multiple that mbirtorch uses for all its kernels, so the code needs no new
constant.  With 8 rows, the back projection at the middle size would take 3% less time.

## 9. Decision about CUDA C++ and HIP

**With kernels in C++, a cone beam reconstruction takes about 41% of today's time on an H100 and 28% on an MI210.**
With the branch, it takes 57% and 35%.  These numbers are for 15 iterations of the nightly case on one GPU.  Greg
decided on 2026-12-25 to change the Triton kernels first, and the decision about C++ is open.

### Benefit

We ran test kernels of Section 2 in reconstructions with the branch.  They are shared-memory kernels, and the forward
kernel sorts the pixels.  The same source compiles as CUDA C++ for the H100 and as HIP for the MI210.

The first table shows the parts of the nightly's VCD test for cone beam on one H100.  The percentages are relative to
today.

| Part of the test | Today | Branch | Branch, relative to today | CUDA C++ | CUDA C++, relative to today |
|---|---|---|---|---|---|
| Kernels of the back projections | 22.2 s | 12.3 s | 55% | 8.3 s | 38% |
| Kernels of the forward projections | 17.6 s | 8.7 s | 50% | 4.7 s | 27% |
| Copies of the sinogram, and filling with zeros | 1.6 s | 0.21 s | 13% | 0.18 s | 11% |
| Geometry arrays | 1.1 s | 1.1 s | 101% | 1.1 s | 101% |
| Steps of VCD outside the projections | 2.4 s | 2.5 s | 104% | 2.4 s | 104% |
| Total | 44.8 s | 24.8 s | 55% | 16.8 s | 37% |

**The kernel order of Section 8 saves the copies, so its effect is in the third row.**  The time of the forward kernels
in CUDA C++ includes the sorting of the pixels.

The second table compares both GPUs.  A reconstruction with 15 iterations consists of the nightly's VCD test and 12 more
iterations with 128 subsets.  We calculated its times from these two parts.

| GPU | Test | Today | Branch | Branch, relative to today | C++ | C++, relative to today |
|---|---|---|---|---|---|---|
| H100 | The nightly's VCD test | 44.8 s | 24.8 s | 55% | 16.8 s | 37% |
| H100 | One iteration with 128 subsets | 12.9 s | 7.5 s | 58% | 5.5 s | 42% |
| H100 | 15 iterations, which is mbirtorch's default | 200 s | 114 s | 57% | 82 s | 41% |
| MI210 | The nightly's VCD test | 264 s | 78.0 s | 30% | 57.9 s | 22% |
| MI210 | One iteration with 128 subsets | 56.8 s | 21.0 s | 37% | 16.9 s | 30% |
| MI210 | 15 iterations, which is mbirtorch's default | 945 s | 330 s | 35% | 261 s | 28% |

**C++ helps less in ordinary parallel beam.**  A new forward kernel brings most of the gain there, and it is written in
Triton (Section 7).

### Costs

- **mbirtorch would contain kernels in a second language.**  It would also keep the Triton kernels, because they are
  needed on some computers and for the cases of the next point.  Each change of a kernel would then need two versions.
- **The test kernels do not cover every case.**  They handle footprints of at most 3 channels and 3 rows.  They have no
  squared weights, which the diagonal of the Hessian needs.  In our tests, the Triton kernel of the branch computed this
  diagonal.  Multi-axis parallel beam would need its own kernels, and no test kernels exist for it.
- **The volumes change more than with the Triton kernels.**  In the nightly's VCD test, they differ from those of the
  branch by up to 2.7e-3 of the largest value.  Today's version and the branch differ by up to 3.1e-5.  Rounding can
  explain the larger difference (`experiments/time_on_amd.md`).
- **The sorting of the pixels needs GPU memory.**  On an H100, the peak of the nightly's VCD test is 22.9 GB with these
  kernels and 22.6 GB with the branch.  Sorting fewer views at a time would reduce this number.

### Computers that cannot compile CUDA C++

mbirtorch would compile the kernels with `torch.cuda._compile_kernel`, as our tests did on both GPUs.  This function is
private, so it can change between PyTorch versions.  It also raises an error if it finds no CUDA installation.

**A try clause solves both problems, as Greg proposed on 2026-12-26.**  If the compilation fails, mbirtorch uses the
Triton kernel.  If Triton is not available either, it uses the torch function.  mbirtorch already chooses between Triton
and torch in this way.  In `kernel_availability.py`, it runs each Triton kernel once in a try clause, and it compares
the result with the torch function.  Kernels in CUDA C++ would get the same check.

We would add two things to the try clause:

- **A folder for the headers.**  Many computers have PyTorch but no separate CUDA installation.  The function would
  always fail there, because it looks for the folder of the CUDA headers.  Our kernels do not use these headers, so
  mbirtorch can name any folder.  The test kernels already do this.
- **A line in the log.**  All kernels give the same result to within rounding, and only the time differs.  mbirtorch
  should therefore write in its log which kernels it uses.  Today, it does not report that it uses torch instead of
  Triton.

### Recommendation

We recommend merging the Triton kernels first.  mbirtorch needs them in any case, because they are the fallback.

The kernels in C++ would then still save time.  In the nightly's VCD test, they take 68% of the time of the branch on an
H100, and 74% on an MI210.  In one iteration with 128 subsets, these numbers are 73% and 81%.  Greg and Charlie can then
decide whether this gain is worth a second language.

## 10. Steps

Greg wants no pull request before more discussion and testing (2026-12-25).

### Stages

The branch `claude/faster-projections` of mbirtorch builds the changes in stages.  Section 2.1 of `changes.md` lists the
commits of each stage.

| Stage | Change | State |
|---|---|---|
| 1 | VCD releases its array of ones | Done on 2026-12-25 |
| 2 | The cone beam projections accept a sinogram in the kernel order | Done on 2026-12-25 |
| 3 | VCD keeps its sinograms in the kernel order for cone beam | Done on 2026-12-25 |
| 5 | The changed cone beam kernels | Done on 2026-12-25 |
| 4 | Stages 2 and 3 for both parallel beam geometries | Done on 2026-12-26 |
| 6 | The changed multi-axis kernels, and the back kernel of ordinary parallel beam | Done on 2026-12-26 |

Greg approved stages 1 to 3 on 2026-12-25 and all six stages on 2026-12-26.  Stage 5 came before stage 4, because it
brings the largest gain in the nightly's VCD test.  The two stages do not depend on each other.

After each stage, mbirtorch's test suite ran on one and on two H100s.  We timed one iteration with 128 subsets and the
nightly's VCD test, and we recorded the peak GPU memory.  From stage 3 on, we also timed the nightly's other sizes.

### Reviews

Greg asked for a panel that reviews the code and the documents (2026-12-26).  The reviewers were Claude agents that had
not written the code or the documents.  They reviewed the code up to commit 80f6144 and the documents of that time.  The
later commits have not had such a review.

- **Code.**  Two reviewers checked the six stages, a third one checked the corrections, and a fourth one checked the
  last corrections.  They found no wrong result in any tested case.  They found one index that could overflow for very
  large detectors, more memory than today for detectors with few rows, and subclasses that could fail.  Later commits
  correct these problems, and new tests cover them.  Section 2.1 of `changes.md` lists the commits.
- **Documents.**  Three reviewers checked the facts, the reasoning, and the style of this plan, of `changes.md`, and of
  two pages in `experiments/`.  We corrected what they found, and we ran the additional tests that they proposed.

The reviewers also found three errors that today's version already has, and our tests showed a fourth one.  The branch
does not change them, and we recommend a separate change:

- With `compile_mode='off'`, the reconstruction of a small volume can need more memory than mbirtorch estimates.
- The check of the memory counts some arrays wrongly that are already on a GPU.  For example, it assumes that a
  reconstruction uses the memory of an initial volume again, but the reconstruction makes a copy of this volume.
- `recon` fails for a sinogram that `prepare_sino_for_devices` has divided among more GPUs than there are views.
- In ordinary parallel beam, the sorting of the pixel columns needs about 50 bytes for each pixel column and view, but
  mbirtorch estimates 28 bytes.  With a larger estimate, mbirtorch could refuse a reconstruction that works today, so
  this change needs a decision first.

### Changes after Greg's questions

Greg asked two questions about the changes on 2026-12-26, and each of them led to a change.

- **What prevents a batch of views that is too large for 32-bit integers?**  Only the limit of 2 GiB prevented it, and
  no test would have failed after an increase of this limit.  The launch functions now check the size of each batch, and
  a test checks the limit (Section 2.5 of `changes.md`).
- **Why do prepared weights need more memory in the kernel order?**  In this order, they also have the rows of zeros.
  Greg decided that prepared weights keep the usual order (Section 8, "Memory").

### Changes after the tests on an AMD GPU

Greg approved tests on an MI210 on 2026-12-26, because the collaborators at ORNL mostly have AMD GPUs.  The tests showed
that back projection gained little from stage 5 on this GPU.  This led to two more changes of the kernels, and Greg
approved both on the same day:

- The threads that run together in a back kernel compute adjacent slices (Section 5).
- The forward kernels of cone beam and multi-axis parallel beam use the add instruction of AMD GPUs (Section 6).

The first version of these changes had two problems, and later commits correct them.  In multi-axis parallel beam, the
back kernel became slower on an H100, because its programs computed too many slices.  The size of a program now depends
on the geometry and on the number of slices.  In ordinary parallel beam, the add instruction made the forward kernel
slower on the MI210, so this kernel does not use it.

### Changes after the tests of other kernels

We tested more kernels on 2026-12-26 and 2026-12-27.  Three changes followed from these tests, and Greg approved them on
2026-12-27:

- Ordinary parallel beam has a new forward kernel, which needs no atomic additions (Section 7).
- The back kernel of multi-axis parallel beam reads the center channel instead of a channel with zero weight (Section
  5).
- On the MI210, the back kernel of cone beam does the same, and it can use more registers (Section 5).

The tests of these changes showed two cases with few detector rows that were slower than before, and the last commits
correct them:

- The new forward kernel of ordinary parallel beam now reads several pixel columns at once (Section 7).
- On the MI210, the other two forward kernels now use smaller programs for such detectors (Section 6).

### State of the branch

The branch contains all these changes.  With the last commit, all 527 tests passed on two GPUs of both models.  With
commit 05c5302, all tests also passed on one GPU of both models, except the 31 tests that need two GPUs.
`experiments/time_final_version.md` and `experiments/time_on_amd.md` give the results.

The whole branch is merged into `greg_dev`, which is the branch that the nightly runs (commit 5826e4b, 2026-12-27).  It
is not merged into `prerelease` or `main`.

The nightly of 2026-12-27 measured an earlier merge (commit c96c619), which contains the branch up to commit 83730f1.
All 522 GPU tests passed.  The VCD test for cone beam at the largest size took 24.8 s on one H100, 13.5 s on two, and
9.1 s on four.  The first two times agree with those of Section 4.

### Work before the stages

The first version of the changed cone beam kernels is on the branch `claude/project-thread-nmq2cq`.  Greg approved both
kernel changes on 2026-12-25, and they were tested and timed on the same day.  This branch stays as the reference for
stage 5.

The folder of this plan had the name `faster_cone_back_projection` until 2026-12-26.  Older commits of this repository
use that name.

### Next steps

1. Greg reviews the branch and the documents.  He then decides about a pull request into `prerelease`.
2. Greg and Charlie decide about C++ kernels (Section 9).
3. After a merge, measure mbirtorch's minimum sizes for several GPUs again (Section 4).  The script
   `dev_scripts/measure_min_problem_sizes.py` does this.
4. Before mbirtorch uses Triton 3.10, make sure that its kernels keep the fused instructions.  Such an instruction
   multiplies and adds in one step, and Triton 3.10 will not use them by default.  The changed cone beam kernels would
   then need 14% to 26% more instructions, and today's kernels 8% to 11% more (`experiments/time_final_version.md`).

## 11. Limits of the results

- The tests ran on two GPU models, the H100 and the MI210.  They used at most two GPUs.  Only the nightly has run the
  branch on four GPUs (Section 10).
- On the MI210, we timed the reconstructions at six to eight sizes of the sinogram, depending on the geometry.
- The times after each single change, and the times of the kernels in C++, are those of one scan size on one GPU.
- All tests of multi-axis parallel beam use an elevation of 25 degrees.
- The nightly's sinogram consists of random numbers.  With 128 subsets, VCD enlarges rounding differences for this
  sinogram.  After seven such iterations, the volumes of the branch and of today's version differ by 0.3% to 1.1% in
  cone beam, by 0.5% to 1.0% in multi-axis parallel beam, and by 6% to 10% in ordinary parallel beam.  Two runs of
  today's version differ by about the same amounts.  This test can therefore not show small errors.
- The test kernels for back projection do not compute squared weights.
- In the reconstructions with the changed kernels, the GPU reached its power limit and lowered its clock at some
  moments.  The times may therefore differ on another H100.
