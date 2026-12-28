# Faster projections: plan and evidence

Status: ACTIVE
Updated: 2026-12-28
Code: mbirtorch branch claude/faster-projections (on main ae82c8f, merged into greg_dev, not into prerelease)
Next step: Greg reviews the branch claude/faster-projections and decides the open points at the end of Section 1.

## 1. Summary

The branch `claude/faster-projections` of mbirtorch makes reconstructions faster on two GPU models, the H100 of NVIDIA
and the MI210 of AMD.  We tested an AMD GPU, because the collaborators at ORNL mostly have AMD GPUs.

**On an H100, our main test takes 53% to 64% of today's time.**  On an MI210, it takes 30% to 35% in cone beam and
multi-axis parallel beam, and 64% to 73% in ordinary parallel beam.  "Today" means mbirtorch 0.2.1.

The main test is the VCD test of mbirtorch's nightly performance test, which we call the nightly.  It runs three
iterations.  At its largest size, the sinogram has 1024 views, 1008 rows, and 992 channels.  The nightly itself runs
this test only in cone beam and ordinary parallel beam, and our script also runs it in multi-axis parallel beam.  The
last column of the table gives the time of the branch as a percentage of today's time.

| Geometry | GPUs | Today | Branch | Branch relative to today |
|---|---|---|---|---|
| Cone beam | one H100 | 44.9 s | 24.6 s | 55% |
| Cone beam | two H100s | 24.0 s | 13.4 s | 56% |
| Cone beam | one MI210 | 261 s | 78.0 s | 30% |
| Cone beam | two MI210s | 138 s | 41.8 s | 30% |
| Multi-axis parallel beam | one H100 | 43.4 s | 23.0 s | 53% |
| Multi-axis parallel beam | two H100s | 23.3 s | 12.5 s | 54% |
| Multi-axis parallel beam | one MI210 | 221 s | 75.3 s | 34% |
| Multi-axis parallel beam | two MI210s | 115 s | 39.8 s | 35% |
| Ordinary parallel beam | one H100 | 14.9 s | 9.6 s | 64% |
| Ordinary parallel beam | two H100s | 8.3 s | 5.2 s | 62% |
| Ordinary parallel beam | one MI210 | 59.2 s | 37.9 s | 64% |
| Ordinary parallel beam | two MI210s | 30.2 s | 22.1 s | 73% |

A kernel is a function that runs on the GPU.  mbirtorch uses six kernels here: one for forward projection and one for
back projection in each of the three geometries.  The branch contains three kinds of changes:

- **The VCD loop no longer copies its sinograms.**  The kernels need the sinogram values in another order than the rest
  of mbirtorch.  We call it the kernel order, and we call the other one the usual order.  Today, every projection copies
  the sinogram from one order into the other.  On the branch, the VCD loop keeps its sinograms in the kernel order.
  Section 8 describes this change.
- **The kernels do less work for the same result.**  They compute fewer memory indices.  Three of the six kernels also
  skip the detector channels to which a voxel does not project.
- **The kernels need less time to read and write the GPU memory.**  Two of the three back kernels now read neighboring
  detector rows together.  In the forward kernels, several parts of the GPU can add to the same detector value at the
  same time.  They therefore need a special, slower addition, which is called an atomic addition.  The new forward
  kernel of ordinary parallel beam needs no atomic additions.  On the MI210, the other two forward kernels now use a
  faster instruction for them.

In the cone beam test on one H100, the kernels of the back projections take 12.2 s instead of 22.3 s.  Those of the
forward projections take 8.7 s instead of 17.6 s.  Sections 5 to 7 describe the changes of the kernels.  `changes.md`
explains all changes and shows the code, and its Section 1.1 explains the technical terms.

**A measured scan gains about as much as this test.**  We reconstructed a measured cone beam scan of about the same size
with 15 iterations, which is mbirtorch's default.  This takes 131 s instead of 220 s, which is 60% of today's time.

**The results agree with today's to within rounding.**  In the nightly's VCD test at its largest size, the volumes
differ by at most 9.0e-5 of the largest value.  We compared every 15th pixel column of the volumes.

**The peak GPU memory of this test does not rise.**  Without sinogram weights, it falls by 3.1 to 3.5 GB on one GPU.

**Some reconstructions gain little or nothing.**  Section 4 gives the details:

- With at most 64 detector rows on an H100, 15 iterations take 96% to 106% of today's time.
- At the smallest sizes of the nightly, the VCD test takes up to 7% or 26 ms longer.
- At the middle sizes of the nightly, a second H100 no longer saves time in cone beam and multi-axis parallel beam.
- With four H100s, ordinary parallel beam takes 86% to 92% of today's time at the largest size of the nightly.
- Reconstructions with at most 128 views on each GPU, or with weights that are already on the GPU, need more memory
  (Section 8).

**Two panels have reviewed the branch, and we corrected what they found.**  The second panel found one case with wrong
results.  On an AMD GPU, commit 862ba8c computes wrong forward projections if one projection has at least 16.8 million
pixel columns.  It also found that the new back kernels were slow for larger voxels and for small scans.  Section 10
describes both reviews.

These decisions are open:

| Decision | Our recommendation | Section |
|---|---|---|
| Merge the branch into `prerelease`? | Yes, after the review by Greg and Charlie | 10 |
| Write some kernels in C++? | Decide after the merge.  With test kernels in C++, 15 iterations of the largest cone beam case take 72% of the branch's time on an H100 and 79% on an MI210. | 9 |
| Correct three errors that today's version already has? | Yes, in a separate change | 10 |
| Run the tests of the kernels on GitHub, without a GPU? | Yes, in a separate change.  It needs about 240 lines of test code and 12 minutes for each run. | 10 |
| Raise the memory estimate for the sorting in ordinary parallel beam? | Open, because mbirtorch could then refuse some reconstructions that run today | 10 |

## 2. The test kernels

We first wrote test kernels for cone beam, in order to find out how fast the projections can be.  This section describes
the test kernels, and Section 3 gives their times.  The test kernels themselves are not part of the branch.  For a
review of the branch, continue with Section 4.

The words in parentheses give the language and the status of each kernel:

- **Recommended** means that the branch contains a kernel of this kind.  It handles every footprint size (Sections 5 and
  6).
- **Rejected** means that we do not plan to use the kernel.
- **Deferred** means that the decision is open (Section 9).

A footprint is the set of detector channels and detector rows to which a voxel projects in one view.  Its footprint
weights give the part of the voxel that projects to each of them.  They are not the sinogram weights of a
reconstruction.

A GPU divides the work of a kernel into programs, and many programs run at the same time.  Triton is a language for
kernels.  It supports NVIDIA and AMD GPUs.  Two of the test kernels are written in CUDA C++, and the same source also
compiles as HIP for AMD GPUs.  We call them the C++ kernels.  Sections 2 and 3 describe tests on an H100, and Section 4
gives the results on an AMD GPU.

### Back projection

- **Today's kernel (Triton)** reads 9 detector values for each voxel and view: 3 channels times 3 rows.  On average, 3.7
  of them have a nonzero footprint weight.
- **The short-formula kernel (Triton, recommended)** is today's kernel with shorter formulas for the memory indices and
  the footprint weights.  It reads the same 9 detector values.
- **The buffer kernel (Triton, rejected based on performance)** handles each view in two passes.  For each pixel column
  and each detector row, pass 1 computes the weighted sum of the 3 channels.  It stores these sums in a buffer in GPU
  memory.  Pass 2 computes each voxel from the sums of 3 rows.
- **The shared-memory kernel (C++, deferred)** has the same two passes, but it stores the sums in shared memory.  Shared
  memory is a small, fast memory on the GPU chip.  Triton gives no direct access to it, so this kernel is written in
  C++.

### Forward projection

Many pixel columns project to the same detector values.  The kernels therefore use atomic additions.  An atomic addition
is correct even if several programs add to the same value at the same time, but it is slower than a normal addition.

- **Today's kernel (Triton)** reads 3 voxels for each pixel column, detector row, and view.  It adds the result to 3
  detector channels with atomic additions.
- **The short-index kernel (Triton, recommended)** is today's kernel with shorter formulas for the memory indices.  It
  skips the channels with a footprint weight of zero.  One program computes all rows of 8 pixel columns, instead of
  128 rows.  In a second version, the programs that compute the same pixel columns in 4 successive views run at about
  the same time.  We recommend the second version.
- **The shared-memory kernel (C++, deferred)** copies the voxels of 4 pixel columns into shared memory and computes the
  rows from there.  For each row, it keeps the sums of 3 channels.  It adds a sum to the sinogram only when the next
  pixel column needs another channel.  In a second version, the pixels of each view are first sorted by channel.  VCD
  would need the second version (Section 3).

## 3. Times of the test kernels

**The best C++ kernels take about half of today's time for VCD subsets, and about a quarter for all pixels at once.**
The recommended Triton kernels are in between.  This section gives the times of cone beam projections on one H100
(2026-12-25).

The scan has 1024 views, a detector with 1008 rows and 992 channels, and a volume of 992 x 992 x 1008 voxels.  We call
it the nightly case, because it is the largest size of the nightly.

**We timed each kernel in two ways.**  First, one projection handles all pixels at once.  Second, 128 projections handle
one VCD subset each, and the subsets together contain all pixels.  Each time is the shortest of five runs.  It includes
the geometry arrays and today's copies of the sinogram.

**The time for the 128 subsets is more important for a reconstruction.**  By default, VCD uses 4, 16, and 64 subsets in
its first three iterations and 128 subsets in all later ones.  It projects all pixels at once only before the first
iteration, for example to compute the initial image.

The time of today's two kernels depends on different operations:

- **The number of machine instructions determines the time of the back kernel.**  Only a quarter of its instructions are
  additions and multiplications.  Many of the others compute memory indices.
- **The number of atomic additions determines the time of the forward kernel.**  More than a third of the atomic
  additions add zero.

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

**The time depends mainly on the number of instructions.**  The short-formula kernel shows this, because it has fewer
instructions and the same detector reads.  It has 48% fewer instructions, and all pixels take 36% less time.  With all
pixels at once, every kernel ran at 59% to 74% of the H100's maximum instruction rate.

**The buffer kernel has no advantage.**  It is slower than the short-formula kernel in both tests, and it needs the
additional buffer.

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

**The shared-memory kernel needs sorted pixels for VCD subsets.**  With sorted pixels, successive pixel columns project
to the same channels, and the kernel needs far fewer atomic additions.  Without the sorting, the shared-memory kernel is
slower than the short-index kernel.

**Only the sorting needs additional GPU memory.**  For 128 subsets, it needs 0.02 GB, and the peak is 5.2 GB with every
kernel.  For all pixels at once, it needs 1.2 GB, and the peak rises from 9.2 GB to 10.4 GB.  In the nightly's VCD test,
which starts with 4 subsets, the peak is 22.9 GB with the C++ kernels and 22.6 GB with the branch (Section 9).

## 4. Effect on a reconstruction

**At the nightly's largest size, the branch takes 46% to 64% of today's time on an H100.**  The table shows two tests at
this size.  The nightly's VCD test has three iterations with 4, 16, and 64 subsets.  The other test is one iteration
with 128 subsets, because a longer reconstruction runs most of its iterations with this number.  The column "Kernel
order" shows the change of Section 8 alone, with today's kernels.

| Geometry | Test | GPUs | Today | Kernel order | Branch | Branch relative to today |
|---|---|---|---|---|---|---|
| Cone beam | The nightly's VCD test | 1 | 44.9 s | 43.6 s | 24.6 s | 55% |
| Cone beam | The nightly's VCD test | 2 | 24.0 s | 22.7 s | 13.4 s | 56% |
| Cone beam | One iteration with 128 subsets | 1 | 13.0 s | 11.0 s | 7.5 s | 58% |
| Multi-axis parallel beam | The nightly's VCD test | 1 | 43.4 s | 42.2 s | 23.0 s | 53% |
| Multi-axis parallel beam | The nightly's VCD test | 2 | 23.3 s | 22.0 s | 12.5 s | 54% |
| Multi-axis parallel beam | One iteration with 128 subsets | 1 | 13.0 s | 10.9 s | 7.1 s | 55% |
| Ordinary parallel beam | The nightly's VCD test | 1 | 14.9 s | 13.3 s | 9.6 s | 64% |
| Ordinary parallel beam | The nightly's VCD test | 2 | 8.3 s | 7.2 s | 5.2 s | 62% |
| Ordinary parallel beam | One iteration with 128 subsets | 1 | 6.8 s | 4.6 s | 3.1 s | 46% |

The column "Branch" shows the last version, which is commit 6310a78.

The column "Kernel order" comes from other jobs than the other two columns.  The time of the same test differs from job
to job, by up to 3% on an H100 and by up to 9% on an MI210.  `experiments/time_final_version.md` describes the tests of
the branch.

**In the nightly's VCD test, most of the saving comes from the changed kernels.**  One iteration with 128 subsets needs
more copies than the whole VCD test, which has 84 subsets.  The kernel order therefore saves more time in this
iteration.  In ordinary parallel beam, it saves even more than the changed kernels.

**The gain is about the same with Triton 3.9.**  All other times in this document come from Triton 3.8, but PyTorch 2.15
and 2.16 use Triton 3.9.  With this version, the times of the branch change by less than 1%, and today's version takes
up to 4% longer.

### Parts of one iteration

**The branch shortens the kernels and removes most of the copies.**  The geometry arrays and the other steps of VCD take
as long as today, and they are now almost a third of the iteration.  The table shows the parts of one iteration with 128
subsets for cone beam.  The geometry arrays describe where each pixel column projects on the detector in each view.
mbirtorch computes them again for each subset, because each subset has different pixel columns.

| Part of the iteration | Today | Branch | Branch relative to today |
|---|---|---|---|
| Kernels of the back projections | 4.57 s | 2.49 s | 54% |
| Kernels of the forward projections | 3.68 s | 2.28 s | 62% |
| Copies of the sinogram, and filling with zeros | 2.37 s | 0.33 s | 14% |
| Geometry arrays | 0.73 s | 0.71 s | 97% |
| Steps of VCD outside the projections | 1.61 s | 1.66 s | 103% |
| Total | 12.97 s | 7.47 s | 58% |

### Reconstructions of measured scans

**On two measured scans, the branch takes 57% to 60% of today's time.**  We reconstructed them on one H100 with 15
iterations, which is mbirtorch's default.  The time includes the initial image.  Today's version ran twice, and the
table shows the shorter time.

| Geometry | Sinogram (views, rows, channels) | Volume | Today | Branch | Branch relative to today |
|---|---|---|---|---|---|
| Cone beam | 1050 x 1024 x 1024 | 1024 x 1024 x 1024 | 220 s | 131 s | 60% |
| Ordinary parallel beam | 1313 x 540 x 1280 | 1664 x 1664 x 540 | 150 s | 85 s | 57% |

### Other sizes

The nightly also tests smaller sizes.  The table shows the time of its VCD test on the branch relative to today.  A size
gives the numbers of views, detector rows, and channels.  The nightly does not test every size in every geometry.

| Size | GPUs | Cone beam | Multi-axis parallel beam | Ordinary parallel beam |
|---|---|---|---|---|
| 129 x 113 x 97 | 1 | | 107% | |
| 200 x 208 x 160 | 1 | 99% | | 106% |
| 256 x 224 x 192 | 1 | | 94% | |
| 512 x 448 x 384 | 1 | 69% | 62% | 78% |
| 512 x 448 x 384 | 2 | 82% | 87% | 98% |
| 513 x 449 x 385 | 1 | 66% | 62% | 81% |
| 513 x 449 x 385 | 2 | | 84% | |
| 1024 x 1008 x 992 | 1 | 55% | 53% | 64% |
| 1024 x 1008 x 992 | 2 | 56% | 54% | 62% |

**The smallest scans do not gain.**  The projections take only a small part of their time.  With at most 200 views, the
test takes 1% less time than today in cone beam.  It takes 7% longer in multi-axis parallel beam and 6% longer in
ordinary parallel beam.  The largest difference is 26 ms.  In ordinary parallel beam, the new forward kernel is a
probable cause.  It sorts the pixel columns in more small steps than today's kernel, and their time does not depend on
the number of rows.

**With few detector rows, the branch saves less time on an H100 than on an MI210.**  This table gives the times for 16
detector rows relative to today.  We calculated the times of 15 iterations from those of the other two tests.

| GPU | Test | Cone beam | Multi-axis parallel beam | Ordinary parallel beam |
|---|---|---|---|---|
| H100 | The nightly's VCD test | 85% | 94% | 90% |
| H100 | One iteration with 128 subsets | 109% | 103% | 104% |
| H100 | 15 iterations | 106% | 102% | 102% |
| MI210 | The nightly's VCD test | 44% | 66% | 83% |
| MI210 | One iteration with 128 subsets | 75% | 94% | 93% |
| MI210 | 15 iterations | 67% | 90% | 91% |

**On an H100, reconstructions with at most 64 detector rows take about as long as today.**  15 iterations take 96% to
106% of today's time.  The kernels take less than half of an iteration there, so faster kernels hardly change its time.
The CPU needs more time to start the kernels, and it executes more steps for each start than today.  With 128 rows, 15
iterations of ordinary parallel beam take 93% of today's time.  The pages `time_final_version.md`, `time_on_amd.md`, and
`time_parallel_kernels.md` in `experiments/` describe these tests.

**At the middle sizes, the default number of GPUs is not always the best one on the branch.**  At 512 x 448 x 384,
mbirtorch uses two GPUs by default in cone beam and in multi-axis parallel beam.  With today's version, two GPUs are
faster than one.  The table shows that they are not faster on the branch.

| Geometry | Version | One H100 | Two H100s |
|---|---|---|---|
| Cone beam | Today | 2.00 s | 1.70 s |
| Cone beam | Branch | 1.37 s | 1.40 s |
| Multi-axis parallel beam | Today | 1.89 s | 1.59 s |
| Multi-axis parallel beam | Branch | 1.17 s | 1.39 s |

**With four H100s, the branch saves less time, and in ordinary parallel beam it saves only 8% to 14%.**  At the largest
size, mbirtorch uses four GPUs by default if the computer has them.  This table gives the times of the VCD test in the
nightly.  The nightly has run the changed kernels twice, and the table shows both times.

| Geometry | H100s | Today | Branch, two runs | Branch relative to today |
|---|---|---|---|---|
| Cone beam | 2 | 24.0 s | 13.6 s and 13.6 s | 57% and 56% |
| Cone beam | 4 | 14.5 s | 9.5 s and 9.2 s | 65% and 63% |
| Ordinary parallel beam | 2 | 8.4 s | 5.4 s and 5.2 s | 65% and 63% |
| Ordinary parallel beam | 4 | 5.7 s | 5.2 s and 4.9 s | 92% and 86% |

In ordinary parallel beam, four H100s save only 3% and 7% of the time of two.  The new forward kernel brings little gain
there.  The version before it (commit 83730f1) took 5.2 s on four H100s.  On one H100, the new kernel saves 21%.  We do
not know the reason for the difference.  The new kernel sorts the pixels, so it needs more calls of torch functions for
each launch.  The CPU may therefore limit the time.  We have not tested this.

The file `_min_problem_sizes.py` contains the smallest sizes at which mbirtorch uses two or four GPUs.  They were
measured in August 2026, and mbirtorch already reports that they may be out of date.  They should be measured again
after a merge.

**With larger voxels, the branch saves about the same part of the time as with voxels of the default size.**  The
default size gives footprints of 3 channels and 3 rows.  We repeated the test with voxels of 2 times the default size in
cone beam and of 3 times the default size in multi-axis parallel beam.  Their footprints have 5 channels and 5 rows.
This table gives the times relative to today.

| GPU | Test | Cone beam | Multi-axis parallel beam |
|---|---|---|---|
| H100 | The nightly's VCD test | 60% | 59% |
| H100 | One iteration with 128 subsets | 61% | 58% |
| MI210 | The nightly's VCD test | 25% | 22% |
| MI210 | One iteration with 128 subsets | 30% | 33% |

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

**At the nightly's smallest sizes, the peak rises slightly.**  With at most 200 views, it is at most 11 MB or 5% higher
than today.  At all larger sizes of the nightly, the change of the peak lies between -11% and +1%.

### AMD GPUs

We repeated the tests on an MI210 of Purdue's cluster Negishi.  The supercomputer Frontier at ORNL uses the MI250X,
which has the same architecture.  `experiments/time_on_amd.md` describes these tests.

**mbirtorch works on the MI210.**  All its tests pass with today's version and with the branch.  Those of the branch
also pass on two MI210s.

**On one MI210, the branch takes 30% to 37% of today's time in cone beam and multi-axis parallel beam.**  In ordinary
parallel beam, it takes 49% to 64%.

| Geometry | Test | Today | Branch | Branch relative to today |
|---|---|---|---|---|
| Cone beam | The nightly's VCD test | 261 s | 78.0 s | 30% |
| Cone beam | One iteration with 128 subsets | 56.7 s | 21.0 s | 37% |
| Multi-axis parallel beam | The nightly's VCD test | 221 s | 75.3 s | 34% |
| Multi-axis parallel beam | One iteration with 128 subsets | 60.6 s | 21.3 s | 35% |
| Ordinary parallel beam | The nightly's VCD test | 59.2 s | 37.9 s | 64% |
| Ordinary parallel beam | One iteration with 128 subsets | 22.1 s | 10.9 s | 49% |

On two MI210s, the nightly's VCD test takes 30% of today's time in cone beam, 35% in multi-axis parallel beam, and 73%
in ordinary parallel beam.

These times come from runs without a profiler library of ROCm that PyTorch usually loads.  Section 10 describes a crash
that this library can cause.

**Some changes save much more time on the MI210 than on an H100.**  They concern the back kernels (the last two parts of
Section 5) and the add instruction of the forward kernels (Section 6).  Without these changes, the cone beam test takes
70% of today's time on the MI210 instead of 30%.  On an H100, it takes 61% instead of 55%.

### Agreement with today's results

- **Back projections are identical to today's.**  This holds for all geometries and sizes of the nightly.
- **Forward projections change by rounding in all geometries.**  The changed kernels add the values in another order.
  The nightly compares sample values with a tolerance of 1e-5, and it reports a warning for cone beam and multi-axis
  parallel beam.  It will therefore report warnings once after a merge.
- **The volumes of the nightly's VCD test agree to within rounding.**  At its largest size on one GPU, the largest
  difference is 3.9e-5 of the largest value.  This number holds for both GPU models with Triton 3.8.  With Triton 3.9,
  the largest difference is 9.0e-5.  Two runs of today's version on an H100 differ by up to 1.8e-5.  These numbers come
  from a sample, which contains every 15th row of pixels of the volume.
- **The volumes of the measured scans differ by 7.0e-5 in cone beam and 5.8e-6 in ordinary parallel beam.**  These
  numbers are the root mean square of the difference, divided by the root mean square of the volume.  Two runs of
  today's version differ by 5.4e-5 and 1.3e-6.  Individual voxels of the cone beam scan differ by up to 1.6e-2 of the
  largest value.  Two runs of today's version differ by up to 8.7e-3.
- **With 16 detector rows, the volumes differ more.**  In cone beam, the largest difference is 2.9e-4 of the largest
  value.  A test shows that rounding can explain it, because two runs of today's version differ by as much if one of
  them uses other batches of views.  In multi-axis parallel beam, the largest difference is 6.7e-2.  Two runs of today's
  version differ by up to 1.6e-1 there, so this test cannot show small errors.  Single projections of the two versions
  differ by at most 8.3e-7 in this geometry.

## 5. The changed back kernel

The changed back kernel computes the same sums as today's kernel.  It needs fewer instructions for the memory indices.
The threads that run together also read adjacent values.  Sections 1.4 and 2.5 of `changes.md` explain the changes and
show the code.  Section 8 explains the kernel order and its rows of zeros.

In short, the first three changes for cone beam are:

1. In the kernel order, the sinogram gets rows of zeros on both sides of the detector rows.  The kernel reads these
   zeros where a voxel projects outside the detector, so it needs no test for each row.
2. The kernel computes one index for all rows of a footprint, because these rows are adjacent in memory.
3. The indices of the views and the channels have 32 bits instead of 64 bits.

**Changes 1 and 2 save the most time.**  The table shows the effect of each change.  The instructions are those for each
voxel and view, and we counted them in the compiled kernels.  The times are from one H100.
`experiments/time_changed_kernel.md` describes this test.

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

On the branch, the threads that run together in the back kernels of cone beam and multi-axis parallel beam compute
adjacent slices.  Section 1.4 of `changes.md` calls this back change 5.

**A warp then reads fewer cache lines.**  A warp is a group of threads that execute each instruction together.  It has
64 threads on the MI210 and 32 threads on an H100.  A cache line is the smallest block of memory that a GPU copies into
its caches.  With changes 1 to 3 alone, each thread computes 4 adjacent slices, and the threads of a warp read detector
rows that are far apart.  On the MI210, one read of a warp then needs about 20 cache lines, and the kernel spends most
of its time on these reads.  With adjacent slices, one read needs about 5 cache lines.

One program also computes more slices of fewer pixel columns than before.  The kernel computes the channels and their
weights once for each pixel column, so more slices share this work.  On an H100, the kernel for cone beam then needs 56
instead of 77 instructions for each voxel and view.

**On the MI210, this change saves more than half of the time that the kernels need with changes 1 to 3.**  On an H100,
it saves about a fifth.  The table shows the time of the back kernels in one iteration with 128 subsets.

| GPU | Geometry | Today | With changes 1 to 3 | Relative to today | With adjacent slices too | Relative to today |
|---|---|---|---|---|---|---|
| H100 | Cone beam | 4.55 s | 3.16 s | 69% | 2.48 s | 55% |
| H100 | Multi-axis parallel beam | 4.26 s | 3.23 s | 76% | 2.67 s | 63% |
| MI210 | Cone beam | 23.4 s | 22.4 s | 96% | 9.74 s | 42% |
| MI210 | Multi-axis parallel beam | 29.0 s | 15.9 s | 55% | 6.93 s | 24% |

**The volumes are identical to those of today's kernels.**  `experiments/time_on_amd.md` describes the tests that led to
this change.

### Sizes of the programs

**The best size of a program depends on the voxels and on the scan.**  The second review led to tests of all possible
sizes.  The first version of back change 5 used the same sizes for all voxels.  For voxels of 8 times the default size,
a back projection of one subset then took up to 10 times as long as with the best size.  The branch now follows two more
rules:

- **A thread computes fewer slices of larger voxels.**  A larger voxel projects to more channels and rows, so each slice
  needs more registers.
- **Small launches use small programs.**  If one launch computes fewer than 700,000 voxels, a thread computes at most 2
  slices.  Small scans have such launches.

The sizes for the nightly's largest case did not change.  `experiments/time_block_sizes.md` describes the tests.

### Faster reads of the sinogram

Two more changes shorten the time in which the back kernels wait for detector values.  Greg approved them on
2026-12-27.  Section 1.4 of `changes.md` calls them back changes 6 and 7.

- **Center channel.**  The kernel reads three channels for each voxel, but on average the voxel projects to only two of
  them.  With the change, the kernel reads the center channel a second time instead of a channel with a footprint weight
  of zero.  The center channel is already in the cache.  This applies to multi-axis parallel beam on all GPUs, and to
  cone beam on the MI210.
- **More registers on an AMD GPU.**  A register holds one value for each thread of a warp.  The compiler for AMD GPUs
  uses few registers for each warp, so that many warps can run at the same time.  The cone beam kernel then has no
  register for the next value until the last one has arrived.  It therefore waits for almost every read.  With the
  change, the compiler plans for 3 warps on each processor of the MI210, and each warp can use more registers.  The
  kernel then starts many reads before it waits.

**On the MI210, these changes save 14% to 18% of the time in cone beam and 5% to 8% in multi-axis parallel beam.**  On
an H100, they save 2% in multi-axis parallel beam.  These numbers are for the nightly's VCD test and for one iteration
with 128 subsets.

**The back projections are identical to those before the changes.**  The cone beam kernel for NVIDIA GPUs has neither of
these two changes.  With the first one, the nightly's VCD test took 2% longer on an H100.  The second one applies only
to AMD GPUs.  `experiments/time_back_kernel_loads.md` describes the tests that led to these changes.

## 6. The changed forward kernel

The changed forward kernel needs fewer atomic additions and fewer instructions.  Sections 1.5 and 2.5 of `changes.md`
explain the changes and show the code.  In short, there are four changes for cone beam:

1. The kernel computes one index for all slices that it reads, and one comparison tests the range of the slices.
2. The kernel makes no atomic additions for channels with a footprint weight of zero.
3. One program computes all detector rows, so it reads the geometry arrays only once.
4. The programs that compute the same pixel columns in 4 successive views run at about the same time.  They read nearly
   the same voxels, and the L2 cache then holds many of them.  A read from this cache is faster than a read from the GPU
   memory.

The table shows the effect of each change.  The instructions and the atomic additions are those for each pixel, row, and
view.  `experiments/time_changed_forward_kernel.md` describes this test.

| Version of the kernel | Instructions | Atomic additions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|---|
| Today's kernel | 125 | 3.0 | 4.80 s | 5.28 s |
| With change 1 | 90 | 3.0 | 4.80 s | 5.14 s |
| With changes 1 and 2 | 91 | 1.9 | 3.44 s | 4.27 s |
| With changes 1, 2, and 3 | 66 | 1.9 | 2.77 s | 3.81 s |
| With changes 1, 2, 3, and 4 | 66 | 1.9 | 2.31 s | 3.85 s |

**The time of today's kernel depends mainly on its atomic additions.**  Change 1 removes 28% of the instructions, but it
saves almost no time.  Change 2 removes 37% of the atomic additions, and it saves the most time.

**With fewer atomic additions, the instructions matter too.**  Change 3 removes another 27% of the instructions, and it
makes both projections faster.

**Change 4 helps if the L2 cache cannot hold the voxels that one projection reads.**  For all pixels at once, these
voxels need 3.1 GB, and the projection takes 17% less time with change 4.  For 128 subsets, the voxels of one subset
need only 24 MB, and the L2 cache of the H100 (50 MB) can already hold them.  The projections then take 1% longer with
change 4.  With 4 subsets, which is the smallest default number, the voxels of one subset need 0.8 GB.  We therefore
expect that change 4 saves time for 4 subsets.  We have not measured this.

**We use groups of 4 views.**  A projection of all pixels at once takes 2.32 s with groups of 4 views.  It takes 2.50 s
with 2 views, 2.38 s with 8 views, and 3.16 s with 16 views.

**The results agree with today's to within rounding.**  They cannot be identical, because the order of the atomic
additions changes from run to run.  The kernel still handles every footprint size.

### The add instruction of AMD GPUs

This change makes the forward kernels for cone beam and multi-axis parallel beam faster on the MI210, the MI250, and the
MI250X.  It changes nothing on an H100.  Section 1.5 of `changes.md` calls it forward change 6.

Triton compiles an atomic addition to a loop for these GPUs.  The loop reads the value and adds to it.  It writes the
sum if no other program has changed the value since the read.  Otherwise, it starts again.  The GPUs also have an
instruction that adds in one step.  Triton does not use it, because it gives wrong results in memory that the GPU and
the CPU can use at the same time.  PyTorch stores its tensors in the GPU's own memory, and the instruction gives the
right result there.

The kernels now contain the instruction as assembly code.  Triton has a documented function for this purpose,
`tl.inline_asm_elementwise`.  We also tested a change of the code that Triton generates.  It gives a similar time, but
it needs parts of Triton that are not documented.

**The instruction saves almost a third of the time of these kernels.**  The table shows the time of the forward kernels
on the MI210 in one iteration with 128 subsets.

| Geometry | Today | Without the instruction | Relative to today | With the instruction | Relative to today |
|---|---|---|---|---|---|
| Cone beam | 21.4 s | 13.6 s | 63% | 9.19 s | 43% |
| Multi-axis parallel beam | 19.9 s | 14.7 s | 74% | 10.3 s | 52% |

**The results agree with today's to within rounding.**

**The assembly code needs one precaution.**  Every thread adds its value, even if several threads hold the same value.
The sum would then be too large.  This happens if a program has more threads than values.  The small programs for
detectors with few rows therefore get fewer warps.

mbirtorch compares each kernel with its torch code before the first use.  Since the second review, this check also runs
the large programs that a real scan needs.  It would therefore find such an error in the smallest and in the largest
programs.  The tests cover the sizes in between.

## 7. Parallel beam

All changes of the kernels apply to multi-axis parallel beam, except the one for more registers (Section 5).  Ordinary
parallel beam gets the kernel order of Section 8, one change of its back kernel, and a new forward kernel.
`experiments/time_parallel_beam.md` describes the first tests of this section.

### Multi-axis parallel beam

**The kernels have the same structure as those of cone beam, so they get the same changes.**  The forward kernel also
gets a fifth change.  It reads fewer slices for each detector row.  In the nightly case, it reads 5 slices today, but at
most 3 of them have a nonzero footprint weight.  The other 2 slices are a margin against rounding errors, and
Section 1.5 of `changes.md` explains why this margin is not needed.

The next two tables show the effect of each change on one H100.  Each row adds one change to the row above it.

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
projection takes 37% less time.  For all pixels at once, back projection takes 37% less time, and forward projection
takes 54% less time.  These tests ran before the back kernel got the change for adjacent slices.

### Ordinary parallel beam

**The back kernel skips the channels with a footprint weight of zero.**  The projections of 128 subsets then take 1.92 s
instead of 2.30 s.  A projection of all pixels at once takes 0.63 s instead of 0.75 s.  The first two changes of
Section 5 are not needed, because each detector row belongs to one slice here.

### A new forward kernel for ordinary parallel beam

**The new kernel needs no atomic additions.**  In today's kernel, several programs add to the same detector channel, so
these additions must be atomic.  With the new kernel, each program computes 16 neighboring channels of one view, and no
other program writes these channels.  mbirtorch first sorts the pixel columns of each view by channel, as it does
today.  A program then goes through the pixel columns that project to its channels.  It writes a channel when no later
pixel column projects to it.  Section 1.5 of `changes.md` calls this forward change 7.

**With at most 128 detector rows, a program reads 8 or 16 pixel columns at once.**  With so few rows, a single pixel
column gives the threads of a program too little work.

**The new kernel reduces the time of 15 iterations from 66% to 49% of today's time on an H100, and from 65% to 52% on an
MI210.**  The table shows its times for the nightly case on one GPU.  A reconstruction with 15 iterations consists of
the nightly's VCD test and 12 more iterations with 128 subsets, and we calculated its times from these two parts.

| GPU | Test | Today | Branch | Branch relative to today |
|---|---|---|---|---|
| H100 | One iteration with 128 subsets | 6.76 s | 3.13 s | 46% |
| H100 | The nightly's VCD test | 14.8 s | 9.54 s | 64% |
| H100 | 15 iterations | 95.9 s | 47.2 s | 49% |
| MI210 | One iteration with 128 subsets | 22.1 s | 10.9 s | 49% |
| MI210 | The nightly's VCD test | 59.2 s | 37.9 s | 64% |
| MI210 | 15 iterations | 325 s | 169 s | 52% |

**This gain does not need C++.**  Greg asked on 2026-12-27 whether kernels in C++ would help ordinary parallel beam.  We
wrote new kernels in C++ and in Triton, and we timed them on both GPUs.  The new kernel is the best one of them for
partitions with many subsets, and it is written in Triton.  `experiments/time_parallel_kernels.md` describes these
tests.

**More new kernels would save 4% of the time of 15 iterations on an H100 and up to 10% on an MI210.**  Two more kernels
are possible:

- A second forward kernel reads each voxel once for a group of 2 or 4 neighboring views, so it reads less from the GPU
  memory.  It is faster for partitions with few subsets, which VCD uses only in the first iterations.  With this kernel
  in C++, 15 iterations take 4% less time than with the new kernel alone.  This holds for both GPUs.
- A new back kernel uses the same method.  On an H100, it made reconstructions slower.  On an MI210, both kernels
  together save 10% of the time of 15 iterations in C++, and 7% in Triton.

**On an H100 with at most 128 detector rows, another kernel would be faster.**  mbirtorch already contains a forward
kernel without the sorting (`MBIRTORCH_SORTED_FORWARD=0`).  With this kernel, 15 iterations take 88% to 92% of today's
time with 16 to 128 rows, and the branch takes 93% to 105% in the same tests.  On an MI210, this kernel is much slower.
We kept one kernel for both GPUs, because the difference is at most 2.5 s.

### Changes that we tested and removed

Four changes of the back kernels reduced the number of instructions, but they saved too little time or none.  Two of
them skipped the channels with a footprint weight of zero in cone beam and in multi-axis parallel beam.  The other two
used 32-bit indices in ordinary parallel beam.  We removed all four.  We also removed the add instruction of AMD GPUs
from ordinary parallel beam, because it saved no time there.

## 8. Copies of the sinogram

The VCD loop needs no copies if it keeps its sinograms in the kernel order.  Greg asked on 2026-12-25 how to reduce the
time of the copies.  This section describes today's copies, the new approach, and its effects.  `changes.md`
explains the kernel order in more detail and shows the code.

### Today's copies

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
about 0.25 s for 128 subsets.  The new forward kernel of ordinary parallel beam does not need these zeros (Section 1.5
of `changes.md`).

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
the forward kernel.  A footprint of 3 rows needs only 3 rows of zeros on each side.  But with 3 rows, one iteration with
128 subsets took 9.6 s instead of 8.1 s in an earlier version of the branch.  With 8, 16, and 32 rows, it took the same
time.  `experiments/time_stages.md` describes this test.

**A forward projection needs fewer arrays.**  Its kernel adds all batches of views to one array, so mbirtorch needs no
new array for each batch.

**The changed kernels also work with the usual order.**  The copy in each back projection then adds the rows of zeros.
This is the case in `back_project`, for example.

### Effect on other parts of the code

- **The VCD loop** keeps four arrays in the kernel order: the weights, the error sinogram, the product of these two, and
  the projection of the update.  Apart from the projections, the loop only multiplies and adds their values, so the
  order does not matter there.
- **The other steps of a reconstruction** use the usual shape.  PyTorch can describe the same memory with another shape,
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
- **The batches of views** of a forward projection in the kernel order have equal size (Section 1.7 of `changes.md`).
- **The estimate of the GPU memory** counts the stored rows, which include the rows of zeros.

### Time

The column "Kernel order" of the first table in Section 4 shows the effect of this change alone.  The pages
`experiments/time_stages.md` and `experiments/time_parallel_beam.md` describe these tests.

**The saving depends on the number of subsets.**  Today, VCD makes the copies for each subset, so the kernel order saves
16 ms for each subset in the nightly case.  The three iterations of the nightly's test have 4, 16, and 64 subsets, which
is 84 subsets in total.  The kernel order therefore saves only 1.3 to 1.6 s in this test on one GPU.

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
the GPUs before the first reconstruction.  Greg chose the usual order on 2026-12-26, because everything that runs today
must still run after a change.  In the kernel order, the weights would need more memory for the rows of zeros, and this
memory would stay in use between the reconstructions.  In the usual order, each reconstruction makes one copy of the
weights, which takes about 9 ms in the nightly case.  Section 1.7 of `changes.md` compares both ways.

## 9. Decision about kernels in C++

**We recommend merging the Triton kernels first, and deciding about C++ afterwards.**  mbirtorch needs the Triton
kernels in any case, because it would use them where it cannot compile C++.  Greg decided on 2026-12-25 to change the
Triton kernels first, and the decision about C++ is open.

**With test kernels in C++, 15 iterations take 72% of the branch's time on an H100 and 79% on an MI210.**  This holds
for the nightly case in cone beam on one GPU.  Greg and Charlie can decide whether this gain is worth a second language.

### Benefit

We ran the C++ kernels of Section 2 in reconstructions with the branch.  They store intermediate sums in shared memory,
and the forward kernel sorts the pixels.  The same source compiles as CUDA C++ for the H100 and as HIP for the MI210.

The first table shows the parts of the nightly's VCD test for cone beam on one H100.  The percentages are relative to
today.

| Part of the test | Today | Branch | Branch, relative to today | C++ | C++, relative to today |
|---|---|---|---|---|---|
| Kernels of the back projections | 22.3 s | 12.2 s | 55% | 8.3 s | 37% |
| Kernels of the forward projections | 17.6 s | 8.7 s | 50% | 4.7 s | 27% |
| Copies of the sinogram, and filling with zeros | 1.6 s | 0.21 s | 13% | 0.18 s | 11% |
| Geometry arrays | 1.1 s | 1.1 s | 100% | 1.1 s | 100% |
| Steps of VCD outside the projections | 2.4 s | 2.4 s | 103% | 2.4 s | 104% |
| Total | 44.9 s | 24.6 s | 55% | 16.8 s | 37% |

**The kernel order of Section 8 saves the copies, so its effect is in the third row.**  The time of the forward kernels
in C++ includes the sorting of the pixels.

The second table compares both GPUs.  A reconstruction with 15 iterations consists of the nightly's VCD test and 12 more
iterations with 128 subsets.  We calculated its times from these two parts.

| GPU | Test | Today | Branch | Branch, relative to today | C++ | C++, relative to today | C++, relative to the branch |
|---|---|---|---|---|---|---|---|
| H100 | The nightly's VCD test | 44.9 s | 24.6 s | 55% | 16.8 s | 37% | 68% |
| H100 | One iteration with 128 subsets | 13.0 s | 7.47 s | 58% | 5.46 s | 42% | 73% |
| H100 | 15 iterations, which is mbirtorch's default | 201 s | 114 s | 57% | 82.3 s | 41% | 72% |
| MI210 | The nightly's VCD test | 261 s | 78.0 s | 30% | 57.9 s | 22% | 74% |
| MI210 | One iteration with 128 subsets | 56.7 s | 21.0 s | 37% | 16.9 s | 30% | 81% |
| MI210 | 15 iterations, which is mbirtorch's default | 941 s | 330 s | 35% | 261 s | 28% | 79% |

The times of the C++ kernels come from other jobs than the times of today's version and of the branch.  The percentages
are therefore uncertain by a few percent.

**C++ helps less in ordinary parallel beam.**  A new forward kernel in Triton brings most of the gain there.  Two more
kernels in C++ would save 4% of the time of 15 iterations on an H100 and 10% on an MI210 (Section 7).

### Costs

- **mbirtorch would contain kernels in a second language.**  It would also keep the Triton kernels, because they are
  needed on some computers and for the cases of the next point.  Each change of a kernel would then need two versions.
- **The test kernels do not cover every case.**  They handle footprints of at most 3 channels and 3 rows.  They have no
  squared weights, which the diagonal of the Hessian needs.  In our tests, the Triton kernel of the branch computed this
  diagonal.  Multi-axis parallel beam would need its own kernels, and no test kernels exist for it.
- **The volumes change more than with the Triton kernels.**  In the nightly's VCD test, they differ from those of the
  branch by up to 2.7e-3 of the largest value.  Today's version and the branch differ by up to 3.9e-5.  Rounding can
  explain the larger difference (`experiments/time_on_amd.md`).
- **The C++ kernels need other settings for each GPU model.**  With the settings for the H100, the nightly's VCD test
  took 82.5 s on the MI210.  With new settings, it took 57.9 s.
- **The sorting of the pixels needs GPU memory.**  On an H100, the peak of the nightly's VCD test is 22.9 GB with these
  kernels and 22.6 GB with the branch.  Sorting fewer views at a time would reduce this number.

### Computers that cannot compile C++

mbirtorch would compile the kernels with `torch.cuda._compile_kernel`, as our tests did on both GPUs.  This function is
private, so it can change between PyTorch versions.  It also raises an error if it finds no CUDA installation.

**A try clause solves both problems, as Greg proposed on 2026-12-26.**  If the compilation fails, mbirtorch uses the
Triton kernel.  If Triton is not available either, it uses the torch function.  mbirtorch already chooses between Triton
and torch in this way.  In `kernel_availability.py`, it runs each Triton kernel once in a try clause, and it compares
the result with the torch function.  Kernels in C++ would get the same check.

We would add two things to the try clause:

- **A folder for the headers.**  Many computers have PyTorch but no separate CUDA installation.  The function would
  always fail there, because it looks for the folder of the CUDA headers.  Our kernels do not use these headers, so
  mbirtorch can name any folder.  The test kernels already do this.
- **A line in the log.**  All kernels give the same result to within rounding, and only the time differs.  mbirtorch
  should therefore write in its log which kernels it uses.  Today, it does not report that it uses torch instead of
  Triton.

## 10. State and next steps

### State of the branch

**The branch `claude/faster-projections` ends at commit 06b7cc9, and all its tests pass.**  It starts at mbirtorch 0.2.1
(commit ae82c8f).  The last five commits do not change what the code computes, so we ran the tests on the clusters with
the commit before them, 6310a78.  All 593 tests passed on two MI210s.  On one H100, all 562 tests that need only one GPU
passed.  On two H100s, all 549 tests of the earlier commit ec4f780 passed.  `experiments/time_final_version.md` and
`experiments/time_on_amd.md` give the results.

**The branch `greg_dev` contains all these changes.**  The nightly runs `greg_dev`, and it measured commit 9a6f8f2
(merge 687707a) in the evening of 2026-12-27.  All 601 GPU tests passed on H100s, including those that need two GPUs.
The next nightly, on 2026-12-28, ran the smaller set of tests, and all 389 passed.  These numbers include tests of other
changes in `greg_dev`.  The times on one and two H100s agree with those of Section 4, which also gives the times on
four.  The branch is not merged into `prerelease` or `main`.

Greg wants no pull request before more discussion and testing (2026-12-25).

### Next steps

1. Greg reviews the branch and the documents.  He then decides about a pull request into `prerelease`.
2. Greg and Charlie decide about kernels in C++ (Section 9).
3. After a merge, measure mbirtorch's minimum sizes for several GPUs again (Section 4).  The script
   `dev_scripts/measure_min_problem_sizes.py` does this.  Before that, find out why four H100s are hardly faster than
   two in ordinary parallel beam.
4. Decide whether the automatic tests on GitHub should run the kernels.  They run without a GPU, so they skip all tests
   of the kernels today.  Triton can also interpret a kernel on a CPU, and we used this in the second review.  It would
   need about 240 lines of test code and 12 minutes for each run.
5. Before mbirtorch uses Triton 3.10, make sure that its kernels keep the fused instructions.  Such an instruction
   multiplies and adds in one step, and Triton 3.10 will not use them by default.  The changed cone beam kernels would
   then need 14% to 26% more instructions, and today's kernels 8% to 11% more (`experiments/time_final_version.md`).

### Errors in today's version

The reviews and our tests found four errors that mbirtorch 0.2.1 already has.  The branch does not change them.  We
recommend correcting the first three in a separate change:

- With `compile_mode='off'`, the reconstruction of a small volume can need more memory than mbirtorch estimates.
- The memory check is wrong for some arrays that are already on a GPU.  For example, it assumes that a reconstruction
  uses the memory of an initial volume again, but the reconstruction makes a copy of this volume.
- `recon` fails for a sinogram that `prepare_sino_for_devices` has divided among more GPUs than there are views.

The fourth error needs a decision first.  In ordinary parallel beam, the sorting of the pixel columns needs about
50 bytes for each pixel column and view, but mbirtorch estimates 28 bytes.  With a larger estimate, mbirtorch could
refuse a reconstruction that runs today.

### A crash on AMD GPUs

**On the MI210, some of our timing tests crashed because of a library that PyTorch loads.**  It is ROCm's profiler
library.  The crash needs three things: the library, a program that records CUDA events, and other work that starts
while a kernel runs.  mbirtorch records such events when it uses several GPUs, also in version 0.2.1.

**mbirtorch itself did not crash.**  Its tests and the nightly's VCD test finished on two MI210s with this library.  If
a user reports such a crash, the environment variable `ROCPROFILER_REGISTER_ENABLED=0` prevents the loading of the
library.  `experiments/time_parallel_kernels.md` describes the tests.

### Reviews

Greg asked for two reviews of the code and the documents.  The reviewers were Claude agents that had not written them.

**The first review covered the branch up to commit 80f6144 (2026-12-26).**  The reviewers found no wrong result in any
tested case.  They found three problems: an index that could overflow for very large detectors, a higher memory use than
today for detectors with few rows, and subclasses that could fail.  Later commits correct these problems, and new tests
cover them.

**The second review covered the next ten commits, up to 862ba8c (2026-12-27).**  It had five reviewers.  They found one
case with wrong results, and a test on an MI210 confirmed it.  On an AMD GPU, the forward projection of commit 862ba8c
is wrong if it has too many pixel columns.  The limit is 16.8 million in cone beam and 33.5 million in multi-axis
parallel beam.  At the default voxel size, a volume has 16.8 million pixel columns if the detector has about 4,600
channels.  `experiments/time_on_amd.md` describes this error.

The reviewers also found these problems:

- The back kernels took up to 10 times as long as necessary for larger voxels, and up to 9 times for small scans
  (Section 5).
- The tests did not run some of the new programs.
- The check of each kernel at its first use ran only the smallest programs.
- The cone beam kernels skipped negative footprint weights, but today's kernels use them.  Only pixel columns behind the
  X-ray source have such weights.
- The documents had some errors and unclear sentences.

Later commits correct the problems in the code, and new tests cover them (Section 2.1 of `changes.md`).  No panel has
reviewed these commits.

### History

Section 2.1 of `changes.md` lists all commits in the order of the work, and it says what led to each group of commits.
The first version of the changed cone beam kernels is on the branch `claude/project-thread-nmq2cq`.  The folder of this
plan had the name `faster_cone_back_projection` until 2026-12-26.  Older commits of this repository use that name.

## 11. Limits of the results

- The tests ran on two GPU models, the H100 and the MI210.  They used at most two GPUs.  Only the nightly has run the
  branch on four GPUs (Section 4).
- On the MI210, we timed only six to eight sizes of the sinogram in each geometry.
- The times of the branch on the MI210 come from runs with `ROCPROFILER_REGISTER_ENABLED=0`, which users do not have.
  In ordinary parallel beam, the sorting of the pixel columns is faster with this variable.  We did not measure how much
  this changes the time of a reconstruction.
- The times after each single change, and the times of the kernels in C++, are those of one scan size on one GPU.
- All tests of multi-axis parallel beam use an elevation of 25 degrees.
- Most tests use voxels of the default size.  For larger voxels, we timed the kernels with seven other sizes, and we
  timed whole reconstructions with one size in each geometry.  We tested no smaller voxels.
- The nightly's sinogram consists of random numbers.  With 128 subsets, VCD enlarges rounding differences for this
  sinogram.  After seven such iterations, the volumes of the branch differ from today's by 0.3% to 1.1% in cone beam and
  by 0.5% to 2.1% in multi-axis parallel beam.  In ordinary parallel beam, they differ by 5% to 10%.  Two runs of
  today's version differ by about the same amounts.  This test can therefore not show small errors.
- The test kernels for back projection do not compute squared weights.
- In the reconstructions with the changed kernels, the GPU reached its power limit and lowered its clock at some
  moments.  The times may therefore differ on another H100.
