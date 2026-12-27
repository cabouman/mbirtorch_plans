# Timing of the last version

Status: run on 2026-12-27 on H100s of gautschi.

## Question

How much time and GPU memory does the last version of the branch `claude/faster-projections` save?  Does it agree with
today's version, and do mbirtorch's tests pass?

- **Time.**  On one GPU, the nightly's VCD test at the largest size takes 55% of today's time in cone beam, 53% in
  multi-axis parallel beam, and 64% in ordinary parallel beam.
- **Memory.**  The peak GPU memory of this test falls by 0.3 to 0.8 GB with weights and by 3.1 to 3.5 GB without
  weights.
- **Agreement.**  The volumes of this test agree to within rounding, and all tests of mbirtorch pass.

## Method

The last version contains all six stages, the corrections after the reviews of the code, two changes that followed from
Greg's questions, and ten commits that followed from later tests.  Section 2.1 of `changes.md` lists its commits.  The
case and the workloads are those of `time_stages.md` and `time_parallel_beam.md`.

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| The version before the last changes | `branch` | 83730f1 |
| The last version without the changes for few detector rows | `new_kernels` | 05c5302 |
| The last version | `last_kernels` | 862ba8c |

The last changes are six commits:

1. **Ordinary parallel beam has a new forward kernel without atomic additions.**  `time_parallel_kernels.md` describes
   the tests that led to it.
2. **The back kernel for multi-axis parallel beam reads no channel with zero weight.**  `time_back_kernel_loads.md`
   describes the tests that led to this change and to the next one.
3. **The back kernel for cone beam changes only on the MI200 series of AMD GPUs.**  On an H100, it is the same before
   and after the last changes.
4. **Three commits change the forward kernels for detectors with few rows.**  In ordinary parallel beam, the new kernel
   reads several pixel columns at once if there are at most 128 rows (`time_parallel_kernels.md`).  On the MI200 series,
   the kernels of the other two geometries use smaller programs if there are at most 64 rows (`time_on_amd.md`).  On an
   H100, this change concerns only cone beam with at most 16 rows.

**The tables of this page contain the times of commit 05c5302.**  The last three commits change nothing for detectors
with more than 128 rows.  Job 21536064 compared both versions of ordinary parallel beam at the nightly's largest size.
The VCD test took 9.39 s with the last commit and 9.43 s with commit 05c5302, and one iteration took 3.08 s and 3.10 s.
The text therefore calls commit 05c5302 the last version too.

`time_on_amd.md` gives the times on an AMD GPU.

| Job | GPUs | Content |
|---|---|---|
| 21523766 | 1 | mbirtorch's test suite, and reconstructions, single projections, and a detector with 16 rows in all geometries |
| 21523919 | 2 | mbirtorch's test suite, and the nightly's tests of all three geometries |
| 21524285 | 1 | Reconstructions without weights, and two measured scans |
| 21523768 | 1 | mbirtorch's test suite and reconstructions in both parallel beam geometries, with Triton 3.9.0 |
| 21536064 | 2 | mbirtorch's test suite with the last commit, ordinary parallel beam with 16 to 1008 detector rows, and cone beam with 16 rows |
| 21466542 | 1 | The effect of rounding on a detector with 16 rows, with the version before the last changes |
| 21466543 | 1 | Reconstructions in cone beam with Triton 3.9.0, with the version before the last changes |

All jobs used torch 2.14.1+cu132.  The jobs with Triton 3.9.0 are marked, and all others used Triton 3.8.0.  The files
are in `results/`, and each file name starts with `h100_job_` and the number of the job.  Jobs 21466539 to 21466543
tested the version before the last changes in the same way, and their files are in the same folder.

A GB is 10^9 bytes, and an MB is 2^20 bytes, as in the nightly.

## Reconstructions on one GPU

**One iteration with 128 subsets.**  This is the workload `iteration`.  The times are in seconds.

| Geometry | Part | Today | Last version | Relative to today |
|---|---|---|---|---|
| Cone beam | Back projections | 6.01 | 2.92 | 49% |
| Cone beam | Forward projections | 5.31 | 2.88 | 54% |
| Cone beam | Everything else | 1.61 | 1.66 | 103% |
| Cone beam | Total | 12.93 | 7.46 | 58% |
| Multi-axis parallel beam | Back projections | 5.50 | 2.71 | 49% |
| Multi-axis parallel beam | Forward projections | 5.84 | 2.73 | 47% |
| Multi-axis parallel beam | Everything else | 1.61 | 1.66 | 103% |
| Multi-axis parallel beam | Total | 12.95 | 7.09 | 55% |
| Ordinary parallel beam | Back projections | 2.30 | 0.87 | 38% |
| Ordinary parallel beam | Forward projections | 2.86 | 0.65 | 23% |
| Ordinary parallel beam | Everything else | 1.61 | 1.61 | 100% |
| Ordinary parallel beam | Total | 6.76 | 3.13 | 46% |

**The three workloads with all three versions.**  `recon` is the nightly's VCD test with weights, and
`recon_unweighted` is the same test without weights.  The times are in seconds.

| Geometry | Test | Today | Before the last changes | Relative to today | Last version | Relative to today |
|---|---|---|---|---|---|---|
| Cone beam | `iteration` | 12.93 | 7.48 | 58% | 7.46 | 58% |
| Cone beam | `recon` | 44.77 | 24.74 | 55% | 24.74 | 55% |
| Cone beam | `recon_unweighted` | 44.10 | 23.93 | 54% | 23.95 | 54% |
| Multi-axis parallel beam | `iteration` | 12.95 | 7.23 | 56% | 7.09 | 55% |
| Multi-axis parallel beam | `recon` | 43.47 | 23.59 | 54% | 23.07 | 53% |
| Multi-axis parallel beam | `recon_unweighted` | 42.64 | 22.78 | 53% | 22.26 | 52% |
| Ordinary parallel beam | `iteration` | 6.76 | 4.26 | 63% | 3.13 | 46% |
| Ordinary parallel beam | `recon` | 14.93 | 12.17 | 82% | 9.60 | 64% |
| Ordinary parallel beam | `recon_unweighted` | 14.07 | 11.32 | 80% | 8.76 | 62% |

**Peak GPU memory in GB.**

| Geometry | Test | Today | Last version | Relative to today |
|---|---|---|---|---|
| Cone beam | `iteration` | 21.34 | 20.72 | 97% |
| Cone beam | `recon` | 22.93 | 22.59 | 99% |
| Cone beam | `recon_unweighted` | 22.93 | 19.47 | 85% |
| Multi-axis parallel beam | `iteration` | 21.33 | 20.71 | 97% |
| Multi-axis parallel beam | `recon` | 22.53 | 22.28 | 99% |
| Multi-axis parallel beam | `recon_unweighted` | 22.53 | 19.47 | 86% |
| Ordinary parallel beam | `iteration` | 21.34 | 20.32 | 95% |
| Ordinary parallel beam | `recon` | 22.83 | 22.05 | 97% |
| Ordinary parallel beam | `recon_unweighted` | 22.83 | 19.34 | 85% |

**Largest difference between the volumes of the last version and of today's version.**  It is relative to the largest
value of the volume.  For `iteration`, the volumes are compared after seven iterations with 128 subsets.

| Geometry | Test | Difference |
|---|---|---|
| Cone beam | `iteration` | 5.4e-3 |
| Cone beam | `recon` | 1.4e-5 |
| Cone beam | `recon_unweighted` | 3.1e-5 |
| Multi-axis parallel beam | `iteration` | 7.0e-3 |
| Multi-axis parallel beam | `recon` | 1.0e-5 |
| Multi-axis parallel beam | `recon_unweighted` | 8.5e-6 |
| Ordinary parallel beam | `iteration` | 9.6e-2 |
| Ordinary parallel beam | `recon` | 5.5e-6 |
| Ordinary parallel beam | `recon_unweighted` | 1.0e-6 |

- **The volumes of the VCD test agree to within rounding.**  The largest difference is 3.1e-5 of the largest value.  Two
  runs of today's version differ by up to 1.8e-5 (`time_parallel_beam.md`).
- **The workload `iteration` cannot show small errors.**  VCD enlarges rounding differences in its seven iterations
  (`time_stages.md`).  Two runs of today's version differ by 0.8% in cone beam, 0.5% in multi-axis parallel beam, and
  5.7% in ordinary parallel beam.  The last version differs from today's by about the same amounts.
- **The GPU reached its power limit in the VCD test.**  Its clock then fell from 1980 MHz at some moments.  The lowest
  clock was 1470 MHz in cone beam, 1665 MHz in multi-axis parallel beam, and 1455 MHz in ordinary parallel beam.
- **mbirtorch's tests pass.**  On one GPU, 490 tests passed with commit 05c5302.  The other 31 tests were skipped,
  because they need two GPUs.  The last three commits add 6 tests.  On two GPUs, 527 tests passed with the last commit,
  and none was skipped.

## Measured scans

The nightly's sinogram consists of random numbers.  We therefore also reconstructed two measured scans with 15
iterations, which is mbirtorch's default.  Both reconstructions use transmission root weights.  The script
`measured_scan.py` runs today's version, the version before the last changes, the last version, and today's version
again.  The time contains the initial image and all iterations.

| Geometry | Sinogram | Volume | Time, today | Time, before the last changes | Time, last version | Relative to today | Peak memory, today | Peak memory, last version | Difference between today and the last version | Difference between two runs of today |
|---|---|---|---|---|---|---|---|---|---|---|
| Cone beam | 1050 x 1024 x 1024 | 1024 x 1024 x 1024 | 220 s | 131 s | 131 s | 60% | 24.7 GB | 24.3 GB | 6.5e-5 | 4.4e-5 |
| Ordinary parallel beam | 1313 x 540 x 1280 | 1664 x 1664 x 540 | 150 s | 116 s | 84 s | 56% | 28.4 GB | 28.0 GB | 5.8e-6 | 1.3e-6 |

- **The last version takes 40% less time in cone beam and 44% less time in ordinary parallel beam.**  The table compares
  it with the faster run of today's version.
- **The volumes agree to within rounding.**  The differences in the table are root mean squares, relative to the root
  mean square of the volume.  In cone beam, the last version differs from today's version by about as much as two runs
  of today's version.  In ordinary parallel beam, it differs by 5.8e-6, and two runs of today's version differ by
  1.3e-6.  The new forward kernel adds the values in another order, so every projection changes by rounding.
- **At single voxels, the differences are larger.**  In cone beam, the largest difference is 1.0e-2 of the largest
  value, and two runs of today's version differ by up to 9.4e-3.  In ordinary parallel beam, these numbers are 2.4e-3
  and 4.1e-4.

## A detector with 16 rows

In cone beam and multi-axis parallel beam, VCD keeps the usual order for a detector with few rows (Section 8 of the
plan).  The changed kernels then still run, but the copy of each back projection contains the rows of zeros.  A sinogram
with 16 rows is copied into an array with 48 rows.  This test shows whether the branch is slower than today's version
there.  The sinogram has 1024 views, 16 rows, and 992 channels.  `time_parallel_kernels.md` describes the same test for
ordinary parallel beam.

This table gives the times in milliseconds.  "Last version" means commit 05c5302 here.

| Geometry | Test | Today | Before the last changes | Relative to today | Last version | Relative to today | Relative to the version before |
|---|---|---|---|---|---|---|---|
| Cone beam | `back_all` | 195.4 | 181.8 | 93% | 181.8 | 93% | 100% |
| Cone beam | `forward_all` | 345.7 | 327.8 | 95% | 327.8 | 95% | 100% |
| Cone beam | `iteration` | 1,664 | 1,669 | 100% | 1,706 | 103% | 102% |
| Cone beam | `recon` | 2,913 | 2,846 | 98% | 2,872 | 99% | 101% |
| Multi-axis parallel beam | `back_all` | 117.5 | 108.0 | 92% | 109.6 | 93% | 101% |
| Multi-axis parallel beam | `forward_all` | 194.4 | 144.1 | 74% | 143.7 | 74% | 100% |
| Multi-axis parallel beam | `iteration` | 1,687 | 1,760 | 104% | 1,746 | 104% | 99% |
| Multi-axis parallel beam | `recon` | 2,067 | 1,923 | 93% | 1,933 | 94% | 101% |

- **The nightly's VCD test (`recon`) takes 1% less time in cone beam and 6% less in multi-axis parallel beam.**  Its
  large subsets gain from the changed kernels.
- **With the last commit, `recon` takes 15% less time than today in cone beam.**  The forward kernel then uses 4 instead
  of 8 warps for this detector.  In the same job (21536064), commit 05c5302 was as fast as today's version.  One
  iteration with 128 subsets takes as long as today.  Multi-axis parallel beam does not change on an H100.
- **With commit 05c5302, one iteration takes 3% longer in cone beam and 4% longer in multi-axis parallel beam.**  In
  earlier jobs, two runs of today's version differed by 4% and 6%.  The kernels themselves take 4% and 11% less time.
  The rest of the back projections takes 0.06 s longer.  The copies are three times as large there, and this is a
  probable cause.
- **The peak GPU memory of `recon` does not rise.**  For `iteration`, it rises by 6 MB in cone beam and by 7 MB in
  multi-axis parallel beam, which is 2%.
- **In cone beam, a back projection of all pixels changes by rounding.**  The largest difference is 8.6e-7 of the
  largest value.  The larger copies need more memory, so mbirtorch puts 13 instead of 14 views into each batch.  The
  kernel then adds the values of the views in another order.  In multi-axis parallel beam, the back projections are
  identical.

**The volumes also change only by rounding.**  In cone beam, the volumes of `recon` differ by 2.9e-4 of the largest
value.  In earlier jobs, two runs of today's version differed by at most 4.7e-5.  Job 21466542 shows that rounding can
explain the difference.  It repeats `recon` with two small changes that alter only the rounding of today's version.
First, each sinogram value is replaced by the next larger or smaller float32 number.  Second, each batch has at most 13
views.  The table shows the largest difference from the first run of today's version in this test.

| Run | Largest difference |
|---|---|
| Today's version, second run | 4.1e-6 |
| Today's version, with the next float32 numbers | 2.1e-4 |
| Today's version, with at most 13 views in each batch | 2.9e-4 |
| The version before the last changes | 3.3e-4 |

Today's version with other batches differs by nearly as much as the version before the last changes, so rounding can
explain the difference.  In cone beam on an H100, the kernels of the last version compute the same values as those of
this version.

In multi-axis parallel beam, VCD enlarges rounding differences much more.  The volumes of `recon` differ by 4.0e-2
there.  The version before the last changes differs by 2.8e-2 in the same job.  Two runs of today's version differed by
1.0e-2 in job 21466542 and by 2.5e-2 in job 21418595.  We did not repeat the test of the rounding in this geometry.

## Triton 3.9

PyTorch 2.15 and 2.16 use Triton 3.9.  In November 2026, this version of Triton slowed down the forward kernel of
ordinary parallel beam, and mbirtorch corrected this (commit 1a6b411).  We therefore repeated the reconstructions with
Triton 3.9.0 and the same version of PyTorch.  In cone beam, we did this only with the version before the last changes,
because its kernels are the same on an H100.  The times are in seconds.

| Geometry | Test | Today, Triton 3.8 | Last version, Triton 3.8 | Today, Triton 3.9 | Last version, Triton 3.9 | Relative to today, Triton 3.9 |
|---|---|---|---|---|---|---|
| Cone beam | `iteration` | 12.93 | 7.46 | 13.27 | 7.45 | 56% |
| Cone beam | `recon` | 44.77 | 24.74 | 46.62 | 24.80 | 53% |
| Cone beam | `recon_unweighted` | 44.10 | 23.95 | 45.76 | 23.99 | 52% |
| Multi-axis parallel beam | `iteration` | 12.95 | 7.09 | 13.27 | 7.08 | 53% |
| Multi-axis parallel beam | `recon` | 43.47 | 23.07 | 45.13 | 23.14 | 51% |
| Ordinary parallel beam | `iteration` | 6.76 | 3.13 | 6.79 | 3.12 | 46% |
| Ordinary parallel beam | `recon` | 14.93 | 9.60 | 15.21 | 9.61 | 63% |

- **The last version is as fast as with Triton 3.8.**  Its times differ by less than 1%.  With Triton 3.9, today's
  version takes 2% to 4% longer in cone beam and multi-axis parallel beam, and up to 2% longer in ordinary parallel
  beam.
- **The savings are therefore about the same.**  With Triton 3.9, the VCD test (`recon`) takes 47% less time in cone
  beam, 49% less in multi-axis parallel beam, and 37% less in ordinary parallel beam.
- **The volumes of the VCD test agree to within rounding.**  The largest difference is 1.8e-5 of the largest value.  In
  `recon`, the last version differs from today's by 1.1e-5 in multi-axis parallel beam and by 3.9e-6 in ordinary
  parallel beam.  Two runs of today's version differ by 5.9e-6 and 6.5e-7 (job 21423456).
- **The workload `iteration` cannot show small errors here either.**  In ordinary parallel beam, the volumes of the two
  versions differ by 9% of the largest value, and two runs of today's version differ by 7%.
- **mbirtorch's tests pass.**  On one GPU, 490 tests passed.  The other 31 tests were skipped, because they need two
  GPUs.

**Triton 3.10 will change a default that concerns all kernels.**  A fused instruction multiplies two values and adds a
third one in one step.  Triton 3.9 warns that Triton 3.10 will use no such instructions by default.  We counted the
instructions without them (`TRITON_DEFAULT_FP_FUSION=0 python count_instructions.py`).  The back kernel of cone beam
then needs 71 instead of 56 instructions for each voxel and view, and the forward kernel needs 75 instead of 66
instructions for each pixel, row, and view.  Today's kernels need 144 instead of 130, and 135 instead of 125.  The
environment variable `TRITON_DEFAULT_FP_FUSION=1` keeps the fused instructions in Triton 3.9.  We have not measured the
times without them.

## The nightly's tests at all sizes

A size gives the numbers of views, detector rows, and channels.  The columns "Forward" and "Back" are projections of all
pixels.  Today's version ran in the same job.  The times are in milliseconds.

### Cone beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 6.7 | 4.7 | 7.2 | 4.4 | 393 | 389 | 99% | 232 MB | 240 MB |
| 512 x 448 x 384 | 1 | 183 | 88.7 | 152 | 89.5 | 2,037 | 1,392 | 68% | 2,202 MB | 2,166 MB |
| 512 x 448 x 384 | 2 | 108 | 66.2 | 101 | 57.9 | 1,700 | 1,396 | 82% | 1,362 MB | 1,374 MB |
| 513 x 449 x 385 | 1 | 189 | 101 | 179 | 96.2 | 2,269 | 1,503 | 66% | 2,219 MB | 2,058 MB |
| 1024 x 1008 x 992 | 1 | 4,816 | 2,312 | 4,536 | 2,350 | 45,153 | 24,662 | 55% | 21,864 MB | 21,542 MB |
| 1024 x 1008 x 992 | 2 | 2,445 | 1,291 | 2,348 | 1,264 | 23,981 | 13,435 | 56% | 11,746 MB | 11,726 MB |

### Multi-axis parallel beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 129 x 113 x 97 | 1 | 2.2 | 2.0 | 1.9 | 2.0 | 366 | 381 | 104% | 73 MB | 74 MB |
| 256 x 224 x 192 | 1 | 12.1 | 6.6 | 11.3 | 6.2 | 429 | 414 | 96% | 323 MB | 313 MB |
| 512 x 448 x 384 | 1 | 182 | 87.5 | 140 | 84.8 | 1,889 | 1,215 | 64% | 1,921 MB | 1,885 MB |
| 512 x 448 x 384 | 2 | 93.4 | 61.2 | 111 | 63.0 | 1,585 | 1,386 | 87% | 1,115 MB | 1,093 MB |
| 513 x 449 x 385 | 1 | 182 | 86.3 | 168 | 86.3 | 2,074 | 1,311 | 63% | 1,936 MB | 1,830 MB |
| 513 x 449 x 385 | 2 | 96.3 | 49.8 | 101 | 63.2 | 1,851 | 1,560 | 84% | 1,131 MB | 1,103 MB |
| 1024 x 1008 x 992 | 1 | 4,827 | 2,238 | 4,176 | 2,236 | 43,389 | 23,049 | 53% | 21,488 MB | 21,248 MB |
| 1024 x 1008 x 992 | 2 | 2,511 | 1,263 | 2,152 | 1,160 | 23,250 | 12,491 | 54% | 11,420 MB | 11,275 MB |

### Ordinary parallel beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 3.1 | 2.9 | 1.8 | 1.9 | 295 | 316 | 107% | 235 MB | 242 MB |
| 512 x 448 x 384 | 1 | 58.2 | 40.4 | 28.9 | 24.5 | 822 | 644 | 78% | 2,146 MB | 2,034 MB |
| 512 x 448 x 384 | 2 | 30.6 | 35.3 | 40.5 | 19.7 | 1,015 | 998 | 98% | 1,163 MB | 1,035 MB |
| 513 x 449 x 385 | 1 | 72.1 | 47.1 | 29.4 | 34.4 | 892 | 717 | 80% | 2,369 MB | 2,286 MB |
| 1024 x 1008 x 992 | 1 | 1,784 | 1,232 | 760 | 632 | 14,907 | 9,576 | 64% | 21,770 MB | 21,029 MB |
| 1024 x 1008 x 992 | 2 | 849 | 603 | 404 | 342 | 8,316 | 5,179 | 62% | 11,468 MB | 10,977 MB |

- **Back projections are identical to today's at all sizes.**
- **Forward projections change by rounding.**  The sums of the results differ by at most 1.9e-6 of their value.
- **The nightly's own comparison finds no error.**  It reports a warning for the forward projections in cone beam and
  multi-axis parallel beam, because some of its sample values change by rounding.  Only the smallest size in multi-axis
  parallel beam gets no warning.
- **The nightly also reports that a second GPU helps less at the middle sizes.**  This concerns the VCD test at 512 x
  448 x 384 in all geometries, and at 513 x 449 x 385 in multi-axis parallel beam.  It also concerns one forward
  projection in cone beam and one back projection in multi-axis parallel beam.  The last version is faster in all these
  tests on one and on two GPUs.  Its gain is larger on one GPU.
- **At the smallest size, two tests take longer.**  The VCD test takes 15 ms or 4% longer in multi-axis parallel beam
  and 21 ms or 7% longer in ordinary parallel beam.  The new forward kernel for ordinary parallel beam needs more small
  steps for the sorting of the pixel columns.  Their time does not depend on the number of rows, and this is a probable
  cause.
- **One forward projection of ordinary parallel beam takes longer on two GPUs.**  At 512 x 448 x 384, it takes 35 ms
  instead of 31 ms.  The two GPUs divide the slices, but each of them sorts all pixel columns.  The sorting therefore
  takes as long as on one GPU, and this is a probable cause.  The nightly does not report this, because it compares only
  times above 100 ms.
- **Short back projections vary from job to job.**  At 513 x 449 x 385, a back projection of ordinary parallel beam took
  34 ms with the last version and 29 ms with today's version.  In four earlier jobs, it took 26 to 35 ms with the
  changed kernel and 29 to 38 ms with today's kernel.

## How to run it

The last sections of `time_back_kernels.md` and `time_stages.md` show how to create the folder on gautschi.  Run these
commands in that folder.  Replace `<scan file>` by the path of a preprocessed scan, and `<environment>` by the path of a
Python environment with Triton 3.9.

```bash
S=mbirtorch_plans/plans/faster_projections/experiments/run_on_gautschi.sh
experiments=tests:new_kernels
for geometry in parallel multiaxis_parallel cone; do
    e=new_kernels_$geometry
    experiments="$experiments $e ${e}_projections ${e}_16_rows"
done
sbatch --time=02:00:00 $S $experiments
sbatch --time=02:00:00 --gpus-per-node=2 --cpus-per-task=28 $S tests:new_kernels nightly_parallel_cells:new_kernels \
    nightly_multiaxis_parallel_cells:new_kernels nightly_cone_cells:new_kernels
sbatch --time=02:00:00 $S new_kernels_cone_unweighted new_kernels_multiaxis_parallel_unweighted \
    new_kernels_parallel_unweighted "measured_parallel_scan:<scan file>" "measured_cone_scan:<scan file>"
PYTHON_FOLDER=<environment> sbatch --time=02:00:00 $S tests:new_kernels new_kernels_parallel \
    new_kernels_multiaxis_parallel
sbatch --gpus-per-node=2 --cpus-per-task=28 $S tests:last_kernels last_kernels_1008_rows last_kernels_128_rows \
    last_kernels_64_rows last_kernels_32_rows last_kernels_16_rows smaller_programs_cone_16_rows
```
