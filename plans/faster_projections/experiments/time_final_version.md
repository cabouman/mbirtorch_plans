# Timing of the last version

Status: run on 2026-12-27 on H100s of gautschi and MI210s of Purdue's cluster Negishi.

## Question

How much time and GPU memory does the last version of the branch `claude/faster-projections` save?  Does it agree with
today's version, and do mbirtorch's tests pass?

- **Time.**  On one H100, the nightly's VCD test at the largest size takes 55% of today's time in cone beam, 53% in
  multi-axis parallel beam, and 64% in ordinary parallel beam.
- **Memory.**  The peak GPU memory of this test falls by 0.3 to 0.8 GB with weights and by 3.1 to 3.5 GB without
  weights.
- **Agreement.**  The volumes of this test agree to within rounding, and all tests of mbirtorch pass.

## Method

The last version is commit 6310a78.  The branch has three more commits.  3b88a42 and 9a6f8f2 change only comments, and
6bdcc9c reduces the number of tests.  Section 2.1 of `changes.md` lists all commits.  Today's version is mbirtorch
0.2.1, commit ae82c8f.  The tables call these two versions "Last version" and "Today".

The case is the nightly's largest one: 1024 views, 1008 detector rows, and 992 channels.  The page uses these workloads:

- **The nightly's VCD test** has three iterations with 4, 16, and 64 subsets, and it uses weights.
- **The same test without weights** gives mbirtorch no weights.
- **One iteration with 128 subsets** shows the time of the later iterations of a longer reconstruction.
- **15 iterations** are mbirtorch's default.  We calculated their time from the VCD test and 12 iterations with 128
  subsets.

Each time is the shortest of 2 runs, after one run that compiles the kernels.  With few detector rows, it is the
shortest of 10 runs.  Some tests of this page used earlier versions of the branch, and the text names these versions.  A
GB is 10^9 bytes, and an MB is 2^20 bytes, as in the nightly.  `time_on_amd.md` describes the tests on the MI210 in more
detail.

## Reconstructions on one H100

**One iteration with 128 subsets.**  The times are in seconds.

| Geometry | Part | Today | Last version | Relative to today |
|---|---|---|---|---|
| Cone beam | Back projections | 6.04 | 2.93 | 49% |
| Cone beam | Forward projections | 5.32 | 2.88 | 54% |
| Cone beam | Everything else | 1.61 | 1.66 | 103% |
| Cone beam | Total | 12.97 | 7.47 | 58% |
| Multi-axis parallel beam | Back projections | 5.50 | 2.70 | 49% |
| Multi-axis parallel beam | Forward projections | 5.84 | 2.71 | 46% |
| Multi-axis parallel beam | Everything else | 1.61 | 1.66 | 103% |
| Multi-axis parallel beam | Total | 12.96 | 7.07 | 55% |
| Ordinary parallel beam | Back projections | 2.29 | 0.87 | 38% |
| Ordinary parallel beam | Forward projections | 2.86 | 0.65 | 23% |
| Ordinary parallel beam | Everything else | 1.61 | 1.61 | 100% |
| Ordinary parallel beam | Total | 6.76 | 3.13 | 46% |

**All three reconstructions.**  The times are in seconds.

| Geometry | Test | Today | Last version | Relative to today |
|---|---|---|---|---|
| Cone beam | One iteration with 128 subsets | 12.97 | 7.47 | 58% |
| Cone beam | The nightly's VCD test | 44.90 | 24.64 | 55% |
| Cone beam | The same test without weights | 44.04 | 23.77 | 54% |
| Multi-axis parallel beam | One iteration with 128 subsets | 12.96 | 7.07 | 55% |
| Multi-axis parallel beam | The nightly's VCD test | 43.36 | 23.04 | 53% |
| Multi-axis parallel beam | The same test without weights | 42.52 | 22.18 | 52% |
| Ordinary parallel beam | One iteration with 128 subsets | 6.76 | 3.13 | 46% |
| Ordinary parallel beam | The nightly's VCD test | 14.81 | 9.54 | 64% |
| Ordinary parallel beam | The same test without weights | 13.98 | 8.67 | 62% |

**Peak GPU memory in GB.**

| Geometry | Test | Today | Last version | Relative to today |
|---|---|---|---|---|
| Cone beam | One iteration with 128 subsets | 21.34 | 20.72 | 97% |
| Cone beam | The nightly's VCD test | 22.93 | 22.59 | 99% |
| Cone beam | The same test without weights | 22.93 | 19.47 | 85% |
| Multi-axis parallel beam | One iteration with 128 subsets | 21.33 | 20.71 | 97% |
| Multi-axis parallel beam | The nightly's VCD test | 22.53 | 22.28 | 99% |
| Multi-axis parallel beam | The same test without weights | 22.53 | 19.47 | 86% |
| Ordinary parallel beam | One iteration with 128 subsets | 21.34 | 20.32 | 95% |
| Ordinary parallel beam | The nightly's VCD test | 22.83 | 22.05 | 97% |
| Ordinary parallel beam | The same test without weights | 22.83 | 19.34 | 85% |

**Largest difference between the volumes of the two versions.**  It is relative to the largest value of the volume.  The
script compares every 15th row of pixels of the volume.  For one iteration with 128 subsets, it compares the volumes
after seven such iterations.

| Geometry | Test | Difference |
|---|---|---|
| Cone beam | One iteration with 128 subsets | 5.5e-3 |
| Cone beam | The nightly's VCD test | 1.7e-5 |
| Cone beam | The same test without weights | 1.4e-5 |
| Multi-axis parallel beam | One iteration with 128 subsets | 6.0e-3 |
| Multi-axis parallel beam | The nightly's VCD test | 1.0e-5 |
| Multi-axis parallel beam | The same test without weights | 1.1e-5 |
| Ordinary parallel beam | One iteration with 128 subsets | 9.5e-2 |
| Ordinary parallel beam | The nightly's VCD test | 4.0e-6 |
| Ordinary parallel beam | The same test without weights | 1.0e-6 |

- **The volumes of the VCD test agree to within rounding.**  The largest difference is 1.7e-5 of the largest value.  Two
  runs of today's version differ by up to 1.8e-5 (`time_parallel_beam.md`).
- **The iterations with 128 subsets cannot show small errors.**  VCD enlarges rounding differences in its seven
  iterations (`time_stages.md`).  Two runs of today's version differ by 0.8% in cone beam, 0.5% in multi-axis parallel
  beam, and 5.7% in ordinary parallel beam.  The last version differs from today's by about the same amounts.
- **The GPU reached its power limit in the VCD tests of cone beam and ordinary parallel beam.**  Its clock then fell
  from 1980 MHz at some moments.  The lowest clock was 1800 MHz in cone beam and 1830 MHz in ordinary parallel beam.

## Reconstructions on MI210s

This table gives the times of the same reconstructions on one MI210 in seconds.

| Geometry | Test | Today | Last version | Relative to today |
|---|---|---|---|---|
| Cone beam | One iteration with 128 subsets | 56.7 | 21.0 | 37% |
| Cone beam | The nightly's VCD test | 261 | 78.0 | 30% |
| Cone beam | The same test without weights | 258 | 76.4 | 30% |
| Multi-axis parallel beam | One iteration with 128 subsets | 60.6 | 21.3 | 35% |
| Multi-axis parallel beam | The nightly's VCD test | 221 | 75.3 | 34% |
| Multi-axis parallel beam | The same test without weights | 213 | 72.9 | 34% |
| Ordinary parallel beam | One iteration with 128 subsets | 22.1 | 10.9 | 49% |
| Ordinary parallel beam | The nightly's VCD test | 59.2 | 37.9 | 64% |
| Ordinary parallel beam | The same test without weights | 57.8 | 34.8 | 60% |

On two MI210s, the nightly's VCD test takes 30% of today's time in cone beam, 35% in multi-axis parallel beam, and 73%
in ordinary parallel beam.  The largest difference between the volumes of the two versions in the VCD test on one MI210
is 3.9e-5 of the largest value.  `time_on_amd.md` shows which changes bring these gains.

## mbirtorch's tests

**All tests pass on both GPU models.**

| GPUs | Triton | Passed | Skipped | Failed |
|---|---|---|---|---|
| two MI210s | 3.8.0 | 593 | 0 | 0 |
| one H100 | 3.8.0 | 562 | 31 | 0 |
| one H100 | 3.9.0 | 562 | 31 | 0 |

The 31 skipped tests need two GPUs.  On two H100s, we ran the tests with the earlier commit ec4f780, and all 549
passed.  The commits after it change the sizes of the back programs and the check at the first use, and they add tests.
The nightly then ran the tests of `greg_dev` on H100s with the merge 687707a, which contains the last version.  All 601
GPU tests passed, including those that need two GPUs.

## Measured scans

The nightly's sinogram consists of random numbers.  We therefore also reconstructed two measured scans with 15
iterations on one H100.  Both reconstructions use transmission root weights.  The script `measured_scan.py` runs today's
version, the last version, and today's version again.  The time contains the initial image and all iterations.

| Geometry | Sinogram | Volume | Time, today | Time, last version | Relative to today | Peak memory, today | Peak memory, last version | Difference between today and the last version | Difference between two runs of today |
|---|---|---|---|---|---|---|---|---|---|
| Cone beam | 1050 x 1024 x 1024 | 1024 x 1024 x 1024 | 220 s | 131 s | 60% | 24.7 GB | 24.3 GB | 7.0e-5 | 5.4e-5 |
| Ordinary parallel beam | 1313 x 540 x 1280 | 1664 x 1664 x 540 | 150 s | 85 s | 57% | 28.4 GB | 28.0 GB | 5.8e-6 | 1.3e-6 |

- **The last version takes 40% less time in cone beam and 43% less time in ordinary parallel beam.**  The table compares
  it with the faster run of today's version.
- **The volumes agree to within rounding.**  The differences in the table are root mean squares, relative to the root
  mean square of the volume.  In cone beam, the last version differs from today's version by about as much as two runs
  of today's version.  In ordinary parallel beam, it differs by 5.8e-6, and two runs of today's version differ by
  1.3e-6.  The new forward kernel adds the values in another order, so every projection changes by rounding.
- **At single voxels, the differences are larger.**  In cone beam, the largest difference is 1.6e-2 of the largest
  value, and two runs of today's version differ by up to 8.7e-3.  In ordinary parallel beam, these numbers are 1.9e-3
  and 3.5e-4.

## Detectors with few rows

VCD keeps the usual order for a detector with few rows in cone beam and multi-axis parallel beam (Section 8 of the
plan).  The changed kernels then still run, but the copy of each back projection contains the rows of zeros.  For
example, a sinogram with 16 rows is copied into an array with 48 rows.  This test shows whether the branch is slower
than today's version there.  The sinogram has 1024 views and 992 channels.  The times are in seconds.  One iteration has
128 subsets.

| GPU | Geometry | Rows | VCD test, today | VCD test, last version | Relative to today | One iteration, today | One iteration, last version | Relative to today | 15 iterations, relative to today |
|---|---|---|---|---|---|---|---|---|---|
| H100 | Cone beam | 16 | 2.91 | 2.48 | 85% | 1.62 | 1.76 | 109% | 106% |
| H100 | Cone beam | 32 | 3.17 | 2.91 | 92% | 1.65 | 1.71 | 104% | 102% |
| H100 | Cone beam | 64 | 4.22 | 3.46 | 82% | 1.90 | 1.88 | 99% | 96% |
| H100 | Multi-axis parallel beam | 16 | 2.04 | 1.93 | 94% | 1.72 | 1.77 | 103% | 102% |
| H100 | Multi-axis parallel beam | 32 | 2.43 | 2.12 | 87% | 1.70 | 1.83 | 108% | 106% |
| H100 | Multi-axis parallel beam | 64 | 3.48 | 2.50 | 72% | 1.68 | 1.83 | 109% | 103% |
| H100 | Ordinary parallel beam | 16 | 1.48 | 1.33 | 90% | 1.11 | 1.15 | 104% | 102% |
| H100 | Ordinary parallel beam | 32 | 1.57 | 1.33 | 85% | 1.13 | 1.18 | 105% | 103% |
| H100 | Ordinary parallel beam | 64 | 1.73 | 1.47 | 85% | 1.14 | 1.17 | 103% | 101% |
| MI210 | Cone beam | 16 | 11.5 | 4.99 | 44% | 2.69 | 2.02 | 75% | 67% |
| MI210 | Cone beam | 32 | 15.0 | 5.83 | 39% | 3.40 | 2.42 | 71% | 62% |
| MI210 | Cone beam | 64 | 22.2 | 8.49 | 38% | 5.30 | 3.31 | 63% | 56% |
| MI210 | Multi-axis parallel beam | 16 | 4.45 | 2.96 | 66% | 2.00 | 1.89 | 94% | 90% |
| MI210 | Multi-axis parallel beam | 32 | 6.36 | 4.08 | 64% | 2.15 | 2.03 | 95% | 89% |
| MI210 | Multi-axis parallel beam | 64 | 10.4 | 5.93 | 57% | 3.25 | 2.58 | 79% | 75% |
| MI210 | Ordinary parallel beam | 16 | 3.49 | 2.88 | 83% | 1.42 | 1.32 | 93% | 91% |
| MI210 | Ordinary parallel beam | 32 | 3.96 | 3.05 | 77% | 1.54 | 1.38 | 89% | 87% |
| MI210 | Ordinary parallel beam | 64 | 5.11 | 3.77 | 74% | 2.03 | 1.57 | 77% | 77% |

The rows for ordinary parallel beam come from commit 862ba8c, because no later commit changes its kernels.

- **On an MI210, the last version saves time with all these detectors.**  15 iterations take 56% to 91% of today's time.
- **On an H100, 15 iterations take about as long as today.**  They take 96% to 106% of today's time.  The VCD test takes
  72% to 94%, and one iteration with 128 subsets takes 99% to 109%.
- **On an H100, the CPU limits the time of an iteration with 128 subsets.**  The CPU starts 2048 projections in such an
  iteration, and the kernels take only 14% to 41% of its time.  On the branch, the CPU executes more steps for each
  start.  An iteration can therefore take longer than today, although its kernels are faster.
- **These times differ from job to job.**  With 16 rows in cone beam, one iteration took 109% of today's time in
  job 21563932, which the table shows.  It took 105% in job 21568067, which repeated the test.  In the second job, it
  took 106% with commit d18f4a7, so the corrections after the review do not cause the longer time.

**The volumes also change only by rounding in cone beam.**  With 16 rows, the volumes of the VCD test differ by 2.9e-4
of the largest value on an H100.  In earlier jobs, two runs of today's version differed by at most 4.7e-5.  Job 21466542
shows that rounding can explain the difference.  It repeats the VCD test with two small changes that alter only the
rounding of today's version.  First, each sinogram value is replaced by the next larger or smaller float32 number.
Second, each batch has at most 13 views.  This job also ran commit 83730f1 of the branch.  The table shows the largest
difference from the first run of today's version in this job.

| Run | Largest difference |
|---|---|
| Today's version, second run | 4.1e-6 |
| Today's version, with the next float32 numbers | 2.1e-4 |
| Today's version, with at most 13 views in each batch | 2.9e-4 |
| Commit 83730f1 | 3.3e-4 |

Today's version with other batches differs by nearly as much as the branch.  The branch also uses other batches in this
test.  Its stored sinograms need more memory because of the rows of zeros, so mbirtorch puts 13 instead of 14 views into
each batch.

**In multi-axis parallel beam, VCD enlarges rounding differences much more.**  The volumes of the VCD test with 16 rows
differ by 6.7e-2 there.  Job 21568343 repeats the test of the rounding in this geometry with the last version.  The
table shows the largest difference from the first run of today's version in this job.

| Volume | Today | Last version |
|---|---|---|
| Repeated runs | 1.6e-1 and 1.2e-2 | 1.2e-2 and 2.6e-2 |
| With the next float32 numbers | 8.2e-2 | 8.2e-2 |
| With at most 13 views in each batch | 1.2e-1 | 1.4e-1 |

- **The last version differs from today's version by no more than two runs of today's version differ from each other.**
  Rounding can therefore explain the difference.  The single projections of the two versions differ by at most 8.3e-7.
- **This test cannot show small errors.**  The volumes of today's version already change by up to 16% of the largest
  value when the test is repeated.

## Larger voxels

mbirtorch chooses the default size of the voxels so that a voxel projects to about one detector channel and one row.
Larger voxels have larger footprints.  This test uses voxels of 2 times the default size in cone beam and of 3 times the
default size in multi-axis parallel beam.  Both footprints then cover 5 channels and 5 rows.  The times are in seconds.

| GPU | Geometry | Test | Today | Commit ec4f780 | Relative to today | Last version | Relative to today |
|---|---|---|---|---|---|---|---|
| H100 | Cone beam | One iteration with 128 subsets | 7.58 | 5.24 | 69% | 4.58 | 61% |
| H100 | Cone beam | The nightly's VCD test | 16.4 | 12.6 | 77% | 9.76 | 60% |
| H100 | Cone beam | 15 iterations | 107 | 75.5 | 70% | 64.8 | 60% |
| H100 | Multi-axis parallel beam | One iteration with 128 subsets | 5.72 | 4.47 | 78% | 3.30 | 58% |
| H100 | Multi-axis parallel beam | The nightly's VCD test | 9.54 | 6.28 | 66% | 5.58 | 59% |
| H100 | Multi-axis parallel beam | 15 iterations | 78.1 | 60.0 | 77% | 45.2 | 58% |
| MI210 | Cone beam | One iteration with 128 subsets | 36.4 | 11.6 | 32% | 11.0 | 30% |
| MI210 | Cone beam | The nightly's VCD test | 118 | 30.1 | 26% | 29.8 | 25% |
| MI210 | Cone beam | 15 iterations | 554 | 170 | 31% | 162 | 29% |
| MI210 | Multi-axis parallel beam | One iteration with 128 subsets | 23.4 | 8.64 | 37% | 7.79 | 33% |
| MI210 | Multi-axis parallel beam | The nightly's VCD test | 70.7 | 16.5 | 23% | 15.5 | 22% |
| MI210 | Multi-axis parallel beam | 15 iterations | 351 | 120 | 34% | 109 | 31% |

- **With larger voxels, the last version saves about the same part of the time as with voxels of the default size.**
  For 15 iterations, it takes 60% of today's time in cone beam and 58% in multi-axis parallel beam on an H100.  On an
  MI210, it takes 29% and 31%.  With voxels of the default size, these numbers are 57%, 54%, 35%, and 35%.
- **The smaller back programs bring a part of this gain.**  Commit ec4f780 used the same sizes of the programs for all
  voxels.  On an H100, it took 70% and 77% of today's time.  On an MI210, the difference is smaller.
  `time_block_sizes.md` describes the choice of the sizes.
- **The volumes of the VCD test agree to within rounding.**  The largest difference is 7.3e-6 of the largest value on an
  H100 and 3.4e-5 on an MI210.

## The first use of a kernel

mbirtorch compares each kernel with its torch code when a process uses the kernel for the first time.  Triton compiles
the kernels for this check and stores them in a folder, so later processes do not compile them again.  On the branch,
the test problem of the check is larger than today, so that the check also runs the largest programs (Section 2.5 of
`changes.md`).  The script `time_first_use.py` measures the time of the two checks of each geometry in new processes,
once with an empty folder and once with the filled folder.  The times are in seconds.

| GPU | Version | Folder of the kernels | Cone beam | Multi-axis parallel beam | Ordinary parallel beam |
|---|---|---|---|---|---|
| H100 | Today | empty | 4.1 | 1.9 | 0.7 |
| H100 | Last version | empty | 3.1 | 1.9 | 0.7 |
| H100 | Today | filled | 1.4 | 0.1 | 0.1 |
| H100 | Last version | filled | 1.4 | 0.1 | 0.1 |
| MI210 | Today | empty | 15.7 | 1.8 | 1.8 |
| MI210 | Last version | empty | 3.2 | 1.7 | 0.7 |
| MI210 | Today | filled | 1.8 | 0.1 | 0.2 |
| MI210 | Last version | filled | 1.9 | 0.2 | 0.2 |

- **The larger test problem costs no measurable time.**  With both kinds of folders, the checks of the last version take
  about as long as those of today's version, or less.
- **A later process needs less than 2 s for all checks.**  Most of this time belongs to its first check, which is the
  back projection in cone beam.
- **One time of today's version on the MI210 is much longer than the others.**  It belongs to the first process of the
  job.  This process probably read files of Triton and ROCm from the disk that later processes found in the computer's
  memory.

## Triton 3.9

PyTorch 2.15 and 2.16 use Triton 3.9.  In November 2026, this version of Triton slowed down the forward kernel of
ordinary parallel beam, and mbirtorch corrected this (commit 1a6b411).  We therefore repeated the reconstructions on one
H100 with Triton 3.9.0 and the same version of PyTorch.  The times are in seconds.

| Geometry | Test | Today, Triton 3.8 | Last version, Triton 3.8 | Today, Triton 3.9 | Last version, Triton 3.9 | Last version relative to today, Triton 3.9 |
|---|---|---|---|---|---|---|
| Cone beam | One iteration with 128 subsets | 12.97 | 7.47 | 13.32 | 7.51 | 56% |
| Cone beam | The nightly's VCD test | 44.90 | 24.64 | 46.50 | 24.63 | 53% |
| Cone beam | The same test without weights | 44.04 | 23.77 | 45.70 | 23.80 | 52% |
| Multi-axis parallel beam | One iteration with 128 subsets | 12.96 | 7.07 | 13.18 | 7.07 | 54% |
| Multi-axis parallel beam | The nightly's VCD test | 43.36 | 23.04 | 44.66 | 23.01 | 52% |
| Multi-axis parallel beam | The same test without weights | 42.52 | 22.18 | 43.79 | 22.14 | 51% |
| Ordinary parallel beam | One iteration with 128 subsets | 6.76 | 3.13 | 6.80 | 3.13 | 46% |
| Ordinary parallel beam | The nightly's VCD test | 14.81 | 9.54 | 15.12 | 9.54 | 63% |
| Ordinary parallel beam | The same test without weights | 13.98 | 8.67 | 14.23 | 8.69 | 61% |

- **The last version is as fast with Triton 3.9 as with Triton 3.8.**  Its times differ by less than 1%.  Today's
  version takes 101% to 104% of its time with Triton 3.8.
- **The volumes of the two versions also agree to within rounding with Triton 3.9.**  In the VCD tests, the largest
  difference is 9.0e-5 of the largest value.

**Triton 3.10 will change a default that concerns all kernels.**  A fused instruction multiplies two values and adds a
third one in one step.  Triton 3.9 warns that Triton 3.10 will use no such instructions by default.  We counted the
instructions without them for commit 83730f1 (`TRITON_DEFAULT_FP_FUSION=0 python count_instructions.py`).

- The back kernel of cone beam then needs 71 instead of 56 instructions for each voxel and view.  Today's kernel needs
  144 instead of 130.
- The forward kernel of cone beam needs 75 instead of 66 instructions for each pixel, row, and view.  Today's kernel
  needs 135 instead of 125.

The environment variable `TRITON_DEFAULT_FP_FUSION=1` keeps the fused instructions in Triton 3.9.  We have not measured
the times without them.

## The nightly's tests at all sizes

A size gives the numbers of views, detector rows, and channels.  The columns "Forward" and "Back" are projections of all
pixels.  In each row, both versions ran in the same job.  The rows for one GPU belong to job 21567305 with the last
version.  The rows for two GPUs belong to the earlier job 21523919 with commit 05c5302.  The later commits do not change
the kernels for the largest size.  The nightly itself does not run the VCD test in multi-axis parallel beam, but our
script does.  The times are in milliseconds.

### Cone beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 6.7 | 4.7 | 7.2 | 4.6 | 391 | 388 | 99% | 232 MB | 243 MB |
| 512 x 448 x 384 | 1 | 188 | 98.0 | 158 | 93.8 | 2,003 | 1,373 | 69% | 2,202 MB | 2,166 MB |
| 512 x 448 x 384 | 2 | 108 | 66.2 | 101 | 57.9 | 1,700 | 1,396 | 82% | 1,362 MB | 1,374 MB |
| 513 x 449 x 385 | 1 | 184 | 101 | 184 | 95.3 | 2,280 | 1,501 | 66% | 2,219 MB | 2,058 MB |
| 1024 x 1008 x 992 | 1 | 4,812 | 2,319 | 4,539 | 2,342 | 44,913 | 24,611 | 55% | 21,864 MB | 21,542 MB |
| 1024 x 1008 x 992 | 2 | 2,445 | 1,291 | 2,348 | 1,264 | 23,981 | 13,435 | 56% | 11,746 MB | 11,726 MB |

### Multi-axis parallel beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 129 x 113 x 97 | 1 | 2.1 | 2.0 | 2.0 | 1.8 | 367 | 393 | 107% | 73 MB | 73 MB |
| 256 x 224 x 192 | 1 | 11.9 | 6.5 | 11.3 | 6.1 | 433 | 405 | 94% | 323 MB | 313 MB |
| 512 x 448 x 384 | 1 | 191 | 82.7 | 147 | 84.6 | 1,892 | 1,167 | 62% | 1,921 MB | 1,885 MB |
| 512 x 448 x 384 | 2 | 93.4 | 61.2 | 111 | 63.0 | 1,585 | 1,386 | 87% | 1,115 MB | 1,093 MB |
| 513 x 449 x 385 | 1 | 186 | 95.5 | 168 | 90.4 | 2,047 | 1,277 | 62% | 1,936 MB | 1,830 MB |
| 513 x 449 x 385 | 2 | 96.3 | 49.8 | 101 | 63.2 | 1,851 | 1,560 | 84% | 1,131 MB | 1,103 MB |
| 1024 x 1008 x 992 | 1 | 4,816 | 2,233 | 4,179 | 2,227 | 43,379 | 23,021 | 53% | 21,488 MB | 21,249 MB |
| 1024 x 1008 x 992 | 2 | 2,511 | 1,263 | 2,152 | 1,160 | 23,250 | 12,491 | 54% | 11,420 MB | 11,275 MB |

### Ordinary parallel beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 3.1 | 2.9 | 1.7 | 1.8 | 299 | 316 | 106% | 235 MB | 242 MB |
| 512 x 448 x 384 | 1 | 58.1 | 40.3 | 37.9 | 30.8 | 821 | 638 | 78% | 2,146 MB | 2,034 MB |
| 512 x 448 x 384 | 2 | 30.6 | 35.3 | 40.5 | 19.7 | 1,015 | 998 | 98% | 1,163 MB | 1,035 MB |
| 513 x 449 x 385 | 1 | 67.5 | 51.7 | 38.4 | 30.3 | 898 | 726 | 81% | 2,369 MB | 2,286 MB |
| 1024 x 1008 x 992 | 1 | 1,793 | 1,232 | 763 | 641 | 14,861 | 9,564 | 64% | 21,770 MB | 21,029 MB |
| 1024 x 1008 x 992 | 2 | 849 | 603 | 404 | 342 | 8,316 | 5,179 | 62% | 11,468 MB | 10,977 MB |

### Results at all sizes

- **With at least 256 views, the VCD test takes less time than today at all sizes.**  It gains most at the largest size.
- **At the two smallest sizes, the VCD test takes 99% to 107% of today's time.**  The largest difference is 26 ms.  The
  kernels take only a small part of the time there.
- **One projection takes longer than today.**  It is the forward projection in ordinary parallel beam with 512 views on
  two GPUs, and it takes 35 ms instead of 31 ms.
- **At 512 x 448 x 384, a second GPU does not make the last version faster in cone beam and multi-axis parallel beam.**
  Section 4 of the plan describes this.

## How to run it

The last sections of `time_back_kernels.md` and `time_stages.md` show how to create the folder on gautschi, and
`time_on_amd.md` shows it for Negishi.  Run these commands in that folder.  Replace `<scan file>` by the path of a
preprocessed scan, and `<environment>` by the path of a Python environment with Triton 3.9.

```bash
S=mbirtorch_plans/plans/faster_projections/experiments/run_on_gautschi.sh
sbatch --gpus-per-node=2 --cpus-per-task=28 $S tests:best_sizes nightly_parallel_cells:best_sizes \
    nightly_multiaxis_parallel_cells:best_sizes nightly_cone_cells:best_sizes
sbatch --time=01:30:00 $S first_use best_sizes_cone best_sizes_multiaxis_parallel best_sizes_parallel \
    best_sizes_cone_larger_voxels best_sizes_multiaxis_parallel_larger_voxels
experiments=
for rows in 64 32 16; do
    experiments="$experiments best_sizes_cone_${rows}_rows best_sizes_multiaxis_parallel_${rows}_rows"
done
sbatch --time=01:15:00 $S $experiments
sbatch $S few_rows_rounding_multiaxis_parallel
sbatch --time=01:15:00 $S "measured_parallel_scan:<scan file>" "measured_cone_scan:<scan file>"
PYTHON_FOLDER=<environment> sbatch $S tests:best_sizes
PYTHON_FOLDER=<environment> sbatch $S best_sizes_cone best_sizes_multiaxis_parallel best_sizes_parallel
```

The same experiments run on an MI210 with `run_on_negishi.sh`.  These jobs ran the tests with the last version:

| Job | GPU | Content |
|---|---|---|
| 21563931 | H100 | The three geometries at the largest size, larger voxels, and the first use of the kernels |
| 21567305 | H100 | mbirtorch's test suite, and the nightly's sizes |
| 21563932 | H100 | Detectors with few rows, and the sizes of the back programs (`time_block_sizes.md`) |
| 21564278 | H100 | The measured scans |
| 21563933 | H100 | mbirtorch's test suite with Triton 3.9.0 |
| 21564279 | H100 | The three geometries at the largest size with Triton 3.9.0 |
| 21568067 | H100 | A repetition of three tests with few rows, and commit d18f4a7 with 16 rows in cone beam |
| 21568343 | H100 | The rounding with 16 rows in multi-axis parallel beam (`few_rows_rounding_multiaxis_parallel`) |
| 48482720 | two MI210s | mbirtorch's test suite |
| 48482721 | MI210 | The first use of the kernels, many pixel columns (`time_on_amd.md`), and the sizes of the back programs (`time_block_sizes.md`) |
| 48483106 | MI210 | The three geometries at the largest size |
| 48483150 | MI210 | Detectors with few rows, and larger voxels |
| 48485128 | two MI210s | The nightly's VCD test in the three geometries |

All jobs used torch 2.14.1.  The jobs without a Triton version in the table used Triton 3.8.0.  The files are in
`results/`.  Each file name starts with the GPU and the number of the job.
