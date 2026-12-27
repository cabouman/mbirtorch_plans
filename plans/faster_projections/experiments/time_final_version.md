# Timing of the last version

Status: run on 2026-12-26 on H100s of gautschi.

## Question

How much time and GPU memory does the last version of the branch `claude/faster-projections` save?  Does it agree with
today's version, and do mbirtorch's tests pass?

- **Time.**  On one GPU, the nightly's VCD test at the largest size takes 55% of today's time in cone beam, 54% in
  multi-axis parallel beam, and 82% in ordinary parallel beam.
- **Memory.**  The peak GPU memory of this test falls by 0.3 to 0.7 GB with weights and by 3.1 to 3.5 GB without
  weights.
- **Agreement.**  The volumes of this test agree to within rounding, and all tests of mbirtorch pass.

## Method

The last version contains all six stages, the corrections after the reviews of the code, two changes that followed from
Greg's questions, and four commits that followed from the tests on an AMD GPU.  Section 2.1 of `changes.md` lists its
commits.  The case and the workloads are those of `time_stages.md` and `time_parallel_beam.md`.

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| The version before the last changes | `final` | 80f6144 |
| The last version | `branch` | 83730f1 |

The last changes are the four commits between the last two versions.  `time_on_amd.md` gives the times on an AMD GPU.

| Job | GPUs | Content |
|---|---|---|
| 21466539 | 1 | mbirtorch's test suite, reconstructions and single projections in cone beam, and the C++ kernels |
| 21466540 | 2 | mbirtorch's test suite, and the nightly's tests of all three geometries |
| 21466541 | 1 | Reconstructions in both parallel beam geometries, and single projections in multi-axis parallel beam |
| 21466542 | 1 | A detector with 16 rows, and two measured scans |
| 21466543 | 1 | mbirtorch's test suite and the reconstructions of all geometries, with Triton 3.9.0 |

All jobs used torch 2.14.1+cu132.  Job 21466543 used Triton 3.9.0, and all others used Triton 3.8.0.  The files are in
`results/`, and each file name starts with `h100_job_` and the number of the job.  Earlier jobs tested the version
before the last changes in the same way.  Their files are in the same folder, for example those of jobs 21412800 and
21418696.

A GB is 10^9 bytes, and an MB is 2^20 bytes, as in the nightly.

## Reconstructions on one GPU

**One iteration with 128 subsets.**  This is the workload `iteration`.  The times are in seconds.

| Geometry | Part | Today | Last version | Relative to today |
|---|---|---|---|---|
| Cone beam | Back projections | 6.00 | 2.92 | 49% |
| Cone beam | Forward projections | 5.31 | 2.89 | 54% |
| Cone beam | Everything else | 1.61 | 1.66 | 103% |
| Cone beam | Total | 12.92 | 7.47 | 58% |
| Multi-axis parallel beam | Back projections | 5.50 | 2.84 | 52% |
| Multi-axis parallel beam | Forward projections | 5.85 | 2.71 | 46% |
| Multi-axis parallel beam | Everything else | 1.61 | 1.66 | 103% |
| Multi-axis parallel beam | Total | 12.96 | 7.21 | 56% |
| Ordinary parallel beam | Back projections | 2.30 | 0.87 | 38% |
| Ordinary parallel beam | Forward projections | 2.86 | 1.79 | 62% |
| Ordinary parallel beam | Everything else | 1.61 | 1.61 | 100% |
| Ordinary parallel beam | Total | 6.77 | 4.27 | 63% |

**The three workloads with all three versions.**  `recon` is the nightly's VCD test with weights, and
`recon_unweighted` is the same test without weights.  The times are in seconds.

| Geometry | Test | Today | Before the last changes | Relative to today | Last version | Relative to today |
|---|---|---|---|---|---|---|
| Cone beam | `iteration` | 12.92 | 8.12 | 63% | 7.47 | 58% |
| Cone beam | `recon` | 44.75 | 27.40 | 61% | 24.80 | 55% |
| Cone beam | `recon_unweighted` | 43.94 | 26.61 | 61% | 23.88 | 54% |
| Multi-axis parallel beam | `iteration` | 12.96 | 7.77 | 60% | 7.21 | 56% |
| Multi-axis parallel beam | `recon` | 43.25 | 25.81 | 60% | 23.54 | 54% |
| Multi-axis parallel beam | `recon_unweighted` | 42.45 | 24.95 | 59% | 22.66 | 53% |
| Ordinary parallel beam | `iteration` | 6.77 | 4.26 | 63% | 4.27 | 63% |
| Ordinary parallel beam | `recon` | 14.91 | 12.16 | 82% | 12.14 | 81% |
| Ordinary parallel beam | `recon_unweighted` | 13.99 | 11.25 | 80% | 11.21 | 80% |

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
| Ordinary parallel beam | `recon` | 22.83 | 22.10 | 97% |
| Ordinary parallel beam | `recon_unweighted` | 22.83 | 19.34 | 85% |

**Largest difference between the volumes of the two versions.**  It is relative to the largest value of the volume.
For `iteration`, the volumes are compared after seven iterations with 128 subsets.

| Geometry | Test | Difference |
|---|---|---|
| Cone beam | `iteration` | 4.9e-3 |
| Cone beam | `recon` | 2.0e-5 |
| Cone beam | `recon_unweighted` | 2.0e-5 |
| Multi-axis parallel beam | `iteration` | 8.4e-3 |
| Multi-axis parallel beam | `recon` | 1.1e-5 |
| Multi-axis parallel beam | `recon_unweighted` | 1.5e-5 |
| Ordinary parallel beam | `iteration` | 6.8e-2 |
| Ordinary parallel beam | `recon` | 6.0e-7 |
| Ordinary parallel beam | `recon_unweighted` | 4.4e-6 |

- **The volumes of the VCD test agree to within rounding.**  The largest difference is 2.0e-5 of the largest value.  Two
  runs of today's version differ by up to 1.8e-5 (`time_parallel_beam.md`).
- **The workload `iteration` cannot show small errors.**  VCD enlarges rounding differences in its seven iterations
  (`time_stages.md`).  Two runs of today's version differ by 0.8% in cone beam, 0.5% in multi-axis parallel beam, and
  5.7% in ordinary parallel beam.  The last version differs from today's by about the same amounts.
- **The GPU reached its power limit in the VCD test.**  Its clock then fell from 1980 MHz at some moments.  The lowest
  clock was 1500 MHz in cone beam, 1770 MHz in multi-axis parallel beam, and 1530 MHz in ordinary parallel beam.
- **mbirtorch's tests pass.**  On one GPU, 486 tests passed.  The other 31 tests were skipped, because they need two
  GPUs.

## Measured scans

The nightly's sinogram consists of random numbers.  We therefore also reconstructed two measured scans with 15
iterations, which is mbirtorch's default.  Both reconstructions use transmission root weights.  The script
`measured_scan.py` runs today's version, the last version, and today's version again.  The time contains the initial
image and all iterations.

| Geometry | Sinogram | Volume | Time, today | Time, last version | Relative to today | Peak memory, today | Peak memory, last version | Difference between the versions | Difference between two runs of today |
|---|---|---|---|---|---|---|---|---|---|
| Cone beam | 1050 x 1024 x 1024 | 1024 x 1024 x 1024 | 219 s | 131 s | 60% | 24.7 GB | 24.3 GB | 5.5e-5 | 5.0e-5 |
| Ordinary parallel beam | 1313 x 540 x 1280 | 1664 x 1664 x 540 | 149 s | 116 s | 77% | 28.4 GB | 28.2 GB | 2.0e-6 | 1.9e-6 |

- **The last version takes 40% less time in cone beam and 23% less time in ordinary parallel beam.**  The table compares
  it with the faster run of today's version.
- **The volumes differ by about as much as those of two runs of today's version.**  The differences in the table are
  root mean squares, relative to the root mean square of the volume.
- **At single voxels, the differences are larger.**  In cone beam, the largest difference is 8.6e-3 of the largest
  value, and two runs of today's version differ by up to 1.1e-2.  In ordinary parallel beam, these numbers are 2.0e-3
  and 2.1e-3.

## A detector with 16 rows

In cone beam and multi-axis parallel beam, VCD keeps the usual order for a detector with few rows (Section 8 of the
plan).  The changed kernels then still run, but the copy of each back projection contains the rows of zeros.  A sinogram
with 16 rows is copied into an array with 48 rows.  This test shows whether the last version is slower than today's
version there.  The sinogram has 1024 views, 16 rows, and 992 channels.  Today's version ran twice.  The times are in
milliseconds.

| Geometry | Test | Today, first run | Last version | Today, second run | Relative to the faster run of today |
|---|---|---|---|---|---|
| Cone beam | `back_all` | 195.8 | 181.8 | 194.4 | 94% |
| Cone beam | `forward_all` | 345.5 | 326.7 | 344.8 | 95% |
| Cone beam | `iteration` | 1,565 | 1,675 | 1,634 | 107% |
| Cone beam | `recon` | 2,918 | 2,832 | 2,914 | 97% |
| Multi-axis parallel beam | `back_all` | 117.4 | 107.3 | 116.7 | 92% |
| Multi-axis parallel beam | `forward_all` | 193.5 | 143.6 | 193.5 | 74% |
| Multi-axis parallel beam | `iteration` | 1,772 | 1,835 | 1,678 | 109% |
| Multi-axis parallel beam | `recon` | 2,030 | 1,911 | 2,024 | 94% |
| Ordinary parallel beam | `back_all` | 68.8 | 64.6 | 68.8 | 94% |
| Ordinary parallel beam | `forward_all` | 174.7 | 174.6 | 174.6 | 100% |
| Ordinary parallel beam | `iteration` | 1,122 | 1,072 | 1,122 | 96% |
| Ordinary parallel beam | `recon` | 1,471 | 1,434 | 1,460 | 98% |

- **The nightly's VCD test (`recon`) takes 2% to 6% less time.**  Its large subsets gain from the changed kernels.
- **One iteration with 128 subsets takes 3% to 7% longer in cone beam and 4% to 9% longer in multi-axis parallel
  beam.**  The two runs of today's version differ by 4% and 6%.  The kernels themselves take 3% and 12% less time.  The
  rest of the back projections takes 0.05 s longer.  The copies are three times as large there, and this is a probable
  cause.  In ordinary parallel beam, the iteration takes 4% less time.
- **The peak GPU memory of `recon` does not rise.**  For `iteration`, it rises by 6 MB in cone beam and by 7 MB in
  multi-axis parallel beam, which is 2%.
- **In cone beam, a back projection of all pixels changes by rounding.**  The largest difference is 8.6e-7 of the
  largest value.  The larger copies need more memory, so mbirtorch puts 13 instead of 14 views into each batch.  The
  kernel then adds the values of the views in another order.  In the other two geometries, the back projections are
  identical.

**The volumes also change only by rounding.**  In cone beam, the volumes of `recon` differ by 3.7e-4 of the largest
value, but two runs of today's version differ by only 4.7e-5.  The last test of this job shows that rounding can explain
the difference.  It repeats `recon` with two small changes that alter only the rounding of today's version.  First, each
sinogram value is replaced by the next larger or smaller float32 number.  Second, each batch has at most 13 views.  The
table shows the largest difference from the first run of today's version in this test.

| Run | Largest difference |
|---|---|
| Today's version, second run | 4.1e-6 |
| Today's version, with the next float32 numbers | 2.1e-4 |
| Today's version, with at most 13 views in each batch | 2.9e-4 |
| Last version | 3.3e-4 |

Today's version with other batches differs by nearly as much as the last version, so rounding can explain the
difference.

In multi-axis parallel beam, VCD enlarges rounding differences much more.  The volumes of `recon` differ by 3.5e-2
there.  Two runs of today's version differ by 1.0e-2 in this job, and they differed by 2.5e-2 in job 21418595.

## Triton 3.9

PyTorch 2.15 and 2.16 use Triton 3.9.  In November 2026, this version of Triton slowed down the forward kernel of
ordinary parallel beam, and mbirtorch corrected this (commit 1a6b411).  We therefore repeated the reconstructions with
Triton 3.9.0 and the same version of PyTorch.  The times are in seconds.

| Geometry | Test | Today, Triton 3.8 | Last version, Triton 3.8 | Today, Triton 3.9 | Last version, Triton 3.9 | Relative to today, Triton 3.9 |
|---|---|---|---|---|---|---|
| Cone beam | `iteration` | 12.92 | 7.47 | 13.27 | 7.45 | 56% |
| Cone beam | `recon` | 44.75 | 24.80 | 46.62 | 24.80 | 53% |
| Cone beam | `recon_unweighted` | 43.94 | 23.88 | 45.76 | 23.99 | 52% |
| Multi-axis parallel beam | `iteration` | 12.96 | 7.21 | 13.17 | 7.22 | 55% |
| Multi-axis parallel beam | `recon` | 43.25 | 23.54 | 45.02 | 23.61 | 52% |
| Multi-axis parallel beam | `recon_unweighted` | 42.45 | 22.66 | 44.23 | 22.71 | 51% |
| Ordinary parallel beam | `iteration` | 6.77 | 4.27 | 6.78 | 4.29 | 63% |
| Ordinary parallel beam | `recon` | 14.91 | 12.14 | 15.14 | 12.37 | 82% |
| Ordinary parallel beam | `recon_unweighted` | 13.99 | 11.21 | 14.25 | 11.50 | 81% |

- **In cone beam and multi-axis parallel beam, the last version is as fast as with Triton 3.8.**  Its times differ by at
  most 1%.  Today's version takes 2% to 4% longer with Triton 3.9.
- **In ordinary parallel beam, the VCD test takes about 2% longer with Triton 3.9.**  This holds for both versions.
- **The savings are therefore about the same.**  With Triton 3.9, the VCD test (`recon`) takes 47% less time in cone
  beam, 48% less in multi-axis parallel beam, and 18% less in ordinary parallel beam.
- **The volumes of the VCD test agree to within rounding.**  The largest difference is 5.5e-5 of the largest value.  In
  `recon`, the last version differs from today's by 1.1e-5 in multi-axis parallel beam and by 1.0e-6 in ordinary
  parallel beam.  Two runs of today's version differ by 5.9e-6 and 6.5e-7 (job 21423456).
- **The workload `iteration` cannot show small errors here either.**  In ordinary parallel beam, the volumes of the two
  versions differ by 10% of the largest value, and two runs of today's version differ by 7%.
- **mbirtorch's tests pass.**  On one GPU, 486 tests passed.  The other 31 tests were skipped, because they need two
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
| 200 x 208 x 160 | 1 | 6.7 | 4.8 | 7.4 | 4.4 | 400 | 379 | 95% | 232 MB | 240 MB |
| 512 x 448 x 384 | 1 | 179 | 93.8 | 154 | 89.7 | 2,043 | 1,407 | 69% | 2,202 MB | 2,166 MB |
| 512 x 448 x 384 | 2 | 110 | 67.3 | 98.0 | 58.0 | 1,712 | 1,416 | 83% | 1,362 MB | 1,374 MB |
| 513 x 449 x 385 | 1 | 189 | 96.5 | 180 | 102 | 2,292 | 1,621 | 71% | 2,219 MB | 2,058 MB |
| 1024 x 1008 x 992 | 1 | 4,813 | 2,341 | 4,532 | 2,346 | 44,934 | 24,822 | 55% | 21,864 MB | 21,542 MB |
| 1024 x 1008 x 992 | 2 | 2,448 | 1,321 | 2,347 | 1,259 | 24,044 | 13,580 | 56% | 11,746 MB | 11,726 MB |

### Multi-axis parallel beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 129 x 113 x 97 | 1 | 2.4 | 2.2 | 2.0 | 2.0 | 389 | 382 | 98% | 73 MB | 74 MB |
| 256 x 224 x 192 | 1 | 12.1 | 6.7 | 11.4 | 6.3 | 449 | 411 | 92% | 323 MB | 313 MB |
| 512 x 448 x 384 | 1 | 182 | 82.9 | 141 | 81.1 | 1,908 | 1,186 | 62% | 1,921 MB | 1,885 MB |
| 512 x 448 x 384 | 2 | 94.5 | 47.4 | 89.0 | 50.6 | 1,580 | 1,367 | 87% | 1,115 MB | 1,093 MB |
| 513 x 449 x 385 | 1 | 182 | 86.6 | 164 | 82.4 | 2,055 | 1,305 | 64% | 1,936 MB | 1,830 MB |
| 513 x 449 x 385 | 2 | 102 | 50.4 | 91.5 | 51.6 | 1,825 | 1,529 | 84% | 1,131 MB | 1,103 MB |
| 1024 x 1008 x 992 | 1 | 4,884 | 2,245 | 4,175 | 2,338 | 43,774 | 23,725 | 54% | 21,488 MB | 21,248 MB |
| 1024 x 1008 x 992 | 2 | 2,526 | 1,272 | 2,152 | 1,226 | 23,364 | 12,814 | 55% | 11,420 MB | 11,275 MB |

### Ordinary parallel beam

| Size | GPUs | Forward, today | Forward, last | Back, today | Back, last | VCD test, today | VCD test, last | VCD test, relative to today | Memory, today | Memory, last |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 3.3 | 3.3 | 2.0 | 1.9 | 303 | 295 | 97% | 235 MB | 250 MB |
| 512 x 448 x 384 | 1 | 57.9 | 58.3 | 28.8 | 24.8 | 827 | 720 | 87% | 2,146 MB | 2,062 MB |
| 512 x 448 x 384 | 2 | 30.7 | 30.6 | 22.7 | 33.4 | 1,077 | 1,004 | 93% | 1,163 MB | 1,043 MB |
| 513 x 449 x 385 | 1 | 71.7 | 67.2 | 38.4 | 29.6 | 891 | 812 | 91% | 2,369 MB | 2,332 MB |
| 1024 x 1008 x 992 | 1 | 1,784 | 1,784 | 776 | 652 | 14,971 | 12,204 | 82% | 21,770 MB | 21,076 MB |
| 1024 x 1008 x 992 | 2 | 852 | 848 | 431 | 350 | 8,290 | 6,696 | 81% | 11,468 MB | 10,977 MB |

- **Back projections are identical to today's at all sizes.**
- **Forward projections change by rounding in cone beam and multi-axis parallel beam.**  The sums of the results differ
  by at most 1.9e-6 of their value.
- **The nightly's own comparison finds no error.**  It reports a warning for the forward projections in cone beam and
  multi-axis parallel beam, because some of its sample values change by rounding.  Only the smallest size in multi-axis
  parallel beam gets no warning.  The nightly also reports that the second GPU helps less in the VCD test at the middle
  sizes.  This concerns 512 x 448 x 384 in both geometries, and 513 x 449 x 385 in multi-axis parallel beam.
- **One back projection of ordinary parallel beam was slower in this job.**  At 512 x 448 x 384 on two GPUs, it took
  33 ms with the last version and 23 ms with today's version.  This time varies much from job to job.  In jobs 21409897
  and 21418696, it took 22 and 36 ms with today's version, and 19 and 17 ms with the same kernel as in the last version.
- **mbirtorch's tests pass.**  On two GPUs, 517 tests passed, and none was skipped.

## How to run it

The last sections of `time_back_kernels.md` and `time_stages.md` show how to create the folder on gautschi.  Run these
commands in that folder.  Replace `<scan file>` by the path of a preprocessed scan, and `<environment>` by the path of a
Python environment with Triton 3.9.

```bash
S=mbirtorch_plans/plans/faster_projections/experiments/run_on_gautschi.sh
sbatch --time=01:30:00 $S tests:branch final_cone final_cone_projections slice_counts_cone shared_memory_in_vcd
sbatch --time=01:15:00 $S final_multiaxis_parallel final_parallel final_multiaxis_projections \
    slice_counts_multiaxis_parallel
sbatch --time=01:30:00 --gpus-per-node=2 --cpus-per-task=28 $S tests:branch nightly_cone_cells:branch \
    nightly_multiaxis_parallel_cells:branch nightly_parallel_cells:branch
sbatch --time=01:45:00 $S few_rows_cone few_rows_multiaxis_parallel few_rows_parallel few_rows_rounding \
    "measured_cone_scan:<scan file>" "measured_parallel_scan:<scan file>"
PYTHON_FOLDER=<environment> sbatch --time=01:30:00 $S tests:branch final_cone final_multiaxis_parallel final_parallel
```
