# Timing of the final version

Status: run on 2026-12-26 on H100s of gautschi.

## Question

How much time and GPU memory does the final version of the branch `claude/faster-projections` save?  Does it agree with
today's version, and do mbirtorch's tests pass?

- **Time.**  On one GPU, the nightly's VCD test at the largest size takes 38% less time in cone beam, 40% less in
  multi-axis parallel beam, and 18% less in ordinary parallel beam.
- **Memory.**  The peak GPU memory of this test falls by 0.3 to 0.7 GB with weights and by 3.1 to 3.5 GB without
  weights.
- **Agreement.**  The volumes of this test agree to within rounding, and all tests of mbirtorch pass.

## Method

The final version contains all six stages, the corrections after the reviews of the code, and two changes that followed
from Greg's questions.  Section 2.1 of `changes.md` lists its commits.  The case and the workloads are those of
`time_stages.md` and `time_parallel_beam.md`.

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| The final version | `final` | 80f6144 |

| Job | GPUs | Commit | Content |
|---|---|---|---|
| 21412800 | 1 | ff0c7d6 | Reconstructions in cone beam and multi-axis parallel beam, and mbirtorch's test suite |
| 21413279 | 1 | c1c8f27 | Reconstructions in ordinary parallel beam |
| 21418595 | 1 | 3c0a19e | A detector with 16 rows, and two measured scans |
| 21418696 | 2 | 7fe8ee0 | The nightly's tests of all three geometries, and mbirtorch's test suite |
| 21420672 | 1 | 7fe8ee0 | The effect of rounding on a detector with 16 rows |
| 21420673 | 1 | 7fe8ee0 | The reconstructions of the first two jobs and mbirtorch's test suite, with Triton 3.9.0 |
| 21423456 | 1 | ae82c8f | Two runs of today's version in both parallel beam geometries, with Triton 3.9.0 |
| 21427015 | 1 | 80f6144 | mbirtorch's test suite, and the reconstructions in cone beam again |
| 21427038 | 2 | 80f6144 | mbirtorch's test suite |

The last two jobs ran the final version.  The jobs before them ran earlier commits, but their results also hold for the
final version.  Commit c1c8f27 changes only the back kernel of ordinary parallel beam.  The later commits do not change
what the kernels compute.  They change the conditions for the kernel order, the check of the GPU memory, the order of
prepared weights, the tests, and the documentation.  They also add a check of the batch size before each start of a
kernel.  The reconstructions on this page do not use prepared weights.

Job 21427015 repeated the reconstructions in cone beam.  Its times differ from those of job 21412800 by at most 0.3%,
and its peak GPU memory is the same.  In the workload `iteration`, the volumes of the two versions differ by 1.1%, and
by 0.5% in job 21412800.  This difference changes from run to run, because VCD enlarges rounding differences there.

All jobs used torch 2.14.1+cu132.  Jobs 21420673 and 21423456 used Triton 3.9.0, and all others used Triton 3.8.0.  The
files are in `results/`, and each file name starts with `h100_job_` and the number of the job.

A GB is 10^9 bytes, and an MB is 2^20 bytes, as in the nightly.

## Reconstructions on one GPU

**One iteration with 128 subsets.**  This is the workload `iteration`.  The times are in seconds.

| Part | Cone beam, today | Cone beam, final | Multi-axis parallel beam, today | Multi-axis parallel beam, final | Ordinary parallel beam, today | Ordinary parallel beam, final |
|---|---|---|---|---|---|---|
| Back projection | 6.04 | 3.62 | 5.50 | 3.42 | 2.30 | 0.87 |
| Forward projection | 5.33 | 2.89 | 5.84 | 2.70 | 2.87 | 1.79 |
| Everything else | 1.61 | 1.66 | 1.61 | 1.66 | 1.61 | 1.61 |
| Total | 12.98 | 8.17 | 12.94 | 7.78 | 6.78 | 4.26 |

**The nightly's VCD test.**  `recon` has weights, and `recon_unweighted` has none.  The times are in seconds.

| Geometry | Test | Today | Final |
|---|---|---|---|
| Cone beam | `recon` | 44.91 | 27.28 |
| Cone beam | `recon_unweighted` | 44.12 | 26.48 |
| Multi-axis parallel beam | `recon` | 43.15 | 25.88 |
| Multi-axis parallel beam | `recon_unweighted` | 42.50 | 25.03 |
| Ordinary parallel beam | `recon` | 14.83 | 12.08 |
| Ordinary parallel beam | `recon_unweighted` | 13.93 | 11.24 |

**Peak GPU memory in GB.**

| Geometry | Test | Today | Final |
|---|---|---|---|
| Cone beam | `iteration` | 21.34 | 20.72 |
| Cone beam | `recon` | 22.93 | 22.59 |
| Cone beam | `recon_unweighted` | 22.93 | 19.47 |
| Multi-axis parallel beam | `iteration` | 21.33 | 20.71 |
| Multi-axis parallel beam | `recon` | 22.53 | 22.28 |
| Multi-axis parallel beam | `recon_unweighted` | 22.53 | 19.47 |
| Ordinary parallel beam | `iteration` | 21.34 | 20.32 |
| Ordinary parallel beam | `recon` | 22.83 | 22.10 |
| Ordinary parallel beam | `recon_unweighted` | 22.83 | 19.34 |

**Largest difference between the volumes of the two versions.**  It is relative to the largest value of the volume.
For `iteration`, the volumes are compared after seven iterations with 128 subsets.

| Geometry | Test | Difference |
|---|---|---|
| Cone beam | `iteration` | 5.5e-3 |
| Cone beam | `recon` | 2.4e-5 |
| Cone beam | `recon_unweighted` | 3.7e-5 |
| Multi-axis parallel beam | `iteration` | 4.7e-3 |
| Multi-axis parallel beam | `recon` | 1.0e-5 |
| Multi-axis parallel beam | `recon_unweighted` | 7.6e-6 |
| Ordinary parallel beam | `iteration` | 5.8e-2 |
| Ordinary parallel beam | `recon` | 7.0e-7 |
| Ordinary parallel beam | `recon_unweighted` | 5.1e-6 |

- **The volumes of the VCD test agree to within rounding.**  The largest difference is 3.7e-5 of the largest value.  Two
  runs of today's version differ by up to 1.8e-5 (`time_parallel_beam.md`).
- **The workload `iteration` cannot show small errors.**  VCD enlarges rounding differences in its seven iterations
  (`time_stages.md`).  Two runs of today's version differ by 0.8% in cone beam, 0.5% in multi-axis parallel beam, and
  5.7% in ordinary parallel beam.  The final version differs from today's by about the same amounts.
- **The GPU reached its power limit in the VCD test.**  Its clock then fell from 1980 MHz at some moments.  The lowest
  clock was 1695 MHz in cone beam and 1635 MHz in ordinary parallel beam.
- **mbirtorch's tests pass.**  With the final version on one GPU, 470 tests passed (job 21427015).  The other 31 tests
  were skipped, because they need two GPUs.

## Measured scans

The nightly's sinogram consists of random numbers.  We therefore also reconstructed two measured scans with 15
iterations, which is mbirtorch's default.  Both reconstructions use transmission root weights.  The script
`measured_scan.py` runs today's version, the final version, and today's version again.  The time contains the initial
image and all iterations.

| Geometry | Sinogram | Volume | Time, today | Time, final | Peak memory, today | Peak memory, final | Difference between the versions | Difference between two runs of today |
|---|---|---|---|---|---|---|---|---|
| Cone beam | 1050 x 1024 x 1024 | 1024 x 1024 x 1024 | 221 s | 142 s | 24.7 GB | 24.3 GB | 7.0e-5 | 4.1e-5 |
| Ordinary parallel beam | 1313 x 540 x 1280 | 1664 x 1664 x 540 | 150 s | 116 s | 28.4 GB | 28.2 GB | 1.3e-6 | 1.5e-6 |

- **The final version takes 36% less time in cone beam and 22% less time in ordinary parallel beam.**  The table
  compares it with the faster run of today's version.
- **The volumes differ by about as much as those of two runs of today's version.**  The differences in the table are
  root mean squares, relative to the root mean square of the volume.
- **At single voxels, the differences are larger.**  In cone beam, the largest difference is 1.0e-2 of the largest
  value, and two runs of today's version differ by up to 9.4e-3.  In ordinary parallel beam, these numbers are 5.6e-4
  and 1.1e-3.

## A detector with 16 rows

In cone beam and multi-axis parallel beam, VCD keeps the usual order for a detector with few rows (Section 8 of the
plan).  The changed kernels then still run, but the copy of each back projection contains the rows of zeros.  A sinogram
with 16 rows is copied into an array with 48 rows.  This test shows whether the final version is slower than today's
version there.  The sinogram has 1024 views, 16 rows, and 992 channels.  Today's version ran twice.  The times are in
milliseconds.

| Geometry | Test | Today, first run | Final | Today, second run |
|---|---|---|---|---|
| Cone beam | `back_all` | 195.7 | 162.8 | 195.5 |
| Cone beam | `forward_all` | 348.9 | 327.6 | 344.9 |
| Cone beam | `iteration` | 1,588 | 1,646 | 1,626 |
| Cone beam | `recon` | 2,903 | 2,737 | 2,897 |
| Multi-axis parallel beam | `back_all` | 118.8 | 89.5 | 117.1 |
| Multi-axis parallel beam | `forward_all` | 197.8 | 143.5 | 196.6 |
| Multi-axis parallel beam | `iteration` | 1,757 | 1,703 | 1,665 |
| Multi-axis parallel beam | `recon` | 2,030 | 1,856 | 2,020 |
| Ordinary parallel beam | `back_all` | 73.7 | 69.8 | 69.5 |
| Ordinary parallel beam | `forward_all` | 174.4 | 175.2 | 174.9 |
| Ordinary parallel beam | `iteration` | 1,116 | 1,067 | 1,129 |
| Ordinary parallel beam | `recon` | 1,486 | 1,451 | 1,493 |

- **The nightly's VCD test (`recon`) takes 2% to 8% less time.**  Its large subsets gain from the changed kernels.
- **In cone beam, one iteration with 128 subsets takes 1% to 4% longer.**  The kernels of its back projections take 13%
  longer.  The copies are three times as large there, and this is a probable cause.  In multi-axis parallel beam, the
  time of the final version lies between the times of the two runs of today's version.
- **The peak GPU memory of `recon` does not rise.**  For `iteration`, it rises by 6 MB in cone beam and by 7 MB in
  multi-axis parallel beam, which is 2%.
- **In cone beam, a back projection of all pixels changes by rounding.**  The largest difference is 8.6e-7 of the
  largest value.  The larger copies need more memory, so mbirtorch puts 13 instead of 14 views into each batch.  The
  kernel then adds the values of the views in another order.  In the other two geometries, the back projections are
  identical.

**The volumes also change only by rounding.**  In cone beam, the volumes of `recon` differ by 3.4e-4 of the largest
value, but two runs of today's version differ by only 3.2e-5.  Job 21420672 therefore tested whether rounding can
explain the difference.  It repeated `recon` with two small changes that alter only the rounding of today's version.
First, each sinogram value was replaced by the next larger or smaller float32 number.  Second, each batch had at most
13 views.  The table shows the largest difference from the first run of today's version in this job.

| Run | Largest difference |
|---|---|
| Today's version, second run | 3.6e-5 |
| Today's version, with the next float32 numbers | 2.0e-4 |
| Today's version, with at most 13 views in each batch | 3.6e-4 |
| Final version | 3.6e-4 |

Today's version with other batches differs by as much as the final version, so rounding explains the difference.  In
multi-axis parallel beam, the final version differs by 3.0e-2, and two runs of today's version differ by 2.5e-2.  VCD
enlarges rounding differences much more there.

## Triton 3.9

PyTorch 2.15 and 2.16 use Triton 3.9.  In November 2026, this version of Triton slowed down the forward kernel of
ordinary parallel beam, and mbirtorch corrected this (commit 1a6b411).  We therefore repeated the reconstructions with
Triton 3.9.0 and the same version of PyTorch.  The times are in seconds.

| Geometry | Test | Today, Triton 3.8 | Final, Triton 3.8 | Today, Triton 3.9 | Final, Triton 3.9 |
|---|---|---|---|---|---|
| Cone beam | `iteration` | 12.98 | 8.17 | 13.24 | 8.17 |
| Cone beam | `recon` | 44.91 | 27.28 | 46.69 | 27.58 |
| Cone beam | `recon_unweighted` | 44.12 | 26.48 | 45.85 | 26.71 |
| Multi-axis parallel beam | `iteration` | 12.94 | 7.78 | 13.23 | 7.79 |
| Multi-axis parallel beam | `recon` | 43.15 | 25.88 | 44.92 | 25.89 |
| Multi-axis parallel beam | `recon_unweighted` | 42.50 | 25.03 | 44.17 | 25.08 |
| Ordinary parallel beam | `iteration` | 6.78 | 4.26 | 6.80 | 4.29 |
| Ordinary parallel beam | `recon` | 14.83 | 12.08 | 15.18 | 12.38 |
| Ordinary parallel beam | `recon_unweighted` | 13.93 | 11.24 | 14.26 | 11.51 |

- **In cone beam and multi-axis parallel beam, the final version is as fast as with Triton 3.8.**  Its times differ by
  at most 1%.  Today's version takes 2% to 4% longer with Triton 3.9.
- **In ordinary parallel beam, the VCD test takes 2% to 3% longer with Triton 3.9.**  This holds for both versions.
- **The savings are therefore about the same.**  With Triton 3.9, the VCD test (`recon`) takes 41% less time in cone
  beam, 42% less in multi-axis parallel beam, and 18% less in ordinary parallel beam.
- **The volumes of the VCD test agree to within rounding.**  The largest difference is 8.9e-5 of the largest value.  In
  `recon`, the final version differs from today's by 1.1e-5 in multi-axis parallel beam and by 1.6e-6 in ordinary
  parallel beam.  Two runs of today's version differ by 5.9e-6 and 6.5e-7 (job 21423456).
- **The workload `iteration` cannot show small errors here either.**  In ordinary parallel beam, the volumes of the two
  versions differ by 10% of the largest value, and two runs of today's version differ by 7%.
- **mbirtorch's tests pass.**  With commit 7fe8ee0 on one GPU, 459 tests passed.  The other 31 tests were skipped,
  because they need two GPUs.

**Triton 3.10 will change a default that concerns all kernels.**  A fused instruction multiplies two values and adds a
third one in one step.  Triton 3.9 warns that Triton 3.10 will use no such instructions by default.  We counted the
instructions without them (`TRITON_DEFAULT_FP_FUSION=0 python count_instructions.py`).  The back kernel of cone beam
then needs 91 instead of 77 instructions for each voxel and view, and the forward kernel needs 75 instead of 66
instructions for each pixel, row, and view.  Today's kernels need 144 instead of 130, and 135 instead of 125.  The
environment variable `TRITON_DEFAULT_FP_FUSION=1` keeps the fused instructions in Triton 3.9.  We have not measured the
times without them.

## The nightly's tests at all sizes

A size gives the numbers of views, detector rows, and channels.  The columns "Forward" and "Back" are projections of all
pixels.  Today's version ran in the same job.  The times are in milliseconds.

### Cone beam

| Size | GPUs | Forward, today | Forward, final | Back, today | Back, final | VCD test, today | VCD test, final | Memory, today | Memory, final |
|---|---|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 6.8 | 4.7 | 7.4 | 5.4 | 391 | 383 | 232 MB | 240 MB |
| 512 x 448 x 384 | 1 | 179 | 92.7 | 152 | 104 | 2,070 | 1,495 | 2,202 MB | 2,166 MB |
| 512 x 448 x 384 | 2 | 94.6 | 53.1 | 97.4 | 69.4 | 1,775 | 1,435 | 1,362 MB | 1,374 MB |
| 513 x 449 x 385 | 1 | 179 | 96.0 | 179 | 117 | 2,399 | 1,630 | 2,219 MB | 2,058 MB |
| 1024 x 1008 x 992 | 1 | 4,815 | 2,311 | 4,501 | 2,938 | 45,057 | 28,020 | 21,864 MB | 21,542 MB |
| 1024 x 1008 x 992 | 2 | 2,450 | 1,301 | 2,333 | 1,545 | 24,145 | 15,012 | 11,746 MB | 11,726 MB |

### Multi-axis parallel beam

| Size | GPUs | Forward, today | Forward, final | Back, today | Back, final | VCD test, today | VCD test, final | Memory, today | Memory, final |
|---|---|---|---|---|---|---|---|---|---|
| 129 x 113 x 97 | 1 | 2.4 | 2.0 | 2.1 | 2.1 | 405 | 366 | 73 MB | 74 MB |
| 256 x 224 x 192 | 1 | 12.3 | 6.6 | 11.4 | 8.5 | 424 | 416 | 323 MB | 313 MB |
| 512 x 448 x 384 | 1 | 183 | 87.7 | 140 | 103 | 1,902 | 1,277 | 1,921 MB | 1,885 MB |
| 512 x 448 x 384 | 2 | 114 | 51.7 | 88.4 | 65.4 | 1,757 | 1,425 | 1,115 MB | 1,093 MB |
| 513 x 449 x 385 | 1 | 182 | 91.1 | 164 | 114 | 2,073 | 1,451 | 1,936 MB | 1,830 MB |
| 513 x 449 x 385 | 2 | 98.0 | 61.4 | 89.0 | 65.3 | 1,941 | 1,671 | 1,131 MB | 1,103 MB |
| 1024 x 1008 x 992 | 1 | 4,819 | 2,232 | 4,175 | 2,632 | 43,267 | 25,999 | 21,488 MB | 21,248 MB |
| 1024 x 1008 x 992 | 2 | 2,499 | 1,253 | 2,152 | 1,345 | 23,324 | 13,892 | 11,420 MB | 11,275 MB |

### Ordinary parallel beam

| Size | GPUs | Forward, today | Forward, final | Back, today | Back, final | VCD test, today | VCD test, final | Memory, today | Memory, final |
|---|---|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 3.2 | 3.3 | 2.1 | 2.0 | 304 | 294 | 235 MB | 250 MB |
| 512 x 448 x 384 | 1 | 58.3 | 58.1 | 29.0 | 24.9 | 828 | 769 | 2,146 MB | 2,062 MB |
| 512 x 448 x 384 | 2 | 30.9 | 30.8 | 35.6 | 17.1 | 1,302 | 1,044 | 1,163 MB | 1,043 MB |
| 513 x 449 x 385 | 1 | 77.1 | 67.2 | 32.4 | 25.5 | 918 | 863 | 2,369 MB | 2,332 MB |
| 1024 x 1008 x 992 | 1 | 1,785 | 1,785 | 753 | 630 | 15,004 | 12,272 | 21,770 MB | 21,076 MB |
| 1024 x 1008 x 992 | 2 | 856 | 855 | 414 | 355 | 8,325 | 6,692 | 11,468 MB | 10,977 MB |

- **Back projections are identical to today's at all sizes.**
- **Forward projections change by rounding in cone beam and multi-axis parallel beam.**  The sums of the results differ
  by at most 1.9e-6 of their value.
- **The nightly's own comparison finds no error.**  It reports a warning for the forward projections in cone beam and
  multi-axis parallel beam, because some of its sample values change by rounding.  Only the smallest size in multi-axis
  parallel beam gets no warning.  The nightly also reports that the second GPU helps less at two middle sizes in
  multi-axis parallel beam.
- **mbirtorch's tests pass.**  With the final version on two GPUs, 501 tests passed, and no test was skipped
  (job 21427038).

## How to run it

The last sections of `time_back_kernels.md` and `time_stages.md` show how to create the folder on gautschi.  Run these
commands in that folder.  Replace `<scan file>` by the path of a preprocessed scan, and `<environment>` by the path of a
Python environment with Triton 3.9.

```bash
S=mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh
sbatch --time=01:30:00 $S final_parallel_back_kernel tests:final final_multiaxis_parallel final_cone final_parallel
sbatch --time=01:30:00 $S few_rows_cone few_rows_multiaxis_parallel few_rows_parallel \
    "measured_cone_scan:<scan file>" "measured_parallel_scan:<scan file>"
sbatch --time=00:20:00 $S few_rows_rounding
sbatch --time=01:30:00 --gpus-per-node=2 --cpus-per-task=28 $S tests:final nightly_cone_cells:final \
    nightly_parallel_cells:final nightly_multiaxis_parallel_cells:final
PYTHON_FOLDER=<environment> sbatch --time=01:30:00 $S final_cone final_multiaxis_parallel final_parallel tests:final
sbatch --time=01:00:00 $S tests:final final_cone
sbatch --time=00:30:00 --gpus-per-node=2 --cpus-per-task=28 $S tests:final
```
