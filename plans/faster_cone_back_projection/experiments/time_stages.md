# Timing of VCD without copies of the sinogram

Status: stages 1 to 3 ran on 2026-12-25 on H100s of gautschi.  Stage 5 has not run yet.

## Question

How much time and GPU memory does a reconstruction save after each of the stages of Section 10 of `plan.md`?

Stage 3 shortens an iteration with 128 subsets from 13.0 s to 10.9 s on one H100.  Stage 1 reduces the peak GPU memory
of a reconstruction without weights from 22.9 GB to 19.3 GB.

## Method

Stages 1 to 3 are one commit each of the mbirtorch branch `claude/faster-projections`, which starts from today's
version.  They change VCD, and they keep today's kernels.  A fourth commit follows them, which makes batches of equal
size from the views of a forward projection.  It lowers the peak memory at the smallest size of the nightly.

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| Stage 1: VCD releases its array of ones | `stage_1` | cc14468 |
| Stage 2: the cone beam projections accept the new order | `stage_2` | 25552b2 |
| Stage 3: VCD keeps its sinograms in the new order | `stage_3` | 33ce9c1 |
| Stage 3 with equal batches of views | `equal_batches` | 0ae2da5 |
| Stage 5: the changed cone beam kernels, added to the equal batches | `stage_5` | fa8992f |

Stage 5 has eight commits, and the table gives the last one.  Its sinograms have 16 rows of zeros before the first
detector row.  The job for stage 5 also times versions with 3, 8, and 32 rows of zeros.  The section "Rows of zeros"
explains why.

The case and the checks are those of `time_back_kernels.md`.  The experiment has three workloads.  `nightly_case.py`
defines them.

- **`iteration`** is one VCD iteration with 128 subsets.  A longer reconstruction runs most of its iterations with this
  partition.
- **`recon`** is the nightly's VCD test.  It has three iterations and weights.
- **`recon_unweighted`** is the same test without weights.  Only this test has an array of ones.

A second job repeats both reconstructions on two GPUs.  It also measures stage 3 at the nightly's cone beam sizes with
`nightly_cone_cells.py`, which `nightly_cone_cells.md` describes.  Another job repeats this measurement with the equal
batches.  mbirtorch's test suite runs for each version on two GPUs, and for the three stages also on one GPU.

## Results

The jobs used commits abd146a and 24a784b of this repository, torch 2.14.1+cu132, and Triton 3.8.0.  The files
`results/h100_job_21404052.csv` (one GPU) and `results/h100_job_21404063.csv` (two GPUs) hold the numbers of the first
three stages.  The times are in seconds.  A GB is 10^9 bytes, so one sinogram has 4.1 GB.

**One iteration with 128 subsets, on one GPU.**  The line "Copies and zeros" is the time of the projections outside the
kernels and the geometry arrays.

| Part | Today | Stage 1 | Stage 2 | Stage 3 | Today, second run |
|---|---|---|---|---|---|
| Back projection | 6.04 | 6.01 | 6.03 | 5.03 | 6.04 |
| Forward projection | 5.33 | 5.31 | 5.32 | 4.29 | 5.33 |
| Everything else | 1.61 | 1.61 | 1.61 | 1.61 | 1.61 |
| Total | 12.98 | 12.93 | 12.96 | 10.93 | 12.98 |
| Copies and zeros, back projection | 1.10 | 1.10 | 1.10 | 0.07 | 1.10 |
| Copies and zeros, forward projection | 1.28 | 1.28 | 1.28 | 0.22 | 1.28 |

**The nightly's VCD test.**

| Test | GPUs | Today | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|---|---|
| `recon` | 1 | 44.99 and 44.87 | 45.04 | 45.03 | 43.59 |
| `recon_unweighted` | 1 | 43.88 | 43.87 | not measured | 42.54 |
| `recon` | 2 | 23.99 | 23.95 | 24.08 | 22.63 |
| `recon_unweighted` | 2 | 23.33 | 23.32 | 23.36 | 22.13 |

**Peak GPU memory in GB.**  With two GPUs, the table gives the larger of the two peaks.

| Workload | GPUs | Today | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|---|---|
| `iteration` | 1 | 21.34 | 21.34 | 21.34 | 20.33 |
| `recon` | 1 | 22.93 | 22.93 | 22.93 | 22.20 |
| `recon_unweighted` | 1 | 22.93 | 19.34 | not measured | 19.34 |
| `recon` | 2 | 12.32 | 12.32 | 12.32 | 12.10 |
| `recon_unweighted` | 2 | 12.04 | 11.09 | 11.09 | 11.09 |

**Largest difference between the volumes.**  Each number compares a volume with that of the first run of today's
version.  It is relative to the largest value of the volume.

| Workload | GPUs | Stage 1 | Stage 2 | Stage 3 | Today, second run |
|---|---|---|---|---|---|
| `recon` | 1 | 1.2e-5 | 4.9e-6 | 1.3e-5 | 7.2e-6 |
| `recon_unweighted` | 1 | 6.4e-6 | not measured | 1.6e-5 | not measured |
| `iteration`, after 7 iterations | 1 | 1.4e-2 | 1.3e-3 | 1.7e-3 | 8.3e-3 |
| `recon` | 2 | 1.8e-5 | 1.6e-5 | 4.1e-6 | not measured |
| `recon_unweighted` | 2 | 2.8e-6 | 1.7e-5 | 9.0e-6 | not measured |

- **The times are repeatable.**  The times of one version differ by at most 0.4%.
- **The GPU clock was 1980 MHz in every run.**  The GPU reported no reason to lower it.
- **mbirtorch's tests pass.**  On one GPU, 272, 282, and 304 tests passed for the three stages.  On two GPUs, 277, 290,
  and 318 tests passed, and no test was skipped.  With the equal batches, 319 tests passed on two GPUs.  No test failed.
  Jobs 21404054, 21404065, and 21405708 ran these tests.

**The nightly's VCD test at all cone beam sizes.**  A size gives the numbers of views, detector rows, and channels.  In
this table, an MB is 2^20 bytes, as in the nightly.  The last column of the times and the last column of the memory are
from job 21405708, which measured today's version again (`results/h100_job_21405708_nightly_cone_cells.csv`).  The
memory of stage 3 is from job 21404063 (`results/h100_job_21404063_nightly_cone_cells.csv`).

| Size | GPUs | Time, today | Time, equal batches | Memory, today | Memory, stage 3 | Memory, equal batches |
|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 0.41 s | 0.39 s | 232 MB | 258 MB | 232 MB |
| 512 x 448 x 384 | 1 | 2.03 s | 1.92 s | 2,202 MB | 2,118 MB | 2,118 MB |
| 512 x 448 x 384 | 2 | 1.70 s | 1.65 s | 1,362 MB | 1,362 MB | 1,362 MB |
| 513 x 449 x 385 | 1 | 2.38 s | 2.16 s | 2,219 MB | 2,155 MB | 2,034 MB |
| 1024 x 1008 x 992 | 1 | 44.9 s | 43.6 s | 21,864 MB | 21,170 MB | 21,170 MB |
| 1024 x 1008 x 992 | 2 | 24.0 s | 22.7 s | 11,746 MB | 11,540 MB | 11,540 MB |

- **The nightly's own comparison reports no change with the equal batches.**  For stage 3, it reported an error, because
  the memory at the smallest size rose by 11%.  Its limit is 8%.
- **The projections of all pixels do not change.**  The back projections are identical, and the sums of the forward
  projections differ by at most 4.7e-8 of their value.
- **One difference in the times has no known cause.**  At 512 x 448 x 384 on two GPUs, the forward projection of all
  pixels took 94 ms with the equal batches and 89 ms with today's version.  Both versions run the same kernel on the
  same batches there.  In the first job, stage 3 needed 99 ms for this forward projection and 107 ms instead of 97 ms
  for the back projection.  The second job did not repeat the difference of the back projection.

## Rows of zeros

The changed back kernel reads a few rows beyond the first and the last detector row.  The sinograms in the new order
therefore have rows of zeros on both sides of the detector rows.  A footprint of three rows needs three rows of zeros on
each side.

The number of rows before the first detector row also changes the forward kernel.  Triton generates shorter code if this
number and the number of stored rows are multiples of 8 or 16.  The table shows the instructions in the loop over the
detector rows for the nightly's largest case.  `count_instructions.py` counts them without a GPU.

| Version | Rows of zeros before the detector rows | Stored rows | Instructions in the loop | Added memory |
|---|---|---|---|---|
| `stage_5_3_rows` | 3 | 1014 | 311 | 0.6% |
| `stage_5_8_rows` | 8 | 1024 | 243 | 1.6% |
| `stage_5` | 16 | 1040 | 243 | 3.2% |
| `stage_5_32_rows` | 32 | 1056 | 243 | 4.8% |

The added memory is relative to a sinogram with 1008 rows.  The counts do not show whether 8, 16, and 32 rows of zeros
take the same time.  The position of a channel in memory can change the time of the atomic additions.  The job for stage
5 measures this.

## Interpretation

**Stage 3 removes nearly all of the time for copies.**  The time of the copies and the zeros falls from 2.38 s to 0.29 s
for each iteration with 128 subsets.  The rest is mainly the filling with zeros, which the forward projection still
needs.

**The gain is small in the nightly's VCD test.**  Stage 3 saves 16 ms for each subset.  The three iterations of this
test have 4, 16, and 64 subsets, which is 84 subsets in total.  The test therefore saves only 1.3 s of 44.9 s.

**Stage 1 saves less than the size of the array.**  The array of ones has 4.1 GB, but the peak falls by 3.6 GB.  Without
the array, another step of the reconstruction has the largest memory use.  On two GPUs, each GPU holds half of the
array, and the peak falls by 1.0 GB.

**The stages do not change the results beyond rounding.**  The volumes of `recon` and `recon_unweighted` differ by at
most 1.8e-5.  Two runs of today's version also differ, because the forward kernel adds its values in another order in
each run.

**After seven iterations with 128 subsets, two runs of today's version differ by up to 0.8%.**  The stages did not cause
this, because both runs use the same code.  In this case, VCD itself enlarges rounding differences.  The nightly case
has a sinogram of random numbers, and `growth_of_rounding.py` shows the effect with such a sinogram in a small case on
the CPU.  It changes each sinogram value to the next float32 number.  With the regularization of the nightly case, the
largest difference between the volumes grows from 5.8e-6 after one iteration to 7.8e-3 after seven.  With the
regularization that mbirtorch chooses for the small case, the difference stays below 1.2e-6.  The workload `iteration`
therefore cannot show an error of the stages that is smaller than about 1%.  The two reconstructions and mbirtorch's
tests are the better check.

**Equal batches of views remove the memory increase at the smallest size.**  With the new order, the whole output of a
forward projection exists before the first batch of views.  Stage 3 projected 200 views in batches of 128 and 72 views.
The geometry arrays of 128 views then existed together with the whole output.  Two batches of 100 views need less memory
at the same time.

## How to run it

The first two commands of the last section of `time_back_kernels.md` create the folder.  These commands submit the jobs
from there.

```bash
git clone https://github.com/cabouman/mbirtorch_metrics.git
git -C mbirtorch fetch origin claude/faster-projections
S=mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh
sbatch $S stages
sbatch $S tests:stage_1 tests:stage_2 tests:stage_3
sbatch --gpus-per-node=2 --cpus-per-task=28 $S stages_on_two_gpus nightly_cone_cells:stage_3
sbatch --gpus-per-node=2 --cpus-per-task=28 $S tests:stage_1 tests:stage_2 tests:stage_3
sbatch --gpus-per-node=2 --cpus-per-task=28 $S nightly_cone_cells:equal_batches tests:equal_batches
sbatch $S changed_kernels_in_vcd tests:stage_5
sbatch --gpus-per-node=2 --cpus-per-task=28 $S changed_kernels_in_vcd_on_two_gpus nightly_cone_cells:stage_5 \
    tests:stage_5
```
