# Timing of VCD without copies of the sinogram

Status: stages 1 to 3 and stage 5 ran on 2026-12-25 on H100s of gautschi.  Stage 4 has not run yet.

## Question

How much time and GPU memory does a reconstruction save after each of the stages of Section 10 of `plan.md`?

After stage 5, the nightly's VCD test takes 27.3 s instead of 44.9 s on one H100, and 14.8 s instead of 24.0 s on two.
An iteration with 128 subsets takes 8.1 s instead of 13.0 s on one H100.  Stage 1 reduces the peak GPU memory of a
reconstruction without weights from 22.9 GB to 19.3 GB.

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
| Stage 4: stages 2 and 3 for both parallel beam geometries, added to stage 5 | `stage_4` | 5d3ec9c |

Stage 5 has eight commits, and the table gives the last one.  Its sinograms have 16 rows of zeros before the first
detector row.  The job for stage 5 also times versions with 3, 8, and 32 rows of zeros.  The section "Rows of zeros"
explains why.

Stage 4 has three commits after stage 5.  They keep today's kernels for parallel beam.

The case and the checks are those of `time_back_kernels.md`.  Stage 4 uses a case of the same size for each of the two
parallel beam geometries.  The experiments have three workloads.  `nightly_case.py` defines them.

- **`iteration`** is one VCD iteration with 128 subsets.  A longer reconstruction runs most of its iterations with this
  partition.
- **`recon`** is the nightly's VCD test.  It has three iterations and weights.
- **`recon_unweighted`** is the same test without weights.  Only this test has an array of ones.

For each stage, a second job repeats both reconstructions on two GPUs.  It also measures the stage at the nightly's
sizes with `nightly_cells.py`, which `nightly_cone_cells.md` describes.  mbirtorch's test suite runs for each stage on
one and on two GPUs.

## Results of stages 1 to 3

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
- **One difference in the times is probably a delay in the measurement.**  At 512 x 448 x 384 on two GPUs, the forward
  projection of all pixels took 94 ms with the equal batches and 89 ms with today's version.  Both versions run the same
  kernel on the same batches there.  In the first job, stage 3 needed 99 ms for this forward projection and 107 ms
  instead of 97 ms for the back projection.  The second job did not repeat the difference of the back projection.  The
  section "Projections at the middle sizes" describes such delays.

## Results of stage 5

Two jobs measured stage 5, with commit e96b92c of this repository and the same versions of torch and Triton.
Job 21406712 used one GPU, and `results/h100_job_21406712.csv` holds its numbers.  Job 21406713 used two GPUs, and its
numbers are in `results/h100_job_21406713.csv`.  The column "Equal batches" is the version before stage 5.

**One iteration with 128 subsets, on one GPU.**  The times are in seconds.

| Part | Today | Equal batches | Stage 5 |
|---|---|---|---|
| Back projection | 6.03 | 5.04 | 3.60 |
| Forward projection | 5.32 | 4.30 | 2.86 |
| Everything else | 1.61 | 1.61 | 1.66 |
| Total | 12.96 | 10.96 | 8.12 |
| Copies and zeros, back projection | 1.10 | 0.07 | 0.07 |
| Copies and zeros, forward projection | 1.28 | 0.22 | 0.23 |

**The nightly's VCD test.**  The times are in seconds.

| Test | GPUs | Today | Equal batches | Stage 5 |
|---|---|---|---|---|
| `recon` | 1 | 44.91 and 44.73 | 43.57 | 27.27 |
| `recon_unweighted` | 1 | 43.94 | not measured | 26.44 |
| `recon` | 2 | 23.97 | 22.64 | 14.78 |
| `recon_unweighted` | 2 | 23.40 | 22.03 | 14.15 |

**Peak GPU memory in GB.**

| Workload | GPUs | Today | Equal batches | Stage 5 |
|---|---|---|---|---|
| `iteration` | 1 | 21.34 | 20.33 | 20.72 |
| `recon` | 1 | 22.93 | 22.20 | 22.59 |
| `recon_unweighted` | 1 | 22.93 | not measured | 19.47 |
| `recon` | 2 | 12.32 | 12.10 | 12.30 |
| `recon_unweighted` | 2 | 12.04 | 11.09 | 11.15 |

- **The volumes agree with those of today's version.**  On one GPU, the largest difference is 1.3e-5 for `recon` and
  5.7e-5 for `recon_unweighted`.  On two GPUs, it is 2.1e-5 and 1.7e-5.  Two runs of today's version differ by 9.9e-6
  for `recon` on one GPU.
- **The GPUs reached their power limit in the reconstructions with stage 5.**  Their clock then fell from 1980 MHz at
  some moments.  The lowest clock was 1665 MHz on one GPU and 1545 MHz on two.  In all other runs, the clock stayed at
  1980 MHz.
- **Two of mbirtorch's tests failed, because of an error in these tests.**  They count how often VCD copies a sinogram.
  They also counted the copies of the back projections before the VCD loop, which use the usual order.  The loop itself
  makes no copies, because the copies and zeros take only 0.07 s of its back projections.  Commit be4c43c corrects the
  tests.
- **All other tests passed.**  These are 320 tests on one GPU and 332 tests on two GPUs.

**The nightly's VCD test at all cone beam sizes.**  An MB is 2^20 bytes.  The numbers are from job 21406713
(`results/h100_job_21406713_nightly_cone_cells.csv`).

| Size | GPUs | Time, today | Time, stage 5 | Memory, today | Memory, stage 5 |
|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 0.41 s | 0.40 s | 232 MB | 240 MB |
| 512 x 448 x 384 | 1 | 2.01 s | 1.42 s | 2,202 MB | 2,166 MB |
| 512 x 448 x 384 | 2 | 1.68 s | 1.40 s | 1,362 MB | 1,374 MB |
| 513 x 449 x 385 | 1 | 2.28 s | 1.60 s | 2,219 MB | 2,058 MB |
| 1024 x 1008 x 992 | 1 | 44.9 s | 27.3 s | 21,864 MB | 21,542 MB |
| 1024 x 1008 x 992 | 2 | 24.0 s | 14.8 s | 11,746 MB | 11,726 MB |

- **The nightly's own comparison reports no error.**  The memory at the smallest size rises by 3%, and the nightly's
  limit is 8%.  Each forward projection gets a warning, because some of its sample values change by rounding.  The first
  version of the changed kernels caused the same warnings.
- **The back projections of all pixels are identical to today's.**

## Projections at the middle sizes

**Three projections on one GPU take longer than with the first version of the changed kernels.**  This first version has
nearly the same kernels as stage 5, and `nightly_cone_cells.md` describes its test.  The table compares the projections
of all pixels at the nightly's two middle sizes.  The times are in milliseconds.  The column "Today" is from
job 21406713.

| Projection | Size | GPUs | Today | First version | Stage 5 |
|---|---|---|---|---|---|
| Back | 512 x 448 x 384 | 1 | 153.2 | 99.3 | 108.5 |
| Back | 512 x 448 x 384 | 2 | 109.4 | 65.7 | 81.8 |
| Back | 513 x 449 x 385 | 1 | 178.8 | 113.6 | 120.9 |
| Forward | 512 x 448 x 384 | 1 | 178.9 | 88.8 | 88.9 |
| Forward | 512 x 448 x 384 | 2 | 89.2 | 53.5 | 49.0 |
| Forward | 513 x 449 x 385 | 1 | 183.7 | 96.2 | 109.3 |

The two versions ran in different jobs on different computers.  Two explanations are therefore possible.

**Delays in the measurement can cause the difference.**  In the nightly, the time of a projection varies while the
kernel stays the same.  The nightly runs each projection three times, and `nightly_trial_times.py` compares these three
runs in 76 results of the nightly.  In 87% of the cases, a longer run takes less than 3.5 ms more than the shortest
run.  In the other cases, the additional time is about 4.6 ms or a multiple of it.  We do not know the cause of these
delays.  On two GPUs, even today's back projection took 109 ms in this job, and 97 to 98 ms in the three earlier jobs.

These delays do not explain everything.  For the back projection at 512 x 448 x 384 on one GPU, the three runs of
stage 5 took the same time to within 0.1 ms, so all three runs had the additional 9 ms.  In the older results of this
projection, 3 of 26 results also have additional time in all three runs.  There, it is only 4 to 6 ms.

**The rows of zeros can also cause the difference.**  The first version stores 3 rows of zeros on each side of the
detector rows.  Stage 5 stores 16 rows before them and 15 or 16 rows after them at these sizes.  At the largest size,
this number changes the time of the back kernel by only 0.7%.

**The next job on one GPU will measure both versions together.**  The experiments `middle_size_back` and
`middle_size_forward` also measure stage 5 with 3 and with 8 rows of zeros.  Each version runs in three processes, with
ten runs in each process.  The results give the total time and the kernel time of every run.  They also give the number
of memory blocks that PyTorch requested from the driver during the run.

## Rows of zeros

The changed back kernel reads a few rows beyond the first and the last detector row.  The sinograms in the new order
therefore have rows of zeros on both sides of the detector rows.  A footprint of three rows needs three rows of zeros on
each side.

The number of rows before the first detector row also changes the forward kernel.  Triton generates shorter code if this
number and the number of stored rows are multiples of 8 or 16.  The table shows the instructions in the loop over the
detector rows for the nightly's largest case.  `count_instructions.py` counts them without a GPU.  The last two columns
are from job 21406712.  They show the time of one iteration with 128 subsets and the part of the forward kernel.

| Version | Rows of zeros before the detector rows | Stored rows | Instructions in the loop | One iteration | Forward kernel |
|---|---|---|---|---|---|
| `stage_5_3_rows` | 3 | 1014 | 311 | 9.61 s | 3.78 s |
| `stage_5_8_rows` | 8 | 1024 | 243 | 8.14 s | 2.34 s |
| `stage_5` | 16 | 1040 | 243 | 8.12 and 8.13 s | 2.28 and 2.27 s |
| `stage_5_32_rows` | 32 | 1056 | 243 | 8.12 s | 2.23 s |

**Three rows of zeros are too few.**  The iteration then takes 1.5 s longer, and the forward kernel causes the whole
difference.

**We keep 16 rows of zeros.**  With 8, 16, and 32 rows, the iteration takes nearly the same time, 8.12 to 8.14 s.  The
peak memory of the iteration would be 0.2 GB lower with 8 rows and 0.2 GB higher with 32 rows.  Both differences are
about 1% of the peak.

## Interpretation

**Stage 3 removes nearly all of the time for copies.**  The time of the copies and the zeros falls from 2.38 s to 0.29 s
for each iteration with 128 subsets.  The rest is mainly the filling with zeros, which the forward projection still
needs.

**The gain is small in the nightly's VCD test.**  Stage 3 saves 16 ms for each subset.  The three iterations of this
test have 4, 16, and 64 subsets, which is 84 subsets in total.  The test therefore saves only 1.3 s of 44.9 s.

**Stage 5 adds the savings of the stages and of the kernels.**  With the first version of the changed kernels, the
nightly's VCD test took 28.4 s on one GPU, and VCD still copied its sinograms.  Stage 5 needs 27.3 s.  The difference of
1.1 s is close to the 1.3 s that stage 3 saves with today's kernels.

**Stage 1 saves less than the size of the array.**  The array of ones has 4.1 GB, but the peak falls by 3.6 GB.  Without
the array, another step of the reconstruction has the largest memory use.  On two GPUs, each GPU holds half of the
array, and the peak falls by 1.0 GB.

**The stages do not change the results beyond rounding.**  After stages 1 to 3, the volumes of `recon` and
`recon_unweighted` differ from today's by at most 1.8e-5.  After stage 5, they differ by at most 5.7e-5, because the
changed forward kernel uses other formulas.  Two runs of today's version also differ, because the forward kernel adds
its values in another order in each run.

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
from there.  The last two jobs measure stage 4, and the first of them also measures the middle sizes of cone beam.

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
sbatch --time=01:30:00 $S middle_size_back middle_size_forward stage_4_parallel stage_4_multiaxis_parallel tests:stage_4
sbatch --time=01:30:00 --gpus-per-node=2 --cpus-per-task=28 $S nightly_parallel_cells:stage_4 \
    nightly_multiaxis_parallel_cells:stage_4 tests:stage_4
```

`nightly_trial_times.py` needs no GPU.  It reads the nightly's results from a clone of mbirtorch_metrics.  The section
"Projections at the middle sizes" uses commit 2561dda.

```bash
python nightly_trial_times.py mbirtorch_metrics
```
