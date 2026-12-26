# Timing of the nightly's other cone beam sizes

Status: run on 2026-12-25 on two H100s of gautschi.

## Question

How much time do the changed kernels save at the nightly's other cone beam sizes, and on two GPUs?

Every projection takes 27% to 51% less time.  The nightly's VCD test takes 18% to 37% less time, with one exception.  At
the smallest size, it takes the same time as today.

## Method

The nightly is the performance test of the mbirtorch_metrics repository, which runs every night.
`nightly_cone_cells.py` uses the nightly's own code to measure two versions of mbirtorch.  The first is today's version
(commit ae82c8f), and the second is the version with all kernel changes (commit 3a0cc02).  The nightly's code then
compares the two versions in the same way as it compares two successive commits.

- **Operations.**  The script measures the forward projection, the back projection, and the VCD test with three
  iterations.
- **Sizes.**  A size gives the numbers of views, detector rows, and detector channels.  The script uses the nightly's
  four sizes for cone beam.  The nightly measures two of them also on several GPUs.
- **Times.**  Each projection ran three times, and the table gives the shortest time.  The VCD test ran once.

## Results

Job 21400853 used commit ae42547 of this repository, commit e11a2e0 of mbirtorch_metrics, torch 2.14.1+cu132, and Triton
3.8.0.  `results/h100_job_21400853.csv` holds all numbers.

**Projections.**  The times are in milliseconds.

| Size | GPUs | Forward, today | Forward, changed | Time saved | Back, today | Back, changed | Time saved |
|---|---|---|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 6.8 | 4.8 | 30% | 7.4 | 5.3 | 27% |
| 512 x 448 x 384 | 1 | 178.7 | 88.8 | 50% | 152.3 | 99.3 | 35% |
| 512 x 448 x 384 | 2 | 90.0 | 53.5 | 41% | 97.4 | 65.7 | 33% |
| 513 x 449 x 385 | 1 | 179.4 | 96.2 | 46% | 178.7 | 113.6 | 36% |
| 1024 x 1008 x 992 | 1 | 4812.5 | 2341.7 | 51% | 4500.6 | 2878.6 | 36% |
| 1024 x 1008 x 992 | 2 | 2440.6 | 1305.8 | 46% | 2336.9 | 1513.8 | 35% |

**The nightly's VCD test.**  The times are in seconds.

| Size | GPUs | Today | Changed kernels | Time saved |
|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 0.40 | 0.40 | 1% |
| 512 x 448 x 384 | 1 | 2.04 | 1.52 | 26% |
| 512 x 448 x 384 | 2 | 1.75 | 1.44 | 18% |
| 513 x 449 x 385 | 1 | 2.28 | 1.71 | 25% |
| 1024 x 1008 x 992 | 1 | 44.9 | 28.5 | 37% |
| 1024 x 1008 x 992 | 2 | 24.0 | 16.1 | 33% |

- **The results agree.**  The back projections are identical.  For the other results, the sums differ by at most 1.9e-6
  of their value, and the L2 norms differ by at most 3.4e-8.
- **The peak memory is nearly the same.**  It increases in two cases: by 0.5 MB for the smallest back projection, and by
  2.9 MB for the largest VCD test on two GPUs.
- **The nightly's comparison reports no error, but it gives a warning for each forward projection.**  The nightly
  compares 12 sample values of each result.  In the forward projections, 3 to 8 of them differ by more than 1e-5 of
  their own value.

## Interpretation

**The gain is largest for the largest size.**  At the smallest size, the VCD test takes 0.40 s, but one projection of
all pixels takes less than 0.01 s.  The kernels therefore take only a small part of this test.

**The gain is a little smaller on two GPUs.**  mbirtorch then also transfers voxel values between the GPUs.  The changed
kernels do not shorten these transfers, which probably explains the difference.

**The warnings come from rounding.**  The changed forward kernel computes the same sums with other formulas and in
another order.  If the change goes into mbirtorch, the nightly will report these warnings once.

## Limits

The nightly also measures two of the sizes on four GPUs.  This job had only two GPUs.

## How to run it

The first two commands of the last section of `time_back_kernels.md` create the folder.  These commands submit the job
from there.  The clone of mbirtorch must contain both commits.

```bash
git clone https://github.com/cabouman/mbirtorch_metrics.git
git -C mbirtorch fetch origin claude/project-thread-nmq2cq && git -C mbirtorch checkout 3a0cc02
S=mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh
sbatch --gpus-per-node=2 --cpus-per-task=28 $S nightly_cone_cells:forward_with_stop
```
