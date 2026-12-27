# Timing of the stages for parallel beam

Status: run on 2026-12-26 on H100s of gautschi.

## Question

How much time and GPU memory do stages 4 and 6 save in the two parallel beam geometries?  Section 2.1 of `changes.md`
lists the commits of each stage.

- **Time after stage 4.**  VCD stores its sinograms in the kernel order.  This saves about 2 s in each iteration with
  128 subsets, in both geometries.
- **Time after stage 6.**  This stage changes the kernels.  In multi-axis parallel beam, the nightly's VCD test takes
  25.0 s instead of 43.4 s on one H100.  In ordinary parallel beam, it takes 12.9 s instead of 14.9 s.
- **Memory.**  On one H100, the peak GPU memory of this test falls by 0.3 GB in multi-axis parallel beam and by 0.7 GB
  in ordinary parallel beam.  Without weights, it falls by 3.1 GB and by 3.5 GB.

After stage 6, we removed some changes of the back kernels again, and a review of the code led to more corrections.
`time_final_version.md` gives the times of the final version.

## Method

The case has the size of the nightly case, and `nightly_case.py` defines it.  Every view of multi-axis parallel beam has
an elevation of 25 degrees, as in the nightly.  The workloads are those of `time_stages.md`.

The table lists the versions.  `changes.md` explains the changes, and it uses the same numbers for them.

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| Stage 5, which has today's kernels for parallel beam | `stage_5` | fa8992f |
| Stage 4: VCD stores its sinograms in the kernel order | `stage_4` | 5d3ec9c |
| Multi-axis parallel beam, back change 1 | `multiaxis_back_change_1` | 3e0acab |
| back changes 1 and 2 | `multiaxis_back_changes_1_2` | 2f2e2c8 |
| back changes 1 to 3 | `multiaxis_back_changes_1_to_3` | 8e61ef6 |
| Multi-axis parallel beam, forward change 1 | `multiaxis_forward_change_1` | e4af896 |
| forward changes 1 and 2 | `multiaxis_forward_changes_1_2` | 5ce772d |
| forward changes 1 to 3 | `multiaxis_forward_changes_1_to_3` | 778d8f3 |
| forward changes 1 to 4 | `multiaxis_forward_changes_1_to_4` | b9c14fb |
| forward changes 1 to 5 | `multiaxis_forward_changes_1_to_5` | b6c47bb |
| Ordinary parallel beam, back change 4 | `parallel_back_change_1` | df5f66f |
| back change 4 with 32-bit indices for the views, removed later | `parallel_back_changes_1_2` | 64d09a3 |
| Stage 6: all of these changes, and back change 4 for cone beam and multi-axis parallel beam | `stage_6` | c34050b |
| Ordinary parallel beam, back change 4 with 32-bit indices inside a view, removed later | `parallel_back_changes_1_3` | 62cdead |

These jobs ran the tests.  Their files are in `results/`, and each file name starts with `h100_job_` and the number of
the job.

| Job | GPUs | Content |
|---|---|---|
| 21409275 | 1 | Reconstructions with stage 4, and mbirtorch's test suite |
| 21409276 | 2 | The nightly's tests with stage 4, and mbirtorch's test suite |
| 21409894 | 1 | Projections with each change of stage 6, and mbirtorch's test suite |
| 21409896 | 1 | Reconstructions with stage 6 |
| 21409897 | 2 | The nightly's tests with stage 6, and mbirtorch's test suite |
| 21412800 | 1 | Projections with 32-bit indices inside a view |

All jobs used torch 2.14.1+cu132 and Triton 3.8.0.  A GB is 10^9 bytes, and an MB is 2^20 bytes, as in the nightly.

## Results of stage 4

**One iteration with 128 subsets, on one GPU.**  The times are in seconds.  Today's version ran twice.

| Part | Multi-axis, today | Multi-axis, stage 4 | Ordinary, today | Ordinary, stage 4 |
|---|---|---|---|---|
| Back projection | 5.49 | 4.44 | 2.30 | 1.24 |
| Forward projection | 5.83 | 4.83 | 2.86 | 1.78 |
| Everything else | 1.58 | 1.58 | 1.58 | 1.58 |
| Total | 12.90 and 12.90 | 10.84 | 6.74 and 6.73 | 4.60 |

**The nightly's VCD test, on one GPU.**  `recon` has weights, and `recon_unweighted` has none.

| Test | Multi-axis, today | Multi-axis, stage 4 | Ordinary, today | Ordinary, stage 4 |
|---|---|---|---|---|
| `recon` | 43.35 s and 43.55 s | 41.77 s | 14.83 s and 14.82 s | 13.21 s |
| `recon_unweighted` | 42.51 s | 41.14 s | 13.98 s | 12.34 s |

**Peak GPU memory in GB, on one GPU.**

| Workload | Multi-axis, today | Multi-axis, stage 4 | Ordinary, today | Ordinary, stage 4 |
|---|---|---|---|---|
| `iteration` | 21.33 | 20.32 | 21.34 | 20.32 |
| `recon` | 22.53 | 21.89 | 22.83 | 22.10 |
| `recon_unweighted` | 22.53 | 19.34 | 22.83 | 19.34 |

- **The volumes agree with those of today's version.**  For `recon` and `recon_unweighted`, the largest difference is
  1.8e-5 of the largest value.  Two runs of today's version differ by the same amount.
- **Stage 5 does not change parallel beam.**  Its times agree with today's to within 0.2%.
- **The GPU reached its power limit in the reconstructions, with both versions.**  Its clock then fell from 1980 MHz at
  some moments.  The lowest clock was 1665 MHz in ordinary and 1875 MHz in multi-axis parallel beam.
- **mbirtorch's tests pass.**  On one GPU, 353 tests passed.  On two GPUs, 375 tests passed, and no test was skipped.

**The nightly's VCD test at all sizes.**  A size gives the numbers of views, detector rows, and channels.

| Geometry | Size | GPUs | Time, today | Time, stage 4 | Memory, today | Memory, stage 4 |
|---|---|---|---|---|---|---|
| Multi-axis | 129 x 113 x 97 | 1 | 0.37 s | 0.36 s | 73 MB | 73 MB |
| Multi-axis | 256 x 224 x 192 | 1 | 0.44 s | 0.42 s | 323 MB | 301 MB |
| Multi-axis | 512 x 448 x 384 | 1 | 1.89 s | 1.78 s | 1,921 MB | 1,837 MB |
| Multi-axis | 512 x 448 x 384 | 2 | 1.61 s | 1.63 s | 1,115 MB | 1,081 MB |
| Multi-axis | 513 x 449 x 385 | 1 | 2.07 s | 1.94 s | 1,936 MB | 1,806 MB |
| Multi-axis | 513 x 449 x 385 | 2 | 1.84 s | 1.76 s | 1,131 MB | 1,097 MB |
| Multi-axis | 1024 x 1008 x 992 | 1 | 43.6 s | 42.2 s | 21,488 MB | 20,876 MB |
| Multi-axis | 1024 x 1008 x 992 | 2 | 23.3 s | 22.0 s | 11,420 MB | 11,213 MB |
| Ordinary | 200 x 208 x 160 | 1 | 0.30 s | 0.29 s | 235 MB | 250 MB |
| Ordinary | 512 x 448 x 384 | 1 | 0.83 s | 0.73 s | 2,146 MB | 2,062 MB |
| Ordinary | 512 x 448 x 384 | 2 | 1.18 s | 1.01 s | 1,163 MB | 1,043 MB |
| Ordinary | 513 x 449 x 385 | 1 | 0.90 s | 0.83 s | 2,369 MB | 2,332 MB |
| Ordinary | 1024 x 1008 x 992 | 1 | 14.9 s | 13.3 s | 21,770 MB | 21,076 MB |
| Ordinary | 1024 x 1008 x 992 | 2 | 8.3 s | 7.2 s | 11,468 MB | 10,977 MB |

- **The nightly's own comparison reports no change for both geometries.**
- **The projections of all pixels change at most by rounding.**  The back projections are identical, and the sums of the
  forward projections differ by at most 1.3e-7 of their value.

## Results of stage 6: the effect of each change

The tables give the time of the whole projection and the time of the kernel alone, in seconds.  A projection of all
pixels handles all pixel columns at once.  "128 subsets" stands for 128 projections, one for each subset of a VCD
partition.  The version of stage 4 ran first and last.

**Multi-axis parallel beam, back projection.**

| Version | All pixels | All pixels, kernel only | 128 subsets | 128 subsets, kernels only |
|---|---|---|---|---|
| Stage 4 | 4.15 and 4.15 | 4.10 and 4.10 | 5.46 and 5.51 | 4.23 and 4.26 |
| Back change 1 | 3.65 | 3.60 | 5.06 | 3.76 |
| Back changes 1 and 2 | 2.65 | 2.60 | 4.57 | 3.28 |
| Back changes 1 to 3 | 2.61 | 2.57 | 4.51 | 3.23 |

**Multi-axis parallel beam, forward projection.**

| Version | All pixels | All pixels, kernel only | 128 subsets | 128 subsets, kernels only |
|---|---|---|---|---|
| Stage 4 | 4.82 and 4.83 | 4.77 and 4.78 | 5.84 and 5.84 | 4.36 and 4.36 |
| Forward change 1 | 4.70 | 4.65 | 5.00 | 3.53 |
| Forward changes 1 and 2 | 3.45 | 3.40 | 4.45 | 2.98 |
| Forward changes 1 to 3 | 2.82 | 2.77 | 3.93 | 2.45 |
| Forward changes 1 to 4 | 2.59 | 2.54 | 3.95 | 2.48 |
| Forward changes 1 to 5 | 2.23 | 2.18 | 3.70 | 2.22 |

**Ordinary parallel beam, back projection.**

| Version | All pixels | All pixels, kernel only | 128 subsets | 128 subsets, kernels only |
|---|---|---|---|---|
| Stage 4 | 0.755 and 0.759 | 0.719 and 0.724 | 2.31 and 2.30 | 1.14 and 1.14 |
| Back change 4 | 0.636 | 0.601 | 1.92 | 0.76 |

- **All back projections are identical to those of stage 4.**  The forward projections differ from those of stage 4 by
  at most 1.7e-5 of the largest value.
- **In multi-axis parallel beam, every change helps in at least one of the two tests.**  Forward change 4 helps only
  when all pixels are projected at once.  For the subsets, the projection takes 0.5% longer with it.
- **The GPU reached its power limit in most forward projections of all pixels in multi-axis parallel beam.**  The lowest
  clock was 1500 MHz, with forward changes 1 to 3.
- **mbirtorch's tests pass.**  On one GPU, 367 tests passed with stage 6.

## Changes that we removed

Four more changes of the back kernels reduce the number of instructions, but they save no time or very little.  We
removed them, and the code became shorter.  The table gives the time of the whole projection in seconds, without and
with each change.

| Kernel | Change | All pixels, without | All pixels, with | 128 subsets, without | 128 subsets, with |
|---|---|---|---|---|---|
| Ordinary parallel beam | 32-bit indices for the views | 0.636 | 0.752 | 1.92 | 2.28 |
| Ordinary parallel beam | 32-bit indices inside a view | 0.634 | 0.612 | 1.92 | 1.98 |
| Cone beam | Back change 4 | 2.94 and 2.92 | 2.98 | 4.64 and 4.66 | 4.86 |
| Multi-axis parallel beam | Back change 4 | 2.61 | 2.46 | 4.51 | 4.56 |

**The second and the last change make one of the two projections faster and the other slower.**  In multi-axis parallel
beam, back change 4 would save about 0.8 s in the nightly's VCD test, whose first two iterations have large subsets.
Each later iteration would take 0.05 s longer.  A reconstruction with 15 iterations would therefore gain only about 0.2
s of about 119 s.  Without the change, the back kernels of cone beam and multi-axis parallel beam keep the same
structure.

**The first change could also give a wrong result.**  In ordinary parallel beam, a batch of views can cover more values
than a 32-bit integer can count.  By default, this happens only for a detector with more than 4096 x 4096 pixels on at
least 5 GPUs.  A Claude agent that reviewed the code found this error.

`count_parallel_kernels.md` explains why these changes did not help.

## Results of stage 6: reconstructions

The times are in seconds.  The kernels are those of commit c34050b.  This commit contains three of the four changes that
we removed later.

**One iteration with 128 subsets, on one GPU.**

| Part | Multi-axis, today | Multi-axis, stage 4 | Multi-axis, stage 6 | Ordinary, today | Ordinary, stage 4 | Ordinary, stage 6 |
|---|---|---|---|---|---|---|
| Back projection | 5.49 | 4.45 | 3.46 | 2.29 | 1.24 | 1.21 |
| Forward projection | 5.84 | 4.84 | 2.69 | 2.86 | 1.78 | 1.78 |
| Everything else | 1.61 | 1.61 | 1.66 | 1.61 | 1.61 | 1.61 |
| Total | 12.94 | 10.90 | 7.81 | 6.76 | 4.63 | 4.60 |

**The nightly's VCD test, on one GPU.**

| Test | Multi-axis, today | Multi-axis, stage 4 | Multi-axis, stage 6 | Ordinary, today | Ordinary, stage 4 | Ordinary, stage 6 |
|---|---|---|---|---|---|---|
| `recon` | 43.44 | 42.11 | 25.05 | 14.90 | 13.29 | 12.86 |
| `recon_unweighted` | 42.64 | not measured | 24.23 | 14.00 | not measured | 12.01 |

**Peak GPU memory in GB, on one GPU.**

| Workload | Multi-axis, today | Multi-axis, stage 4 | Multi-axis, stage 6 | Ordinary, today | Ordinary, stage 4 | Ordinary, stage 6 |
|---|---|---|---|---|---|---|
| `iteration` | 21.33 | 20.32 | 20.71 | 21.34 | 20.32 | 20.32 |
| `recon` | 22.53 | 21.89 | 22.28 | 22.83 | 22.10 | 22.10 |
| `recon_unweighted` | 22.53 | not measured | 19.47 | 22.83 | not measured | 19.34 |

- **The volumes agree with those of today's version.**  For `recon` and `recon_unweighted`, the largest difference is
  2.9e-5 in multi-axis parallel beam and 2.3e-6 in ordinary parallel beam.
- **In multi-axis parallel beam, the changed kernels need rows of zeros.**  The peak is therefore 0.4 GB higher than
  after stage 4, but it is still lower than today's.
- **mbirtorch's tests pass.**  On two GPUs, 389 tests passed with stage 6, and no test was skipped.

**The nightly's VCD test on two GPUs** takes 13.4 s instead of 23.6 s in multi-axis parallel beam.  In ordinary parallel
beam, it takes 7.2 s instead of 8.2 s.  The files of job 21409897 contain the results at all sizes, also for cone beam.

## How to run it

The last sections of `time_back_kernels.md` and `time_stages.md` show how to create the folder on gautschi.  These
commands submit the jobs in that folder.

```bash
S=mbirtorch_plans/plans/faster_projections/experiments/run_on_gautschi.sh
sbatch --time=01:30:00 $S middle_size_back middle_size_forward stage_4_parallel stage_4_multiaxis_parallel tests:stage_4
sbatch --time=01:30:00 --gpus-per-node=2 --cpus-per-task=28 $S nightly_parallel_cells:stage_4 \
    nightly_multiaxis_parallel_cells:stage_4 tests:stage_4
sbatch --time=01:30:00 $S stage_6_parallel_back_kernel stage_6_cone_back_kernel stage_6_multiaxis_kernels tests:stage_6
sbatch --time=01:30:00 $S stage_6_multiaxis_parallel stage_6_parallel stage_6_cone
sbatch --time=02:00:00 --gpus-per-node=2 --cpus-per-task=28 $S tests:stage_6 nightly_parallel_cells:stage_6 \
    nightly_multiaxis_parallel_cells:stage_6 nightly_cone_cells:stage_6
```
