# Timing of the changed forward kernel on one H100

Status: run on 2026-12-25 on one H100 of gautschi.

## Question

How fast is mbirtorch's forward kernel after each of the forward changes 1 to 4 of `changes.md`?  How long does the
nightly's VCD test take with both changed kernels?

With all four changes, forward projection takes 2.31 s instead of 4.80 s for all pixels, and 3.85 s instead of 5.28 s
for 128 VCD subsets.  The nightly's VCD test takes 28.3 s instead of 44.9 s with both changed kernels.

This experiment also corrects an earlier conclusion.  Atomic additions are the main limit of today's forward kernel, and
not the number of instructions.

## Method

The case, the workloads, and the checks are those of `time_forward_kernels.md`.  This experiment differs in four ways.

- **Kernels.**  Each kernel is mbirtorch's own kernel at one commit of the branch `claude/project-thread-nmq2cq`.  The
  commits of the forward kernel also contain the three changes of the back kernel.
- **Views in one group.**  Change 4 lets the programs of 4 views run at about the same time.  The experiment also times
  the test kernels with groups of 2, 4, 8, and 16 views, to find out whether 4 is a good choice.
- **Reconstruction.**  The experiment repeats the nightly's VCD test with today's kernels, with the changed back kernel,
  and with both changed kernels.
- **Batches of one view.**  mbirtorch projects the views in batches.  In the case of this test, a batch has 52 or 128
  views.  With little GPU memory, a batch can have fewer views.  A second job therefore projects all pixels in batches
  of one view, which is the workload `forward_single`.

If the number of views in a batch is not a multiple of 4, some programs have no view after change 4.  The last commit of
the branch stops these programs at once.  The second job compares the kernel with and without this stop.

| Kernel | Name in the scripts | Commit |
|---|---|---|
| Today's kernels | `today` | ae82c8f |
| Forward change 1: shorter formulas | `forward_change_1` | 8ff9e4e |
| Forward changes 1 and 2: no additions of zeros | `forward_changes_1_2` | 22106f0 |
| Forward changes 1 to 3: all rows in one program | `forward_changes_1_to_3` | c4907fe |
| Forward changes 1 to 4: another order of the programs | `forward_changes_1_to_4` | 25ccb46 |
| All changes, and a stop for programs without a view | `forward_with_stop` | 3a0cc02 |
| The changed back kernel and today's forward kernel | `changes_1_2_3` | 1fc1051 |

## Results

Job 21399507 used commit b4c9d02 of this repository, torch 2.14.1+cu132, Triton 3.8.0, and driver 595.71.05.
`results/h100_job_21399507.csv` holds all numbers.  The second job, 21400850, used commit ae42547 and the same versions,
and `results/h100_job_21400850.csv` holds its numbers.  The tables give the shortest time in seconds.

**Forward projection.**  The instructions and the atomic additions are those for each pixel, row, and view.
`count_instructions.py` and `memory_traffic.py` computed them.

| Kernel | Instructions | Atomic additions | `forward_all`, total | `forward_all`, kernel | `forward_vcd`, total | `forward_vcd`, kernel |
|---|---|---|---|---|---|---|
| `today` | 125 | 3.0 | 4.80 | 4.70 | 5.29 | 3.67 |
| `forward_change_1` | 90 | 3.0 | 4.80 | 4.69 | 5.14 | 3.52 |
| `forward_changes_1_2` | 91 | 1.9 | 3.44 | 3.33 | 4.27 | 2.65 |
| `forward_changes_1_to_3` | 66 | 1.9 | 2.77 | 2.66 | 3.81 | 2.19 |
| `forward_changes_1_to_4` | 66 | 1.9 | 2.31 | 2.21 | 3.85 | 2.23 |
| `today`, second run | 125 | 3.0 | 4.80 | 4.70 | 5.28 | 3.66 |

**Views in one group.**  These are test kernels in the workload `forward_all`.

| Kernel | Total | Kernel |
|---|---|---|
| `triton_2_views` | 2.50 | 2.40 |
| `triton_4_views` | 2.32 | 2.21 |
| `triton_8_views` | 2.38 | 2.27 |
| `triton_16_views` | 3.16 | 3.05 |

**Batches of one view.**  The second job measured these times.

| Kernel | `forward_single` | `forward_all` | `forward_vcd` |
|---|---|---|---|
| `today` | 5.17 | 4.81 | 5.30 |
| `forward_changes_1_to_4` | 7.43 | 2.31 | 3.85 |
| `forward_with_stop` | 3.16 | 2.31 | 3.85 |

**The nightly's VCD test.**

| Part | `today` | `changes_1_2_3` | `forward_changes_1_to_4` |
|---|---|---|---|
| Back projection | 23.6 | 15.9 | 16.0 |
| Forward projection | 18.9 | 18.9 | 10.1 |
| Everything else | 2.3 | 2.3 | 2.3 |
| Total | 44.9 | 37.1 | 28.3 |

- **The times are repeatable.**  The five times of one kernel differ by at most 0.4%.  The two runs of today's kernel
  differ by at most 0.2%.
- **The outputs agree to within float32 rounding.**  The largest difference from today's kernel is 4.0e-6 of the largest
  value for `forward_all` and 1.1e-5 for `forward_vcd`.  The reconstructions differ by at most 1.3e-5.
- **The peak memory is the same for every version.**  It is 8,791 MB for `forward_all`, 4,968 MB for `forward_vcd`, and
  21,864 MB for the VCD test.
- **mbirtorch's tests pass.**  The test suite ran in both jobs, with the four changes and with the last commit.  Each
  time, 274 tests passed, and none failed.  The other 5 tests need two GPUs.  They passed in job 21399508 with the last
  commit.
- **The fast kernels reach the power limit of 700 W with `forward_all`.**  The GPU then lowers its clock for some of the
  time, to 1425 MHz at the lowest.  In the runs of `forward_vcd`, the clock stayed at 1980 MHz.  In the VCD test with
  both changed kernels, the lowest clock was 1695 MHz.

## Interpretation

**Atomic additions are the main limit of today's kernel.**  Change 1 removes 28% of the instructions and no atomic
additions.  The kernel time stays the same for `forward_all`, and it falls by 4% for `forward_vcd`.  Change 2 removes
37% of the atomic additions and no instructions.  The kernel time then falls by 29% for `forward_all` and by 25% for
`forward_vcd`.

**With fewer atomic additions, the instructions matter too.**  Change 3 removes 27% of the remaining instructions, and
the number of atomic additions stays the same.  The kernel time falls by 20% for `forward_all` and by 18% for
`forward_vcd`.

**The order of the programs matters if the L2 cache cannot hold the voxels that one projection reads.**  This is the
case for `forward_all`, and change 4 then saves another 17% of the kernel time.  The GPU memory is busy 13% of the time
instead of 35%, because the L2 cache serves more of the reads.  For `forward_vcd`, change 4 makes the kernel 2% slower.
A subset has few pixel columns there, and the L2 cache can already hold them.

**Groups of 4 views are a good choice.**  Groups of 8 views take almost the same time, and groups of 2 or 16 views are
slower.

**The stop for programs without a view is necessary.**  With batches of one view, three of four programs have no view.
Without the stop, they do all their arithmetic for nothing, and the kernel is slower than today's kernel.  With the
stop, the projection takes 39% less time than with today's kernel.  The stop does not change the times of the larger
batches.

**The first test of the forward kernels could not separate the two limits.**  The test kernel `triton_128_rows` has
fewer instructions than today's kernel, and it also has fewer atomic additions.  `time_forward_kernels.md` first
attributed its shorter time to the instructions.

## How to run it

The first two commands of the last section of `time_back_kernels.md` create the folder.  These commands submit the jobs
from there.  The clone of mbirtorch must contain the branch, and its checked-out commit is the one that the tests use.

```bash
git -C mbirtorch fetch origin claude/project-thread-nmq2cq && git -C mbirtorch checkout 3a0cc02
S=mbirtorch_plans/plans/faster_projections/experiments/run_on_gautschi.sh
sbatch $S changed_forward_kernel tests
sbatch $S forward_programs_without_view tests
sbatch --gpus-per-node=2 --cpus-per-task=28 $S tests/test_kernels_sharded.py
```
