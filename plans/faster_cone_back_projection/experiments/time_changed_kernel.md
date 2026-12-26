# Timing of the changed back kernel on one H100

Status: run on 2026-12-25 on one H100 of gautschi.

## Question

How fast is mbirtorch's back kernel after each of the back changes 1 to 3 of `changes.md`?  How much time does
mbirtorch spend outside the kernel, and for what?

With all three changes, back projection takes 2.86 s instead of 4.50 s.  The nightly's VCD test takes 37.1 s instead of
44.9 s.

## Method

The case, the workloads of the back projection, and the checks are those of `time_back_kernels.md`.  This experiment
differs in four ways.

- **Kernels.**  Each kernel is mbirtorch's own kernel at one commit of the branch `claude/project-thread-nmq2cq`.
- **Parts.**  CUDA events measure the parts of each projection separately: the geometry arrays, the copy of the
  sinogram, and the kernel.  mbirtorch 0.2.1 has no function for the copy, so the copy is not measured there.
- **Forward projection.**  The experiment also times today's forward projection.  These times are the starting point for
  the test of the forward kernel.
- **Reconstruction.**  The experiment repeats the nightly's VCD test with today's kernel and with all three changes.
  This test has three iterations and weights that are not constant.  It runs once to compile the kernels and then twice
  for the times.

| Kernel | Name in the scripts | Commit |
|---|---|---|
| Today's kernel | `today` | ae82c8f |
| Change 1: zeros outside the detector rows | `change_1` | cac0b11 |
| Changes 1 and 2: one index for the 3 rows | `changes_1_2` | 793f2d3 |
| Changes 1, 2, and 3: 32-bit indices for the views | `changes_1_2_3` | 1fc1051 |

The same job runs mbirtorch's test suite with all three changes.

## Results

Job 21395838 used commit b1f5832 of this repository, torch 2.14.1+cu132, Triton 3.8.0, and driver 595.71.05.
`results/h100_job_21395838.csv` holds all numbers.  The tables give the shortest time in seconds.

**Back projection.**  The set `all` is one call with every pixel column, and the set `vcd` is 128 calls.  We made the
estimates before this run.  They interpolate between the measured times of two kernels by their numbers of instructions.

| Kernel | `all`, total | `all`, kernel | `vcd`, total | `vcd`, kernel |
|---|---|---|---|---|
| `today` | 4.53 | 4.43 | 5.98 | 4.54 |
| `change_1` | 3.97 | 3.86 | 5.52 | 3.98 |
| `changes_1_2` | 3.12 | 3.01 | 4.80 | 3.26 |
| `changes_1_2_3` | 2.86 | 2.75 | 4.63 | 3.09 |
| `today`, second run | 4.50 | 4.39 | 6.02 | 4.57 |
| Estimate for all three changes | 3.1 | | 4.8 | |

**Time outside the kernel.**  The table shows the parts of 128 calls, one for each VCD subset.  The last column is the
total time without the other parts.  It includes the copy where the copy is not measured.

| Projection | Kernel | Geometry arrays | Copy of the sinogram | Everything else |
|---|---|---|---|---|
| Back, today | 4.54 | 0.35 | not measured | 1.09 |
| Back, all three changes | 3.09 | 0.34 | 1.15 | 0.04 |
| Forward, today | 3.68 | 0.37 | none | 1.28 |

For one call with every pixel column, today's forward projection takes 4.81 s.  The kernel takes 4.70 s of this time.

**The nightly's VCD test.**

| Part | Today | All three changes |
|---|---|---|
| Back projection | 23.6 | 15.8 |
| Forward projection | 18.9 | 18.9 |
| Everything else | 2.4 | 2.3 |
| Total | 44.9 | 37.1 |

- **The back projections are identical.**  The script compares every twelfth pixel column for `all` and every pixel
  column of the last subset for `vcd`.  The largest difference from today's kernel is zero.
- **The reconstructions differ by at most 1.4e-5 of the largest value.**  The forward kernel adds its values in an order
  that can change from run to run, so the rounding can also change.
- **The peak memory is nearly the same.**  For `all` it is 8,593 MB before and after the changes.  For `vcd` it is
  4,483 MB instead of 4,480 MB, because of the rows of zeros.  For the VCD test it is 21,864 MB before and after.
- **The tests pass.**  mbirtorch's test suite ran in the same job with all three changes.  271 tests passed, and none
  failed.  The other 5 tests need two GPUs.  They passed in job 21397802 on two H100 GPUs.
- **The clock was nearly constant.**  It stayed at 1980 MHz except in the last run.  There the GPU reached its power
  limit once, and the lowest clock was 1905 MHz.  This was the VCD test with all three changes.

## Interpretation

**The copy of the sinogram takes most of the time outside the kernel.**  For 128 subsets, it takes 1.15 s with the rows
of zeros.  Today's copy takes about 1.05 s.  This number is the rest of 1.09 s without the 0.04 s that remain in the
other row of the table.

**Forward projection has a similar cost.**  For 128 subsets, 1.28 s are neither kernel nor geometry arrays.  During this
time, mbirtorch fills the output array of each batch with zeros, and it copies each result into the usual order of the
sinogram.  The test does not measure these two parts separately.

**Today's forward kernel is slower when it gets all pixel columns at once.**  It then takes 4.70 s instead of 3.68 s,
although it executes the same instructions.  Neighboring pixel columns project to the same detector values.  With all
pixel columns at once, many threads therefore add to the same values at nearly the same time.  We suspect that these
threads wait for each other, but this test does not prove it.

## How to run it

The first two commands of the last section of `time_back_kernels.md` create the folder.  This command submits the job
from there.  The clone of mbirtorch must contain the branch, and its checked-out commit is the one that the tests use.

```bash
git -C mbirtorch fetch origin claude/project-thread-nmq2cq && git -C mbirtorch checkout 1fc1051
sbatch mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh changed_kernel tests
```
