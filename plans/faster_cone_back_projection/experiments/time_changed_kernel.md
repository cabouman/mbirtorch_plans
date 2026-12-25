# Timing of the changed back kernel on one H100

Status: the job has not run yet.

## Question

How fast is mbirtorch's back kernel after each of the three changes of Section 5 of `plan.md`?  How much time does
mbirtorch spend outside the kernel, and for what?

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

## How to run it

The first two commands of the last section of `time_back_kernels.md` create the folder.  This command submits the job
from there.  The clone of mbirtorch must contain the branch, and its checked-out commit is the one that the tests use.

```bash
git -C mbirtorch fetch origin claude/project-thread-nmq2cq && git -C mbirtorch checkout 1fc1051
sbatch mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh changed_kernel tests
```
