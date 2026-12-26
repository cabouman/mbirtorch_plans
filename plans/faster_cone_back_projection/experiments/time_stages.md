# Timing of VCD without copies of the sinogram

Status: not run yet.

## Question

How much time and GPU memory does a reconstruction save after each of the first three stages of Section 9 of `plan.md`?

## Method

A stage is one commit of the mbirtorch branch `claude/faster-projections`, which starts from today's version.  The
stages change VCD, and they keep today's kernels.

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| Stage 1: VCD releases its array of ones | `stage_1` | cc14468 |
| Stage 2: the cone beam projections accept the new order | `stage_2` | 25552b2 |
| Stage 3: VCD keeps its sinograms in the new order | `stage_3` | 33ce9c1 |

The case and the checks are those of `time_back_kernels.md`.  The experiment has three workloads.  `nightly_case.py`
defines them.

- **`iteration`** is one VCD iteration with 128 subsets.  A longer reconstruction runs most of its iterations with this
  partition.
- **`recon`** is the nightly's VCD test.  It has three iterations and weights.
- **`recon_unweighted`** is the same test without weights.  Only this test has an array of ones.

A second job repeats both reconstructions on two GPUs.  It also measures the nightly's cone beam cells with
`nightly_cone_cells.py`, which `nightly_cone_cells.md` describes.  mbirtorch's test suite runs for each stage on one GPU
and on two GPUs.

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
```
