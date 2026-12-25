# Timing of the back kernels on one H100

Status: run on 2026-12-25 on one H100 of gautschi.

## Question

What limits the speed of today's cone beam back kernel, and how much faster are the kernels that do less
work for each voxel?

The number of machine instructions limits today's kernel.  The fastest test kernel takes 1.27 s instead of 4.50 s.

## Kernels

All kernels compute the same sums with the same footprint weights.  A voxel's footprint covers at most 3
detector channels and 3 detector rows.

| Kernel | Name in the scripts | Language | Work for each view |
|---|---|---|---|
| Today's kernel | `today` | Triton | It reads 9 detector values for each voxel. |
| Short-formula kernel | `short_formulas` | Triton | It reads the same 9 values.  Its formulas for memory indices and weights are shorter. |
| Buffer kernel | `buffer` | Triton | Pass 1 adds the channels once for each detector row and stores the row values in a buffer in GPU memory.  Pass 2 computes each voxel from 3 row values. |
| Shared-memory kernel | `shared_16x64`, `shared_8x128`, `shared_8x256` | CUDA C++, also valid as HIP for AMD GPUs | It has the same two passes.  It stores the row values in shared memory, which is on the GPU chip. |

The two numbers in the names of the shared-memory kernel are the pixel columns and the slices of one block.

## Method

- **Case.**  The case is the largest cone beam case of the nightly performance test.  It has 1024 views, a detector
  with 1008 rows and 992 channels, and a volume of 992 x 992 x 1008 voxels.  The region of reconstruction has
  771,240 pixel columns.
- **One change at a time.**  Every kernel runs inside mbirtorch's own back projection.  The geometry arrays, the
  batches of 52 views, the output array, and the input are the same for every kernel.  Only the kernel and its
  copy of the sinogram differ.
- **Pixels.**  Each kernel projects two sets of pixels.  The set `all` is one call with every pixel column, as in
  the nightly.  The set `vcd` is 128 calls, one for each subset of a VCD partition.  VCD uses 128 subsets from
  iteration 4 on.  Both sets contain every pixel column, so their times can be compared.
- **Time.**  Each kernel runs in its own process.  One projection compiles the kernel, and the next five are timed.
  CUDA events also measure the kernels alone, without the geometry arrays and the sinogram copy.
- **Drift.**  Today's kernel runs first and last.  The difference between the two runs shows how much the GPU
  changes during the job.
- **Clock.**  nvidia-smi reads the clock and the power every 0.1 s.  A lower clock would make a kernel slower for
  a reason that has nothing to do with the kernel.
- **Memory.**  The peak is `torch.cuda.max_memory_allocated`, as in the nightly.
- **Result check.**  The table lists the largest difference from the output of today's kernel, relative to the
  largest value.
- **Activity counters.**  A separate run of 8 s reads counters of the GPU: the share of time with integer
  instructions, the share with float32 arithmetic, the share of warps in use, and the share of the GPU memory's
  speed.  They help to explain the times.

## Results

Job 21391131 used mbirtorch ae82c8f, commit bd47825 of this repository, torch 2.14.1+cu132, Triton 3.8.0, and driver
595.71.05.  `results/h100_job_21391131.csv` holds all numbers.  The table gives the shortest of five times in seconds.
The kernel time is the part of the total time that the kernel itself takes.

| Kernel | `all`, total | `all`, kernel | `vcd`, total | `vcd`, kernel |
|---|---|---|---|---|
| `today` | 4.50 | 4.40 | 5.96 | 4.57 |
| `short_formulas` | 2.87 | 2.76 | 4.62 | 3.15 |
| `buffer` | 3.45 | 3.34 | 5.35 | 3.90 |
| `shared_16x64` | 1.43 | 1.32 | 3.10 | 1.68 |
| `shared_8x128` | 1.27 | 1.16 | 2.84 | 1.43 |
| `shared_8x256` | 1.28 | 1.17 | 2.87 | 1.46 |
| `today`, second run | 4.53 | 4.43 | 5.92 | 4.54 |

- **The times are repeatable.**  The five times of one kernel differ by at most 0.5%.  The two runs of today's kernel
  differ by at most 0.7%.
- **The outputs agree.**  The largest difference from today's kernel is 6e-7 for the Triton kernels and 3e-6 for the
  shared-memory kernel, relative to the largest value.
- **The peak memory is nearly the same.**  It is 8,593 MB for every kernel with `all`.  With `vcd` it is 4,532 MB for
  the buffer kernel and 4,477 to 4,481 MB for the others.
- **The clock was constant.**  It stayed at 1980 MHz, and the GPU reported no throttling.  The highest power was 678 W.

## Interpretation

**Instructions are the main limit of today's kernel.**  The short-formula kernel has 47% fewer instructions and the
same detector reads.  Its kernel time is 37% shorter.  The activity counters support this explanation.  The integer
units of the GPU were busy 72% of the time with today's kernel, and 28% with the short-formula kernel.  Today's kernel
uses most of its integer instructions to compute and limit the index of each detector read.

**mbirtorch spends 1.4 s outside the kernel with `vcd`, and 0.1 s with `all`.**  This time is the same for every kernel.
During this time, mbirtorch computes the geometry arrays, and it copies the sinogram into another order.  The copy has
neighboring rows adjacent in memory, as the kernels need.  With `vcd`, mbirtorch copies the whole sinogram for each of
the 128 subsets.  The test does not measure the two parts separately.  It contains no forward projection.

`predicted_times.md` compares the times with the predictions that were made before the run.

## Files

- `nightly_case.py` defines the case.
- `triton_kernels.py` holds the short-formula kernel and the buffer kernel.
- `shared_memory_back.cu` holds the shared-memory kernel, and `shared_memory_common.h` holds functions that it uses.
- `test_kernels.py` makes mbirtorch run one of the kernels in its back projection.
- `check_on_cpu.py` compares the kernels with mbirtorch's torch code on small scans.
- `time_kernels.py` makes the measurements.  This experiment is `test_kernels` in the script.  It was a separate script
  when the job ran, and it had fewer columns in its results.
- `run_on_gautschi.sh` is the Slurm job.

The page `predicted_times.md` describes `count_instructions.py` and `memory_traffic.py`, which predict the times.

## How to run it

These commands run on a login node of gautschi.  They create the folder, get both repositories, and submit the
job.

```bash
mkdir -p /scratch/gautschi/$USER/cone_back_kernels && cd /scratch/gautschi/$USER/cone_back_kernels
git clone https://github.com/cabouman/mbirtorch.git && git -C mbirtorch checkout ae82c8f
git clone --branch claude/project-thread-nmq2cq https://github.com/cabouman/mbirtorch_plans.git
sbatch mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh test_kernels
```

The log is `cone_kernels-<job>.log` in that folder.  It ends with the table of results.  The folder
`results_<job>/test_kernels` holds `results.csv`, the versions in `environment.txt`, and the counter readings.

## Checks without a GPU

`check_on_cpu.py` passes for every test kernel (2026-12-25).  It makes three checks.  Each difference is relative to the
largest value.

- **Small scans.**  The script compares the kernels with mbirtorch's torch code.  For scans with 270 detector rows, the
  largest difference is 1.8e-5 for back projection and 5.1e-6 for forward projection.
- **Voxels exactly between two detector rows.**  Float rounding could select the wrong row for these voxels.  The
  script compares the kernels with a float64 evaluation.  The largest difference is 1.6e-6.
- **Rounding errors at the size of the nightly case.**  The script compares the kernels with a float64 evaluation, for
  512 pixel columns of a VCD subset and two views.  The table shows the largest differences.

| Code | Back projection | Forward projection |
|---|---|---|
| mbirtorch's torch code | 4.2e-5 | 3.4e-5 |
| Test kernels in Triton | 4.2e-5 | 3.7e-5 |
| Test kernels in CUDA C++ | 2.5e-5 | 2.5e-5 |
| mbirtorch's changed Triton kernels | 4.2e-5 | 3.7e-5 |

`check_changed_kernel.py` checks mbirtorch's changed kernels, which Sections 5 and 6 of `plan.md` describe.  It runs
mbirtorch's own tests of the cone beam kernels on the CPU, and all 24 cases pass (2026-12-25).  It also computes the
last row of the table.
