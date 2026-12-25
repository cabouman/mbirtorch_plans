# Timing of the forward kernels on one H100

Status: run on 2026-12-25 on one H100 of gautschi.

## Question

What limits the speed of today's cone beam forward kernel?  How much faster is a kernel with fewer instructions, and how
much faster is a kernel with fewer atomic additions?

An atomic addition adds to a value in GPU memory.  It is correct even if several threads add to the same value at the
same time.  Forward projection needs atomic additions, because many pixel columns project to the same detector values.

Atomic additions are the main limit of today's kernel, and instructions are the second limit.  A later test showed this
order (`time_changed_forward_kernel.md`).  The best kernel in Triton takes 2.36 s instead of 4.81 s for all pixels.  The
best kernel in CUDA C++ takes 1.28 s, and it needs even fewer instructions and atomic additions.

## Kernels

All kernels compute the same sums with the same footprint weights.  For each pixel column, detector row, and view, a
kernel combines 3 voxels and adds the result to at most 3 detector channels.

| Name in the scripts | Language | Difference from another kernel |
|---|---|---|
| `today` | Triton | This is mbirtorch's own kernel.  One program computes 8 pixel columns and 128 rows of one view. |
| `triton_128_rows` | Triton | It differs from `today` in its formulas for memory indices, which are shorter.  It also skips channels with zero weight. |
| `triton_all_rows` | Triton | It differs from `triton_128_rows` in the size of a program.  One program computes all rows. |
| `triton_4_views` | Triton | It differs from `triton_all_rows` in the order of the programs.  Programs of 4 views run at about the same time. |
| `cuda` | CUDA C++ | It uses shared memory, as the text below explains. |
| `cuda_512_rows` | CUDA C++ | It differs from `cuda` in the size of a block, which is 512 rows instead of 1024. |
| `cuda_1_view` | CUDA C++ | It differs from `cuda` in the order of the blocks.  The blocks of one view run after those of the previous view. |
| `cuda_no_sums` | CUDA C++ | It differs from `cuda` in the additions.  It adds each pixel column to the sinogram by itself. |
| `cuda_sorted` | CUDA C++ | It differs from `cuda` in the order of the pixels.  It sorts the pixels of each view by detector channel. |

The kernels in CUDA C++ have two passes, and they handle 4 pixel columns at a time.  Pass 1 multiplies the voxels by the
cone angle factor and stores the products in shared memory.  Pass 2 computes each detector row from 3 products.

Except in `cuda_no_sums`, each thread keeps the sums of 3 channels.  It adds a sum to the sinogram only when the next
pixel column needs another channel.  Neighboring pixel columns often project to the same channels, so this needs fewer
atomic additions.  The pixel columns of a VCD subset are far apart, so there it helps only if the pixels are sorted.

The table shows the work for each pixel, row, and view.  `count_instructions.py` and `memory_traffic.py` computed it.

| Kernel | Instructions | Atomic additions, all pixels | Atomic additions, a VCD subset |
|---|---|---|---|
| `today` | 125 | 3.00 | 3.00 |
| `triton_128_rows` | 91 | 1.90 | 1.91 |
| `triton_all_rows` | 69 | 1.90 | 1.91 |
| `triton_4_views` | 68 | 1.90 | 1.91 |
| `cuda`, `cuda_512_rows`, and `cuda_1_view` | about 33 | 0.68 | 1.86 |
| `cuda_no_sums` | about 33 | 1.90 | 1.91 |
| `cuda_sorted` | about 33 | 0.09 | 0.24 |

The instructions of the kernels in CUDA C++ depend on the data, because a thread adds a sum only when its channel
changes.  We estimated their number by hand from the compiled kernel with blocks of 1024 rows.

## Method

The case, the times, and the checks are those of `time_back_kernels.md`.  The kernels run inside mbirtorch's own forward
projection.  The test has two workloads.

- `forward_all` is one projection with every pixel column.
- `forward_vcd` is 128 projections, one for each subset of a VCD partition.

`time_changed_kernel.md` lists the parts of a projection that the script measures.  The part `forward/order` is the
sorting of the pixels for `cuda_sorted`.

## Results

Job 21397801 used mbirtorch ae82c8f, commit 14e083f of this repository, torch 2.14.1+cu132, Triton 3.8.0, and driver
595.71.05.  `results/h100_job_21397801.csv` holds all numbers.  The table gives the shortest of five times in seconds.

| Kernel | `forward_all`, total | `forward_all`, kernel | `forward_vcd`, total | `forward_vcd`, kernel |
|---|---|---|---|---|
| `today` | 4.81 | 4.70 | 5.29 | 3.66 |
| `triton_128_rows` | 3.49 | 3.37 | 4.29 | 2.68 |
| `triton_all_rows` | 2.79 | 2.67 | 3.80 | 2.19 |
| `triton_4_views` | 2.36 | 2.24 | 3.84 | 2.23 |
| `cuda` | 1.42 | 1.31 | 4.32 | 2.70 |
| `cuda_512_rows` | 1.51 | 1.40 | 3.91 | 2.29 |
| `cuda_1_view` | 1.66 | 1.54 | 4.38 | 2.75 |
| `cuda_no_sums` | 2.29 | 2.18 | 4.52 | 2.91 |
| `cuda_sorted` | 1.28 | 1.13 | 2.82 | 1.13 |
| `today`, second run | 4.81 | 4.70 | 5.31 | 3.68 |

- **The times are repeatable.**  The five times of one kernel differ by at most 0.8%.  The two runs of today's kernel
  differ by at most 0.5%.
- **The sorting is fast.**  The sorting for `cuda_sorted` takes 0.04 s for `forward_all` and 0.06 s for `forward_vcd`.
  The total time includes it, and the kernel time does not.
- **The time outside the kernel is the same for every kernel.**  For `forward_vcd` it is 1.6 s.  The geometry arrays
  take 0.35 s of this time.  Filling the output with zeros and copying it into the usual order takes the other 1.27 s.
- **The peak memory is nearly the same, except for `cuda_sorted`.**  For `forward_all`, `cuda_sorted` needs 9,922 MB
  because of the sorting.  The other kernels need 8,791 to 8,795 MB.  For `forward_vcd`, all kernels need 4,965 to
  5,004 MB.
- **The GPU reached its power limit of 700 W.**  This happened in every run of `forward_all` except the one of
  `cuda_no_sums`.  The GPU then lowered its clock for some of the time, to 1365 MHz at the lowest.  Today's kernel
  needed the same time in job 21395838, where the clock stayed at 1980 MHz.  The fast kernels may be slower because of
  this limit.  In the runs of `forward_vcd`, the clock stayed at 1905 MHz or more.
- **The outputs agree to within float32 rounding.**  The largest difference from today's kernel is 1.9e-5 of the largest
  value.  `check_on_cpu.py` also compares the kernels with a float64 evaluation at the size of the nightly case.  The
  largest error is 2.5e-5 for the kernels in CUDA C++, 3.7e-5 for the kernels in Triton, and 3.4e-5 for mbirtorch's
  torch code.

## Interpretation

**This test does not separate the two limits of today's kernel.**  `triton_128_rows` has 27% fewer instructions than
today's kernel, and it also has 37% fewer atomic additions.  Its kernel time is 27% shorter for `forward_vcd` and 28%
shorter for `forward_all`.  `time_changed_forward_kernel.md` describes a later test that makes the two changes one after
another.  Fewer atomic additions save most of this time.

**With fewer atomic additions, the instructions matter too.**  `triton_all_rows` has 24% fewer instructions than
`triton_128_rows` and the same number of atomic additions.  Its kernel time is 21% shorter for `forward_all` and 18%
shorter for `forward_vcd`.

**Today's kernel is slower when all pixels are projected at once.**  It executes the same instructions as for the
subsets.  Two effects can explain this.  First, programs that run at the same time add to the same
detector values, and these additions wait for each other.  Second, the kernel reads the whole volume from GPU memory for
each view.  `triton_4_views` reduces both effects, and its kernel time is the same for both workloads.  The test does
not separate the two effects.

**Atomic additions limit the kernels in CUDA C++.**  Two comparisons show this, and each changes one thing.

- `cuda` keeps the sums of 3 channels, and `cuda_no_sums` does not.  For `forward_all`, `cuda` has 64% fewer atomic
  additions, and its kernel time is 40% shorter.
- `cuda_sorted` sorts the pixels, and `cuda` does not.  For `forward_vcd`, `cuda_sorted` has 87% fewer atomic additions,
  and its kernel time is 58% shorter.

**VCD subsets need sorted pixels.**  The pixel columns of a subset are far apart.  Without sorting, successive pixel
columns rarely project to the same channels, so the sums do not reduce the number of atomic additions.  The kernel in
CUDA C++ is then slower than the best kernel in Triton.

**Two earlier tests came to another conclusion.**  In August 2026, a Triton kernel that grouped pixels was slower than
today's kernel, and so was today's kernel with sorted pixels.  Sections 1.32 and 1.33 of
`archive/torch_port/active/multigpu_findings.md` describe these tests.  They concluded that the reads of the voxels
limit the kernel.  The new Triton kernels read the same voxels as today's kernel, and they are up to twice as fast.  The
reads are therefore not the main limit.  The grouped kernel of August had fewer atomic additions, but it needed about
five times as many operations for each voxel.  The test with sorted pixels did not change the kernel, so the kernel had
as many atomic additions and instructions as before.

## How to run it

The first two commands of the last section of `time_back_kernels.md` create the folder.  This command submits the job
from there.

```bash
sbatch mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh forward_kernels
```

## Checks without a GPU

`check_on_cpu.py` passes for every test kernel (2026-12-25).  The last section of `time_back_kernels.md` lists its
results for both directions.
