# Timing of the forward kernels on one H100

Status: the job has not run yet.

## Question

What limits the speed of today's cone beam forward kernel?  How much faster is a kernel with fewer instructions, and how
much faster is a kernel with fewer atomic additions?

An atomic addition adds to a value in GPU memory.  It is correct even if several threads add to the same value at the
same time.  Forward projection needs atomic additions, because many pixel columns project to the same detector values.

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

## How to run it

The first two commands of the last section of `time_back_kernels.md` create the folder.  This command submits the job
from there.

```bash
sbatch mbirtorch_plans/plans/faster_cone_back_projection/experiments/run_on_gautschi.sh forward_kernels
```

## Checks without a GPU

`check_on_cpu.py` passes for every test kernel (2026-12-25).  The largest difference of the forward kernels from
mbirtorch's torch code is 5.1e-6 of the largest value, for scans with 270 detector rows.
