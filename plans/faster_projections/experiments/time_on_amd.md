# Timing on an AMD GPU

Status: run on 2026-12-26 on MI210s of Purdue's cluster Negishi, and on H100s of gautschi for comparison.

## Question

Does mbirtorch work on an AMD GPU?  How much time does the branch `claude/faster-projections` save there?  How fast are
kernels in HIP, which is AMD's form of CUDA C++?

- **mbirtorch works on the MI210.**  All its tests pass with today's version and with the last version of the branch.
- **The branch saves much time.**  The nightly's VCD test takes 35% of today's time in cone beam, 38% in multi-axis
  parallel beam, and 78% in ordinary parallel beam.
- **Two changes that came from these tests give a large part of this gain.**  The threads that run together in a back
  kernel now compute adjacent slices.  The forward kernels for cone beam and multi-axis parallel beam now use the GPU's
  own instruction for an atomic addition.  Without these changes, the cone beam test takes 70% of today's time.
- **The HIP kernels are faster still.**  With them, the cone beam test takes 22% of today's time.  One iteration with
  128 subsets takes 30% instead of 43%.

## Method

The collaborators at ORNL mostly have AMD GPUs.  The supercomputer Frontier at ORNL uses the MI250X, which has the same
architecture as the MI210 (gfx90a).  The table compares the MI210 with the H100 of the other pages.

| Property | MI210 | H100 |
|---|---|---|
| GPU memory | 64 GB | 80 GB |
| Bandwidth of the GPU memory | 1.6 TB/s | 3.35 TB/s |
| Highest number of float32 operations per second | 22.6 x 10^12 | 67 x 10^12 |
| L2 cache | 8 MB | 50 MB |
| Cache line of the L1 cache | 64 bytes | 128 bytes |
| Threads in a warp | 64 | 32 |

A warp is a group of threads that execute each instruction together.  AMD calls it a wavefront.

The case and the workloads are those of `time_final_version.md`.  This page compares three versions of mbirtorch:

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| The branch before the last changes | `final` | 80f6144 |
| The last version of the branch | `branch` | 83730f1 |

The four commits between the last two versions follow from the tests on this page.  The sections "Versions of the back
kernel" and "Versions of the forward kernel" describe the tests that led to them.

Each job used one GPU, except for the jobs 48449216 and 48449598 with two MI210s.  The jobs on the MI210 used torch
2.14.1+rocm7.2, triton-rocm 3.8.0, and version 6.16.13 of the driver.  PyTorch also loaded ROCm's profiler library in
these jobs.  `time_parallel_kernels.md` describes a crash that needs this library.

| Job | GPU | Content |
|---|---|---|
| 48440038 | MI210 | mbirtorch's test suite with the first two versions |
| 48440039 | MI210 | Single projections of the first two versions |
| 48440040 | MI210 | Reconstructions of the first two versions in cone beam |
| 48441295 | MI210 | Versions of the back kernel |
| 48442189 | MI210 | Versions that read the rows of one channel together |
| 48441623 | MI210 | The forward kernel with the GPU's own add instruction |
| 48443968, 48444212 | MI210 | The forward kernel with the same instruction as assembly code |
| 48441296 | MI210 | The HIP kernels with the settings for an H100 |
| 48444638 | MI210 | The HIP kernels with other settings |
| 48442997 | MI210 | Reconstructions with test versions of both changes and with the HIP kernels |
| 48444696 | MI210 | mbirtorch's test suite and ordinary parallel beam with commit bf8740e |
| 48445457 | MI210 | mbirtorch's test suite with the last version, and reconstructions of all three versions in cone beam |
| 48445459 | MI210 | Reconstructions of all three versions in both parallel beam geometries |
| 48445458 | MI210 | Reconstructions with the last version and with the fastest HIP kernels |
| 48449216 | two MI210s | mbirtorch's test suite with the last version |
| 48449598 | two MI210s | The nightly's VCD test in cone beam and ordinary parallel beam with today's version and the last version |
| 21461076 | H100 | Versions of the back kernel |

The files are in `results/`.  Each file name starts with the GPU and the number of the job.

## mbirtorch's tests

| Version | Commit | MI210s | Passed | Skipped | Failed |
|---|---|---|---|---|---|
| Today's version | ae82c8f | 1 | 269 | 5 | 0 |
| The branch before the last changes | 80f6144 | 1 | 470 | 31 | 0 |
| The branch with the first two of the last changes | bf8740e | 1 | 480 | 31 | 2 |
| The last version of the branch | 83730f1 | 1 | 486 | 31 | 0 |
| The last version of the branch | 83730f1 | 2 | 517 | 0 | 0 |

Every skipped test needs two GPUs.  mbirtorch compares each Triton kernel with its torch code before the first use.  All
six kernels pass this check on the MI210.

**The two failed tests did not allow for rounding.**  They compare the back kernel with the torch code for 300 and 600
detector rows.  Both compute the position of a slice on the detector as a float32 number, and they round it in different
ways.  The results then differ by up to 4.0e-5, and the tests allowed 1e-5.  The torch code itself differs from a
float64 computation by 3.5e-5.  The tests now allow 1e-4, as the test of multi-axis parallel beam does.

## Reconstructions

This table gives the times in seconds.  The last column gives the last version relative to today on an H100.

| Geometry | Test | Today | Before the last changes | Relative to today | Last version | Relative to today | The same on an H100 |
|---|---|---|---|---|---|---|---|
| Cone beam | One iteration with 128 subsets | 56.9 | 41.6 | 73% | 24.5 | 43% | 58% |
| Cone beam | The nightly's VCD test, with weights | 263.1 | 185.1 | 70% | 90.8 | 35% | 55% |
| Cone beam | The nightly's VCD test, without weights | 263.1 | 180.3 | 69% | 89.2 | 34% | 54% |
| Multi-axis parallel beam | One iteration with 128 subsets | 60.6 | 35.7 | 59% | 22.5 | 37% | 56% |
| Multi-axis parallel beam | The nightly's VCD test, with weights | 214.4 | 144.5 | 67% | 80.7 | 38% | 54% |
| Multi-axis parallel beam | The nightly's VCD test, without weights | 212.8 | 142.5 | 67% | 78.5 | 37% | 53% |
| Ordinary parallel beam | One iteration with 128 subsets | 22.2 | 13.5 | 61% | 13.5 | 61% | 63% |
| Ordinary parallel beam | The nightly's VCD test, with weights | 59.4 | 46.4 | 78% | 46.4 | 78% | 81% |
| Ordinary parallel beam | The nightly's VCD test, without weights | 57.9 | 45.0 | 78% | 45.0 | 78% | 80% |

- **The branch saves more time on the MI210 than on an H100 in cone beam and multi-axis parallel beam.**  The memory of
  the MI210 is slower, and it limited the kernels before the last changes.
- **In ordinary parallel beam, the last changes do nothing.**  Its kernels are those of commit 80f6144.
- **The volumes of the VCD test agree with today's to within rounding.**  The largest difference is 4.2e-5 of the
  largest value.
- **On two MI210s, the branch saves about the same part of the time as on one.**  The nightly's VCD test takes 48.7 s
  instead of 141.3 s in cone beam (34%).  In ordinary parallel beam, it takes 23.8 s instead of 30.9 s (77%).

## Versions of the back kernel

**The memory limited the back kernel on the MI210.**  Before the last changes, the kernel needed fewer instructions than
today's kernel, but its time hardly fell.  In Triton's arrangement of the threads, each thread computes 4 adjacent
slices.  One load instruction of a warp reads 64 values at once, and these values are then in about 20 cache lines of
the L1 cache.  On an H100, one load instruction reads 32 values from about 6 cache lines, and each line is twice as
long.

A calculation supports this explanation.  The L1 cache of the MI210 holds only 16 KB, so most cache lines come from the
L2 cache.  The kernel reads 2.8 cache lines for each voxel and view.  At the highest bandwidth of the L2 cache, this
takes 20.6 s for all pixels.  The measured time of the kernel is 23.2 s.

The following versions of the kernel of commit 80f6144 test the explanation.  They divide the work among the threads in
another way, and their volumes are identical.

- **Other blocks.**  A program computes a block of pixel columns and slices with several warps.  These versions change
  the size of the block or the number of warps.
- **Adjacent slices.**  In these versions, the 64 threads of a warp compute 64 adjacent slices.  One load instruction
  then reads about 5 cache lines instead of 20.  On an H100, the 32 threads of a warp compute 32 adjacent slices.
- **Without masks.**  The kernel of commit 80f6144 reads the sinogram with a mask, so that a voxel outside the volume
  reads no value.  The mask is not necessary.  The kernel limits every index to the detector and the rows of zeros
  around it, so each read stays inside the sinogram.
- **Rows together.**  These versions read the three detector rows of one channel before they go to the next channel.
  The other versions read the three channels of one row first.
- **C++.**  These are the shared-memory kernels of `time_back_kernels.md`.  The same source compiles as CUDA C++ and as
  HIP.

This table gives the time of the kernel alone on the MI210, in seconds.

| Kernel | Pixel columns x slices | Warps | 128 subsets | Relative to today | All pixels | Relative to today |
|---|---|---|---|---|---|---|
| Today's kernel | 16 x 64 | 4 | 23.6 | 100% | 23.8 | 100% |
| Kernel of commit 80f6144 | 16 x 64 | 4 | 21.9 | 93% | 23.2 | 98% |
| Kernel of commit 80f6144, without masks | 16 x 64 | 4 | 21.8 | 92% | 23.6 | 99% |
| Kernel of commit 80f6144 | 8 x 64 | 4 | 19.9 | 85% | 26.2 | 110% |
| Kernel of commit 80f6144 | 8 x 64 | 8 | 15.0 | 64% | 25.0 | 105% |
| Adjacent slices without masks | 4 x 256 | 4 | 12.3 | 52% | 11.5 | 48% |
| Adjacent slices without masks | 8 x 256 | 4 | 10.2 | 43% | 9.0 | 38% |
| Adjacent slices | 8 x 256 | 8 | 10.2 | 43% | 13.1 | 55% |
| Adjacent slices without masks | 8 x 256 | 8 | 12.1 | 51% | 11.3 | 47% |
| Adjacent slices without masks | 4 x 512 | 4 | 9.2 | 39% | 8.4 | 35% |
| Adjacent slices without masks | 8 x 512 | 8 | 9.4 | 40% | 8.4 | 35% |
| Adjacent slices, rows together | 8 x 256 | 4 | 10.2 | 43% | | |
| Adjacent slices, rows together | 8 x 256 | 8 | 10.0 | 43% | | |
| Adjacent slices, rows together without masks | 8 x 256 | 8 | 10.2 | 43% | | |
| Adjacent slices, rows together | 4 x 512 | 4 | 9.0 | 38% | | |
| Adjacent slices, rows together without masks | 4 x 512 | 4 | 9.2 | 39% | | |
| Adjacent slices, rows together | 8 x 512 | 8 | 9.1 | 39% | | |
| C++ | 16 x 64 |  | 7.2 | 30% | 5.9 | 25% |
| C++ | 8 x 128 |  | 7.2 | 31% | 6.3 | 26% |
| C++ | 8 x 256 |  | 25.0 | 106% | 22.3 | 94% |

- **Adjacent slices make the kernel more than twice as fast.**  The best Triton version has blocks of 4 pixel columns
  and 512 slices, and it uses no masks.  The last version of the branch uses these blocks in the nightly case.
- **Reading the rows of one channel together saves less than 3%.**  The branch does not use this order.  On an H100, it
  makes the kernel slower (`time_block_sizes.md`).

This table gives the same times on an H100.

| Kernel | Pixel columns x slices | Warps | 128 subsets | Relative to today | All pixels | Relative to today |
|---|---|---|---|---|---|---|
| Today's kernel | 16 x 64 | 4 | 4.54 | 100% | 4.39 | 100% |
| Kernel of commit 80f6144 | 16 x 64 | 4 | 3.11 | 68% | 2.81 | 64% |
| Kernel of commit 80f6144, without masks | 16 x 64 | 4 | 2.94 | 65% | 2.46 | 56% |
| Kernel of commit 80f6144 | 8 x 64 | 4 | 3.05 | 67% | 2.76 | 63% |
| Kernel of commit 80f6144 | 8 x 64 | 8 | 3.22 | 71% | 3.13 | 71% |
| Adjacent slices without masks | 4 x 256 | 4 | 3.33 | 73% | 2.71 | 62% |
| Adjacent slices without masks | 8 x 256 | 4 | 2.80 | 62% | 2.27 | 52% |
| Adjacent slices | 8 x 256 | 8 | 3.55 | 78% | 3.69 | 84% |
| Adjacent slices without masks | 8 x 256 | 8 | 3.48 | 77% | 2.78 | 63% |
| Adjacent slices without masks | 4 x 512 | 4 | 2.39 | 53% | 2.19 | 50% |
| Adjacent slices without masks | 8 x 512 | 8 | 2.42 | 53% | 2.26 | 51% |

- **The same version is the fastest Triton version on both GPUs.**
- **The gain is smaller on the H100, because its memory does not limit the kernel of commit 80f6144.**  The new kernel
  needs about a quarter fewer instructions, and it takes about a quarter less time.

For other numbers of slices, other blocks are the best.  `time_block_sizes.md` describes these tests.

## Versions of the forward kernel

**Triton compiles an atomic addition to a loop for the MI210.**  Several programs add to the same detector value at the
same time, so forward projection needs atomic additions.  The loop reads the value, adds to it, and writes the sum only
if no other program has changed the value.  The MI210 also has an instruction that adds in one step.  Triton does not
use it, because it gives wrong results in one kind of memory.  This kind is memory that the GPU and the CPU can use at
the same time.  PyTorch stores its tensors in HIP's normal GPU memory, which is not of this kind.

We tested two ways to use the instruction in cone beam.  In the first one, the test function `use_add_instruction`
changes the code that Triton generates.  In the second one, the kernel itself contains the instruction as assembly code
(`use_add_assembly`), and Triton does not change.

This table gives the time of the kernel alone on the MI210, in seconds.  For the C++ kernel with sorted pixels, it
includes the sorting.

| Kernel | 128 subsets | Relative to today | All pixels | Relative to today |
|---|---|---|---|---|
| Today's kernel | 21.4 | 100% | 40.3 | 100% |
| Today's kernel with the add instruction | 13.6 | 63% | 14.7 | 37% |
| Kernel of commit 80f6144 | 13.6 | 64% | 13.9 | 35% |
| Kernel of commit 80f6144 with the add instruction | 8.8 | 41% | 8.2 | 20% |
| The same instruction as assembly code | 8.9 | 42% | 8.9 | 22% |
| C++ | 7.7 | 36% | 6.0 | 15% |
| C++, sorted pixels | 6.1 | 28% | 5.5 | 14% |

- **The add instruction saves time in both kernels.**  With it, the kernel of commit 80f6144 takes 8.8 s for 128 subsets
  instead of 13.6 s.
- **The assembly code gives nearly the same gain as the change of Triton.**  Its kernel takes 2% longer for 128 subsets
  and 8% longer for all pixels.  The branch uses the assembly code, because it needs only documented functions of
  Triton.
- **Skipping the instruction saves only 1% to 2%.**  In another test version, a warp skips the instruction if none of
  its threads has a value to add.  The branch does not use this version, because its code is longer.
- **An H100 does not need this change.**  Triton already compiles the atomic addition to one instruction for it.

**With assembly code, every thread adds its value, also if several threads hold the same value.**  This happens in a
block with fewer values than the program has threads.  mbirtorch used such small blocks for small detectors, and our
first test (job 48443702) failed for this reason.  mbirtorch compares each kernel with its torch code before the first
use, and this check found the error.  On the MI210, the branch therefore always uses the full block.

**In ordinary parallel beam, the instruction saves no time.**  The forward kernel sorts the pixels by channel, so it
needs only few atomic additions.  With commit bf8740e, the forward kernel took 4.81 s for one iteration with 128
subsets, and before this commit it took 4.52 s.  In the nightly's VCD test, both versions took about the same time.  The
last commit of the branch therefore removes the instruction from this kernel.

## The HIP kernels

**We wrote these kernels for an H100, so we adapted their settings to the MI210.**  A program of these kernels stores
values in shared memory, which is on the GPU chip.  The MI210 has less shared memory than an H100, so it can run fewer
of these programs at the same time.  In the new settings, more threads use the same shared memory.

This table gives the time of the kernels alone on the MI210, in seconds.  The forward times include the sorting of the
pixels.

| Direction | Settings of a program | 128 subsets | All pixels |
|---|---|---|---|
| Back | 16 columns x 64 slices, 128 threads | 7.12 | 5.91 |
| Back | 16 columns x 64 slices, 256 threads | 7.56 | 7.03 |
| Back | 8 columns x 128 slices, 64 threads | 7.18 | 6.24 |
| Back | 8 columns x 128 slices, 128 threads | 6.82 | 5.84 |
| Back | 8 columns x 256 slices, 256 threads | 5.68 | 5.11 |
| Forward | 128 threads, 4 columns at a time | 6.05 | 5.48 |
| Forward | 128 threads, 4 columns at a time, 512 rows at a time | 5.93 | 5.36 |
| Forward | 256 threads, 4 columns at a time | 5.18 | 4.50 |
| Forward | 128 threads, 2 columns at a time | 5.19 | 4.00 |

- **The best back kernel has 8 pixel columns, 256 slices, and 256 threads.**
- **The best forward kernel stores 2 instead of 4 pixel columns at a time.**  With 256 threads, it is as fast for 128
  subsets, but it is slower for all pixels.

This table compares reconstructions with these kernels to the last version of the branch.  The times are in seconds.

| Test | Today | Last version | Relative to today | HIP kernels | Relative to today | Relative to the last version |
|---|---|---|---|---|---|---|
| One iteration with 128 subsets | 56.9 | 24.5 | 43% | 16.9 | 30% | 69% |
| The nightly's VCD test, with weights | 263.1 | 90.8 | 35% | 57.9 | 22% | 64% |
| The nightly's VCD test, without weights | 263.1 | 89.2 | 34% | 56.4 | 21% | 63% |

**The HIP kernels cannot compute the diagonal of the Hessian.**  The Triton kernel of the branch computes it in these
tests.  The VCD test back projects all pixels 5 times in total, and the diagonal is one of these times.

**The volumes of the VCD test differ by up to 2.2e-3 of the largest value, and rounding can explain this.**  The volumes
of the Triton versions differ much less, because their back projections are identical.  The back projections of the HIP
kernels differ by up to 2.4e-6, and their forward projections differ by up to 2.4e-5.  VCD enlarges the differences of
the back projections much more.  The script `growth_of_rounding.py` shows this for a small case on the CPU with a random
sinogram, as in the nightly.  Random changes of 2.4e-6 in all back projections change the volume by 6.3e-3.  Random
changes of 1.8e-5 in all forward projections change it by only 1.9e-4.

## How to run it

These commands create the folder on Negishi.  The Python environment needs 15 GB.

```bash
ROOT=/scratch/negishi/$USER/cone_back_kernels
mkdir -p $ROOT/tmp $ROOT/pip_cache && cd $ROOT
git clone https://github.com/cabouman/mbirtorch.git
git -C mbirtorch fetch origin claude/faster-projections && git -C mbirtorch checkout ae82c8f
git clone https://github.com/cabouman/mbirtorch_plans.git
module purge; module load conda/2026.03
python -m venv python_rocm
export TMPDIR=$ROOT/tmp PIP_CACHE_DIR=$ROOT/pip_cache
python_rocm/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/rocm7.2
python_rocm/bin/pip install "$ROOT/mbirtorch[test]"
```

This version of PyTorch installs Triton for AMD GPUs, and mbirtorch then keeps both.  These commands submit the jobs:

```bash
S=mbirtorch_plans/plans/faster_projections/experiments/run_on_negishi.sh
sbatch $S tests tests:final tests:branch
sbatch --time=03:00:00 $S final_cone final_cone_projections
sbatch --time=03:30:00 $S final_multiaxis_parallel final_parallel
sbatch $S final_cone_back_blocks final_cone_back_row_order
sbatch $S final_cone_add_instruction final_cone_add_assembly
sbatch $S shared_memory_kernels shared_memory_on_amd shared_memory_in_vcd
```

This command submits the job for the H100 on gautschi:

```bash
sbatch mbirtorch_plans/plans/faster_projections/experiments/run_on_gautschi.sh \
    final_cone_back_blocks final_multiaxis_back_masks shared_memory_in_vcd
```
