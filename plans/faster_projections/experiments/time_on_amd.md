# Timing on an AMD GPU

Status: run on 2026-12-26 and 2026-12-27 on MI210s of Purdue's cluster Negishi, and on H100s of gautschi for comparison.

## Question

Does mbirtorch work on an AMD GPU?  How much time does the branch `claude/faster-projections` save there?  How fast are
kernels in C++?  The source of the C++ kernels compiles as HIP, which is AMD's form of CUDA C++.

- **mbirtorch works on the MI210.**  All its tests pass with today's version and with the branch.
- **The branch saves much time.**  The nightly's VCD test takes 30% of today's time in cone beam, 35% in multi-axis
  parallel beam, and 63% in ordinary parallel beam.
- **Changes that came from tests on the MI210 give a large part of this gain.**  The threads that run together in a back
  kernel now compute adjacent slices.  The forward kernels for cone beam and multi-axis parallel beam now use the GPU's
  own instruction for an atomic addition.  The back kernels read fewer cache lines, and the cone beam kernel waits less
  often for them.  Without these changes, the cone beam test takes 70% of today's time.
- **The C++ kernels are faster still.**  With them, the cone beam test takes 22% of today's time.  One iteration with
  128 subsets takes 30% instead of 37%.
- **The second review found one error on AMD GPUs, which is corrected.**  If one projection had 16.8 million or more
  pixel columns in cone beam, the forward projection of commit 862ba8c was wrong.  The section "More than 16 million
  pixel columns" describes this error.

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

The case and the workloads are those of `time_final_version.md`.  This page compares these versions of mbirtorch:

| Version | Name in the scripts | Commit |
|---|---|---|
| Today's version | `today` | ae82c8f |
| The branch before the tests of this page | `final` | 80f6144 |
| The branch after these tests | `branch` | 83730f1 |
| The branch with more changes of the back kernels and a new forward kernel for ordinary parallel beam | `new_kernels` | 05c5302 |
| The branch with smaller programs of the forward kernels | `smaller_programs` | d18f4a7 |
| The branch before the second review | `last_kernels` | 862ba8c |
| The last version, after the second review | `best_sizes` | 6310a78 |

The four commits between 80f6144 and 83730f1 follow from the tests on this page.  The sections "Versions of the back
kernel" and "Versions of the forward kernel" describe these tests.  The next three commits, up to 05c5302, follow from
the tests in `time_parallel_kernels.md` and `time_back_kernel_loads.md`.

**Most tables of this page contain the times of commit 05c5302.**  The three commits from there to 862ba8c change the
forward kernels only for detectors with at most 128 rows.  At the nightly's largest size, the VCD test of ordinary
parallel beam took 37.3 s with commit 862ba8c and 36.2 s with commit 05c5302.  The unchanged back kernel also took 3%
longer in this run, so the difference does not come from the later commits.  The section "Detectors with few rows"
contains the times of the later commits.

The jobs on the MI210 used torch 2.14.1+rocm7.2, triton-rocm 3.8.0, and version 6.16.13 of the driver.  In the jobs up
to 48449598, PyTorch also loaded ROCm's profiler library.  A later section describes a crash that needs this library.
The last section lists the jobs.

## mbirtorch's tests

| Version | Commit | MI210s | Passed | Skipped | Failed |
|---|---|---|---|---|---|
| Today's version | ae82c8f | 1 | 269 | 5 | 0 |
| The branch before the tests of this page | 80f6144 | 1 | 470 | 31 | 0 |
| The branch with the first two changes of this page | bf8740e | 1 | 480 | 31 | 2 |
| The branch after these tests | 83730f1 | 1 | 486 | 31 | 0 |
| The branch after these tests | 83730f1 | 2 | 517 | 0 | 0 |
| With more changes of the back kernels and a new forward kernel | 05c5302 | 1 | 490 | 31 | 0 |
| With more changes of the back kernels and a new forward kernel | 05c5302 | 2 | 521 | 0 | 0 |
| The branch before the second review | 862ba8c | 2 | 527 | 0 | 0 |
| The last version, after the second review | 6310a78 | 2 | 593 | 0 | 0 |

Every skipped test needs two GPUs.  mbirtorch compares each Triton kernel with its torch code before the first use.  All
six kernels pass this check on the MI210.

**The two failed tests allowed too little rounding.**  They compare the back kernel with the torch code for 300 and 600
detector rows.  Both compute the position of a slice on the detector as a float32 number, and they round it in different
ways.  The results then differ by up to 4.0e-5, and the tests allowed 1e-5.  The torch code itself differs from a
float64 computation by 3.5e-5.  The tests now allow 1e-4, as the test of multi-axis parallel beam does.

## Reconstructions

This table gives the times of three versions in seconds.  All versions of one geometry ran in the same job.  `recon` is
the nightly's VCD test, and `iteration` is one iteration with 128 subsets.

| Geometry | Test | Today | Commit 83730f1 | Relative to today | Commit 05c5302 | Relative to today | Relative to commit 83730f1 |
|---|---|---|---|---|---|---|---|
| Cone beam | `iteration` | 56.82 | 24.47 | 43% | 20.99 | 37% | 86% |
| Cone beam | `recon` | 263.51 | 94.66 | 36% | 78.02 | 30% | 82% |
| Multi-axis parallel beam | `iteration` | 60.49 | 22.44 | 37% | 21.34 | 35% | 95% |
| Multi-axis parallel beam | `recon` | 214.53 | 80.79 | 38% | 74.57 | 35% | 92% |
| Ordinary parallel beam | `iteration` | 22.15 | 13.51 | 61% | 10.98 | 50% | 81% |
| Ordinary parallel beam | `recon` | 60.02 | 49.00 | 82% | 37.60 | 63% | 77% |

- **The branch saves more time on the MI210 than on an H100 in cone beam and multi-axis parallel beam.**  On an H100,
  the nightly's VCD test takes 55% and 53% of today's time.  The memory of the MI210 is slower, and today's kernels
  spend most of their time on it.
- **In ordinary parallel beam, the savings are about the same on both GPUs.**  The nightly's VCD test takes 64% of
  today's time on an H100.
- **The volumes of the VCD test agree with today's to within rounding.**  The largest difference is 1.9e-5 of the
  largest value.
- **On two MI210s, the branch saves about the same part of the time as on one.**  The nightly's VCD test takes 43.2 s
  instead of 138 s in cone beam (31%).  In multi-axis parallel beam, it takes 38.9 s instead of 115 s (34%).  In
  ordinary parallel beam, it takes 20.2 s instead of 29.7 s (68%).

The next table shows what the changes of this page save.  Its times come from the jobs 48445457, 48445458, and
48445459.  The last column gives commit 83730f1 relative to today on an H100.

| Geometry | Test | Today | Commit 80f6144 | Relative to today | Commit 83730f1 | Relative to today | The same on an H100 |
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

**The commits up to 83730f1 do not change the kernels of ordinary parallel beam.**  Small differences between the two
versions are differences between runs.

## Other sizes

This table gives the times on one MI210 in milliseconds for two smaller sizes of the nightly.  They have 512 x 448 x 384
and 200 x 208 x 160 views, rows, and channels.

| Geometry | Test | Today | Commit 83730f1 | Relative to today | Commit 05c5302 | Relative to today | Relative to commit 83730f1 |
|---|---|---|---|---|---|---|---|
| Cone beam, 512 views | `back_all` | 777.2 | 310.6 | 40% | 248.0 | 32% | 80% |
| Cone beam, 512 views | `forward_all` | 1,929 | 324.7 | 17% | 324.5 | 17% | 100% |
| Cone beam, 512 views | `iteration` | 3,048 | 1,814 | 60% | 1,738 | 57% | 96% |
| Cone beam, 512 views | `recon` | 10,496 | 3,686 | 35% | 3,271 | 31% | 89% |
| Cone beam, 200 views | `back_all` | 26.9 | 10.7 | 40% | 8.6 | 32% | 81% |
| Cone beam, 200 views | `forward_all` | 86.0 | 14.5 | 17% | 14.5 | 17% | 100% |
| Cone beam, 200 views | `iteration` | 627.7 | 614.5 | 98% | 599.4 | 96% | 98% |
| Cone beam, 200 views | `recon` | 709.5 | 497.1 | 70% | 489.5 | 69% | 98% |
| Multi-axis parallel beam, 512 views | `back_all` | 448.6 | 252.6 | 56% | 204.1 | 46% | 81% |
| Multi-axis parallel beam, 512 views | `forward_all` | 1,605 | 280.2 | 17% | 285.4 | 18% | 102% |
| Multi-axis parallel beam, 512 views | `iteration` | 2,545 | 1,583 | 62% | 1,441 | 57% | 91% |
| Multi-axis parallel beam, 512 views | `recon` | 8,173 | 3,208 | 39% | 2,846 | 35% | 89% |
| Multi-axis parallel beam, 200 views | `back_all` | 17.0 | 9.1 | 54% | 8.2 | 48% | 89% |
| Multi-axis parallel beam, 200 views | `forward_all` | 67.1 | 11.8 | 18% | 11.8 | 18% | 100% |
| Multi-axis parallel beam, 200 views | `iteration` | 629.5 | 620.0 | 98% | 599.2 | 95% | 97% |
| Multi-axis parallel beam, 200 views | `recon` | 603.1 | 456.9 | 76% | 457.7 | 76% | 100% |
| Ordinary parallel beam, 512 views | `back_all` | 110.1 | 89.3 | 81% | 92.9 | 84% | 104% |
| Ordinary parallel beam, 512 views | `forward_all` | 203.0 | 208.9 | 103% | 130.3 | 64% | 62% |
| Ordinary parallel beam, 512 views | `iteration` | 1,607 | 1,007 | 63% | 798.9 | 50% | 79% |
| Ordinary parallel beam, 512 views | `recon` | 2,069 | 1,553 | 75% | 1,304 | 63% | 84% |
| Ordinary parallel beam, 200 views | `back_all` | 3.5 | 3.0 | 85% | 3.0 | 85% | 100% |
| Ordinary parallel beam, 200 views | `forward_all` | 7.3 | 7.3 | 100% | 5.3 | 72% | 72% |
| Ordinary parallel beam, 200 views | `iteration` | 435.9 | 428.7 | 98% | 446.5 | 102% | 104% |
| Ordinary parallel beam, 200 views | `recon` | 341.8 | 335.7 | 98% | 341.6 | 100% | 102% |

- **With 512 views, the branch saves about the same part of the time as at the largest size.**  The nightly's VCD test
  (`recon`) takes 31% of today's time in cone beam, 35% in multi-axis parallel beam, and 63% in ordinary parallel beam.
- **With 200 views, one iteration with 128 subsets takes about as long as today.**  The CPU needs more time to start the
  many small projections than the GPU needs to compute them.  In the VCD test, cone beam takes 69% of today's time, and
  multi-axis parallel beam takes 76%.  Ordinary parallel beam takes as long as today.

## Detectors with few rows

**With commit 05c5302, some tests with few detector rows were slower than today.**  On the MI210, each program of the
forward kernels for cone beam and multi-axis parallel beam computed 128 rows, even if the detector had only 16 rows.
With 16 rows, one iteration with 128 subsets took 28% longer than today in cone beam and 35% longer in multi-axis
parallel beam.  In multi-axis parallel beam, the nightly's VCD test took 51% longer.

Commit d18f4a7 corrects this.  A program for a detector with at most 64 rows now computes only 16, 32, or 64 rows, and
it has fewer warps.  It then never has more threads than values.  With more than 64 rows, nothing changes.  On an H100,
only cone beam with at most 16 rows changes.  The forward kernel has 4 instead of 8 warps there.

The next table compares this commit with commit 05c5302 and with today's version.  The sinogram has 1024 views and 992
channels.  VCD keeps the usual order in these cases (Section 8 of the plan).  The times are in milliseconds.
`time_parallel_kernels.md` describes the same test for ordinary parallel beam.

| GPU | Geometry | Rows | Test | Today | Commit 05c5302 | Commit 862ba8c | Relative to today | Relative to commit 05c5302 |
|---|---|---|---|---|---|---|---|---|
| H100 | Cone beam | 16 | Forward projection of all pixels | 347 | 326 | 226 | 65% | 69% |
| H100 | Cone beam | 16 | One iteration with 128 subsets | 1,644 | 1,736 | 1,638 | 100% | 94% |
| H100 | Cone beam | 16 | The nightly's VCD test | 2,915 | 2,909 | 2,483 | 85% | 85% |
| MI210 | Cone beam | 16 | Forward projection of all pixels | 3,330 | 2,011 | 477 | 14% | 24% |
| MI210 | Cone beam | 16 | One iteration with 128 subsets | 2,694 | 3,437 | 2,114 | 78% | 62% |
| MI210 | Cone beam | 16 | The nightly's VCD test | 11,505 | 10,182 | 4,550 | 40% | 45% |
| MI210 | Cone beam | 32 | Forward projection of all pixels | 3,789 | 1,792 | 644 | 17% | 36% |
| MI210 | Cone beam | 32 | One iteration with 128 subsets | 3,438 | 3,604 | 2,434 | 71% | 68% |
| MI210 | Cone beam | 32 | The nightly's VCD test | 15,083 | 10,471 | 5,826 | 39% | 56% |
| MI210 | Cone beam | 64 | Forward projection of all pixels | 4,220 | 1,821 | 1,069 | 25% | 59% |
| MI210 | Cone beam | 64 | One iteration with 128 subsets | 5,308 | 4,033 | 3,238 | 61% | 80% |
| MI210 | Cone beam | 64 | The nightly's VCD test | 22,272 | 11,510 | 8,543 | 38% | 74% |
| MI210 | Multi-axis parallel beam | 16 | Forward projection of all pixels | 863 | 1,244 | 274 | 32% | 22% |
| MI210 | Multi-axis parallel beam | 16 | One iteration with 128 subsets | 1,965 | 2,655 | 1,981 | 101% | 75% |
| MI210 | Multi-axis parallel beam | 16 | The nightly's VCD test | 4,466 | 6,745 | 2,948 | 66% | 44% |
| MI210 | Multi-axis parallel beam | 32 | Forward projection of all pixels | 1,375 | 1,245 | 445 | 32% | 36% |
| MI210 | Multi-axis parallel beam | 32 | One iteration with 128 subsets | 2,152 | 2,749 | 1,990 | 92% | 72% |
| MI210 | Multi-axis parallel beam | 32 | The nightly's VCD test | 6,360 | 7,270 | 4,104 | 65% | 56% |
| MI210 | Multi-axis parallel beam | 64 | Forward projection of all pixels | 2,001 | 1,222 | 695 | 35% | 57% |
| MI210 | Multi-axis parallel beam | 64 | One iteration with 128 subsets | 3,252 | 3,089 | 2,560 | 79% | 83% |
| MI210 | Multi-axis parallel beam | 64 | The nightly's VCD test | 10,355 | 8,068 | 5,964 | 58% | 74% |

- **With commit d18f4a7, no test in this table takes more than 1% longer than today.**  A later job repeated the test of
  cone beam with 16 rows on an H100.  One iteration then took 6% longer than today (`time_final_version.md`).  On the
  MI210, the nightly's VCD test takes 38% to 40% of today's time in cone beam and 58% to 66% in multi-axis parallel
  beam.
- **One iteration with 128 subsets gains less, because the kernels take a smaller part of its time.**  It takes 61% to
  78% of today's time in cone beam and 79% to 101% in multi-axis parallel beam.
- **The smaller programs also help with 64 rows.**  With commit 05c5302, half of the rows of each program were outside
  the detector.  Without them, the VCD test takes 26% less time in both geometries.
- **On an H100, cone beam with 16 rows gains too.**  The VCD test takes 85% of today's time, and with commit 05c5302 it
  took as long as today.

## Versions of the back kernel

**On the MI210, the back kernel spent most of its time on reads from the memory.**  At commit 80f6144, the kernel needed
fewer instructions than today's kernel, but its time was hardly shorter.  In Triton's arrangement of the threads, each
thread computes 4 adjacent slices.  One read of a warp gets 64 values at once, and these values are then in about 20
cache lines of the L1 cache.  On an H100, one read gets 32 values from about 6 cache lines, and each line is twice as
long.

A calculation supports this explanation.  The L1 cache of the MI210 holds only 16 KB, so most cache lines come from the
L2 cache.  The kernel reads 2.8 cache lines for each voxel and view.  At the highest bandwidth of the L2 cache, this
takes 20.6 s for all pixels.  The measured time of the kernel is 23.2 s.

The following versions of the kernel of commit 80f6144 test the explanation.  They divide the work among the threads in
another way, and their volumes are identical.

- **Other blocks.**  A program computes a block of pixel columns and slices with several warps.  These versions change
  the size of the block or the number of warps.
- **Adjacent slices.**  In these versions, the 64 threads of a warp compute 64 adjacent slices.  One read then needs
  about 5 cache lines instead of 20.  On an H100, the 32 threads of a warp compute 32 adjacent slices.
- **Without masks.**  The kernel of commit 80f6144 reads the sinogram with a mask, so that a voxel outside the volume
  reads no value.  The mask is not necessary.  The kernel limits every index to the detector and the rows of zeros
  around it, so each read stays inside the sinogram.
- **Rows together.**  These versions read the three detector rows of one channel before they go to the next channel.
  The other versions read the three channels of one row first.
- **C++.**  These are the C++ kernels of `time_back_kernels.md`.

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
  and 512 slices, and it uses no masks.  The branch uses these blocks in the nightly case.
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
- **The gain is smaller on the H100, because the kernel of commit 80f6144 spends less of its time on the memory
  there.**  The new kernel needs about a quarter fewer instructions, and it takes about a quarter less time.

For other numbers of slices, other blocks are the best.  `time_block_sizes.md` describes these tests.

## Versions of the forward kernel

**Triton compiles an atomic addition to a loop for the MI210.**  Several programs add to the same detector value at the
same time, so forward projection needs atomic additions.  The loop reads the value and adds to it.  It writes the sum if
no other program has changed the value since the read.  Otherwise, it starts again.  The MI210 also has an instruction
that adds in one step.  Triton does not use it, because it gives wrong results in one kind of memory.  This kind is
memory that the GPU and the CPU can use at the same time.  PyTorch stores its tensors in HIP's normal GPU memory, which
is not of this kind.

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

**With assembly code, every thread adds its value, even if several threads hold the same value.**  The sum is then too
large.  This happens in a program with more threads than values.  mbirtorch had such programs for detectors with few
rows, and our first test (job 48443702) failed for this reason.  mbirtorch compares each kernel with its torch code
before the first use, and this check found the error.  In commit bf8740e, each program on the MI210 therefore computes
128 rows.  Commit d18f4a7 has a better solution, which the section "Detectors with few rows" describes.

**In ordinary parallel beam, the instruction saves no time.**  The forward kernel sorts the pixels by channel, so it
needed only a few atomic additions.  With commit bf8740e, the forward kernel took 4.81 s for one iteration with 128
subsets, and before this commit it took 4.52 s.  In the nightly's VCD test, both versions took about the same time.
Commit 83730f1 therefore removes the instruction from this kernel.  Since commit 04f6ff8, ordinary parallel beam has
another forward kernel, which needs no atomic additions (`time_parallel_kernels.md`).

## The C++ kernels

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

This table compares reconstructions with these kernels to commit 83730f1 in the same jobs.  The times are in seconds.

| Test | Today | Commit 83730f1 | Relative to today | C++ kernels | Relative to today | Relative to commit 83730f1 |
|---|---|---|---|---|---|---|
| One iteration with 128 subsets | 56.9 | 24.5 | 43% | 16.9 | 30% | 69% |
| The nightly's VCD test, with weights | 263.1 | 90.8 | 35% | 57.9 | 22% | 64% |
| The nightly's VCD test, without weights | 263.1 | 89.2 | 34% | 56.4 | 21% | 63% |

**Commit 05c5302 is closer to the C++ kernels.**  The nightly's VCD test takes 78.0 s with it, and the C++ kernels take
74% of this time.  In one iteration with 128 subsets, they take 81%.  These times come from different jobs, so the
percentages are uncertain by a few percent.

**The C++ kernels cannot compute the diagonal of the Hessian.**  The Triton kernel of the branch computes it in these
tests.  The VCD test back projects all pixels 5 times.  One of these back projections computes the diagonal.

**The volumes of the VCD test differ by up to 2.2e-3 of the largest value, and rounding can explain this.**  The volumes
of the Triton versions differ much less, because their back projections are identical.  The back projections of the C++
kernels differ by up to 2.4e-6, and their forward projections differ by up to 2.4e-5.  VCD enlarges the differences of
the back projections much more.  The script `growth_of_rounding.py` shows this for a small case on the CPU with a random
sinogram, as in the nightly.  Random changes of 2.4e-6 in all back projections change the volume by 6.3e-3.  Random
changes of 1.8e-5 in all forward projections change it by only 1.9e-4.

## More than 16 million pixel columns

**On an AMD GPU, the versions of the branch up to commit 862ba8c computed wrong forward projections of very large
volumes.**  In cone beam, the error occurred with 16.8 million or more pixel columns in one projection.  In multi-axis
parallel beam, it occurred with 33.5 million or more.  Almost all values of the projection were then zero, and no error
message appeared.

**The kernels started too many threads in one dimension.**  HIP is the library that starts kernels on AMD GPUs.  It
supports fewer than 2^32 threads in one dimension of a launch.  Forward change 4 of `changes.md` puts the programs for
4 views into the same dimension.  The kernels therefore reached this number with a quarter of the pixel columns that
today's version can project.

**A reconstruction needs a very large detector for so many pixel columns.**  At the default voxel size, a volume has
16.8 million pixel columns if the detector has about 4,600 channels.  A reconstruction on one GPU then projects all of
them at once when it starts.  On several GPUs, one projection has at most 32,768 pixel columns, so the error could not
occur.

**Commit 0d70128 corrects the error.**  For so many pixel columns, it puts only one view into this dimension, as today's
version does.  The table shows projections of a sinogram with few rows and views.  The difference is relative to the
largest value of today's projection.

| Geometry | Pixel columns | Difference of commit 862ba8c | Difference of the last version | Kernel time of the last version, relative to today |
|---|---|---|---|---|
| Cone beam | 16.9 million | 0.97 | 7.2e-7 | 73% |
| Multi-axis parallel beam | 33.8 million | 1.0 | 8.5e-7 | 68% |

On an H100, commit 862ba8c computed the same projection correctly (job 21559594).

**Today's version probably has the same error with 4 times as many pixel columns.**  In cone beam, its limit is 67
million.  We derived this number from the code and did not test it.

## A crash with ROCm's profiler library

**On the MI210, some of our timing tests crashed at first.**  These tests projected 128 subsets in ordinary parallel
beam with new kernels.  The errors were in host memory, and they differed from run to run.  The script
`find_crash_on_amd.py` repeats the parts of a projection and changes one thing at a time.  Its tests show that the crash
needs three things:

- PyTorch has loaded ROCm's profiler library.  It does this in every process, even if no profiler runs.
- The process records CUDA events.  Our tests use them to measure the time of each kernel.
- The process starts other work while a kernel still runs.

The new kernels are not the cause.  The back kernel of commit 83730f1 crashed in the same way.

**The environment variable `ROCPROFILER_REGISTER_ENABLED=0` prevents the crash.**  PyTorch then does not load this
library.  From job 48449214 on, our jobs on the MI210 set this variable, except for the two jobs named below.  The
sorting of the pixel columns is also faster without the library, so the times of these jobs can be slightly shorter than
those of earlier jobs.  Users do not set this variable, and we did not measure its effect on a whole reconstruction.

**mbirtorch itself did not crash.**  It records such events when a reconstruction runs on several GPUs.  We therefore
ran mbirtorch's tests and the nightly's VCD test on two MI210s with the library (jobs 48449216 and 48449598), and all of
them finished.  The errors differed from run to run, so these two jobs do not prove that a crash is impossible.  If a
user reports such a crash, we recommend trying the variable first.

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
for geometry in parallel cone multiaxis_parallel; do
    e=new_kernels_$geometry
    sbatch --time=04:00:00 $S tests:new_kernels $e ${e}_projections ${e}_16_rows ${e}_512_views ${e}_200_views
done
sbatch --gres=gpu:2 --cpus-per-task=20 $S tests:new_kernels new_kernels_cone_on_two_gpus \
    new_kernels_multiaxis_parallel_on_two_gpus new_kernels_parallel_on_two_gpus
sbatch $S smaller_programs_cone_16_rows smaller_programs_cone_32_rows smaller_programs_cone_64_rows \
    smaller_programs_multiaxis_parallel_16_rows smaller_programs_multiaxis_parallel_32_rows \
    smaller_programs_multiaxis_parallel_64_rows
sbatch --gres=gpu:2 --cpus-per-task=20 $S tests:last_kernels last_kernels_1008_rows last_kernels_128_rows \
    last_kernels_64_rows last_kernels_32_rows last_kernels_16_rows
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

These jobs ran the tests:

| Job | GPU | Content |
|---|---|---|
| 48440038 | MI210 | mbirtorch's test suite with the first two versions |
| 48440039 | MI210 | Single projections of the first two versions |
| 48440040 | MI210 | Reconstructions of the first two versions in cone beam |
| 48441295 | MI210 | Versions of the back kernel |
| 48442189 | MI210 | Versions that read the rows of one channel together |
| 48441623 | MI210 | The forward kernel with the GPU's own add instruction |
| 48443968, 48444212 | MI210 | The forward kernel with the same instruction as assembly code |
| 48441296 | MI210 | The C++ kernels with the settings for an H100 |
| 48444638 | MI210 | The C++ kernels with other settings |
| 48442997 | MI210 | Reconstructions with test versions of both changes and with the C++ kernels |
| 48444696 | MI210 | mbirtorch's test suite and ordinary parallel beam with commit bf8740e |
| 48445457 | MI210 | mbirtorch's test suite with commit 83730f1, and reconstructions of the first three versions in cone beam |
| 48445459 | MI210 | Reconstructions of the first three versions in both parallel beam geometries |
| 48445458 | MI210 | Reconstructions with commit 83730f1 and with the fastest C++ kernels |
| 48449216 | two MI210s | mbirtorch's test suite with commit 83730f1 |
| 48449598 | two MI210s | The nightly's VCD test in cone beam and ordinary parallel beam with commit 83730f1 |
| 48467506 | MI210 | mbirtorch's test suite with commit 05c5302, and ordinary parallel beam at several sizes |
| 48467507 | two MI210s | mbirtorch's test suite and the nightly's VCD test in all geometries, with commit 05c5302 |
| 48467508 | MI210 | Cone beam at several sizes with commit 05c5302 |
| 48467509 | MI210 | Multi-axis parallel beam at several sizes with commit 05c5302 |
| 48470446 | MI210 | Cone beam and multi-axis parallel beam with 16, 32, and 64 detector rows, with commit d18f4a7 |
| 48471178 | two MI210s | mbirtorch's test suite with commit 862ba8c, and ordinary parallel beam with 16 to 1008 detector rows |
| 48481026 | MI210 | Forward projections of 16.9 and 33.8 million pixel columns with commit 862ba8c |
| 21461076 | H100 | Versions of the back kernel |

`time_final_version.md` lists the jobs with commit 6310a78, and `time_block_sizes.md` lists the jobs that compare the
sizes of the programs.

The files are in `results/`.  Each file name starts with the GPU and the number of the job.
