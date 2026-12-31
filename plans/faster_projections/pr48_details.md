# Details for mbirtorch PR 48: faster projections, and no compilation for new parameter values

This page has the measurements and limits behind the short text of [PR 48](https://github.com/cabouman/mbirtorch/pull/48). The commit is a144ced of `greg_dev`.

The pull request makes reconstructions faster on GPUs, on CPUs, and on Macs. It has three main changes:

1. **The projections are faster on NVIDIA and AMD GPUs.** The test is a cone beam reconstruction of the largest nightly size. It takes 55% (nearly 2x speed-up) of the time of 0.2.1 on one H100, and 30% (over 3x speed-up) on one AMD MI210.
2. **New parameter values no longer cause a compilation.** In our tests on an H100, this saves 10 to 21 seconds for each new scan. On a Mac's GPU (MPS), this change also makes the projections faster. A reconstruction with 200 views takes 51% of the time in cone beam and 91% in parallel beam. For a new scan, it takes 27% and 20%, because torch compiles nothing.
3. **The parallel beam back projection is faster on a CPU.** On a Mac's CPU, it takes 17% to 51% of the time of 0.2.1.

The arguments of `recon`, `prox_map`, and the denoiser stay the same.

**The results change only by rounding.** We compared both versions in two ways: single projections of random values with 40 geometry settings, and whole reconstructions of random and of measured data. The section "Agreement with 0.2.1" lists the tests and the largest differences.

All percentages in this text are times relative to 0.2.1, so 50% means half the time.

## 1. Faster projections on GPUs

**The reconstruction loop no longer copies the sinogram for each projection.** The GPU kernels need a sinogram in the order (views, channels, rows). The rest of mbirtorch uses the order (views, rows, channels). In 0.2.1, every projection copies the sinogram from one order into the other. Now the loop keeps its sinograms in the order of the kernels.

**In cone beam and multi-axis parallel beam, the new order can need more GPU memory than the copies.** It adds rows of zeros to each sinogram of the loop, and these rows stay in memory during the whole reconstruction. A copy holds only one batch of at most 128 views, and mbirtorch frees it after the projection. The estimated peak memory of a cone beam reconstruction therefore rises by up to 3% with 1008 detector rows, and by up to 14% with 128 rows. In parallel beam, it does not rise.

For this reason, the loop keeps the usual order, with copies, in two cases:

- The sinograms in the new order do not fit in the free GPU memory, but the reconstruction with copies does.
- The rows of zeros would add more than 25% to the detector rows. In cone beam with the default voxel size, this is always the case with fewer than 77 rows, and never with 128 rows or more.

**The six Triton kernels do less work for the same result.** They compute fewer memory indices, and they need less time to read and write the GPU memory.

The table shows the reconstruction test of the nightly at its largest size. The test has 3 iterations, and the sinogram has 1024 views, 1008 rows, and 992 channels. The cone and parallel beam times on H100s come from the nightly. For this PR, they are from the run of the final code. For 0.2.1, they are averages of three runs. The other times come from separate runs of the faster projections alone.

| Geometry | GPUs | 0.2.1 | This PR | Relative to 0.2.1 |
|---|---|---|---|---|
| Cone beam | 1 H100 | 45.0 s | 24.9 s | 55% |
| Cone beam | 2 H100s | 24.0 s | 13.7 s | 57% |
| Cone beam | 4 H100s | 14.4 s | 9.2 s | 64% |
| Multi-axis parallel beam | 1 H100 | 43.4 s | 23.0 s | 53% |
| Multi-axis parallel beam | 2 H100s | 23.3 s | 12.5 s | 54% |
| Parallel beam | 1 H100 | 14.9 s | 9.9 s | 67% |
| Parallel beam | 2 H100s | 8.3 s | 5.4 s | 65% |
| Parallel beam | 4 H100s | 5.7 s | 4.9 s | 87% |
| Cone beam | 1 MI210 | 261 s | 78.0 s | 30% |
| Multi-axis parallel beam | 1 MI210 | 221 s | 75.3 s | 34% |
| Parallel beam | 1 MI210 | 59.2 s | 37.9 s | 64% |

**Two measured scans gain about as much.** The cone beam scan has 1050 views, 1024 rows, and 1024 channels. With 15 iterations on one H100, it takes 131 s instead of 220 s (60%). The parallel beam scan has 1313 views, 540 rows, and 1280 channels. It takes 85 s instead of 150 s (57%).

**Some reconstructions gain little or nothing:**

- With at most 64 detector rows on an H100, 15 iterations take 96% to 106%.
- At the smallest sizes of the nightly, the test takes up to 7% longer. The difference is at most 26 ms.
- With four H100s, parallel beam is hardly faster than with two. We do not know the reason.

## 2. No compilation for new parameter values

**In 0.2.1, almost every new scan makes torch compile functions again.** The prior parameter `sigma_x` depends on the data, and torch compiled its value into the code as a constant. The values of `sigma_x`, `sigma_y`, `sigma_prox`, and the geometry now reach the compiled functions as tensors, so a new value causes no compilation.

**A new random choice of the pixel subsets could also cause a compilation.** The loop uses lists of neighboring pixels, and their length depended on this choice. The length is now the same for every choice.

The table shows the second of two scans in one process on an H100. The second scan has new data and a new geometry. These times come from this change alone, without the faster kernels of Section 1.

| Case | Iterations | 0.2.1 | With this change | Relative to 0.2.1 |
|---|---|---|---|---|
| Cone beam, 512 x 512 x 512 | 10 | 31.3 s | 14.2 s | 46% |
| Cone beam, 992 x 992 x 1008 | 3 | 66.8 s | 45.9 s | 69% |
| Denoiser, 512 x 512 x 512 | 10 | 10.6 s | 0.95 s | 9% |

**The geometry values matter only where torch compiles the projections.** On an NVIDIA or AMD GPU, torch compiles only the projections of translation CT, because the other geometries have Triton kernels. On a CPU and on a Mac, torch compiles almost all projections. We timed a small parallel beam reconstruction with a new detector offset and a new pixel size on the CPU of an M3 Max. It takes 13%, which includes the change of Section 3.

**On a Mac's GPU (MPS), reconstructions are faster even without a new compilation.** The projections with the values as tensors are faster there. We did not study the reason on MPS. The table shows reconstructions with 3 iterations and the denoiser with 10 iterations on an M3 Max. The reconstructions have 200 views, 208 rows, and 160 channels, and the denoiser has a volume of this size. A new scan has a new detector offset, and in parallel beam also a new pixel size. For the denoiser, it has a new noise level.

| Case on MPS | 0.2.1 | This PR | Relative to 0.2.1 |
|---|---|---|---|
| Cone beam, same scan again | 7.36 s | 3.76 s | 51% |
| Cone beam, new scan | 13.98 s | 3.78 s | 27% |
| Parallel beam, same scan again | 1.77 s | 1.61 s | 91% |
| Parallel beam, new scan | 7.96 s | 1.61 s | 20% |
| Denoiser, same scan again | 0.125 s | 0.122 s | 97% |
| Denoiser, new scan | 1.50 s | 0.12 s | 8% |

Single projections of this size take 36% to 77% of the time of 0.2.1. In translation CT, the forward projection takes the same time as before, and the back projection takes 58%. Projections of 5 detector rows can take up to 44% longer, but the difference is at most 1 ms.

**On a Mac's CPU, cone beam also gains without a new compilation.** In the CPU nightly, a cone beam reconstruction takes 43% to 57% of the time of 0.2.1, and the process needs 42% to 50% of the memory. With the values as tensors, torch generates code that stores fewer temporary arrays.

**Torch still compiles in these cases:**

- An array has a new size. Examples are a new volume size, a new number of views, and a new number of detector rows.
- A voxel covers a new number of detector rows or channels, because the voxel size or the detector pixel size has changed.
- A process uses weights or `prox_map` for the first time.
- The parameter `p`, `q`, or `T` has a new value. For the denoiser, this also holds for `max_alpha`.
- In translation CT, a distance, an offset, or a pixel size has a new value. The forward projection still gets these values as constants, because tensors doubled its peak memory.

## 3. Faster parallel beam back projection on a CPU

On a CPU, the parallel beam back projection now uses the function `embedding_bag` of torch. This function computes weighted sums of rows, and a back projection consists of such sums. It needs no compilation.

| Computer | Test | Relative to 0.2.1 |
|---|---|---|
| M3 Max, CPU nightly | Back projection | 17% to 51% |
| M3 Max, CPU nightly | Reconstruction | 45% to 83% |
| Linux, one CPU core | Back projection with 112 or more detector rows | 3% to 12% |
| Linux, one CPU core | Back projection with 32 detector rows | 18% to 37% |
| Linux, one CPU core | Back projection with 16 detector rows | 35% to 87% |

**Detectors with fewer than 16 rows still use the function that torch compiles**, because `embedding_bag` is slower for them. We measured this limit only on a Linux computer. The compiled function now gets the geometry values as tensors (Section 2). With 1 to 12 rows, it takes 53% to 172% of the time of 0.2.1, and the pixel size decides whether it is faster or slower.

**A model with `compile_mode='off'` also uses the earlier function**, because `embedding_bag` does not support second derivatives.

**The new function needs more temporary memory.** One batch of views needs at most about 256 MiB.

## Smaller changes

- A first run on a Mac no longer prints the warning "float64 cast requested". The warning was harmless.
- A reconstruction without weights needs 3.1 to 3.5 GB less memory on one GPU at the largest nightly size. It now releases an array of ones before the iterations.
- mbirtorch compares each GPU kernel with its torch code at the first use. This check now also covers the code for large scans, and it takes no measurable additional time.

## Agreement with 0.2.1

We tested whether the two versions agree with random values, with the nightly's test, and with two measured scans.

**Single projections of random values agree in 40 geometry settings.** We projected random voxel values and random sinograms with both versions, for half of the pixels in random order. Most settings change one part of the geometry: the detector offsets, the detector pixel sizes, the voxel sizes and shapes, the slice offset, the number of rows, the cone angle, the elevation, a curved detector, or a helical scan. In each geometry, one setting changes everything at once. The table shows the largest difference in all settings, relative to the largest value of 0.2.1.

| Compared code | Geometries | Forward | Back | Back with squared weights |
|---|---|---|---|---|
| GPU kernels on an H100 | All except translation CT | 2.4e-5 | 7.7e-8 | 3.6e-8 |
| GPU kernels on an MI210 | All except translation CT | 3.9e-5 | 1.1e-7 | 8.5e-8 |
| Torch functions on an H100 | All four | 1.3e-4 | 1.4e-4 | 1.9e-4 |
| Torch functions on an MI210 | All four | 1.2e-4 | 7.3e-5 | 1.3e-4 |
| Torch functions on a Mac's GPU (MPS) | All four | 2.3e-5 | 3.1e-5 | 2.8e-5 |
| Torch functions on a CPU | All four | 2.0e-6 | 5.1e-6 | 7.8e-6 |

The kernels ran 30 of the settings. Translation CT has no kernels, and one extreme cone beam setting takes many minutes to compile. For this setting, Triton needs less time for this PR than for 0.2.1. On the MI210, this setting also has no result for the torch functions, because 0.2.1 did not finish it within 4 minutes.

**These differences are rounding errors.** On a CPU, we compared both versions with the same projections in double precision. The largest differences from double precision are 1.7e-4 for this PR and 2.0e-4 for 0.2.1. They leave out one voxel of 3.9 million, where both versions have the same value and the same larger error. The rounding errors grow with the size of the scan. The H100 and the MI210 ran the largest scan (32 x 400 x 160), and the run on the CPU in the table used the smallest one (8 x 24 x 32).

In every setting, the forward and back projections are as close to adjoint as in 0.2.1.

**Whole reconstructions differ from 0.2.1 by 1.3 to 5 times as much as two runs of 0.2.1 differ from each other.** Such runs differ because a GPU adds numbers in a varying order.

| Reconstruction on one H100 | Measure of the difference | 0.2.1 and this PR | Two runs of 0.2.1 |
|---|---|---|---|
| Nightly's test at its largest size, random sinogram, three geometries | Largest difference, relative to the largest value | 9.0e-5 | 1.8e-5 |
| Measured cone beam scan, 1050 x 1024 x 1024, 15 iterations | Root mean square, relative | 7.0e-5 | 5.4e-5 |
| Measured parallel beam scan, 1313 x 540 x 1280, 15 iterations | Root mean square, relative | 5.8e-6 | 1.3e-6 |

In the first row, 9.0e-5 is the difference with Triton 3.9. With Triton 3.8, it is 3.9e-5.

**The nightly's results on H100s also agree.** For the final code and 0.2.1, the sums, means, and norms of all projections and reconstructions agree within 1e-5. The GPU tests also compare each kernel with its torch function for random values.

**One nightly test cannot show small errors.** In multi-axis parallel beam with 16 detector rows, two runs of 0.2.1 differ by up to 16% of the largest value, because the sinogram is random. Single projections of this size agree within 8.3e-7.

## What users may notice

- **Results change by rounding.** The section "Agreement with 0.2.1" gives the size of the differences.
- **The denoiser takes slightly longer on two and four GPUs.** In the nightly of the final code, it takes 1% to 2% longer. In three nightlies of earlier commits, it took 2% to 12% longer. Runs of the same code also differ by up to 7%. We do not know the cause. mbirtorch chooses several GPUs for the denoiser only if the image does not fit on one GPU.
- **The denoiser takes longer on a Mac's CPU for a small image.** For 128 x 144 x 160, two CPU nightlies took 0.67 s and 0.71 s instead of 0.63 s (7% and 12% longer). For 225 x 241 x 257, the time falls by 14% to 27%.
- **Some reconstructions need more GPU memory.** This concerns scans with at most 128 views on each GPU, and weights that are already on the GPU. In the second case, the weights are in memory twice. mbirtorch uses the additional memory only if it is free. A reconstruction that fits in memory with 0.2.1 therefore still runs.

## What developers of a geometry may notice

- A compiled projection function now receives each floating-point geometry value as a tensor with one element. A function with the attribute `_mbirtorch_float_geometry = True` still receives floats.
- The methods `sparse_forward_project`, `sparse_back_project`, and `create_vcd_subset_updater` have a new optional argument, `kernel_order`. A subclass that replaces one of these methods without this argument still works. Its reconstruction then copies the sinogram for each projection, as in 0.2.1.
- A GPU kernel now raises an error if one array of a batch of views has more than 2^31 - 1 values. The default limit of the batch size prevents such batches.
- `_vcd_recon` may now copy `init_error_sinogram` instead of updating it in place.
- `docs/source/dev_adding_geometry.rst` describes the tensors, and it says what a GPU kernel needs for the new order.

## Tests

The final code is commit a144ced of `greg_dev`. It contains the corrections from the reviews (see below).

- On a computer without a GPU, 240 tests of the final code pass, and 137 are skipped.
- On an M3 Max, 262 tests of the final code pass in the CPU nightly of December 29, and 136 are skipped. The comparison with two runs of 0.2.1 gives no failure and one warning. It concerns the memory of a small parallel beam back projection (11% more).
- On four H100s, all 398 tests of the final code pass in the nightly of December 29.
- On four A100s of Perlmutter with torch 2.13.0, all 398 tests pass if `TORCHINDUCTOR_CACHE_DIR` names a folder on scratch (Charlie, December 30). With the default folder, the 5 tests in `tests/test_recompilation.py` fail. The home directory of a compute node does not support file locks, so torch cannot compile, and mbirtorch runs without compilation. The cause is not in this PR. In a CPU test with simulated lock errors, the same 5 tests fail, and 0.2.1 also runs without compilation and gives no message.
- On two MI210s, all 593 tests of the faster projections alone pass.
- This PR adds 44 test functions with 117 cases. They check four things: new parameter values cause no compilation, reconstructions agree with and without the copies of the sinogram, the new kernels and the CPU back projection agree with the earlier torch code, and the projections of each geometry stay adjoint with changed offsets, pitches, and voxel shapes.
- The nightly's comparison of the final code with 0.2.1 gives no failure and 28 warnings. The first nightly run of `prerelease` after the merge will therefore report about the same warnings. Of these, 21 come from rounding. The other 7 come from several GPUs, which now save less time relative to one GPU.

## Reviews and limits

- Independent Claude agents reviewed Section 1 twice, and Sections 2 and 3 once. Another agent compared all new comments and all new documentation with the existing ones.
- The reviews of Sections 2 and 3 found no wrong result for valid input. They found compilations that remained in the denoiser, and slower back projections on a CPU for few detector rows. Both are corrected.
- The commits that correct the findings have had no further review.
- On MPS, torch cannot compile some cone beam projections if a voxel covers many detector pixels, because Metal limits the number of arrays in one kernel. mbirtorch then runs them without compilation, which is slow. This is so in 0.2.1 and in this PR.
- We measured the GPU times of Section 2 before these corrections. On a CPU, the correction does not change the time of the denoiser.
- The GPU times come from the H100 and the MI210 only. The runs on the MI210 used `ROCPROFILER_REGISTER_ENABLED=0`, because a profiler library of ROCm crashed some timing scripts.
- The GPU tests ran with torch 2.14.1. The CPU nightly and the timing scripts for the Mac used torch 2.13.

## Records

- Faster projections: [`plan_and_evidence.md`](https://github.com/cabouman/mbirtorch_plans/blob/claude/project-thread-nmq2cq/plans/faster_projections/plan_and_evidence.md) and [`changes.md`](https://github.com/cabouman/mbirtorch_plans/blob/claude/project-thread-nmq2cq/plans/faster_projections/changes.md), which explains each change with its code.
- Compilation: [`time_new_scans.md`](https://github.com/cabouman/mbirtorch_plans/blob/main/plans/limit_recompilation/experiments/time_new_scans.md).
- Agreement with 0.2.1: [`compare_projectors.md`](https://github.com/cabouman/mbirtorch_plans/blob/claude/project-thread-21wsix/plans/faster_projections/experiments/compare_projectors.md) and Section 4 of `plan_and_evidence.md`.
- CPU and Mac: [`time_projections_on_mac.md`](https://github.com/cabouman/mbirtorch_plans/blob/claude/project-thread-21wsix/plans/limit_recompilation/experiments/time_projections_on_mac.md) and [`time_few_detector_rows.md`](https://github.com/cabouman/mbirtorch_plans/blob/claude/project-thread-21wsix/plans/limit_recompilation/experiments/time_few_detector_rows.md).
