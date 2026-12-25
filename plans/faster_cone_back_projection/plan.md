# Faster cone beam back projection: plan

Status: ACTIVE
Updated: 2026-12-25
Code: mbirtorch main ae82c8f (0.2.1), unchanged; the test kernels are in experiments/ of this folder
Next step: Run experiments/run_on_gautschi.sh on one H100 and compare the times with the predictions in Section 3.

## 1. Summary

The largest cone beam case of the nightly performance test takes 4.53 s for one back projection on one H100.  This
plan tests whether a kernel that does less work for each voxel can take 1 to 2.5 s.

There is room for improvement.  The projection needs 3.8 multiply-adds for each voxel and view, if the footprint
weights are given.  These would take 0.09 s at the GPU's published speed.

Today's kernel does two kinds of work that a new kernel can reduce:
- **Instructions.**  It executes 130 machine instructions for each voxel and view.  Only a quarter of them are
  additions and multiplications.
- **Detector reads.**  It reads 9 detector values for each voxel and view.  On average, 3.7 of them have a nonzero
  weight.

We do not know which of the two limits the speed.  The first step measures this.  It times today's kernel and three
test kernels on one H100.  Greg approved this step on 2026-12-25.

## 2. The kernels

- **The short-formula kernel** is today's kernel with shorter formulas for the footprint weights.  It halves the
  instructions, and it keeps the 9 detector reads.  It shows which kind of work limits today's kernel.
- **The buffer kernel** handles each view in two passes.  Pass 1 adds the detector channels once for each detector
  row, and it stores the row values in a buffer in GPU memory.  Pass 2 computes each voxel from 3 row values.
- **The shared-memory kernel** has the same two passes, but it stores the row values in shared memory.  Shared
  memory is a small, fast memory on the GPU chip.  Triton gives no direct access to it, so this kernel is written in
  CUDA C++.  The same source compiles as HIP for AMD GPUs.

The first two are Triton kernels, and Triton supports NVIDIA and AMD GPUs.  Support for AMD matters because the
collaborators at ORNL mostly have AMD GPUs.

## 3. Predictions

Each prediction is a lower limit on the time.  Two kinds of limits apply to each kernel:
- **Instructions.**  This limit is the time to execute all machine instructions at the H100's maximum rate.
- **Memory traffic.**  This limit is the time to read and write the caches and the shared memory.  It assumes that the
  L1 cache and the shared memory move one 128-byte line per clock.

The GPU can do both kinds of work at the same time, so the larger limit applies.  VCD projects scattered subsets of the
pixel columns, which share fewer detector values.  The last column gives the limit for 128 such subsets together.

| Kernel | Instructions for each voxel and view | Limit from instructions | Limit from memory traffic | Limit from memory traffic, VCD subsets |
|---|---|---|---|---|
| Today's kernel (measured: 4.53 s) | 130 | 3.1 s | 4.2 s | 5.1 s |
| Short-formula kernel | 68 | 1.7 s | 4.2 s | 5.1 s |
| Buffer kernel | 81 | 2.0 s | 2.8 s | 3.3 s |
| Shared-memory kernel, blocks of 16 columns and 64 slices | 41 | 1.0 s | 1.0 s | 1.6 s |
| Shared-memory kernel, blocks of 8 columns and 128 slices | 34 | 0.8 s | 0.9 s | 1.4 s |
| Shared-memory kernel, blocks of 8 columns and 256 slices | 31 | 0.7 s | 0.8 s | 1.4 s |

The instruction counts are reliable, because they come from machine code that was compiled for the H100.  The rate of
one line per clock is an assumption.  If the H100 can read several lines per clock, the limits from memory traffic are
too high.  `experiments/predicted_times.md` describes both calculations.

The peak GPU memory should not change.  It is 8,593 MB, and it occurs while mbirtorch computes the geometry arrays,
before the kernel starts.  The buffer kernel needs a buffer of 377 MB, which fits below this peak.

## 4. How the results decide

The short-formula kernel separates the two explanations, because it changes only the instructions.  Three outcomes
are possible:
- If instructions limit today's kernel, the short-formula kernel takes about 2.4 s.
- If detector reads limit today's kernel, the short-formula kernel takes more than 4 s.  Only a kernel with two passes
  can then be much faster.
- If the time lies between these values, both kinds of work matter.

Greg and Charlie then choose among three options, or they keep today's kernel:
1. **The short-formula kernel.**  It is the smallest change, because it replaces formulas in one Triton kernel.
2. **The buffer kernel.**  It also stays in Triton, but it needs the extra buffer.
3. **The shared-memory kernel.**  Its predicted time is the lowest, but it has two costs.  First, mbirtorch would
   contain kernels in a second language.  Second, it would compile them with `torch.cuda._compile_kernel`.  That
   function is private, so it can change between PyTorch versions.  It also raises an error on a computer without a
   CUDA installation, unless the caller sets a folder for the CUDA headers.

## 5. Steps

1. Time the kernels on one H100 (`experiments/time_back_kernels.md`).  This step is approved.
2. Repeat the timing on an AMD GPU, for example an MI210 of Purdue's Negishi cluster.  This step needs access to
   Negishi.
3. Review the times with Greg and Charlie, and choose a kernel.
4. Implement the choice in mbirtorch with tests.  The new kernel must also compute the squared weights of the Hessian
   diagonal.  Footprints of more than 3 channels or 3 rows would keep today's kernel.

## 6. Limits of the first step

- It tests one scan size, one GPU model, and one GPU at a time.
- It does not measure a whole reconstruction.  VCD also needs the forward projection and the prior.
- The test kernels do not compute squared weights.
