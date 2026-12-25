# Faster cone beam back projection: plan

Status: ACTIVE
Updated: 2026-12-25
Code: mbirtorch main ae82c8f (0.2.1), unchanged; the test kernels are in experiments/ of this folder
Next step: Greg and Charlie choose which kernel goes into mbirtorch (Section 5).

## 1. Summary

Cone beam back projection can be 3.5 times as fast on an H100.  For the largest cone beam case of the nightly
performance test, today's kernel takes 4.50 s.  A test kernel in CUDA C++ takes 1.27 s, and a test kernel that stays in
Triton takes 2.87 s.  All three need the same GPU memory, and their results agree to within float32 rounding.

The number of machine instructions limits today's kernel.  It executes 130 instructions for each voxel and view, and
only a quarter of them are additions and multiplications.  The two faster kernels execute 34 and 68.

We recommend putting the faster Triton kernel into mbirtorch first, because it is a small change.  The decision about
CUDA C++ can wait until the forward kernel has been tested in the same way.

## 2. The kernels

- **Today's kernel** is written in Triton.  It reads 9 detector values for each voxel and view: 3 channels times 3 rows.
  On average, 3.7 of them have a nonzero weight.
- **The short-formula kernel** is today's kernel with shorter formulas for the footprint weights.  It reads the same 9
  detector values.
- **The buffer kernel** handles each view in two passes.  Pass 1 adds the detector channels once for each detector
  row, and it stores the row values in a buffer in GPU memory.  Pass 2 computes each voxel from 3 row values.  This
  kernel is also written in Triton.
- **The shared-memory kernel** has the same two passes, but it stores the row values in shared memory.  Shared
  memory is a small, fast memory on the GPU chip.  Triton gives no direct access to it, so this kernel is written in
  CUDA C++.  The same source compiles as HIP for AMD GPUs.

Support for AMD GPUs matters because the collaborators at ORNL mostly have them.  Triton supports NVIDIA and AMD GPUs.

## 3. Results

Each time is the shortest of five projections on one H100 (2026-12-25).  The case has 1024 views, a detector with 1008
rows and 992 channels, and a volume of 992 x 992 x 1008 voxels.  `experiments/time_back_kernels.md` describes the test.

| Kernel | Instructions for each voxel and view | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|
| Today's kernel | 130 | 4.50 s | 5.96 s |
| Short-formula kernel | 68 | 2.87 s | 4.62 s |
| Buffer kernel | 81 | 3.45 s | 5.35 s |
| Shared-memory kernel, blocks of 16 columns and 64 slices | 41 | 1.43 s | 3.10 s |
| Shared-memory kernel, blocks of 8 columns and 128 slices | 34 | 1.27 s | 2.84 s |
| Shared-memory kernel, blocks of 8 columns and 256 slices | 31 | 1.28 s | 2.87 s |

**Instructions are the main limit.**  The short-formula kernel shows this, because it has fewer instructions and the
same detector reads.  It has 47% fewer instructions, and the kernel takes 37% less time.  With all pixels at once,
every kernel ran at 59% to 74% of the H100's maximum instruction rate.

**The buffer kernel has no advantage.**  It is slower than the short-formula kernel in both tests, and it needs the
extra buffer.

**The gain is smaller for VCD subsets.**  mbirtorch spends 1.4 s outside the kernel in this test, with every kernel.
With all pixels at once, it spends 0.1 s.  This time includes the geometry arrays and a copy of the sinogram, which
mbirtorch makes again for each subset.  The test does not measure the two parts separately.

**The peak GPU memory does not change.**  It is 8,593 MB for all pixels at once.

## 4. Effect on a reconstruction

We estimate the effect from the nightly's VCD test of the same case, which takes 45.0 s on one H100.  This test runs
three iterations and contains five back projections: one for the initial image, one for the Hessian diagonal, and one
for each iteration.  If each back projection saves as much time as in Section 3, the test takes about 37 s with the
short-formula kernel and about 29 s with the shared-memory kernel.  We have not run this test with the new kernels.

## 5. Choice for Greg and Charlie

There are two candidates:
1. **The short-formula kernel.**  It replaces formulas in one Triton kernel.  It makes back projection 1.6 times as
   fast.
2. **The shared-memory kernel.**  It makes back projection 3.5 times as fast, and it has two costs.  First, mbirtorch
   would contain kernels in a second language.  Second, it would compile them with `torch.cuda._compile_kernel`.  That
   function is private, so it can change between PyTorch versions.  It also raises an error on a computer without a
   CUDA installation, unless the caller sets a folder for the CUDA headers.

We recommend starting with the short-formula kernel.  It remains useful if mbirtorch adopts the shared-memory kernel
later, because some computers may not be able to compile CUDA C++.

We also recommend testing the forward kernel before the decision about CUDA C++.  The forward projection of this case
takes 4.81 s.  After a faster back projection, it would take most of the time of a reconstruction.  A second language
is easier to justify if it makes both projections faster.

## 6. Steps

1. Time the back kernels on one H100.  Done on 2026-12-25.
2. Choose a kernel (Section 5).
3. Implement the chosen kernel in mbirtorch with tests.  It must also compute the squared weights of the Hessian
   diagonal.  Footprints of more than 3 channels or 3 rows would keep today's kernel.
4. Test the forward kernel in the same way, with shorter formulas in Triton and with shared memory in CUDA C++.
5. Measure the parts of the 1.4 s that mbirtorch spends outside the kernel for VCD subsets.
6. Repeat the timing on an AMD GPU, for example an MI210 of Purdue's Negishi cluster.  This step needs access to
   Negishi.

## 7. Limits of the results

- The test covers one scan size, one GPU model, and one GPU at a time.
- The test kernels do not compute squared weights.
- The shared-memory kernel has not run on an AMD GPU.  It only compiles for AMD.
