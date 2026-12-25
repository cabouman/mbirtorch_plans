# Faster cone beam back projection: plan

Status: ACTIVE
Updated: 2026-12-25
Code: mbirtorch branch claude/project-thread-nmq2cq (on main ae82c8f, not merged); test kernels in experiments/
Next step: run the test of the forward kernels on one H100 (Section 7, step 4).

## 1. Summary

Cone beam back projection can be 3.5 times as fast on an H100.  For the largest cone beam case of the nightly
performance test, today's kernel takes 4.50 s.  A test kernel in CUDA C++ takes 1.27 s, and a test kernel that stays in
Triton takes 2.87 s.  All three need the same GPU memory, and their results agree to within float32 rounding.

The number of machine instructions limits today's kernel.  It executes 130 instructions for each voxel and view, and
only a quarter of them are additions and multiplications.  Many of the others compute memory indices.

A small change to today's Triton kernel removes 41% of the instructions.  Section 5 describes the change, and a branch
of mbirtorch holds it.  With this change, back projection takes 2.86 s instead of 4.50 s, and the results and the peak
memory stay the same.  The nightly's VCD test takes 37.1 s instead of 44.9 s.

The next step is to test the forward kernel in the same way.  The decision about CUDA C++ can wait for that test.

## 2. The kernels

- **Today's kernel** is written in Triton.  It reads 9 detector values for each voxel and view: 3 channels times 3 rows.
  On average, 3.7 of them have a nonzero weight.
- **The short-formula kernel** is today's kernel with shorter formulas for the memory indices and the footprint
  weights.  It reads the same 9 detector values.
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

**The peak GPU memory does not change.**  It is 8,593 MB for all pixels at once.

**The gain is smaller for VCD subsets.**  With 128 subsets, mbirtorch spends 1.4 s outside the kernel, and this time is
the same for every kernel.  With all pixels at once, it spends 0.1 s.  During this time, mbirtorch prepares the input of
the kernel.  It repeats two tasks for each subset:

- **mbirtorch copies the sinogram into another order.**  This is a copy from GPU memory to GPU memory.  It is not a
  forward projection, and the test contains none.  In the sinogram, neighboring channels are adjacent in memory.  The
  back kernel needs neighboring rows to be adjacent, because each pixel column reads many rows of only a few channels.
  Each subset uses all 1024 views, so each subset copies the whole sinogram, which has 4.1 GB.
- **mbirtorch computes the geometry arrays.**  These arrays describe where each pixel column projects on the detector in
  each view.  Each subset has different pixel columns, so it needs different arrays.

A second run measured the two tasks separately (`experiments/time_changed_kernel.md`).  The 128 copies take 1.05 s, and
the geometry arrays take 0.35 s.

In a reconstruction, the update of each subset changes the error sinogram.  The copy from the previous subset is then
out of date, so each subset needs a new copy.

## 4. Effect on a reconstruction

We measured the effect with the nightly's VCD test of the same case.  This test runs three iterations.  It contains five
back projections: one for the initial image, one for the Hessian diagonal, and one for each iteration.  The table
compares today's kernel with the change of Section 5.

| Part of the test | Today | With the change |
|---|---|---|
| Back projection | 23.6 s | 15.8 s |
| Forward projection | 18.9 s | 18.9 s |
| Everything else | 2.4 s | 2.3 s |
| Total | 44.9 s | 37.1 s |

With the change, forward projection takes half of the time.  With the shared-memory kernel, we estimate a total of 29 s.
We have not run the test with that kernel.

A longer reconstruction saves a smaller share, because most of its iterations use 128 subsets.  The two projections of
one such iteration take 11.3 s today, and the change saves 1.4 s of this time.

## 5. Change to today's kernel

The change shortens the computation of memory indices.  Each voxel still reads the same 9 detector values and uses the
same weights.

For each voxel and view, the kernel computes the detector row to which the center of the voxel projects.  The nearest
integer row is called the center row.  The kernel reads the center row and the row on each side of it, in 3 channels.
Three changes shorten this part.  The code below shows them one after another.  Lines with a minus sign are removed, and
lines with a plus sign are new.  Three dots stand for lines that do not change.

### Change 1: zeros outside the detector rows

Today, the kernel tests for each of the 3 rows whether the row is on the detector.  It also limits each row index to the
detector, so that the read is valid.

After the change, the sinogram copy of Section 3 has 3 rows of zeros before the first detector row and after the last
one.  A voxel that projects outside the detector reads these zeros, so the kernel needs no test.  In the code,
`row_stride` is the number of rows in the copy, including the zeros.

```diff
-            w_row = tl.where((m_tap_i >= 0) & (m_tap_i < num_rows), w_row, 0.0)
             ...
-            m_row = tl.minimum(tl.maximum(m_tap_i, 0), num_rows - 1)
+            m_row = m_tap_i + ROW_MARGIN
             ...
-                chan_ptr = sino_view_ptr + n_chan.to(tl.int64) * num_rows
+                chan_ptr = sino_view_ptr + n_chan.to(tl.int64) * row_stride
```

The function that launches the kernel makes the copy:

```diff
-    sino_t = sino_batch.permute(0, 2, 1).contiguous()
+    row_margin = _row_margin(det_row_radius)
+    sino_t = _channels_first_copy(sino_batch, row_margin)
```

The new function `_row_margin` returns the number of rows of zeros at each end, which is 3 for a footprint of 3 rows.
The new function `_channels_first_copy` makes the copy with these rows.

### Change 2: one index for the 3 rows

Today, the kernel computes an integer index for each of the 3 rows and a memory address for each of the 9 reads.

After the change, the kernel computes only the index of the center row.  The 3 rows are adjacent in memory, so the
kernel computes 3 addresses, one for each channel.  It also computes the distance between the projected voxel center and
the center row only once.

```diff
+        m_dist = m - m_center
+        center_row = m_center.to(tl.int32)
         ...
-        for tr in _tap_range(0, 2 * DET_ROW_RADIUS + 1):
-            m_tap = m_center + (tr - DET_ROW_RADIUS)
-            m_tap_i = m_tap.to(tl.int32)
-            w_row = tl.maximum((w_p_r[:, None] + 1.0) / 2.0 - _tl_abs(m - m_tap), 0.0)
+        for tr in _tap_range(-DET_ROW_RADIUS, DET_ROW_RADIUS + 1):
+            w_row = tl.maximum((w_p_r[:, None] + 1.0) / 2.0 - _tl_abs(m_dist - tr), 0.0)
             ...
-            m_row = m_tap_i + ROW_MARGIN
             ...
-                vals = tl.load(chan_ptr[:, None] + m_row, mask=tile_mask, other=0.0)
+                vals = tl.load((chan_ptr[:, None] + center_row) + (ROW_MARGIN + tr), mask=tile_mask, other=0.0)
```

### Change 3: 32-bit indices for the views

Today, the kernel computes the position of each view in the arrays with 64-bit integers, which need more instructions.

After the change, it uses 32-bit integers.  They are large enough, because mbirtorch limits the arrays of one batch of
views to 2 GiB.  A limit above 8 GiB would need 64-bit integers again.

One 64-bit integer stays, and the code below does not show it.  The kernel uses it for the position of each voxel in the
output.  The output can hold the whole volume, and a volume of about 1400 x 1400 x 1400 voxels has more values than a
32-bit integer can count.  The kernel computes this position once for each batch of views, so it costs almost no time.

```diff
-        pix_base = v.to(tl.int64) * num_pixels + p_offs
+        pix_base = v * num_pixels + p_offs
         ...
-        sino_view_ptr = sino_ptr + v.to(tl.int64) * sino_view_stride
+        sino_view_ptr = sino_ptr + v * sino_view_stride
         ...
-                chan_ptr = sino_view_ptr + n_chan.to(tl.int64) * row_stride
+                chan_ptr = sino_view_ptr + n_chan * row_stride
```

### Effect on the speed

The table shows the machine instructions for each voxel and view, which we counted in the compiled kernels.  It also
shows the time of each version on one H100.  `experiments/time_changed_kernel.md` describes this test.
`experiments/predicted_times.md` lists the instructions for larger footprints and for squared weights.

| Version of the kernel | Instructions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|
| Today's kernel | 130 | 4.50 s | 5.98 s |
| With change 1 | 112 | 3.97 s | 5.52 s |
| With changes 1 and 2 | 84 | 3.12 s | 4.80 s |
| With changes 1, 2, and 3 | 77 | 2.86 s | 4.63 s |

### Files

The branch `claude/project-thread-nmq2cq` of mbirtorch holds the complete code, with one commit for each of the three
changes.  `experiments/proposed_change.patch` holds the same commits.  Two files of mbirtorch change:

- `mbirtorch/triton_cone.py` holds the kernel and the function that launches it.  The function that estimates the
  memory, `_cone_back_view_batch_cost`, also counts the rows of zeros.
- `tests/test_triton_cone.py` gets one new test.  In this test, the volume extends past the detector rows at both ends.

### What stays the same

- The results stay the same.  In the timing test, the back projections with and without the change were identical.
- The user interface and the arguments of the projection functions stay the same.
- The peak GPU memory stays nearly the same.  For 128 VCD subsets, the rows of zeros increase it from 4,480 MB to
  4,483 MB.
- The kernel still handles every footprint size and the squared weights of the Hessian diagonal.  No second version of
  the kernel is needed.
- The torch code, the forward kernel, and the kernels of the other geometries stay the same.

### Difference from the short-formula kernel

The short-formula kernel has two more changes, which we leave out.  It computes one of the 3 row weights by subtraction,
and it applies the cone angle factor once for each voxel instead of once for each row.  Together they remove another 8
instructions, but they save no time.  The short-formula kernel takes 2.87 s, and the changed kernel takes 2.86 s.  The
formulas with the subtraction also hold only for footprints of at most 3 rows.

### Checks

mbirtorch's test suite ran on one H100 with all three changes.  271 tests passed, and none failed.  The other 5 tests
need two GPUs, so they did not run.  The suite compares the kernel with the torch code for flat and curved detectors,
helical scans, thick slices, and squared weights.

The changed kernel also compiles for two AMD architectures, those of the MI250X and the MI300.

## 6. Decision about CUDA C++

Greg agreed on 2026-12-25 to start with the faster Triton kernel and then to test the forward kernel.  The decision
about CUDA C++ follows after that test.

The shared-memory kernel makes back projection 3.5 times as fast, and it has two costs.  First, mbirtorch would contain
kernels in a second language.  Second, it would compile them with `torch.cuda._compile_kernel`.  That function is
private, so it can change between PyTorch versions.  It also raises an error on a computer without a CUDA installation,
unless the caller sets a folder for the CUDA headers.

The forward projection of this case takes 4.81 s.  With the faster back projection, it takes half of the time of the
nightly's VCD test (Section 4).  A second language is easier to justify if it makes both projections faster.

The changed Triton kernel remains useful if mbirtorch adopts the shared-memory kernel later, because some computers may
not be able to compile CUDA C++.

## 7. Steps

1. Time the back kernels on one H100.  Done on 2026-12-25.
2. Review the proposed change to today's kernel (Section 5).  Greg approved it on 2026-12-25.
3. Put the change on a branch of mbirtorch.  Run the GPU tests on one H100, and time the kernel after each of the three
   changes.  Done on 2026-12-25.  The 5 tests that need two GPUs still have to run.
4. Test the forward kernel in the same way, with fewer index computations in Triton and with shared memory in CUDA C++.
   Today's forward kernel has four 64-bit integers.  Three of them belong to one batch of views, so they could become
   32-bit integers.  The fourth belongs to the voxels of the whole volume, so it has to stay.
   `experiments/time_forward_kernels.md` describes the test kernels.
5. Decide about CUDA C++ (Section 6).
6. Consider how VCD could avoid copies of the sinogram.  With 128 subsets, the copies for back projection take 1.05 s of
   each iteration.  Forward projection spends another 1.28 s outside its kernel and the geometry arrays.  In this time,
   it fills its output with zeros and copies the output into the usual order.  VCD could store the error sinogram with
   neighboring rows adjacent, which is the order of both kernels.  Both copies would then go away.
7. Repeat the timing on an AMD GPU, for example an MI210 of Purdue's Negishi cluster.  This step needs access to
   Negishi.

The back kernel for multi-axis parallel beam computes its indices in the same way as today's cone beam kernel.  It could
get the same change later.

## 8. Limits of the results

- The test covers one scan size, one GPU model, and one GPU at a time.
- The test kernels do not compute squared weights.
- The shared-memory kernel has not run on an AMD GPU.  It only compiles for AMD.
