# Faster cone beam projections: plan

Status: ACTIVE
Updated: 2026-12-25
Code: mbirtorch branch claude/project-thread-nmq2cq (on main ae82c8f, not merged); test kernels in experiments/
Next step: Greg decides about the change to today's forward kernel (Section 6).

## 1. Summary

Both cone beam projections can be more than three times as fast on an H100.  The table shows the time of one projection
for the largest cone beam case of the nightly performance test.

| Kernel | Back projection | Forward projection |
|---|---|---|
| Today's kernel | 4.50 s | 4.81 s |
| Faster kernel in Triton | 2.86 s | 2.36 s |
| Test kernel in CUDA C++ | 1.27 s | 1.28 s |

The number of machine instructions limits today's kernels.  Only a quarter of the instructions in the back kernel are
additions and multiplications.  Many of the others compute memory indices.  The faster kernels compute the same
projections with fewer instructions, and their results agree with today's results to within float32 rounding.

**The faster back kernel in Triton is ready.**  It is a small change to today's kernel, and a branch of mbirtorch holds
it.  The nightly's VCD test takes 37.1 s instead of 44.9 s with this change.

**The faster forward kernel in Triton is a test kernel.**  Section 6 proposes to change mbirtorch's forward kernel in
the same way.  We estimate that the nightly's VCD test would then take 28 to 30 s.

**CUDA C++ for both projections would be faster still.**  We estimate 15 to 18 s for the nightly's VCD test.  However,
mbirtorch would then contain kernels in a second language.  Section 7 describes this decision.

## 2. The kernels

Support for AMD GPUs matters, because the collaborators at ORNL mostly have them.  Triton supports NVIDIA and AMD GPUs.
The kernels in CUDA C++ also compile as HIP for AMD GPUs.

### Back projection

- **Today's kernel** is written in Triton.  It reads 9 detector values for each voxel and view: 3 channels times 3 rows.
  On average, 3.7 of them have a nonzero weight.
- **The short-formula kernel** is today's kernel with shorter formulas for the memory indices and the footprint
  weights.  It reads the same 9 detector values.
- **The buffer kernel** handles each view in two passes.  Pass 1 adds the detector channels once for each detector
  row, and it stores the row values in a buffer in GPU memory.  Pass 2 computes each voxel from 3 row values.  This
  kernel is also written in Triton.
- **The shared-memory kernel** has the same two passes, but it stores the row values in shared memory.  Shared
  memory is a small, fast memory on the GPU chip.  Triton gives no direct access to it, so this kernel is written in
  CUDA C++.

### Forward projection

Many pixel columns project to the same detector values.  The kernels therefore use atomic additions.  An atomic addition
is correct even if several threads add to the same value at the same time, but it is slower than a normal addition.

- **Today's kernel** is written in Triton.  For each pixel column, detector row, and view, it reads 3 voxels.  It adds
  the result to 3 detector channels with atomic additions.
- **The short-index kernel** is today's kernel with shorter formulas for the memory indices.  It skips the channels with
  zero weight.  One program computes all rows of 8 pixel columns, instead of 128 rows.  In a second version, programs of
  4 views run at about the same time.
- **The shared-memory kernel** is written in CUDA C++.  It copies the voxels of 4 pixel columns into shared memory and
  computes the rows from there.  Each thread keeps the sums of 3 channels.  It adds a sum to the sinogram only when the
  next pixel column needs another channel.  In a second version, the pixels of each view are first sorted by channel.

## 3. Results

Each time is the shortest of five projections on one H100 (2026-12-25).  The case has 1024 views, a detector with 1008
rows and 992 channels, and a volume of 992 x 992 x 1008 voxels.

### Back projection

`experiments/time_back_kernels.md` describes this test.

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

### Forward projection

`experiments/time_forward_kernels.md` describes this test and the other test kernels.

| Kernel | Instructions for each pixel, row, and view | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|
| Today's kernel | 125 | 4.81 s | 5.29 s |
| Short-index kernel | 69 | 2.79 s | 3.80 s |
| Short-index kernel, 4 views at about the same time | 68 | 2.36 s | 3.84 s |
| Shared-memory kernel | about 33 | 1.42 s | 4.32 s |
| Shared-memory kernel, sorted pixels | about 33 | 1.28 s | 2.82 s |

**Instructions are the main limit of the Triton kernels.**  For VCD subsets, they run at 73% to 81% of the H100's
maximum instruction rate.

**The order of the programs matters when all pixels are projected at once.**  The version with 4 views is then faster by
0.43 s.  It reads the volume from GPU memory less often.  Its programs also add less often to the same detector values
at the same time.

**Atomic additions limit the shared-memory kernel.**  With sorted pixels, successive pixel columns project to the same
channels, and the kernel needs far fewer atomic additions.  VCD subsets need this sorting.  Without it, the
shared-memory kernel is slower than the short-index kernel.

**The peak GPU memory changes only with sorted pixels.**  For all pixels at once, it is 9.9 GB instead of 8.8 GB.  The
sorting could handle fewer views at a time, which would reduce this difference.

**These results change an earlier conclusion.**  In August 2026, two tests of the forward kernel found no gain, and the
work on this kernel stopped.  One test grouped the pixels, and the other sorted them (sections 1.32 and 1.33 of
`archive/torch_port/active/multigpu_findings.md`).  Neither test reduced the number of instructions.

### Time outside the kernels

The gain is smaller for VCD subsets, because mbirtorch also spends time outside the kernels.  With 128 subsets, this
time is 1.4 s for back projection and 1.6 s for forward projection.  It is the same for every kernel.  With all pixels
at once, it is 0.1 s for each projection.  mbirtorch repeats three tasks for each subset:

- **For back projection, mbirtorch copies the sinogram into another order.**  This is a copy from GPU memory to GPU
  memory.  In the sinogram, neighboring channels are adjacent in memory.  The back kernel needs neighboring rows to be
  adjacent, because each pixel column reads many rows of only a few channels.  Each subset uses all 1024 views, so each
  subset copies the whole sinogram, which has 4.1 GB.  The 128 copies take 1.05 s.
- **For forward projection, mbirtorch fills the output with zeros and copies it into the usual order.**  The forward
  kernel also needs neighboring rows to be adjacent.  These steps take 1.27 s for 128 subsets.
- **For both projections, mbirtorch computes the geometry arrays.**  These arrays describe where each pixel column
  projects on the detector in each view.  Each subset has different pixel columns, so it needs different arrays.  They
  take 0.35 s for each projection.

In a reconstruction, the update of each subset changes the error sinogram.  The copy from the previous subset is then
out of date, so each subset needs a new copy.  `experiments/time_changed_kernel.md` describes the measurement of these
tasks.

## 4. Effect on a reconstruction

We measured the effect of the faster back kernel with the nightly's VCD test of the same case.  This test runs three
iterations.  It contains five back projections: one for the initial image, one for the Hessian diagonal, and one for
each iteration.  The table also shows our estimates for the forward kernels, which we have not yet used in a
reconstruction.

| Part of the test | Today | Faster back kernel in Triton | Both kernels in Triton, estimated | Both kernels in CUDA C++, estimated |
|---|---|---|---|---|
| Back projection | 23.6 s | 15.8 s | 15.8 s | 7.2 to 8.4 s |
| Forward projection | 18.9 s | 18.9 s | 9.7 to 12.0 s | 5.7 to 7.1 s |
| Everything else | 2.4 s | 2.3 s | 2.3 s | 2.3 s |
| Total | 44.9 s | 37.1 s | 28 to 30 s | 15 to 18 s |

The test uses partitions with 4, 16, and 64 subsets.  Its gain should therefore lie between the gain for all pixels at
once and the gain for 128 subsets.  The two ends of each range use these two gains.

A longer reconstruction runs most of its iterations with 128 subsets.  The two projections of one such iteration take
11.3 s today.  They take 9.9 s with the faster back kernel, and they would take 8.5 s with both kernels in Triton and
5.7 s with both kernels in CUDA C++.  About 3 s of each of these times are outside the kernels.

## 5. Change to today's back kernel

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

mbirtorch's test suite passes on H100 GPUs with all three changes.  271 tests ran on one GPU, and the 5 tests that need
two GPUs ran in a second job.  The suite compares the kernel with the torch code for flat and curved detectors, helical
scans, thick slices, and squared weights.

The changed kernel also compiles for two AMD architectures, those of the MI250X and the MI300.

## 6. Proposed change to today's forward kernel

Greg has not approved this change yet.  It has three steps, and each step corresponds to one of the Triton test kernels.
The kernel `short_index_forward_kernel` in `experiments/triton_kernels.py` contains all three steps.

1. **Shorter formulas.**  Today, the kernel computes an integer index and tests its range for each of the 3 slices of a
   footprint.  After the change, it computes one index for the 3 slices, and one comparison tests the range.  It
   computes the tangent of the cone angle with a linear formula.  It also skips the channels with zero weight, which
   saves atomic additions.
2. **All rows in one program.**  Today, one program computes 128 detector rows of 8 pixel columns in one view.  After
   the change, it computes all rows.  It therefore reads the geometry arrays once, not 8 times.
3. **Order of the programs.**  After the change, 4 successive programs compute the same pixel columns in 4 different
   views.  They run at about the same time and read nearly the same voxels.  The L2 cache can then serve many of the
   reads.

The table shows the instructions for each pixel, row, and view, and the measured times of the test kernels.

| Version of the kernel | Instructions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|
| Today's kernel | 125 | 4.81 s | 5.29 s |
| With step 1 | 91 | 3.49 s | 4.29 s |
| With steps 1 and 2 | 69 | 2.79 s | 3.80 s |
| With steps 1, 2, and 3 | 68 | 2.36 s | 3.84 s |

The user interface, the footprint weights, and the peak GPU memory stay the same.  The kernel still handles every
footprint size.

## 7. Decision about CUDA C++

Greg agreed on 2026-12-25 to start with the faster Triton kernels.  The decision about CUDA C++ follows after the test
of the forward kernel, and that test is done.

**Benefit.**  For all pixels at once, the test kernels in CUDA C++ are about twice as fast as the faster Triton kernels.
For the nightly's VCD test, we estimate 15 to 18 s instead of 28 to 30 s.

**Costs.**

- mbirtorch would contain kernels in a second language.
- mbirtorch would compile them with `torch.cuda._compile_kernel`.  That function is private, so it can change between
  PyTorch versions.  It also raises an error on a computer without a CUDA installation, unless the caller sets a folder
  for the CUDA headers.
- The test kernels handle footprints of at most 3 channels and 3 rows, and they have no squared weights.  For the other
  cases, mbirtorch would need the Triton kernels or longer kernels in CUDA C++.
- The forward kernel needs sorted pixels.  The sorting is fast, but for all pixels at once it needs 1.1 GB of GPU
  memory.

**Recommendation.**  We recommend to change both Triton kernels first and to decide about CUDA C++ afterward.  The
changes to the Triton kernels are small.  mbirtorch would need these kernels in any case, because some computers may not
be able to compile CUDA C++.

## 8. Steps

1. Time the back kernels on one H100.  Done on 2026-12-25.
2. Review the change to today's back kernel (Section 5).  Greg approved it on 2026-12-25.
3. Put the change on a branch of mbirtorch.  Run the GPU tests on one H100, and time the kernel after each of the three
   changes.  Done on 2026-12-25.
4. Time the forward kernels on one H100.  Done on 2026-12-25.
5. Review the proposed change to today's forward kernel (Section 6).
6. Put the change on the same branch of mbirtorch.  Run the GPU tests, the three timing steps, and the nightly's VCD
   test.
7. Decide about CUDA C++ (Section 7).
8. Consider how VCD could avoid copies of the sinogram.  With 128 subsets, these copies take 2.3 s of each iteration
   (Section 3).  VCD could store the error sinogram with neighboring rows adjacent, which is the order of both kernels.
   The copies would then go away.
9. Repeat the timing on an AMD GPU, for example an MI210 of Purdue's Negishi cluster.  This step needs access to
   Negishi.

The back kernel for multi-axis parallel beam computes its indices in the same way as today's cone beam kernel.  It could
get the same change later.

## 9. Limits of the results

- The test covers one scan size, one GPU model, and one GPU at a time.
- The test kernels for back projection do not compute squared weights.
- The kernels in CUDA C++ have not run on an AMD GPU.  They only compile for AMD.
- With all pixels at once, the forward kernels reached the power limit of the GPU.  Their times may differ on another
  H100.
