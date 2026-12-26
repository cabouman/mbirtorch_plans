# Faster cone beam projections: plan

Status: ACTIVE
Updated: 2026-12-25
Code: mbirtorch branches claude/faster-projections and claude/project-thread-nmq2cq (on main ae82c8f, not merged)
Next step: test and time stage 4 on H100s (Section 10).

## 1. Summary

Both cone beam projections can be more than three times as fast on an H100.  The table shows the time of one projection
for the largest cone beam case of the nightly performance test.

| Kernel | Back projection | Forward projection |
|---|---|---|
| Today's kernel | 4.50 s | 4.81 s |
| Faster kernel in Triton | 2.86 s | 2.31 s |
| Test kernel in CUDA C++ | 1.27 s | 1.28 s |

Today's kernels have different limits:

- **The number of machine instructions limits the back kernel.**  Only a quarter of its instructions are additions and
  multiplications.  Many of the others compute memory indices.
- **The number of atomic additions limits the forward kernel.**  An atomic addition adds to a detector value that other
  threads can change at the same time.  More than a third of the atomic additions add zero.

The faster kernels compute the same projections with less of this work.  Their results agree with today's results to
within float32 rounding.

**The faster kernels in Triton are on a branch of mbirtorch.**  They are small changes to today's kernels.  Sections 5
and 6 show every changed line.  The nightly's VCD test takes 28.3 s instead of 44.9 s with both changed kernels.  At all
four sizes of the nightly, every projection takes 27% to 51% less time.

**A reconstruction is also faster without copies of the sinogram.**  VCD copies the sinogram for each subset, because
the kernels need another order of its values.  VCD can store its sinograms in this order and avoid the copies.  One
iteration with 128 subsets then takes 10.9 s instead of 13.0 s, still with today's kernels.  The nightly's VCD test has
only 84 subsets in total, so it saves only 1.3 s.  Section 8 describes this change.

**Both changes together save 39% of the time of the nightly's VCD test.**  The test then takes 27.3 s instead of
44.9 s.  One iteration with 128 subsets takes 8.1 s instead of 13.0 s.  For a reconstruction with 15 iterations, we
estimate 125 s instead of 201 s.

**We build all changes again in stages on a second branch.**  The branch starts with the copies and continues with the
kernels.  Section 10 lists the stages and their state.

**The same changes would help multi-axis parallel beam.**  Its kernels have the same structure as today's cone beam
kernels.  Section 7 describes what applies to parallel beam.

**CUDA C++ for both projections would be faster still.**  We estimate 15 to 18 s for the nightly's VCD test.  However,
mbirtorch would then contain kernels in a second language.  Section 9 describes this decision.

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

The table also lists the instructions and the atomic additions for each pixel, row, and view.  The second number of
atomic additions is the one for VCD subsets.

| Kernel | Instructions | Atomic additions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|---|
| Today's kernel | 125 | 3.0 / 3.0 | 4.81 s | 5.29 s |
| Short-index kernel | 69 | 1.9 / 1.9 | 2.79 s | 3.80 s |
| Short-index kernel, 4 views at about the same time | 68 | 1.9 / 1.9 | 2.36 s | 3.84 s |
| Shared-memory kernel | about 33 | 0.7 / 1.9 | 1.42 s | 4.32 s |
| Shared-memory kernel, sorted pixels | about 33 | 0.1 / 0.2 | 1.28 s | 2.82 s |

**Atomic additions are the main limit of today's kernel.**  Instructions are the second limit.  Section 6 shows this,
because it makes the changes one after another.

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
`archive/torch_port/active/multigpu_findings.md`).  The kernel with grouped pixels had fewer atomic additions, but it
needed about five times as many operations for each voxel.  The other test did not change the kernel.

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
tasks.  Section 8 describes how VCD avoids both copies for cone beam.

## 4. Effect on a reconstruction

The nightly's VCD test of the same case takes 28.3 s instead of 44.9 s with both faster kernels in Triton.  This test
runs three iterations.  It contains five back projections: one for the initial image, one for the Hessian diagonal, and
one for each iteration.  The last column of the table is an estimate, because we have not used the kernels in CUDA C++
in a reconstruction.  `experiments/time_changed_forward_kernel.md` describes this test.

| Part of the test | Today | Faster back kernel in Triton | Both faster kernels in Triton | Both kernels in CUDA C++, estimated |
|---|---|---|---|---|
| Back projection | 23.6 s | 15.9 s | 16.0 s | 7.2 to 8.4 s |
| Forward projection | 18.9 s | 18.9 s | 10.1 s | 5.7 to 7.1 s |
| Everything else | 2.3 s | 2.3 s | 2.3 s | 2.3 s |
| Total | 44.9 s | 37.1 s | 28.3 s | 15 to 18 s |

The test uses partitions with 4, 16, and 64 subsets.  Its gain should therefore lie between the gain for all pixels at
once and the gain for 128 subsets.  The two ends of each range in the last column use these two gains.  We made the same
estimate for both kernels in Triton before the test.  It was 28 to 30 s, so it agrees with the measured time.

A longer reconstruction runs most of its iterations with 128 subsets.  The two projections of one such iteration take
11.3 s today, 9.9 s with the faster back kernel, and 8.5 s with both faster kernels in Triton.  They would take 5.7 s
with both kernels in CUDA C++.  About 3 s of each of these times are outside the kernels.

**The faster kernels also help at smaller sizes and on two GPUs.**  The next table shows how much less time each test of
the nightly takes with both faster kernels in Triton.  A size gives the numbers of views, detector rows, and channels.
`experiments/nightly_cone_cells.md` describes this test.

| Size | GPUs | Forward projection | Back projection | VCD test |
|---|---|---|---|---|
| 200 x 208 x 160 | 1 | 30% less | 27% less | 1% less |
| 512 x 448 x 384 | 1 | 50% less | 35% less | 26% less |
| 512 x 448 x 384 | 2 | 41% less | 33% less | 18% less |
| 513 x 449 x 385 | 1 | 46% less | 36% less | 25% less |
| 1024 x 1008 x 992 | 1 | 51% less | 36% less | 37% less |
| 1024 x 1008 x 992 | 2 | 46% less | 35% less | 33% less |

At the smallest size, the VCD test does not become faster, because the kernels take only a small part of its 0.4 s.

All times in this section still contain the copies of the sinogram.  Section 8 gives the times without them.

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
changes.  Stage 5 of Section 8 brings the same changes to the branch `claude/faster-projections`.  Two files of
mbirtorch change:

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

## 6. Change to today's forward kernel

Greg approved this change on 2026-12-25.  It removes 37% of the atomic additions and nearly half of the instructions.
Forward projection of all pixels then takes 2.31 s instead of 4.80 s.

For each pixel column, detector row, and view, the kernel computes the position of the row in the pixel column, in
slices.  The nearest integer slice is called the center slice.  The kernel reads the center slice and the slice on each
side of it.  It multiplies each of the 3 voxels by its footprint weight and by the cone angle factor.  Then it adds the
sum to 3 detector channels.  Four changes make this computation faster.  The code below shows them in the same way as in
Section 5.

### Change 1: shorter formulas

Today, the kernel computes an integer index for each of the 3 slices, and two comparisons test whether the index is in
the range of slices.  It also limits each index to this range.

After the change, the kernel computes only the index of the center slice.  One comparison tests the range.  It compares
unsigned integers, so a negative index counts as a large number.  A slice outside the range is not read, so its index
needs no limits.

```diff
+    center_slice = k_center.to(tl.int32) - slice_start
     ...
-        k_ind = k_center + k_off
-        k_ind_i = k_ind.to(tl.int32)
         ...
-        in_band = (k_ind_i >= slice_start) & (k_ind_i < slice_start + band_len)
-        w_slice = tl.where(in_band, w_slice, 0.0)
+        in_band = (center_slice + tk).to(tl.uint32) < band_len
         ...
-        k_local = tl.minimum(tl.maximum(k_ind_i - slice_start, 0), band_len - 1)
-        vals = tl.load(values_ptr + p_offs.to(tl.int64)[:, None] * band_len
-                       + k_local, mask=tile_mask & in_band, other=0.0)
+        vals = tl.load((column_ptr + center_slice) + tk, mask=tile_mask & in_band,
+                       other=0.0)
```

The cone angle factor of a slice depends on the tangent of its cone angle.  The tangent is a linear function of the
slice index.  After the change, the kernel computes the tangent at the center slice and adds the same step for each
neighboring slice.

```diff
+    tan_step = (elevation_mag * inv_sdd * delta_voxel_slice)[:, None]
+    tan_slice_0 = (elevation_mag * inv_sdd
+                   * (z_offset - delta_voxel_slice * slice_center))[:, None]
+    tan_center = tan_slice_0 + tan_step * k_center
     ...
-        v_det = elevation_mag[:, None] * (delta_voxel_slice * (k_ind - slice_center)
-                                      + z_offset)
-        inv_cos_phi = _tl_sqrt(1.0 + (v_det * inv_sdd) * (v_det * inv_sdd))
+        tan_phi = tan_center + tan_step * tk
+        inv_cos_phi = _tl_sqrt(1.0 + tan_phi * tan_phi)
```

This change also contains two smaller ones.  First, the kernel multiplies by the inverse of the row width instead of
dividing each position by the row width.  Second, three 64-bit integers for the positions of a view become 32-bit
integers, for the same reason as in the back kernel.  One 64-bit integer stays.  The kernel uses it for the position of
a pixel column in the whole volume.

```diff
-    k_m = (r_offs.to(tl.float32)[None, :] - m0[:, None]) / slope
+    k_m = (r_offs.to(tl.float32)[None, :] - m0[:, None]) * (1.0 / slope)
     ...
-    pix_base = v.to(tl.int64) * num_pixels + p_offs
+    pix_base = v * num_pixels + p_offs
     ...
-    out_view_ptr = out_ptr + v.to(tl.int64) * out_view_stride
+    out_view_ptr = out_ptr + v * out_view_stride
     ...
-        out_ptrs = (out_view_ptr + n_chan.to(tl.int64)[:, None] * num_rows
-                    + r_offs[None, :])
+        out_ptrs = (out_view_ptr + n_chan * num_rows)[:, None] + r_offs[None, :]
```

### Change 2: no additions of zeros

Today, the kernel adds to 3 channels for each pixel column, even if a channel has zero weight.  After the change, it
skips the channels with zero weight.  In the nightly case, this removes 37% of the atomic additions.

```diff
-                      mask=tile_mask & ((n_tap >= 0)
-                                        & (n_tap < num_channels))[:, None])
+                      mask=tile_mask & ((n_tap >= 0) & (n_tap < num_channels)
+                                        & (w_chan > 0.0))[:, None])
```

### Change 3: all rows in one program

The GPU divides its work into programs.  Today, one program computes 128 detector rows of 8 pixel columns in one view.
Each program reads the geometry arrays of its pixel columns, although their values are the same for every row.

After the change, one program computes all detector rows in a loop, 128 rows at a time.  It reads the geometry arrays
once.

```diff
-    r_offs = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)     # (BLOCK_R,)
-    v = tl.program_id(2)
+    v = tl.program_id(1)
     ...
+    for first_row in range(0, num_rows, BLOCK_R):
+        r_offs = first_row + tl.arange(0, BLOCK_R)                  # (BLOCK_R,)
```

### Change 4: another order of the programs

The GPU starts the programs in the order of their numbers.  Today, successive programs compute different pixel columns
of the same view.  With all pixels at once, the kernel therefore reads the whole volume from GPU memory for each view.

After the change, 4 successive programs compute the same pixel columns in 4 different views.  They run at about the same
time and read nearly the same voxels.  The L2 cache can then serve many of the reads.

If the number of views in a batch is not a multiple of 4, some programs have no view, and they stop at once.  The kernel
is therefore also faster for small batches, which mbirtorch uses when the GPU has little memory.  With batches of one
view, a projection of all pixels takes 3.16 s instead of 5.17 s.

Groups of 4 views are a good choice.  With groups of 2, 4, 8, and 16 views, a projection of all pixels takes 2.50 s,
2.32 s, 2.38 s, and 3.16 s.

```diff
-    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)     # (BLOCK_P,)
-    v = tl.program_id(1)
+    v = tl.program_id(1) * VIEW_GROUP + tl.program_id(0) % VIEW_GROUP
+    if v >= num_views:                     # The last group can have fewer views.
+        return
+    p_offs = tl.program_id(0) // VIEW_GROUP * BLOCK_P + tl.arange(0, BLOCK_P)  # (BLOCK_P,)
```

### Effect on the speed

The table shows the instructions and the atomic additions for each pixel, row, and view.  It also shows the time of each
version on one H100.  `experiments/time_changed_forward_kernel.md` describes this test.

| Version of the kernel | Instructions | Atomic additions | Time for all pixels at once | Time for 128 VCD subsets |
|---|---|---|---|---|
| Today's kernel | 125 | 3.0 | 4.80 s | 5.28 s |
| With change 1 | 90 | 3.0 | 4.80 s | 5.14 s |
| With changes 1 and 2 | 91 | 1.9 | 3.44 s | 4.27 s |
| With changes 1, 2, and 3 | 66 | 1.9 | 2.77 s | 3.81 s |
| With changes 1, 2, 3, and 4 | 66 | 1.9 | 2.31 s | 3.85 s |

**The atomic additions are the main limit of today's kernel.**  Change 1 removes 28% of the instructions, but it saves
almost no time.  Change 2 removes 37% of the atomic additions, and it saves the most time.

**With fewer atomic additions, the instructions matter too.**  Change 3 removes another 27% of the instructions, and it
makes both projections faster.

**Change 4 helps only when all pixels are projected at once.**  For VCD subsets, the projection takes 1% longer with it.
A subset has few pixel columns, and the L2 cache can already hold them.

### Files

The branch `claude/project-thread-nmq2cq` of mbirtorch holds five commits for the forward kernel, after the three
commits of the back kernel.  There is one commit for each change, and the fifth commit stops the programs that have no
view.  Two files of mbirtorch change:

- `mbirtorch/triton_cone.py` holds the kernel and the function that launches it.
- `tests/test_triton_cone.py` gets one new test and one new case of an existing test.  The new test projects a part of
  the slices.  The new case has more rows than one block of the kernel.

### What stays the same

- The results stay the same to within float32 rounding.  They cannot be identical, because the order of the atomic
  additions changes from run to run.
- The user interface and the arguments of the projection functions stay the same.
- The peak GPU memory stays the same.
- The kernel still handles every footprint size.  For the largest footprint, 7 channels and 7 slices, the instructions
  fall from 255 to 131.
- The torch code and the kernels of the other geometries stay the same.

### Checks

mbirtorch's tests of the cone kernels pass with all changes on the CPU, in Triton's interpreter.  The rounding errors
are nearly the same as those of mbirtorch's torch code.  `experiments/check_changed_kernel.py` does both checks.

mbirtorch's test suite passes on H100 GPUs with all five commits.  274 tests ran on one GPU, and the 5 tests that need
two GPUs ran in a second job.

The changed kernel also compiles for the MI250X and the MI300.

## 7. Parallel beam

Greg asked on 2026-12-25 whether the changes also apply to parallel beam.  They apply to multi-axis parallel beam, and
we expect similar gains there.  For ordinary parallel beam, only the back kernel would gain.  These statements rest on
counts of instructions.  No parallel beam kernel on the branch has changed, and we have not timed a changed one.

The table shows the nightly's times of one projection with mbirtorch ae82c8f, at the size 1024 x 1008 x 992 on one H100.
It also shows the instructions for each voxel and view of a back kernel, and for each pixel, detector row, and view of a
forward kernel.  `experiments/count_parallel_kernels.md` describes these counts.

| Kernel | Time today | Instructions today | Instructions with the changes |
|---|---|---|---|
| Multi-axis parallel beam, back | 4.18 s | 125 | 72 |
| Multi-axis parallel beam, forward | 4.83 s | 140 | 54 |
| Ordinary parallel beam, back | 0.76 s | 22 | 16 |
| Ordinary parallel beam, forward | 1.79 s | not counted | no change proposed |

**Multi-axis parallel beam can use all changes.**  Its kernels have the same structure as today's cone beam kernels.
The changes also remove 37% of the atomic additions of the forward kernel.  If the changes save the same share of the
time as for cone beam, back projection will take about 2.7 s, and forward projection will take about 2.3 s.

**The multi-axis forward kernel can also read fewer slices.**  In the nightly's case, it reads 5 slices for each
detector row, but at most 3 of them have a nonzero weight.  The other 2 slices are a margin against rounding errors,
which the kernel does not need.  The count of 54 instructions includes this change.

**For ordinary parallel beam, the changes shorten only the back kernel.**  Each detector row belongs to one slice, so
this kernel has no row weights and no row indices.  The changes of Section 5 can still shorten the channel indices.  The
gain is small, because back projection takes only 0.76 s today.

**The forward kernel for ordinary parallel beam already uses the main ideas of Section 6.**  It sorts the pixels by
channel, so it needs few atomic additions.  In a test of August 2026, the time for reading voxels from GPU memory
limited this kernel.  The changes of Section 6 would not reduce these reads.

**Fewer copies of the sinogram would help every geometry.**  VCD copies the sinogram in the same way for parallel beam.
In our cone beam case, the copies take about 2 s in each iteration with 128 subsets.  A parallel beam sinogram of the
same size needs the same copies.  For ordinary parallel beam, this may be the largest possible gain, because one back
projection and one forward projection of all pixels take only 2.6 s together.  Stage 4 removes these copies, and
Section 8 describes it.

**Recommendation.**  We recommend changing the two multi-axis kernels in the same way as the cone beam kernels.  Each
change would be a separate commit, and we would time it on an H100.  This is stage 6 of Section 10.

## 8. VCD without copies of the sinogram

Greg asked on 2026-12-25 how to reduce the time of the copies that Section 3 describes.  VCD does not need the copies if
it stores its sinograms in the order of the kernels.  One iteration with 128 subsets then takes 10.9 s instead of 13.0 s
on one H100, with today's kernels.

### Approaches

With 128 subsets, the copies and the filling with zeros take 2.3 s of each iteration.  We compared four approaches:

1. **Store the sinograms of VCD in the order of the kernels.**  Both copies go away.  Only the filling with zeros
   remains, and it takes about 0.2 s.
2. **Do each copy in a step that VCD needs anyway.**  For example, VCD multiplies the error sinogram by the weights
   before each back projection.  This step could write its result in the order of the kernels.  We expect nearly the
   same saving, but this approach needs up to three new kernels.
3. **Copy faster.**  PyTorch's copy uses only about 30% of the bandwidth of the GPU memory.  We estimate that a new
   kernel for the copy would save a little more than 1 s.
4. **Copy during a projection.**  The GPU could copy the next batch of views while it projects the current batch.
   However, our kernels occupy all processors of the GPU, and a second kernel starts only when the first one leaves
   room.  The gain is therefore uncertain, and it cannot be larger than that of approach 1.

We chose approach 1.  It saves the most time, and it needs no new kernel.

### The order of the kernels

A sinogram usually has the shape (views, rows, channels).  In the order of the kernels, it has the shape (views,
channels, stored rows).  Neighboring detector rows are then adjacent in memory.

The number of stored rows is always a multiple of 16.  The stored rows that are not detector rows hold zeros.  We use a
multiple of 16 because a forward kernel can be three times slower with another number of rows.  The multi-axis kernel
showed this in August 2026 (section 1.51 of `archive/torch_port/active/multigpu_findings.md`).

VCD keeps four arrays in this order: the weights, the error sinogram, the product of these two, and the projection of
the update.  The steps outside the VCD loop use views of these arrays with the usual shape.  A view shares the memory of
its array, so it needs no copy.

### Changes in the code

The branch `claude/faster-projections` of mbirtorch starts from main.  It has one commit for each of the first three
stages of Section 10, one commit that reduces the memory at small sizes, eight commits for stage 5, and three commits
for stage 4.  Each commit works without the later ones.

**Stage 1: VCD releases its array of ones.**  A reconstruction without weights makes an array of ones, which is as large
as the sinogram.  It needs this array only for the Hessian diagonal, but today it keeps the array until the end of the
VCD loop.

```diff
             fm_hessian = self.compute_hessian_diagonal(weights=hess_weights,
                                                        output_sharded=True,
                                                        indices=hess_indices)
+            # An unweighted run needs its array of ones only for the Hessian diagonal.
+            hess_weights = None
```

**Stage 2: the cone beam projections accept the new order.**  They get an optional argument `kernel_order`.  Its value
is an object of the new class `KernelOrder`, which describes the order.  With this argument, the back projection reads
the sinogram without a copy:

```diff
-    sino_t = sino_batch.permute(0, 2, 1).contiguous()
+    if kernel_order is None:
+        sino_t = sino_batch.permute(0, 2, 1).contiguous()
+    else:
+        sino_t = sino_batch
```

The forward projection adds its result directly to the output, instead of to a new array for each batch of views:

```diff
-    out = torch.zeros((num_views, num_channels, launch_rows), dtype=_F32,
-                      device=values.device)
+    out = accumulate_into
+    if out is None:
+        out = torch.zeros((num_views, num_channels, launch_rows), dtype=_F32,
+                          device=values.device)
```

**Stage 3: VCD uses the new order.**  The new method `_sinogram_for_vcd` returns a sinogram in the order of the kernels
and a view of it with the usual shape.  Only the VCD loop uses the first one:

```diff
-            weights = self._shard_sinogram(weights)
+            stored_weights, weights = self._sinogram_for_vcd(self._shard_sinogram(weights))
         ...
-        error_sinogram = self._shard_sinogram(error_sinogram)
+        stored_error, error_sinogram = self._sinogram_for_vcd(
+            self._shard_sinogram(error_sinogram))
         ...
         vcd_subset_updater = self.create_vcd_subset_updater(
-            fm_hessian, weights=weights, prox_input=prox_input)
+            fm_hessian, weights=stored_weights, prox_input=prox_input,
+            kernel_order=self.projector_functions.kernel_order())
```

The function that updates one subset passes `kernel_order` to its projections.  The first forward projection also writes
its result in the new order, because this result becomes the error sinogram.

`prepare_sino_for_devices` stores the weights in the new order and returns a view with the usual shape.  MACE uses this
function, so its repeated calls of `prox_map` do not copy the weights.

If the kernels of a geometry do not accept the new order, `kernel_order()` returns None, and VCD works as before.  This
is the case for translation geometry and for computers without Triton.  Before stage 4, it was also the case for the
parallel beam geometries.

**Equal batches of views.**  A forward projection handles at most 128 views at a time.  With the new order, the whole
output exists before the first batch of views.  In the smallest case of the nightly, the batches had 128 and 72 of the
200 views.  The large geometry arrays of the first batch then existed together with the whole output, and the peak
memory rose from 232 MB to 258 MB.  The forward projection now makes two batches of 100 views, and the peak is 232 MB
again.

```diff
+            num_batches = max(1, math.ceil((v1 - v0) / vb_size))
+            vb_size = max(1, math.ceil((v1 - v0) / num_batches))
```

**Stage 5: the changed kernels.**  These commits bring the changes of Sections 5 and 6 to the new branch, with one
commit for each change.  Two details are different from the first version of the kernels:

- **The stored sinograms have rows of zeros on both sides of the detector rows.**  The changed back kernel reads zeros
  where a voxel projects outside the detector.  A stored sinogram has 16 rows of zeros before the first detector row.
  After the last one, it has at least as many as the kernel can read, which is 3 for a footprint of 3 rows.  VCD
  therefore still needs no copy.
- **The forward kernel gets the distance between two channels as a separate argument.**  This distance is now larger
  than the number of rows that the kernel computes.

**Three rows of zeros before the first detector row would be enough, but they would make the forward kernel slower.**
The address of the first detector row and the number of stored rows would then not be multiples of 16.  The compiler
would generate other code, with 311 instead of 243 machine instructions in the loop over the detector rows.  On an H100,
one iteration with 128 subsets takes 9.6 s with 3 rows.  It takes 8.1 s with 8, 16, or 32 rows, and we keep 16 rows.

**Stage 4: parallel beam.**  With these commits, VCD uses the new order for both parallel beam geometries.  The formulas
of the kernels stay the same.

- **Multi-axis parallel beam** gets the same changes as cone beam in stages 2 and 3.  Its back kernel limits every row
  index to the detector.  Its sinograms therefore need no rows of zeros before the first detector row.
- **Ordinary parallel beam** needs one more change, because each detector row belongs to one slice.  On several GPUs,
  one back projection computes only some of the slices, so it needs only some of the detector rows.  Today, mbirtorch
  selects these rows before the copy.

After the change, the function that launches the back kernel of ordinary parallel beam selects the rows in the stored
sinogram:

```diff
+    first_row = kernel_order.first_row + int(slice_start)
+    rows_before = first_row % KERNEL_WIDTH_MULTIPLE
+    launch_rows = padded_kernel_width(rows_before + num_band_rows)
+    sino_t = sino_batch[:, :, first_row - rows_before:]
```

The kernel always starts at a multiple of 16 rows.  It can therefore compute up to 15 slices before the first slice that
the projection needs.  The function leaves these slices out of its result.

### Time

The table shows times on H100s for cone beam.  Only stage 5 has the changed kernels.  `experiments/time_stages.md`
describes these tests.

| Test | GPUs | Today | Stage 1 | Stage 2 | Stage 3 | Stage 5 |
|---|---|---|---|---|---|---|
| One iteration with 128 subsets | 1 | 12.98 s | 12.93 s | 12.96 s | 10.93 s | 8.12 s |
| The nightly's VCD test | 1 | 44.9 s | 45.0 s | 45.0 s | 43.6 s | 27.3 s |
| The nightly's VCD test | 2 | 24.0 s | 23.9 s | 24.1 s | 22.6 s | 14.8 s |

**Stage 3 removes nearly all of the time for the copies.**  With 128 subsets, the copies and the filling with zeros take
0.3 s of each iteration instead of 2.4 s.

**The gain depends on the number of subsets.**  VCD made the copies once for each subset, so stage 3 saves 16 ms for
each subset.  The three iterations of the nightly's test have 4, 16, and 64 subsets, which is 84 subsets in total.  The
test therefore saves only 1.3 s.

**A longer reconstruction saves more.**  From the fourth iteration on, VCD uses 128 subsets by default.  A
reconstruction with 15 iterations has 1,620 subsets.  From the measured times, we estimate 201 s today, 175 s after
stage 3, and 125 s after stage 5.

**Stage 5 saves as much as we expected.**  From the times of the first version of the kernels, we had expected about
27 s for the nightly's VCD test and about 8 s for one iteration with 128 subsets.

**At two middle sizes of the nightly, stage 5 may be slower than the first version of the kernels.**  Three projections
on one GPU took 6% to 14% longer.  They still took at least 29% less time than today.  Delays in the measurement may
cause this difference.  The next job on one GPU will measure both versions together.  `experiments/time_stages.md` gives
the times.

**Stage 4 has not run on a GPU yet.**  The time of the copies depends only on the size of the sinogram.  We therefore
expect the same saving as for cone beam, which is 16 ms for each subset.  For ordinary parallel beam, the nightly's VCD
test takes 15.0 s today, so it should take about 13.7 s.  An iteration with 128 subsets should take about 2 s less for
each of the two geometries.

### Memory

The table shows the peak GPU memory of the nightly's VCD test for cone beam.  One sinogram has 4.1 GB.  For two GPUs, it
gives the larger of the two peaks.

| Test | GPUs | Today | Stage 1 | Stage 2 | Stage 3 | Stage 5 |
|---|---|---|---|---|---|---|
| With weights | 1 | 22.9 GB | 22.9 GB | 22.9 GB | 22.2 GB | 22.6 GB |
| Without weights | 1 | 22.9 GB | 19.3 GB | not measured | 19.3 GB | 19.5 GB |
| With weights | 2 | 12.3 GB | 12.3 GB | 12.3 GB | 12.1 GB | 12.3 GB |
| Without weights | 2 | 12.0 GB | 11.1 GB | 11.1 GB | 11.1 GB | 11.2 GB |

**Stage 1 saves 3.6 GB in a reconstruction without weights on one GPU.**  This is less than the 4.1 GB of the array of
ones, because another step of the reconstruction then has the largest memory use.

**Stage 3 needs no additional memory at this size.**  The arrays in the new order replace the arrays in the usual
order.  With weights, the peak falls by 0.7 GB, because the projections no longer copy batches of views.  mbirtorch's
estimate of the peak still includes the copies.  It is 23.5 GB for the test with weights after stage 3, and 23.9 GB
after stage 5.  It therefore stays on the safe side.

**After stage 3, the peak at the nightly's other cone beam sizes is the same as today or lower.**  The commit with equal
batches is necessary for this at the smallest size.

**A scan with at most 128 views on each GPU can need more memory than today.**  All of its views are in one batch.  The
increase is at most the size of one sinogram.  For 100 views of the nightly's smallest case, a calculation on the CPU
gives 158 MB instead of 145 MB.

**Stage 5 makes each stored sinogram slightly larger.**  In the nightly case, a stored sinogram has 1040 rows instead of
1008.  It therefore needs 0.13 GB more.  With weights, the peak on one GPU is 0.4 GB higher than after stage 3.  No peak
in the table is higher than today.  At the nightly's other cone beam sizes, the largest increase is 3%.  It occurs at
the smallest size, where the peak is 240 MB instead of 232 MB today.

**Stage 4 reduces the peak for parallel beam at most sizes.**  We calculated the peak on the CPU for the nightly's sizes
with up to 513 views.  With at least 200 views, it falls by 2% to 18%.  With 129 views, it rises by 2% for multi-axis
parallel beam.

### What stays the same

- The results stay the same to within float32 rounding.  In the nightly's VCD test, the largest difference is 1.8e-5 of
  the largest value after the stages 1 to 3, and 5.7e-5 after stage 5.  Two runs of today's version differ by up to
  1.0e-5.
- The arguments of `recon` and `prox_map` stay the same.  The projection functions get an optional argument.
- Every sinogram that a function returns has the usual shape.  This includes the error sinogram that a user can save for
  a restart.

### Checks

- mbirtorch's test suite passes on one and on two H100s after each of the stages 1 to 3.  With the equal batches, 319
  tests pass on two H100s, and the nightly's own comparison of the cone beam results reports no change.
- New tests compare the projections and the reconstructions in both orders.  They cover reconstructions with and without
  weights, with a positivity constraint, for `prox_map`, and on two GPUs.
- Other new tests count the copies.  The VCD loop makes none, and a restart from saved arrays makes none either.
- After stage 5, 320 tests pass on one H100, and 332 tests pass on two.  Two other tests fail because of an error in
  these tests.  They count the copies of the VCD loop, but they also counted copies that a back projection before the
  loop makes.  A commit of stage 4 corrects them.
- After stage 4, the tests that run on the CPU pass.  The changed functions also ran on the CPU, in Triton's
  interpreter.  There, the back projections are identical in both orders, and the reconstructions differ by at most
  5e-7.  The tests on H100s will follow.

## 9. Decision about CUDA C++

Greg decided on 2026-12-25 to change the Triton kernels first.  The decision about CUDA C++ is open.

**Benefit.**  For all pixels at once, the test kernels in CUDA C++ are about twice as fast as the faster Triton kernels.
For the nightly's VCD test, we estimate 15 to 18 s instead of 28.3 s.

**Costs.**

- mbirtorch would contain kernels in a second language.
- mbirtorch would compile them with `torch.cuda._compile_kernel`.  That function is private, so it can change between
  PyTorch versions.  It also raises an error on a computer without a CUDA installation, unless the caller sets a folder
  for the CUDA headers.
- The test kernels handle footprints of at most 3 channels and 3 rows, and they have no squared weights.  For the other
  cases, mbirtorch would need the Triton kernels or longer kernels in CUDA C++.
- The forward kernel needs sorted pixels.  The sorting is fast, but for all pixels at once it needs 1.1 GB of GPU
  memory.

**Recommendation.**  We recommend finishing the stages of Section 10 before this decision.  With 128 subsets, kernels in
CUDA C++ would save another 2.8 s of each iteration, but they need the second language.  mbirtorch would also keep the
Triton kernels, because some computers may not be able to compile CUDA C++.

## 10. Steps

Greg wants no pull request before more discussion and testing (2026-12-25).

### Stages

The branch `claude/faster-projections` of mbirtorch builds the changes again, in this order:

| Stage | Change | State |
|---|---|---|
| 1 | VCD releases its array of ones (Section 8) | Done on 2026-12-25 |
| 2 | The cone beam projections accept a sinogram in the order of the kernels (Section 8) | Done on 2026-12-25 |
| 3 | VCD stores its sinograms in this order for cone beam (Section 8) | Done on 2026-12-25 |
| 5 | The changed cone beam kernels (Sections 5, 6, and 8) | Done on 2026-12-25 |
| 4 | Stages 2 and 3 for both parallel beam geometries (Section 8) | Built on 2026-12-25; the tests on H100s follow |
| 6 | The changed multi-axis kernels, then the back kernel of ordinary parallel beam (Section 7) | Not approved yet |

Greg approved stages 1 to 3 on 2026-12-25.  On the same day, he agreed that stage 5 comes before stage 4.  Stage 5
brings the largest gain in the nightly's VCD test, and the two stages do not depend on each other.

Each stage ends with the same tests on H100s:

- mbirtorch's test suite runs on one and on two GPUs.
- We time one iteration with 128 subsets, the nightly's VCD test, and the nightly's other sizes of the same geometry.
- We record the peak GPU memory.

### Work before the stages

The first version of the changed kernels is on the branch `claude/project-thread-nmq2cq`.  Greg approved the change to
the back kernel and the change to the forward kernel on 2026-12-25.  Both changes were tested and timed on H100s on the
same day (Sections 3 to 6).  This branch stays as the reference for stage 5.

### Later steps

1. Decide about CUDA C++ (Section 9).
2. Repeat the timing on an AMD GPU, for example an MI210 of Purdue's Negishi cluster.  This step needs access to
   Negishi.  Triton compiles an atomic addition to a loop for the MI210 and the MI250X, and to one instruction for the
   MI300.  Forward projection may therefore be slower on the MI210 and the MI250X, with today's kernel and with the
   changed kernel.

## 11. Limits of the results

- All tests ran on one GPU model, the H100.
- The times after each single change, and the times of the kernels in CUDA C++, are those of one scan size on one GPU.
- The test kernels for back projection do not compute squared weights.
- The times for reconstructions with 15 iterations are estimates.
- The kernels in CUDA C++ have not run on an AMD GPU.  They only compile for AMD.
- With all pixels at once, the forward kernels reached the power limit of the GPU.  Their times may differ on another
  H100.
