"""This module holds the two Triton test kernels for cone beam back projection.

Both kernels compute the same sums as today's kernel, ``_cone_back_kernel`` in mbirtorch/triton_cone.py of the
mbirtorch repository.  They handle footprints of at most 3 channels and 3 rows, which is a tap radius of 1.
The geometry arrays and most argument names are the same as in today's kernel.
"""
import triton
import triton.language as tl


@triton.jit
def short_formulas_back_kernel(n_p_ptr, centers_ptr, w_p_c_ptr, weight_scale_ptr,
                               m0_ptr, w_p_r_ptr, elevation_mag_ptr, z_offset_ptr,
                               sino_ptr, out_ptr,
                               num_views, num_pixels, num_channels, num_rows_f, row_stride, band_len,
                               slice_start, sino_view_stride,
                               delta_voxel_slice, slice_center, inv_sdd,
                               ACCUMULATE: tl.constexpr, ROW_MARGIN: tl.constexpr,
                               BLOCK_P: tl.constexpr, BLOCK_L: tl.constexpr):
    """This kernel is today's kernel with shorter formulas for the memory indices and the weights.

    It reads the same 9 detector values for each voxel and view as today's kernel.  Five changes remove
    instructions.  The first three are also the changes of proposed_change.patch, and they remove the most.
    1. The sinogram copy has ``ROW_MARGIN`` rows of zeros before the first row and after the last row.  The
       kernel limits the row position to this range, so it needs no test for each row.
    2. The kernel computes the integer index of the center row once, not once for each of the three rows.
    3. The indices of the views are 32-bit integers.
    4. The three row weights of a voxel sum to ``w_p_r``.  The kernel computes two of them and subtracts.
    5. The cone angle factor multiplies the sum over the three rows, not each row weight.

    ``sino_ptr`` points to row 0 of the first channel, after the margin.
    """
    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    l_offs = tl.program_id(1) * BLOCK_L + tl.arange(0, BLOCK_L)
    p_mask = p_offs < num_pixels
    tile_mask = p_mask[:, None] & (l_offs < band_len)[None, :]
    k = (slice_start + l_offs).to(tl.float32)
    z_at_k = delta_voxel_slice * (k - slice_center)
    acc = tl.zeros((BLOCK_P, BLOCK_L), dtype=tl.float32)
    for v in range(num_views):
        pix_base = v * num_pixels + p_offs
        n_p = tl.load(n_p_ptr + pix_base, mask=p_mask, other=0.0)
        centers = tl.load(centers_ptr + pix_base, mask=p_mask, other=0)
        w_p_c = tl.load(w_p_c_ptr + pix_base, mask=p_mask, other=0.0)
        weight_scale = tl.load(weight_scale_ptr + pix_base, mask=p_mask, other=0.0)
        m0 = tl.load(m0_ptr + pix_base, mask=p_mask, other=0.0)
        w_p_r = tl.load(w_p_r_ptr + pix_base, mask=p_mask, other=0.0)
        elevation_mag = tl.load(elevation_mag_ptr + pix_base, mask=p_mask, other=0.0)
        z_offset = tl.load(z_offset_ptr + v)

        # m is the detector row of each slice.  At both limits, the three rows of the voxel are in the margin.
        m = m0[:, None] + w_p_r[:, None] * k[None, :]
        m = tl.minimum(tl.maximum(m, 1.0 - ROW_MARGIN), num_rows_f + (ROW_MARGIN - 2.0))
        m_center = tl.floor(m + 0.5)
        d = m - m_center
        half_r = ((w_p_r - 1.0) / 2.0)[:, None]
        w_up = tl.maximum(half_r + d, 0.0)
        w_down = tl.maximum(half_r - d, 0.0)
        w_mid = w_p_r[:, None] - w_up - w_down
        row = m_center.to(tl.int32)

        # This loop adds the three channels for the row below, at, and above the center.
        sino_view_ptr = sino_ptr + v * sino_view_stride
        half_c = (w_p_c + 1.0) / 2.0
        cap_c = tl.minimum(w_p_c, 1.0)
        below = tl.zeros((BLOCK_P, BLOCK_L), dtype=tl.float32)
        middle = tl.zeros((BLOCK_P, BLOCK_L), dtype=tl.float32)
        above = tl.zeros((BLOCK_P, BLOCK_L), dtype=tl.float32)
        for tap in tl.static_range(-1, 2):
            n_tap = centers + tap
            w_chan = tl.minimum(tl.maximum(half_c - tl.abs(n_p - n_tap.to(tl.float32)), 0.0), cap_c) * weight_scale
            w_chan = tl.where((n_tap >= 0) & (n_tap < num_channels), w_chan, 0.0)[:, None]
            n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
            ptr = (sino_view_ptr + n_chan * row_stride)[:, None] + row
            below = below + w_chan * tl.load(ptr - 1, mask=tile_mask, other=0.0)
            middle = middle + w_chan * tl.load(ptr, mask=tile_mask, other=0.0)
            above = above + w_chan * tl.load(ptr + 1, mask=tile_mask, other=0.0)
        slope = (elevation_mag * inv_sdd)[:, None] * (z_at_k + z_offset)[None, :]
        acc = acc + tl.sqrt(1.0 + slope * slope) * (w_mid * middle + w_down * below + w_up * above)

    out_ptrs = out_ptr + p_offs.to(tl.int64)[:, None] * band_len + l_offs[None, :]
    if ACCUMULATE:
        acc = tl.load(out_ptrs, mask=tile_mask, other=0.0) + acc
    tl.store(out_ptrs, acc, mask=tile_mask)


@triton.jit
def buffer_back_kernel(n_p_ptr, centers_ptr, w_p_c_ptr, weight_scale_ptr,
                       m0_ptr, w_p_r_ptr, elevation_mag_ptr, z_offset_ptr,
                       sino_ptr, out_ptr, buffer_ptr,
                       num_views, num_pixels, num_channels, num_rows, row_stride, band_len,
                       slice_start, first_l_block, sino_view_stride,
                       delta_voxel_slice, slice_center, inv_sdd,
                       ACCUMULATE: tl.constexpr, BLOCK_P: tl.constexpr,
                       BLOCK_L: tl.constexpr, BLOCK_W: tl.constexpr, ROW_ALIGN: tl.constexpr):
    """This kernel handles each view in two passes and stores the row values in a buffer in GPU memory.

    Pass 1 adds the channels of each pixel column, once for each detector row, and writes the row values
    to the buffer.  Pass 2 computes each voxel from three row values.  One launch can compute a part of the
    slices, starting at the block of slices ``first_l_block``.  Each program uses its own BLOCK_P * BLOCK_W
    values of the buffer.
    """
    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    l_first = (first_l_block + tl.program_id(1)) * BLOCK_L
    l_offs = l_first + tl.arange(0, BLOCK_L)
    w_offs = tl.arange(0, BLOCK_W)
    p_mask = p_offs < num_pixels
    tile_mask = p_mask[:, None] & (l_offs < band_len)[None, :]
    k_first = (slice_start + l_first).to(tl.float32)
    k = (slice_start + l_offs).to(tl.float32)
    z_at_k = delta_voxel_slice * (k - slice_center)
    column_ptr = buffer_ptr + (tl.program_id(1) * tl.num_programs(0) * BLOCK_P + p_offs)[:, None] * BLOCK_W
    acc = tl.zeros((BLOCK_P, BLOCK_L), dtype=tl.float32)
    for v in range(num_views):
        pix_base = v * num_pixels + p_offs
        n_p = tl.load(n_p_ptr + pix_base, mask=p_mask, other=0.0)
        centers = tl.load(centers_ptr + pix_base, mask=p_mask, other=0)
        w_p_c = tl.load(w_p_c_ptr + pix_base, mask=p_mask, other=0.0)
        weight_scale = tl.load(weight_scale_ptr + pix_base, mask=p_mask, other=0.0)
        m0 = tl.load(m0_ptr + pix_base, mask=p_mask, other=0.0)
        w_p_r = tl.load(w_p_r_ptr + pix_base, mask=p_mask, other=0.0)
        elevation_mag = tl.load(elevation_mag_ptr + pix_base, mask=p_mask, other=0.0)
        z_offset = tl.load(z_offset_ptr + v)

        # Pass 1.  The buffer holds BLOCK_W detector rows of each pixel column.  The first of them, row0, is a
        # multiple of ROW_ALIGN, which is a power of two.  The first slice needs the row below its center row.
        # The formula starts one more row below, so float rounding cannot move a read out of the buffer.
        m_first = tl.floor(m0 + w_p_r * k_first + 0.5).to(tl.int32) - 2
        # The & rounds down, also for negative rows, which // alone does not.  The // and * do not change the value.
        # They show Triton that row0 is a multiple of ROW_ALIGN, so that it loads several rows at once.
        row0 = (m_first & -ROW_ALIGN) // ROW_ALIGN * ROW_ALIGN
        rows = row0[:, None] + w_offs[None, :]
        row_ok = (rows >= 0) & (rows < num_rows)
        sino_view_ptr = sino_ptr + v * sino_view_stride
        half_c = (w_p_c + 1.0) / 2.0
        cap_c = tl.minimum(w_p_c, 1.0)
        row_values = tl.zeros((BLOCK_P, BLOCK_W), dtype=tl.float32)
        for tap in tl.static_range(-1, 2):
            n_tap = centers + tap
            w_chan = tl.minimum(tl.maximum(half_c - tl.abs(n_p - n_tap.to(tl.float32)), 0.0), cap_c) * weight_scale
            chan_ok = (n_tap >= 0) & (n_tap < num_channels) & p_mask
            n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
            chan_ptr = sino_view_ptr + n_chan * row_stride
            row_values = row_values + w_chan[:, None] * tl.load(chan_ptr[:, None] + rows,
                                                                mask=row_ok & chan_ok[:, None], other=0.0)
        tl.store(column_ptr + w_offs[None, :], row_values)
        tl.debug_barrier()          # Every thread of the program waits here until the buffer is written.

        # Pass 2.  The row weights are the same as in short_formulas_back_kernel.
        m = m0[:, None] + w_p_r[:, None] * k[None, :]
        m_center = tl.floor(m + 0.5)
        d = m - m_center
        half_r = ((w_p_r - 1.0) / 2.0)[:, None]
        w_up = tl.maximum(half_r + d, 0.0)
        w_down = tl.maximum(half_r - d, 0.0)
        w_mid = w_p_r[:, None] - w_up - w_down
        at = column_ptr + (m_center.to(tl.int32) - row0[:, None])
        total = w_mid * tl.load(at) + w_down * tl.load(at - 1) + w_up * tl.load(at + 1)
        tl.debug_barrier()          # The next view must not overwrite the buffer before all threads have read it.
        slope = (elevation_mag * inv_sdd)[:, None] * (z_at_k + z_offset)[None, :]
        acc = acc + tl.sqrt(1.0 + slope * slope) * total

    out_ptrs = out_ptr + p_offs.to(tl.int64)[:, None] * band_len + l_offs[None, :]
    if ACCUMULATE:
        acc = tl.load(out_ptrs, mask=tile_mask, other=0.0) + acc
    tl.store(out_ptrs, acc, mask=tile_mask)
