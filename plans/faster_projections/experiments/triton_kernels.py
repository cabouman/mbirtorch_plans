"""This module holds the Triton test kernels for cone beam projection: three back kernels and one forward kernel.

The back kernels compute the same sums as today's kernel, ``_cone_back_kernel`` in mbirtorch/triton_cone.py of the
mbirtorch repository.  Two of them handle footprints of at most 3 channels and 3 rows, which is a tap radius of 1.  The
third one, ``adjacent_slices_back_kernel``, handles every footprint size.  The forward kernel computes the same sums as
``_cone_forward_kernel`` there, and it handles every footprint size.  The geometry arrays and most argument names are
the same as in today's kernels.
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
    instructions.  The first three are also the changes of mbirtorch's back kernel, and they remove the most.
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


@triton.jit
def _add_to_element(values, index: tl.constexpr, addend):
    """This function returns the tuple ``values`` with ``addend`` added to the element ``index``."""
    return values[:index] + (values[index] + addend,) + values[index + 1:]


@triton.jit
def adjacent_slices_back_kernel(n_p_ptr, centers_ptr, w_p_c_ptr, weight_scale_ptr,
                                m0_ptr, w_p_r_ptr, elevation_mag_ptr, z_offset_ptr,
                                sino_ptr, out_ptr,
                                num_views, num_pixels, num_channels, row_stride, band_len,
                                slice_start, sino_view_stride,
                                delta_voxel_slice, slice_center, inv_sdd, num_rows_f,
                                DET_CHANNEL_RADIUS: tl.constexpr, DET_ROW_RADIUS: tl.constexpr,
                                FIRST_ROW: tl.constexpr,
                                COEFF_POWER: tl.constexpr, ACCUMULATE: tl.constexpr,
                                BLOCK_P: tl.constexpr, GROUPS: tl.constexpr, GROUP_SLICES: tl.constexpr,
                                ROWS_TOGETHER: tl.constexpr):
    """This kernel is the back kernel of the final version, but it divides the slices among the threads in another way.

    A GPU runs threads in groups that execute each instruction together.  Such a group is called a warp.  It has 32
    threads on an NVIDIA GPU and 64 threads on an AMD GPU.  In the final version, each thread computes 4 adjacent
    slices.  One load instruction of a warp then reads every fourth slice of several pixel columns.  In this kernel,
    the threads of a warp compute adjacent slices of one pixel column.  One load instruction then reads adjacent
    detector rows, which are in fewer cache lines.

    One program computes ``BLOCK_P`` pixel columns and ``GROUPS`` groups of adjacent slices.  ``GROUP_SLICES`` is the
    number of slices in a group.  It should be the number of threads in a warp.

    ``ROWS_TOGETHER`` chooses the order of the reads.  The reads for the row taps of one channel are in nearly the same
    cache lines.  If ``ROWS_TOGETHER`` is True, these reads follow each other, so the L1 cache can serve more of them.
    If it is False, the reads have the same order as in the final version.  The result does not depend on the order.
    """
    ROW_TAPS: tl.constexpr = 2 * DET_ROW_RADIUS + 1
    CHANNEL_TAPS: tl.constexpr = 2 * DET_CHANNEL_RADIUS + 1
    # Triton gives the last axis of a block to the threads of a warp, and it gives the axis before it to the warps.
    # The blocks therefore have the shape (GROUPS, BLOCK_P, GROUP_SLICES).
    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    l_offs = groups[:, None] * GROUP_SLICES + tl.arange(0, GROUP_SLICES)[None, :]
    p_mask = p_offs < num_pixels
    tile_mask = p_mask[None, :, None] & (l_offs < band_len)[:, None, :]
    k = (slice_start + l_offs).to(tl.float32)[:, None, :]
    z_at_k = delta_voxel_slice * (k - slice_center)
    acc = tl.zeros((GROUPS, BLOCK_P, GROUP_SLICES), dtype=tl.float32)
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

        m = m0[None, :, None] + w_p_r[None, :, None] * k
        m_center = tl.floor(m + 0.5)
        m_center = tl.minimum(tl.maximum(m_center, -1.0 - DET_ROW_RADIUS), num_rows_f + DET_ROW_RADIUS)
        m_dist = m - m_center
        center_row = m_center.to(tl.int32)
        v_det = elevation_mag[None, :, None] * (z_at_k + z_offset)
        inv_cos_phi = tl.sqrt(1.0 + (v_det * inv_sdd) * (v_det * inv_sdd))
        l_max_r = tl.minimum(w_p_r, 1.0)[None, :, None]
        sino_view_ptr = sino_ptr + v * sino_view_stride

        # row_sums has one sum over the channel taps for each row tap.
        row_sums = (tl.zeros((GROUPS, BLOCK_P, GROUP_SLICES), dtype=tl.float32),) * ROW_TAPS
        for first in tl.static_range(0, CHANNEL_TAPS if ROWS_TOGETHER else ROW_TAPS):
            for second in tl.static_range(0, ROW_TAPS if ROWS_TOGETHER else CHANNEL_TAPS):
                tc = first if ROWS_TOGETHER else second
                tr = second if ROWS_TOGETHER else first
                n_tap = centers + (tc - DET_CHANNEL_RADIUS)
                w_chan = tl.maximum((w_p_c + 1.0) / 2.0 - tl.abs(n_p - n_tap.to(tl.float32)), 0.0)
                w_chan = tl.minimum(w_chan, tl.minimum(w_p_c, 1.0)) * weight_scale
                w_chan = tl.where((n_tap >= 0) & (n_tap < num_channels), w_chan, 0.0)
                if COEFF_POWER == 2:
                    w_chan = w_chan * w_chan
                n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
                row_ptr = (sino_view_ptr + n_chan * row_stride)[None, :, None] + center_row
                vals = tl.load(row_ptr + (FIRST_ROW + tr - DET_ROW_RADIUS), mask=tile_mask, other=0.0)
                row_sums = _add_to_element(row_sums, second if ROWS_TOGETHER else first, w_chan[None, :, None] * vals)
        for tr in tl.static_range(0, ROW_TAPS):
            w_row = tl.maximum((w_p_r[None, :, None] + 1.0) / 2.0 - tl.abs(m_dist - (tr - DET_ROW_RADIUS)), 0.0)
            w_row = tl.minimum(w_row, l_max_r) * inv_cos_phi
            if COEFF_POWER == 2:
                w_row = w_row * w_row
            acc = acc + w_row * row_sums[tr]

    # If Triton knows that the slices of a group are adjacent in the output, it gives 4 adjacent slices to each thread
    # in the whole kernel.  This step is always 1, but Triton does not know its value.
    step = (row_stride > 0).to(tl.int32)
    out_ptrs = out_ptr + p_offs.to(tl.int64)[None, :, None] * band_len + (l_offs * step)[:, None, :]
    if ACCUMULATE:
        acc = tl.load(out_ptrs, mask=tile_mask, other=0.0) + acc
    tl.store(out_ptrs, acc, mask=tile_mask)


@triton.jit
def short_index_forward_kernel(n_p_ptr, centers_ptr, w_p_c_ptr, weight_scale_ptr,
                               m0_ptr, w_p_r_ptr, elevation_mag_ptr, z_offset_ptr,
                               values_ptr, out_ptr,
                               num_views, num_pixels, num_channels, num_rows, band_len, slice_start, out_view_stride,
                               delta_voxel_slice, slice_center, inv_sdd, k_center_lo, k_center_hi,
                               DET_CHANNEL_RADIUS: tl.constexpr, VOX_SLICE_RADIUS: tl.constexpr,
                               BLOCK_P: tl.constexpr, BLOCK_R: tl.constexpr,
                               PROGRAM_ROWS: tl.constexpr, VIEW_GROUP: tl.constexpr):
    """This kernel is today's forward kernel with fewer instructions for the memory indices.

    It reads the same voxels and uses the same weights as today's kernel.  Five changes remove instructions.
    1. The kernel computes the integer index of the center slice once, not once for each slice of the footprint.
    2. One comparison tests whether a slice is in the range of slices.
    3. The tangent of the cone angle is a linear function of the slice.
    4. The indices of the views are 32-bit integers.
    5. The kernel skips the channels that have zero weight.  This saves atomic additions, not instructions.

    One program computes ``PROGRAM_ROWS`` detector rows, ``BLOCK_R`` rows at a time.  A larger number of rows saves
    instructions, because the program reads the geometry arrays only once.  Programs of ``VIEW_GROUP`` views run at
    about the same time.  They read nearly the same voxels, so the L2 cache can serve some of the reads.
    """
    v = tl.program_id(2) * VIEW_GROUP + tl.program_id(0) % VIEW_GROUP
    p_offs = tl.program_id(0) // VIEW_GROUP * BLOCK_P + tl.arange(0, BLOCK_P)
    v_mask = v < num_views
    p_mask = v_mask & (p_offs < num_pixels)
    pix_base = v * num_pixels + p_offs
    n_p = tl.load(n_p_ptr + pix_base, mask=p_mask, other=0.0)
    centers = tl.load(centers_ptr + pix_base, mask=p_mask, other=0)
    w_p_c = tl.load(w_p_c_ptr + pix_base, mask=p_mask, other=0.0)
    weight_scale = tl.load(weight_scale_ptr + pix_base, mask=p_mask, other=0.0)
    m0 = tl.load(m0_ptr + pix_base, mask=p_mask, other=0.0)
    w_p_r = tl.load(w_p_r_ptr + pix_base, mask=p_mask, other=1.0)       # The kernel divides by w_p_r.
    elevation_mag = tl.load(elevation_mag_ptr + pix_base, mask=p_mask, other=0.0)
    z_offset = tl.load(z_offset_ptr + v, mask=v_mask, other=0.0)

    # These values of a pixel column are the same for every detector row.
    slices_per_row = (1.0 / w_p_r)[:, None]
    half_r = ((w_p_r + 1.0) / 2.0)[:, None]
    cap_r = tl.minimum(w_p_r, 1.0)[:, None]
    row_width = w_p_r[:, None]
    slope_step = (elevation_mag * inv_sdd * delta_voxel_slice)[:, None]
    slope_at_0 = (elevation_mag * inv_sdd * (z_offset - delta_voxel_slice * slice_center))[:, None]
    column_ptr = (values_ptr + p_offs.to(tl.int64) * band_len)[:, None]
    view_ptr = out_ptr + v * out_view_stride

    for first_row in range(0, PROGRAM_ROWS, BLOCK_R):
        r_offs = tl.program_id(1) * PROGRAM_ROWS + first_row + tl.arange(0, BLOCK_R)
        tile_mask = p_mask[:, None] & (r_offs < num_rows)[None, :]
        # k is the fractional slice index of each detector row.  At both limits, every slice of the footprint is
        # outside the range of slices.
        k = (r_offs.to(tl.float32)[None, :] - m0[:, None]) * slices_per_row
        k_center = tl.minimum(tl.maximum(tl.floor(k + 0.5), k_center_lo), k_center_hi)
        d = row_width * (k_center - k)
        center = k_center.to(tl.int32) - slice_start
        slope_at_center = slope_at_0 + slope_step * k_center
        row_values = tl.zeros((BLOCK_P, BLOCK_R), dtype=tl.float32)
        for tap in tl.static_range(-VOX_SLICE_RADIUS, VOX_SLICE_RADIUS + 1):
            w_slice = tl.minimum(tl.maximum(half_r - tl.abs(d + row_width * tap), 0.0), cap_r)
            slope = slope_at_center + slope_step * tap
            in_band = (center + tap).to(tl.uint32) < band_len.to(tl.uint32)     # A negative index becomes large.
            voxels = tl.load((column_ptr + center) + tap, mask=tile_mask & in_band, other=0.0)
            row_values = row_values + w_slice * (voxels * tl.sqrt(1.0 + slope * slope))

        for tap in tl.static_range(-DET_CHANNEL_RADIUS, DET_CHANNEL_RADIUS + 1):
            n_tap = centers + tap
            w_chan = tl.maximum((w_p_c + 1.0) / 2.0 - tl.abs(n_p - n_tap.to(tl.float32)), 0.0)
            w_chan = tl.minimum(w_chan, tl.minimum(w_p_c, 1.0)) * weight_scale
            n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
            used = (n_tap >= 0) & (n_tap < num_channels) & (w_chan > 0.0)
            tl.atomic_add((view_ptr + n_chan * num_rows)[:, None] + r_offs[None, :], w_chan[:, None] * row_values,
                          mask=tile_mask & used[:, None], sem='relaxed')


@triton.jit
def add_in_one_instruction(pointers, values, sem: tl.constexpr, mask):
    """This function replaces ``tl.atomic_add`` for float32 numbers on an MI210 or an MI250X.

    Triton compiles ``tl.atomic_add`` to a loop for these GPUs.  This function names the GPU's own instruction for an
    atomic addition, ``global_atomic_add_f32``.  test_kernels.use_add_instruction explains when this instruction gives
    the right result.  The other three lines of assembly turn off the threads whose ``mask`` is False and turn them on
    again after the addition.  The additions have no order, so ``sem`` must be 'relaxed'.

    Every thread adds its values, also if another thread of the program holds the same values.  The arrays must
    therefore have at least as many values as the program has threads (test_kernels.use_add_assembly).
    """
    tl.inline_asm_elementwise(
        asm="v_cmp_ne_u32_e32 vcc, 0, $3\n"
            "s_and_saveexec_b64 $0, vcc\n"
            "global_atomic_add_f32 $1, $2, off\n"
            "s_mov_b64 exec, $0",
        constraints="=&s,v,v,v,~{vcc},~{scc},~{memory}",
        args=[pointers.to(tl.int64), values, mask.to(tl.int32)], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def add_or_skip(pointers, values, sem: tl.constexpr, mask):
    """This function does the same as ``add_in_one_instruction``.  A warp skips the addition if ``mask`` is False for
    all of its threads."""
    tl.inline_asm_elementwise(
        asm="v_cmp_ne_u32_e32 vcc, 0, $3\n"
            "s_and_saveexec_b64 $0, vcc\n"
            "s_cbranch_execz .Lskip_add_${:uid}\n"
            "global_atomic_add_f32 $1, $2, off\n"
            ".Lskip_add_${:uid}:\n"
            "s_mov_b64 exec, $0",
        constraints="=&s,v,v,v,~{vcc},~{scc},~{memory}",
        args=[pointers.to(tl.int64), values, mask.to(tl.int32)], dtype=tl.int64, is_pure=False, pack=1)
