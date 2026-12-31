"""This module holds the Triton test kernels.  Three back kernels and one forward kernel are for cone beam.  The kernels
``parallel_back_group_kernel`` and ``parallel_forward_group_kernel`` are for ordinary parallel beam.

The back kernels compute the same sums as today's kernel, ``_cone_back_kernel`` in mbirtorch/triton_cone.py of the
mbirtorch repository.  Two of them handle footprints of at most 3 channels and 3 rows, which is a tap radius of 1.  The
third one, ``adjacent_slices_back_kernel``, handles every footprint size.  The forward kernel for cone beam computes the
same sums as ``_cone_forward_kernel`` there, and it handles every footprint size.  The geometry arrays and most argument
names are the same as in today's kernels.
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


@triton.jit
def _add(pointers, values, mask, ADD_ASSEMBLY: tl.constexpr):
    """This function adds ``values`` to the numbers at ``pointers`` where ``mask`` is True."""
    if ADD_ASSEMBLY:
        add_in_one_instruction(pointers, values, sem='relaxed', mask=mask)
    else:
        tl.atomic_add(pointers, values, sem='relaxed', mask=mask)


@triton.jit
def _channel_and_weight(n_p, w_p_c, weight_scale, num_channels, SLOT: tl.constexpr):
    """This function returns one channel of a footprint and its weight.

    The footprint is centered at ``n_p``, and it has a width of ``w_p_c`` channels.  It covers the nearest channel and
    the channels on both sides of it.  The function returns the one whose remainder by 3 is ``SLOT``.  A channel outside
    the detector has zero weight.
    """
    n_center = tl.floor(n_p + 0.5)
    center = n_center.to(tl.int32)
    # These are the weights of the channels center + 1, center - 1, and center.  Their sum is w_p_c.
    half, d = 0.5 * (w_p_c - 1.0), n_p - n_center
    w_up, w_down = tl.maximum(half + d, 0.0), tl.maximum(half - d, 0.0)
    w_center = w_p_c - w_up - w_down
    is_center = (center + 3) % 3 == SLOT
    is_up = (center + 4) % 3 == SLOT
    channel = center + tl.where(is_center, 0, tl.where(is_up, 1, -1))
    weight = tl.where(is_center, w_center, tl.where(is_up, w_up, w_down)) * weight_scale
    return channel, tl.where((channel >= 0) & (channel < num_channels), weight, 0.0)


@triton.jit
def _add_to_channel(sums, held, channel, weight, voxels, row_ptrs, row_stride, r_mask, ADD_ASSEMBLY: tl.constexpr):
    """This function adds ``weight * voxels`` to the sums of a channel.

    ``sums`` belongs to the channel ``held``.  If ``channel`` is another channel, the function first adds ``sums`` to
    the sinogram.  It returns the new sums and their channel.  A pixel column with zero weight changes nothing.
    """
    new_sums, new_held = sums, held
    if weight > 0.0:
        if channel == held:
            new_sums = sums + weight * voxels
        else:
            _add(row_ptrs + held * row_stride, sums, r_mask & (held >= 0), ADD_ASSEMBLY)
            new_sums, new_held = weight * voxels, channel
    return new_sums, new_held


@triton.jit
def parallel_forward_group_kernel(n_p_ptr, w_p_c_ptr, weight_scale_ptr, order_ptr, values_ptr, out_ptr,
                                  num_views, num_pixels, num_channels, num_rows, values_stride, row_stride,
                                  VIEWS: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_R: tl.constexpr,
                                  ADD_ASSEMBLY: tl.constexpr):
    """This forward kernel for ordinary parallel beam uses the method of shared_memory_parallel_forward.cu.

    One program projects ``BLOCK_P`` pixel columns onto ``BLOCK_R`` detector rows of ``VIEWS`` neighboring views.  It
    reads each voxel once for all these views.  It keeps the sums of three channels for each view, and it adds a sum to
    the sinogram only when a pixel column projects to another channel.

    ``order_ptr`` points to one order of the pixel columns for each group of ``VIEWS`` views.  The values have the shape
    (pixel columns, ``values_stride``), and the output has the shape (views, channels, ``row_stride``).  Every program
    computes ``BLOCK_R`` rows, so ``ADD_ASSEMBLY`` can be True if ``BLOCK_R`` is at least the number of threads (see
    ``add_in_one_instruction``).
    """
    r_offs = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < num_rows
    first = tl.program_id(0) * BLOCK_P
    last = tl.minimum(first + BLOCK_P, num_pixels)
    first_view = tl.program_id(2) * VIEWS
    order = order_ptr + tl.program_id(2).to(tl.int64) * num_pixels
    # Entry 3 * i + slot of both tuples belongs to view i of the group and to a channel with channel % 3 = slot.  The
    # channels of one footprint are therefore in different entries.  The channel -1 means that there are no sums yet.
    zeros = tl.zeros((BLOCK_R,), dtype=tl.float32)
    sums, held = (), ()
    for _ in tl.static_range(3 * VIEWS):
        sums, held = sums + (zeros,), held + (-1,)

    for position in range(first, last):
        p = tl.load(order + position)
        voxels = tl.load(values_ptr + p.to(tl.int64) * values_stride + r_offs, mask=r_mask, other=0.0)
        new_sums, new_held = (), ()
        for i in tl.static_range(VIEWS):
            # The last group can have fewer views.  Its other views get zero weights.
            v = tl.minimum(first_view + i, num_views - 1)
            weight_scale = tl.where(first_view + i < num_views, tl.load(weight_scale_ptr + v), 0.0)
            w_p_c = tl.load(w_p_c_ptr + v)
            n_p = tl.load(n_p_ptr + v.to(tl.int64) * num_pixels + p)
            row_ptrs = out_ptr + v.to(tl.int64) * num_channels * row_stride + r_offs
            for slot in tl.static_range(3):
                channel, weight = _channel_and_weight(n_p, w_p_c, weight_scale, num_channels, SLOT=slot)
                slot_sums, slot_held = _add_to_channel(sums[3 * i + slot], held[3 * i + slot], channel, weight, voxels,
                                                       row_ptrs, row_stride, r_mask, ADD_ASSEMBLY)
                new_sums, new_held = new_sums + (slot_sums,), new_held + (slot_held,)
        sums, held = new_sums, new_held

    for i in tl.static_range(VIEWS):
        row_ptrs = out_ptr + (first_view + i).to(tl.int64) * num_channels * row_stride + r_offs
        for slot in tl.static_range(3):
            channel = held[3 * i + slot]
            _add(row_ptrs + channel * row_stride, sums[3 * i + slot], r_mask & (channel >= 0), ADD_ASSEMBLY)


@triton.jit
def parallel_forward_store_kernel(n_p_ptr, w_p_c_ptr, weight_scale_ptr, order_ptr, first_ptr, values_ptr, out_ptr,
                                  num_views, num_pixels, num_channels, num_rows, values_stride, row_stride,
                                  VIEW_GROUP: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr):
    """This forward kernel for ordinary parallel beam needs no atomic additions.

    One program computes ``BLOCK_R`` detector rows of ``BLOCK_C`` neighboring channels in one view.  No other program
    writes these values.  The program goes through the pixel columns in the order of their nearest channel.  It needs
    the pixel columns whose nearest channel is one of its channels or a neighbor of them.  After the last pixel column
    of a channel, the sum of the previous channel is complete, and the program writes it.  The kernel replaces the
    values in the output, so it does not need an output of zeros.

    ``order_ptr`` points to one order of the pixel columns for each view.  The array at ``first_ptr`` has the shape
    (views, ``num_channels + 3``).  Entry c + 1 of a view is the position of the first pixel column whose nearest
    channel is at least c.  The values have the shape (pixel columns, ``values_stride``), and the output has the shape
    (views, channels, ``row_stride``).  Programs with successive numbers compute the same channels in ``VIEW_GROUP``
    neighboring views.  They read many of the same voxels at about the same time, so the L2 cache can serve them.
    """
    v = tl.program_id(1) * VIEW_GROUP + tl.program_id(0) % VIEW_GROUP
    first_channel = tl.program_id(0) // VIEW_GROUP * BLOCK_C
    end_channel = tl.minimum(first_channel + BLOCK_C, num_channels)
    # The last group can have fewer views.  The loop of its other programs is empty.
    end_center = tl.where(v < num_views, end_channel + 1, first_channel - 1)
    v = tl.minimum(v, num_views - 1).to(tl.int64)
    r_offs = tl.program_id(2) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < num_rows
    positions, order, first = n_p_ptr + v * num_pixels, order_ptr + v * num_pixels, first_ptr + v * (num_channels + 3)
    row_ptrs = out_ptr + v * num_channels * row_stride + r_offs
    w_p_c, weight_scale = tl.load(w_p_c_ptr + v), tl.load(weight_scale_ptr + v)
    half = 0.5 * (w_p_c - 1.0)

    # These are the sums of the channels center - 1, center, and center + 1.
    zeros = tl.zeros((BLOCK_R,), dtype=tl.float32)
    below, here, above = zeros, zeros, zeros
    for center in range(first_channel - 1, end_center):
        for position in range(tl.load(first + center + 1), tl.load(first + center + 2)):
            p = tl.load(order + position)
            voxels = tl.load(values_ptr + p.to(tl.int64) * values_stride + r_offs, mask=r_mask, other=0.0)
            d = tl.load(positions + p) - center
            # These are the weights of the channels center + 1 and center - 1.  The sum of the three weights is w_p_c.
            w_above, w_below = tl.maximum(half + d, 0.0), tl.maximum(half - d, 0.0)
            below = below + w_below * voxels
            here = here + (w_p_c - w_above - w_below) * voxels
            above = above + w_above * voxels
        tl.store(row_ptrs + (center - 1) * row_stride, weight_scale * below, mask=r_mask & (center > first_channel))
        below, here, above = here, above, zeros


@triton.jit
def _read_channel(rows, held, channel, weight, row_ptrs, row_stride, r_mask):
    """This function returns the rows of a channel and the channel.

    ``rows`` belongs to the channel ``held``.  The function reads the sinogram only if ``channel`` is another channel
    and if its weight is not zero.
    """
    new_rows, new_held = rows, held
    if (weight > 0.0) & (channel != held):
        new_rows, new_held = tl.load(row_ptrs + channel * row_stride, mask=r_mask, other=0.0), channel
    return new_rows, new_held


@triton.jit
def _add_if_weight(sums, weight, rows):
    """This function returns ``sums + weight * rows``.  It skips the computation if the weight is zero."""
    new_sums = sums
    if weight > 0.0:
        new_sums = sums + weight * rows
    return new_sums


@triton.jit
def parallel_back_group_kernel(n_p_ptr, w_p_c_ptr, weight_scale_ptr, order_ptr, sino_ptr, out_ptr,
                               num_views, num_pixels, num_channels, num_rows, row_stride, out_stride,
                               VIEWS: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_R: tl.constexpr,
                               ADD_ASSEMBLY: tl.constexpr):
    """This back kernel for ordinary parallel beam uses the method of shared_memory_parallel_back.cu.

    One program back projects ``BLOCK_R`` detector rows of ``VIEWS`` neighboring views onto ``BLOCK_P`` pixel columns.
    It keeps the rows of three channels for each view, and it reads a channel only when a pixel column needs a channel
    that it does not hold.  It adds the sum over these views to the volume once for each pixel column.

    ``order_ptr`` and ``ADD_ASSEMBLY`` are the same as in ``parallel_forward_group_kernel``.  The sinogram has the shape
    (views, channels, ``row_stride``), and the output has the shape (pixel columns, ``out_stride``).
    """
    r_offs = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < num_rows
    first = tl.program_id(0) * BLOCK_P
    last = tl.minimum(first + BLOCK_P, num_pixels)
    first_view = tl.program_id(2) * VIEWS
    order = order_ptr + tl.program_id(2).to(tl.int64) * num_pixels
    # The entries of both tuples have the same meaning as in the forward kernel.
    zeros = tl.zeros((BLOCK_R,), dtype=tl.float32)
    rows, held = (), ()
    for _ in tl.static_range(3 * VIEWS):
        rows, held = rows + (zeros,), held + (-1,)

    for position in range(first, last):
        p = tl.load(order + position)
        new_rows, new_held, weights = (), (), ()
        # The program first starts the reads of all views, and then it uses the values.
        for i in tl.static_range(VIEWS):
            v = tl.minimum(first_view + i, num_views - 1)
            weight_scale = tl.where(first_view + i < num_views, tl.load(weight_scale_ptr + v), 0.0)
            w_p_c = tl.load(w_p_c_ptr + v)
            n_p = tl.load(n_p_ptr + v.to(tl.int64) * num_pixels + p)
            row_ptrs = sino_ptr + v.to(tl.int64) * num_channels * row_stride + r_offs
            for slot in tl.static_range(3):
                channel, weight = _channel_and_weight(n_p, w_p_c, weight_scale, num_channels, SLOT=slot)
                slot_rows, slot_held = _read_channel(rows[3 * i + slot], held[3 * i + slot], channel, weight, row_ptrs,
                                                     row_stride, r_mask)
                new_rows, new_held, weights = new_rows + (slot_rows,), new_held + (slot_held,), weights + (weight,)
        rows, held = new_rows, new_held
        sums = zeros
        for i in tl.static_range(3 * VIEWS):
            sums = _add_if_weight(sums, weights[i], rows[i])
        _add(out_ptr + p.to(tl.int64) * out_stride + r_offs, sums, r_mask, ADD_ASSEMBLY)
