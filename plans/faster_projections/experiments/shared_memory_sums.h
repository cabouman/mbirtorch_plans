// This file holds the functions with which the shared-memory forward kernels add their results to the sinogram.
//
// Each thread keeps the sums of its detector rows for three channels.  It adds a sum to the sinogram only when the next
// pixel column projects to another channel.  Neighboring pixel columns often project to the same channels, so this
// needs fewer atomic additions than adding every pixel column by itself.  The result does not depend on the order of
// the pixel columns.
//
// The compile command sets the numbers of shared_memory_footprint.h and this number:
//   KEEP_SUMS  1 to keep the sums of three channels, or 0 to add every pixel column by itself
#pragma once
#include "shared_memory_footprint.h"

// This function adds the rows of one pixel column to its channels.  ``first`` is the first row of the thread in channel
// 0.  If ``last_row_exists`` is false, the last row of the thread is outside the detector.
HOST_DEVICE void add_column(const Footprint &footprint, const float *rows, ThreeChannels &sums, float *first,
                            int row_stride, bool last_row_exists = true) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        const int channel = footprint.channel[slot];
        const float w = footprint.weight[slot];
        if (channel == NO_CHANNEL) continue;
        if (KEEP_SUMS && channel == sums.channel[slot]) {
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) sums.rows[slot][i] += w * rows[i];
            continue;
        }
        if (KEEP_SUMS && sums.channel[slot] != NO_CHANNEL)
            add_rows(first + (long long)sums.channel[slot] * row_stride, last_row_exists, sums.rows[slot]);
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) sums.rows[slot][i] = w * rows[i];
        sums.channel[slot] = channel;
        if (!KEEP_SUMS) add_rows(first + (long long)channel * row_stride, last_row_exists, sums.rows[slot]);
    }
}

// This function adds the sums to the sinogram after the last pixel column of the block.
HOST_DEVICE void finish(const ThreeChannels &sums, float *first, int row_stride, bool last_row_exists = true) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot)
        if (KEEP_SUMS && sums.channel[slot] != NO_CHANNEL)
            add_rows(first + (long long)sums.channel[slot] * row_stride, last_row_exists, sums.rows[slot]);
}
