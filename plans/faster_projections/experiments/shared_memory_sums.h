// This file holds the functions with which the shared-memory forward kernels add their results to the sinogram.
//
// Each thread keeps the sums of its detector rows for three channels.  It adds a sum to the sinogram only when the next
// pixel column projects to another channel.  Neighboring pixel columns often project to the same channels, so this
// needs fewer atomic additions than adding every pixel column by itself.  The result does not depend on the order of
// the pixel columns.
//
// The compile command sets these numbers:
//   BLOCK_R    the number of detector rows in one block
//   THREADS    the number of threads in one block; it divides BLOCK_R
//   KEEP_SUMS  1 to keep the sums of three channels, or 0 to add every pixel column by itself
#pragma once
#include "shared_memory_common.h"

#define ROWS_PER_THREAD (BLOCK_R / THREADS)
#define NO_CHANNEL (-1)

// These are the channels of one pixel column in one view, and the weights of these channels.
struct Footprint {
    int channel[3];                                         // channel[i] is NO_CHANNEL, or its remainder by 3 is i.
    float weight[3];
};

// This function computes the footprint of a pixel column with the center n_p, in units of channels.  ``center`` is n_p
// rounded to an integer, and w_p_c is the width of a pixel.  ``scale`` multiplies the weights.  If ``exists`` is false,
// the footprint has no channels.
HOST_DEVICE Footprint find_footprint(float n_p, int center, float w_p_c, float scale, int num_channels, bool exists) {
    Footprint footprint;
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        // n is the channel from center - 1 to center + 1 with n % 3 = slot.
        const int n = center + 1 - (center + 1 - slot + 3 * num_channels) % 3;
        const float w = fminf(0.5f * w_p_c + 0.5f - fabsf(n_p - (float)n), fminf(w_p_c, 1.0f)) * scale;
        const bool used = exists && w > 0.0f && (unsigned)n < (unsigned)num_channels;
        footprint.channel[slot] = used ? n : NO_CHANNEL;
        footprint.weight[slot] = used ? w : 0.0f;
    }
    return footprint;
}

// This function adds the rows of one thread to a channel.  ``first`` is the first row of the thread in channel 0.  If
// ``last_row_exists`` is false, the last row of the thread is outside the detector.
HOST_DEVICE void add_to_sinogram(float *first, int row_stride, int channel, const float *rows, bool last_row_exists) {
    float *address = first + (long long)channel * row_stride;
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
        if (i + 1 < ROWS_PER_THREAD || last_row_exists) add_atomically(address + i * THREADS, rows[i]);
}

// These are the sums of one thread for three channels.  Slot i holds a channel with channel % 3 = i, so the channels of
// a footprint are always in different slots.
struct Sums { float rows[3][ROWS_PER_THREAD]; int channel[3]; };

HOST_DEVICE void clear(Sums &sums) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        sums.channel[slot] = NO_CHANNEL;
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) sums.rows[slot][i] = 0.0f;
    }
}

// This function adds the rows of one pixel column to its channels.
HOST_DEVICE void add_column(const Footprint &footprint, const float *rows, Sums &sums, float *first, int row_stride,
                            bool last_row_exists = true) {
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
            add_to_sinogram(first, row_stride, sums.channel[slot], sums.rows[slot], last_row_exists);
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) sums.rows[slot][i] = w * rows[i];
        sums.channel[slot] = channel;
        if (!KEEP_SUMS) add_to_sinogram(first, row_stride, channel, sums.rows[slot], last_row_exists);
    }
}

// This function adds the sums to the sinogram after the last pixel column of the block.
HOST_DEVICE void finish(const Sums &sums, float *first, int row_stride, bool last_row_exists = true) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot)
        if (KEEP_SUMS && sums.channel[slot] != NO_CHANNEL)
            add_to_sinogram(first, row_stride, sums.channel[slot], sums.rows[slot], last_row_exists);
}
