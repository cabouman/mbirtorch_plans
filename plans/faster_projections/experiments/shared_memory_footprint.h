// This file holds the functions for footprints and detector rows that several shared-memory kernels use.
//
// A footprint has at most three channels, which is a tap radius of 1.  Each thread of a block computes ROWS_PER_THREAD
// rows, and neighboring rows of a thread are THREADS rows apart.
//
// The compile command sets these numbers:
//   BLOCK_R  the number of detector rows in one block
//   THREADS  the number of threads in one block; it divides BLOCK_R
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

// These are the rows of one thread for three channels of one view.  Slot i holds a channel with channel % 3 = i, so the
// channels of a footprint are always in different slots.
struct ThreeChannels { float rows[3][ROWS_PER_THREAD]; int channel[3]; };

HOST_DEVICE void clear(ThreeChannels &held) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        held.channel[slot] = NO_CHANNEL;
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) held.rows[slot][i] = 0.0f;
    }
}

// This function reads the rows of one thread.  ``first`` is the first of them.  If ``last_row_exists`` is false, the
// last row of the thread is outside the detector, and its value is zero.
HOST_DEVICE void read_rows(const float *first, bool last_row_exists, float *rows) {
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
        rows[i] = i + 1 < ROWS_PER_THREAD || last_row_exists ? first[i * THREADS] : 0.0f;
}

// This function adds the rows of one thread to memory.  It has the same arguments as read_rows.
HOST_DEVICE void add_rows(float *first, bool last_row_exists, const float *rows) {
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
        if (i + 1 < ROWS_PER_THREAD || last_row_exists) add_atomically(first + i * THREADS, rows[i]);
}
