// This file holds the functions that both shared-memory kernels for ordinary parallel beam use.
//
// In parallel beam, detector row r depends only on slice r.  One block of a kernel computes BLOCK_P pixel columns and
// BLOCK_R rows for VIEWS neighboring views.  The threads first store the channels and weights of the pixel columns in
// shared memory.  Each thread then goes through the pixel columns.
//
// The array ``order`` gives one order of the pixel columns for each group of VIEWS views.  Successive pixel columns
// should project to the same channels, or to neighboring ones, in each of these views.  The result is correct for any
// order, but a bad order needs more memory accesses.
//
// The weights are the weights of today's kernels in mbirtorch for a tap radius of 1.
//
// The compile command sets the numbers of shared_memory_footprint.h and these numbers:
//   BLOCK_P  the number of pixel columns in one block; it is at most THREADS
//   VIEWS    the number of views that one block computes
#pragma once
#include "shared_memory_footprint.h"

struct Arrays {
    const float *n_p; const int *centers; const float *w_p_c; const float *weight_scale;
    const int *order;
    int num_views, num_pixels, num_channels;
};

// This function returns the pixel column at place q of the order of a group of views.
HOST_DEVICE int pixel_at(const Arrays &a, int group, int q) {
    // The last block has fewer pixel columns than the others.  It then reads the last pixel column again.
    return a.order[(long long)group * a.num_pixels + (q < a.num_pixels ? q : a.num_pixels - 1)];
}

// This function computes the channels and weights of the pixel column at place q in view v.
HOST_DEVICE Footprint describe(const Arrays &a, int group, int v, int q) {
    const bool exists = q < a.num_pixels && v < a.num_views;
    if (v >= a.num_views) v = a.num_views - 1;
    const long long i = (long long)v * a.num_pixels + pixel_at(a, group, q);
    return find_footprint(a.n_p[i], a.centers[i], a.w_p_c[v], a.weight_scale[v], a.num_channels, exists);
}

#if defined(__CUDACC__) || defined(__HIP__)
// These are the values in shared memory: the footprints and the indices of the pixel columns of a block.
struct Block { Footprint footprints[VIEWS][BLOCK_P]; int pixels[BLOCK_P]; };

// Every thread calls this function once.  Together the threads fill ``block``, and then they wait for each other.
// ``first_q`` is the place of the first pixel column in the order.
HOST_DEVICE void fill(Block &block, const Arrays &a, int group, int first_q) {
    const int j = threadIdx.x;
#pragma unroll 1
    for (int i = j; i < VIEWS * BLOCK_P; i += THREADS)
        block.footprints[i / BLOCK_P][i % BLOCK_P] =
            describe(a, group, group * VIEWS + i / BLOCK_P, first_q + i % BLOCK_P);
    if (j < BLOCK_P) block.pixels[j] = pixel_at(a, group, first_q + j);
    __syncthreads();
}
#endif
