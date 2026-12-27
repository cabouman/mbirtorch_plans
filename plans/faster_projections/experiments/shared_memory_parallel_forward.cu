// This file holds a forward projection kernel for ordinary parallel beam that uses shared memory.  The same source
// compiles as CUDA C++ for NVIDIA GPUs and as HIP for AMD GPUs.
//
// In parallel beam, detector row r depends only on slice r.  One block projects BLOCK_P pixel columns onto BLOCK_R
// detector rows of VIEWS neighboring views, and it reads each voxel once for all these views.  The threads first store
// the channels and weights of the pixel columns in shared memory.  Each thread then goes through the pixel columns and
// keeps the sums of its rows, as shared_memory_sums.h explains.
//
// The array ``order`` gives one order of the pixel columns for each group of VIEWS views.  Successive pixel columns
// should project to the same channels, or to neighboring ones, in each of these views.  The result is correct for any
// order, but a bad order needs more atomic additions.
//
// The weights are the weights of today's kernel in mbirtorch for a tap radius of 1.  A CPU build runs the same
// functions in a test.
#include "shared_memory_sums.h"

// The compile command sets these numbers and the numbers of shared_memory_sums.h:
//   BLOCK_P  the number of pixel columns in one block
//   COLUMNS  the number of pixel columns that a thread reads before it uses them; it divides BLOCK_P
//   VIEWS    the number of views that one block computes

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

// This function reads the voxels of one thread from a pixel column.  ``first`` is the first of them.
HOST_DEVICE void read_rows(const float *first, bool last_row_exists, float *rows) {
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
        rows[i] = i + 1 < ROWS_PER_THREAD || last_row_exists ? first[i * THREADS] : 0.0f;
}

#if defined(__CUDACC__) || defined(__HIP__)
// ``values`` has ``values_stride`` entries for each pixel column, and ``out`` has ``row_stride`` entries for each
// channel.  The blocks cover ``num_rows`` rows, and only the last row of a thread can be outside this range.
extern "C" __global__ void shared_memory_parallel_forward(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const int *order, const float *values, float *out,
    int num_views, int num_pixels, int num_channels, int num_rows, int values_stride, int row_stride)
{
    __shared__ Footprint footprints[VIEWS][BLOCK_P];
    __shared__ int pixels[BLOCK_P];
    const Arrays a = {n_p, centers, w_p_c, weight_scale, order, num_views, num_pixels, num_channels};
    const int group = blockIdx.z, first_q = blockIdx.x * BLOCK_P;
    const int j = threadIdx.x;
#pragma unroll 1
    for (int i = j; i < VIEWS * BLOCK_P; i += THREADS)
        footprints[i / BLOCK_P][i % BLOCK_P] = describe(a, group, group * VIEWS + i / BLOCK_P, first_q + i % BLOCK_P);
    if (j < BLOCK_P) pixels[j] = pixel_at(a, group, first_q + j);
    const int row = blockIdx.y * BLOCK_R + j;
    const bool last_row_exists = row + (ROWS_PER_THREAD - 1) * THREADS < num_rows;
    const long long view_stride = (long long)num_channels * row_stride;
    float *first = out + (group * VIEWS * view_stride + row);
    Sums sums[VIEWS];
#pragma unroll
    for (int v = 0; v < VIEWS; ++v) clear(sums[v]);
    __syncthreads();                      // Every thread reads the values of every pixel column.
#pragma unroll 1
    for (int b = 0; b < BLOCK_P; b += COLUMNS) {
        float rows[COLUMNS][ROWS_PER_THREAD];
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c)
            read_rows(values + ((long long)pixels[b + c] * values_stride + row), last_row_exists, rows[c]);
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c) {
#pragma unroll
            for (int v = 0; v < VIEWS; ++v) {
                const Footprint footprint = footprints[v][b + c];
                add_column(footprint, rows[c], sums[v], first + v * view_stride, row_stride, last_row_exists);
            }
        }
    }
#pragma unroll
    for (int v = 0; v < VIEWS; ++v) finish(sums[v], first + v * view_stride, row_stride, last_row_exists);
}
#else
// This function runs the same steps on the CPU, one thread after another.
extern "C" void shared_memory_parallel_forward_cpu(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const int *order, const float *values, float *out,
    int num_views, int num_pixels, int num_channels, int num_rows, int values_stride, int row_stride)
{
    const Arrays a = {n_p, centers, w_p_c, weight_scale, order, num_views, num_pixels, num_channels};
    const long long view_stride = (long long)num_channels * row_stride;
    for (int group = 0; group * VIEWS < num_views; ++group)
        for (int first_row = 0; first_row < num_rows; first_row += BLOCK_R)
            for (int first_q = 0; first_q < num_pixels; first_q += BLOCK_P)
                for (int j = 0; j < THREADS; ++j) {
                    const int row = first_row + j;
                    const bool last_row_exists = row + (ROWS_PER_THREAD - 1) * THREADS < num_rows;
                    float *first = out + (group * VIEWS * view_stride + row);
                    Sums sums[VIEWS];
                    for (Sums &s : sums) clear(s);
                    for (int b = 0; b < BLOCK_P; ++b) {
                        float rows[ROWS_PER_THREAD];
                        read_rows(values + ((long long)pixel_at(a, group, first_q + b) * values_stride + row),
                                  last_row_exists, rows);
                        for (int v = 0; v < VIEWS; ++v)
                            add_column(describe(a, group, group * VIEWS + v, first_q + b), rows, sums[v],
                                       first + v * view_stride, row_stride, last_row_exists);
                    }
                    for (int v = 0; v < VIEWS; ++v)
                        finish(sums[v], first + v * view_stride, row_stride, last_row_exists);
                }
}
#endif
