// This file holds a forward projection kernel for ordinary parallel beam that uses shared memory.  The same source
// compiles as CUDA C++ for NVIDIA GPUs and as HIP for AMD GPUs.
//
// One block projects BLOCK_P pixel columns onto BLOCK_R detector rows of VIEWS neighboring views, and it reads each
// voxel once for all these views.  Each thread goes through the pixel columns and keeps the sums of its rows, as
// shared_memory_sums.h explains.  shared_memory_parallel.h explains the order of the pixel columns.  A CPU build runs
// the same functions in a test.
#include "shared_memory_parallel.h"
#include "shared_memory_sums.h"

// The compile command sets the numbers of the two header files and this number:
//   COLUMNS  the number of pixel columns that a thread reads before it uses them; it divides BLOCK_P

#if defined(__CUDACC__) || defined(__HIP__)
// ``values`` has ``values_stride`` entries for each pixel column, and ``out`` has ``row_stride`` entries for each
// channel.  The blocks cover ``num_rows`` rows, and only the last row of a thread can be outside this range.
extern "C" __global__ void shared_memory_parallel_forward(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const int *order, const float *values, float *out,
    int num_views, int num_pixels, int num_channels, int num_rows, int values_stride, int row_stride)
{
    __shared__ Block block;
    const int group = blockIdx.z;
    fill(block, {n_p, centers, w_p_c, weight_scale, order, num_views, num_pixels, num_channels}, group,
         blockIdx.x * BLOCK_P);
    const int row = blockIdx.y * BLOCK_R + threadIdx.x;
    const bool last_row_exists = row + (ROWS_PER_THREAD - 1) * THREADS < num_rows;
    const long long view_stride = (long long)num_channels * row_stride;
    float *first = out + (group * VIEWS * view_stride + row);
    ThreeChannels sums[VIEWS];
#pragma unroll
    for (int v = 0; v < VIEWS; ++v) clear(sums[v]);
#pragma unroll 1
    for (int b = 0; b < BLOCK_P; b += COLUMNS) {
        float rows[COLUMNS][ROWS_PER_THREAD];
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c)
            read_rows(values + ((long long)block.pixels[b + c] * values_stride + row), last_row_exists, rows[c]);
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c) {
#pragma unroll
            for (int v = 0; v < VIEWS; ++v) {
                const Footprint footprint = block.footprints[v][b + c];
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
                for (int row = first_row; row < first_row + THREADS; ++row) {
                    const bool last_row_exists = row + (ROWS_PER_THREAD - 1) * THREADS < num_rows;
                    float *first = out + (group * VIEWS * view_stride + row);
                    ThreeChannels sums[VIEWS];
                    for (ThreeChannels &s : sums) clear(s);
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
