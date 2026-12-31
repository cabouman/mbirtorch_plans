// This file holds a back projection kernel for ordinary parallel beam that uses shared memory.  The same source
// compiles as CUDA C++ for NVIDIA GPUs and as HIP for AMD GPUs.
//
// One block back projects BLOCK_R detector rows of VIEWS neighboring views onto BLOCK_P pixel columns.  Each thread
// goes through the pixel columns, and it keeps its detector rows of three channels of each view.  It reads a channel
// only when the next pixel column needs a channel that the thread does not hold.  It adds the sum over the VIEWS views
// to the volume once for each pixel column.  shared_memory_parallel.h explains the order of the pixel columns.  A CPU
// build runs the same functions in a test.
#include "shared_memory_parallel.h"

// This function reads the channels of a footprint that the thread does not hold yet.  ``first`` is the first row of the
// thread in channel 0 of the view.
HOST_DEVICE void read_channels(const Footprint &footprint, const float *first, int row_stride, bool last_row_exists,
                               ThreeChannels &held) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        const int channel = footprint.channel[slot];
        if (channel == NO_CHANNEL || channel == held.channel[slot]) continue;
        read_rows(first + (long long)channel * row_stride, last_row_exists, held.rows[slot]);
        held.channel[slot] = channel;
    }
}

// This function adds the values of one view to the sums of a pixel column.
HOST_DEVICE void add_view(const Footprint &footprint, const ThreeChannels &held, float *sums) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        if (footprint.channel[slot] == NO_CHANNEL) continue;
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) sums[i] += footprint.weight[slot] * held.rows[slot][i];
    }
}

#if defined(__CUDACC__) || defined(__HIP__)
// ``sino`` has ``row_stride`` entries for each channel, and ``out`` has ``out_stride`` entries for each pixel column.
// The blocks cover ``num_rows`` rows, and only the last row of a thread can be outside this range.
extern "C" __global__ void shared_memory_parallel_back(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const int *order, const float *sino, float *out,
    int num_views, int num_pixels, int num_channels, int num_rows, int row_stride, int out_stride)
{
    __shared__ Block block;
    const int group = blockIdx.z, first_q = blockIdx.x * BLOCK_P;
    fill(block, {n_p, centers, w_p_c, weight_scale, order, num_views, num_pixels, num_channels}, group, first_q);
    const int row = blockIdx.y * BLOCK_R + threadIdx.x;
    const bool last_row_exists = row + (ROWS_PER_THREAD - 1) * THREADS < num_rows;
    const long long view_stride = (long long)num_channels * row_stride;
    const float *first = sino + (group * VIEWS * view_stride + row);
    ThreeChannels held[VIEWS];
#pragma unroll
    for (int v = 0; v < VIEWS; ++v) clear(held[v]);
#pragma unroll 1
    for (int b = 0; b < BLOCK_P && first_q + b < num_pixels; ++b) {
        Footprint footprints[VIEWS];
        float sums[ROWS_PER_THREAD];
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) sums[i] = 0.0f;
        // The thread first starts the reads of all views, and then it uses the values.
#pragma unroll
        for (int v = 0; v < VIEWS; ++v) {
            footprints[v] = block.footprints[v][b];
            read_channels(footprints[v], first + v * view_stride, row_stride, last_row_exists, held[v]);
        }
#pragma unroll
        for (int v = 0; v < VIEWS; ++v) add_view(footprints[v], held[v], sums);
        add_rows(out + ((long long)block.pixels[b] * out_stride + row), last_row_exists, sums);
    }
}
#else
// This function runs the same steps on the CPU, one thread after another.
extern "C" void shared_memory_parallel_back_cpu(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const int *order, const float *sino, float *out,
    int num_views, int num_pixels, int num_channels, int num_rows, int row_stride, int out_stride)
{
    const Arrays a = {n_p, centers, w_p_c, weight_scale, order, num_views, num_pixels, num_channels};
    const long long view_stride = (long long)num_channels * row_stride;
    for (int group = 0; group * VIEWS < num_views; ++group)
        for (int first_row = 0; first_row < num_rows; first_row += BLOCK_R)
            for (int first_q = 0; first_q < num_pixels; first_q += BLOCK_P)
                for (int row = first_row; row < first_row + THREADS; ++row) {
                    const bool last_row_exists = row + (ROWS_PER_THREAD - 1) * THREADS < num_rows;
                    const float *first = sino + (group * VIEWS * view_stride + row);
                    ThreeChannels held[VIEWS];
                    for (ThreeChannels &h : held) clear(h);
                    for (int q = first_q; q < first_q + BLOCK_P && q < num_pixels; ++q) {
                        float sums[ROWS_PER_THREAD] = {};
                        for (int v = 0; v < VIEWS; ++v) {
                            const Footprint footprint = describe(a, group, group * VIEWS + v, q);
                            read_channels(footprint, first + v * view_stride, row_stride, last_row_exists, held[v]);
                            add_view(footprint, held[v], sums);
                        }
                        add_rows(out + ((long long)pixel_at(a, group, q) * out_stride + row), last_row_exists, sums);
                    }
                }
}
#endif
