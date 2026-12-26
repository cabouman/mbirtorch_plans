// This file holds a cone beam forward projection kernel that uses shared memory.  The same source compiles as CUDA C++
// for NVIDIA GPUs and as HIP for AMD GPUs.
//
// One block projects BLOCK_P pixel columns onto BLOCK_R detector rows of one view.  It handles GROUP pixel columns at a
// time.  Pass 1 multiplies their voxels by the cone angle factor and stores the products in shared memory.  Pass 2
// computes each detector row of a pixel column from three products.  It then adds the row to three neighboring
// channels.
//
// With KEEP_SUMS, each thread keeps the sums of its rows for three channels.  It adds a sum to the sinogram only when
// the next pixel column projects to another channel.  Neighboring pixel columns often project to the same channels, so
// this needs fewer atomic additions than adding every pixel column by itself.  The result does not depend on the order
// of the pixel columns.
//
// The weights are the weights of today's kernel in mbirtorch for footprints of at most 3 channels and 3 slices, which
// is a tap radius of 1.  A CPU build runs the same functions in a test.
#include "shared_memory_common.h"

// The compile command sets these numbers:
//   BLOCK_P     the number of pixel columns in one block
//   GROUP       the number of pixel columns that are in shared memory at the same time; it divides BLOCK_P
//   BLOCK_R     the number of detector rows in one block
//   BLOCK_K     the number of slices that one block stores for each pixel column, a multiple of 8
//   THREADS     the number of threads in one block; it is at least BLOCK_P, and it divides BLOCK_R
//   VIEW_GROUP  blocks of this many views run at about the same time
//   KEEP_SUMS   1 to keep the sums of three channels, or 0 to add every pixel column by itself
//   SORTED      1 if the array ``order`` gives the order of the pixel columns in each view, otherwise 0
#define ROWS_PER_THREAD (BLOCK_R / THREADS)
#define SLICES_PER_LOAD 4
#define SLICES_PER_THREAD 8                                 // the slices that one thread handles in one step of pass 1
// The extra 8 values put the pixel columns of a group into different memory banks.
#define PITCH (BLOCK_K + 8)
#define NO_CHANNEL (-1)

struct Arrays {
    const float *n_p; const int *centers; const float *w_p_c; const float *weight_scale;
    const float *m0; const float *w_p_r; const float *elevation_mag; const float *z_offset;
    const int *order; const float *values;
    int num_pixels, num_channels, band_len;
    float slice_step_over_sdd, inv_sdd, slice_center;
};

// These values describe one pixel column in one view.  Slice k0 is the first stored slice.  The alignment lets a thread
// read four of the values with one instruction.
struct alignas(16) ColumnView {
    long long first_value;                                  // the index of slice k0 in the array of voxels
    int k0, num_stored;
    float slope0, slope_step;                               // the tangent of the cone angle at slice k0, and its step
    float w_p_r, side;                                      // the constants of the three slice weights
    float position0, slices_per_row;                        // the position of the first row, counted from slice k0
    int channel[3];                                         // channel[i] is NO_CHANNEL, or its remainder by 3 is i.
    float channel_weight[3];
};

// This function computes the values of one pixel column.  q counts the pixel columns of the whole launch.
HOST_DEVICE ColumnView describe_column(const Arrays &a, int v, int q, float first_row, float slice_start) {
    ColumnView c;
    const bool exists = q < a.num_pixels;                   // The last block has fewer pixel columns than the others.
    if (!exists) q = 0;                                     // The block then repeats pixel column 0 with weight 0.
    const int p = SORTED ? a.order[v * a.num_pixels + q] : q;
    const int i = v * a.num_pixels + p;
    c.w_p_r = a.w_p_r[i];
    c.side = 0.5f - 0.5f * c.w_p_r;
    c.slices_per_row = 1.0f / c.w_p_r;
    const float position = (first_row - a.m0[i]) * c.slices_per_row - slice_start;
    // The first row needs the slice below its center slice.  The formula starts one more slice below, so float rounding
    // cannot move a read out of the stored slices.
    c.k0 = nearest(position - 2.0f) & ~(SLICES_PER_LOAD - 1);
    c.first_value = (long long)p * a.band_len + c.k0;
    c.position0 = position - (float)c.k0;
    const int needed = nearest(c.position0 + (BLOCK_R - 1) * c.slices_per_row) + 3;
    c.num_stored = needed < BLOCK_K ? needed : BLOCK_K;
    const float elevation_mag = a.elevation_mag[i];
    c.slope_step = elevation_mag * a.slice_step_over_sdd;
    c.slope0 = elevation_mag * (a.slice_step_over_sdd * (slice_start + (float)c.k0 - a.slice_center)
                                + a.z_offset[v] * a.inv_sdd);
    const int center = a.centers[i];
    const float n_p = a.n_p[i], w_p_c = a.w_p_c[i], scale = a.weight_scale[i];
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        // n is the channel from center - 1 to center + 1 with n % 3 = slot.
        const int n = center + 1 - (center + 1 - slot + 3 * a.num_channels) % 3;
        const float w = fminf(0.5f * w_p_c + 0.5f - fabsf(n_p - (float)n), fminf(w_p_c, 1.0f)) * scale;
        const bool used = exists && w > 0.0f && (unsigned)n < (unsigned)a.num_channels;
        c.channel[slot] = used ? n : NO_CHANNEL;
        c.channel_weight[slot] = used ? w : 0.0f;
    }
    return c;
}

// Pass 1: a thread multiplies its slices by the cone angle factor and stores the products.  ``first`` is the first of
// these slices, counted from slice k0.
HOST_DEVICE void scale_voxels(const float *values, int band_len, const ColumnView &c, int first, float first_f,
                              float *products) {
    const float *column = values + c.first_value;
    float slope = c.slope0 + c.slope_step * first_f;
#pragma unroll 1
    for (int i = first; i < c.num_stored; i += SLICES_PER_THREAD * THREADS) {
#pragma unroll
        for (int s = 0; s < SLICES_PER_THREAD; s += SLICES_PER_LOAD) {
            float4 x;
            if ((unsigned)(c.k0 + i + s) < (unsigned)band_len) {
                x = *(const float4 *)(column + i + s);
                const float s0 = slope + (float)s * c.slope_step, s1 = slope + (float)(s + 1) * c.slope_step;
                const float s2 = slope + (float)(s + 2) * c.slope_step, s3 = slope + (float)(s + 3) * c.slope_step;
                x.x *= sqrtf(s0 * s0 + 1.0f);
                x.y *= sqrtf(s1 * s1 + 1.0f);
                x.z *= sqrtf(s2 * s2 + 1.0f);
                x.w *= sqrtf(s3 * s3 + 1.0f);
                *(float4 *)(products + i + s) = x;
            } else {
                x.x = x.y = x.z = x.w = 0.0f;               // The slices outside the volume are zero.
                *(float4 *)(products + i + s) = x;
            }
        }
        slope += c.slope_step * (SLICES_PER_THREAD * THREADS);
    }
}

// Pass 2: a thread computes its detector rows of one pixel column.  ``first_f`` is the first of them, counted from the
// first row of the block.  products points to the stored slices of the whole group, and the slices of this pixel column
// start at column_offset.
HOST_DEVICE void compute_rows(const ColumnView &c, float first_f, const float *products, unsigned column_offset,
                              float *rows) {
    const float position = c.position0 + c.slices_per_row * first_f;
    const float step = c.slices_per_row * THREADS;
    const unsigned base = 4u * column_offset - 4u * ROUND_CONSTANT_BITS;       // This is an offset in bytes.
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        const float x = i == 0 ? position : position + step * (float)i;
        const float rounded = x + ROUND_CONSTANT;
        const float d = x - (rounded - ROUND_CONSTANT);
        const float *t = (const float *)((const char *)products + (4u * float_bits(rounded) + base));
        const float w_up = clamped_fma(c.w_p_r, d, c.side);
        const float w_down = clamped_fma(-c.w_p_r, d, c.side);
        const float w_mid = 1.0f - w_up - w_down;           // The three slice weights sum to 1.
        rows[i] = w_mid * t[0] + w_up * t[1] + w_down * t[-1];
    }
}

// This function adds the rows of one thread to a channel.  ``first`` is the first row of the thread in channel 0.
HOST_DEVICE void add_to_sinogram(float *first, int row_stride, int channel, const float *rows) {
    float *address = first + (long long)channel * row_stride;
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) add_atomically(address + i * THREADS, rows[i]);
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
HOST_DEVICE void add_column(const ColumnView &c, const float *rows, Sums &sums, float *first, int row_stride) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        const int channel = c.channel[slot];
        const float w = c.channel_weight[slot];
        if (channel == NO_CHANNEL) continue;
        if (KEEP_SUMS && channel == sums.channel[slot]) {
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) sums.rows[slot][i] += w * rows[i];
            continue;
        }
        if (KEEP_SUMS && sums.channel[slot] != NO_CHANNEL)
            add_to_sinogram(first, row_stride, sums.channel[slot], sums.rows[slot]);
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) sums.rows[slot][i] = w * rows[i];
        sums.channel[slot] = channel;
        if (!KEEP_SUMS) add_to_sinogram(first, row_stride, channel, sums.rows[slot]);
    }
}

// This function adds the sums to the sinogram after the last pixel column of the block.
HOST_DEVICE void finish(const Sums &sums, float *first, int row_stride) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot)
        if (KEEP_SUMS && sums.channel[slot] != NO_CHANNEL)
            add_to_sinogram(first, row_stride, sums.channel[slot], sums.rows[slot]);
}

#if defined(__CUDACC__) || defined(__HIP__)
// Each channel of ``out`` has ``row_stride`` rows, which is a multiple of BLOCK_R.  The kernel also computes the rows
// after the last detector row, and the caller ignores them.
extern "C" __global__ void shared_memory_forward(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const float *m0, const float *w_p_r, const float *elevation_mag, const float *z_offset,
    const int *order, const float *values, float *out,
    int num_views, int num_pixels, int num_channels, int row_stride, int band_len, int slice_start,
    double delta_voxel_slice, double slice_center, double inv_sdd)
{
    __shared__ __align__(16) float products[GROUP * PITCH];
    __shared__ ColumnView columns[BLOCK_P];
    const int v = blockIdx.z * VIEW_GROUP + blockIdx.x % VIEW_GROUP;
    if (v >= num_views) return;
    const int first_row = blockIdx.y * BLOCK_R;
    const int j = threadIdx.x;
    const float j_f = (float)j;
    const Arrays a = {n_p, centers, w_p_c, weight_scale, m0, w_p_r, elevation_mag, z_offset, order, values,
                      num_pixels, num_channels, band_len,
                      (float)(delta_voxel_slice * inv_sdd), (float)inv_sdd, (float)slice_center};
    if (j < BLOCK_P)
        columns[j] = describe_column(a, v, blockIdx.x / VIEW_GROUP * BLOCK_P + j, (float)first_row, (float)slice_start);
    float *first = out + ((long long)v * num_channels * row_stride + first_row + j);
    float rows[ROWS_PER_THREAD];
    Sums sums;
    clear(sums);
    __syncthreads();                      // Every thread reads the values of every pixel column.
#pragma unroll 1
    for (int group = 0; group < BLOCK_P; group += GROUP) {
#pragma unroll
        for (int g = 0; g < GROUP; ++g) {
            const ColumnView c = columns[group + g];
            scale_voxels(values, band_len, c, SLICES_PER_THREAD * j, SLICES_PER_THREAD * j_f, products + g * PITCH);
        }
        __syncthreads();                  // Pass 2 reads products that other threads wrote.
#pragma unroll 1
        for (int g = 0; g < GROUP; ++g) {
            const ColumnView c = columns[group + g];
            compute_rows(c, j_f, products, g * PITCH, rows);
            add_column(c, rows, sums, first, row_stride);
        }
        __syncthreads();                  // The next group overwrites the products.
    }
    finish(sums, first, row_stride);
}
#else
// This function runs the same two passes on the CPU, one thread after another.
extern "C" void shared_memory_forward_cpu(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const float *m0, const float *w_p_r, const float *elevation_mag, const float *z_offset,
    const int *order, const float *values, float *out,
    int num_views, int num_pixels, int num_channels, int row_stride, int band_len, int slice_start,
    double delta_voxel_slice, double slice_center, double inv_sdd)
{
    const Arrays a = {n_p, centers, w_p_c, weight_scale, m0, w_p_r, elevation_mag, z_offset, order, values,
                      num_pixels, num_channels, band_len,
                      (float)(delta_voxel_slice * inv_sdd), (float)inv_sdd, (float)slice_center};
    std::vector<float4> storage(PITCH / 4 + 4);
    float *products = (float *)&storage[2];
    std::vector<Sums> sums(THREADS);
    for (int v = 0; v < num_views; ++v)
        for (int first_row = 0; first_row < row_stride; first_row += BLOCK_R)
            for (int first_q = 0; first_q < num_pixels; first_q += BLOCK_P) {
                float *first = out + ((long long)v * num_channels * row_stride + first_row);
                for (Sums &s : sums) clear(s);
                for (int b = 0; b < BLOCK_P; ++b) {
                    const ColumnView c = describe_column(a, v, first_q + b, (float)first_row, (float)slice_start);
                    // A read outside the stored slices gives NaN, even if its weight is zero.
                    for (float4 &x : storage) x.x = x.y = x.z = x.w = NAN;
                    for (int first_k = 0; first_k < SLICES_PER_THREAD * THREADS; first_k += SLICES_PER_THREAD)
                        scale_voxels(values, band_len, c, first_k, (float)first_k, products);
                    for (int j = 0; j < THREADS; ++j) {
                        float rows[ROWS_PER_THREAD];
                        compute_rows(c, (float)j, products, 0, rows);
                        add_column(c, rows, sums[j], first + j, row_stride);
                    }
                }
                for (int j = 0; j < THREADS; ++j) finish(sums[j], first + j, row_stride);
            }
}
#endif
