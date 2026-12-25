// This file holds a cone beam back projection kernel that handles each view in two passes.  The same
// source compiles as CUDA C++ for NVIDIA GPUs and as HIP for AMD GPUs.
//
// One block computes BLOCK_P pixel columns and BLOCK_L slices for one batch of views.  Pass 1 adds the
// detector channels of each pixel column, once for each detector row, and stores the row values in shared
// memory.  Pass 2 computes each voxel from three row values.
//
// The weights are the weights of today's kernel in mbirtorch for footprints of at most 3 channels and
// 3 rows, which is a tap radius of 1.  The two passes are ordinary functions.  A CPU build runs the same
// functions in a test.

#if defined(__HIP__) && !defined(__HIPCC_RTC__)
#include <hip/hip_runtime.h>
#endif
#if defined(__CUDACC__) || defined(__HIP__)
#define HOST_DEVICE static __device__ __forceinline__
// This function returns a + b, limited to the range 0 to 1.
#ifdef __HIP__
HOST_DEVICE float clamped_sum(float a, float b) { return fminf(fmaxf(a + b, 0.0f), 1.0f); }
#else
HOST_DEVICE float clamped_sum(float a, float b) {      // This is one instruction on an NVIDIA GPU.
    float r; asm("add.ftz.sat.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
#endif
HOST_DEVICE unsigned float_bits(float x) { return (unsigned)__float_as_int(x); }
#else
#include <algorithm>
#include <cmath>
#include <cstring>
#define HOST_DEVICE static inline
struct float4 { float x, y, z, w; };
HOST_DEVICE float clamped_sum(float a, float b) { return std::min(std::max(a + b, 0.0f), 1.0f); }
HOST_DEVICE unsigned float_bits(float x) { unsigned i; std::memcpy(&i, &x, 4); return i; }
#endif

// The compile command sets the block size:
//   BLOCK_P    the number of pixel columns in one block
//   BLOCK_L    the number of slices in one block
//   BLOCK_W    the number of detector rows that one block stores for each pixel column
//   ROW_ALIGN  a power of two; the first stored row is a multiple of it
#define THREADS_PER_PIXEL 8
#define ROWS_PER_LOAD 4
// The extra 8 values put the four pixel columns of a warp into different memory banks.
#define PITCH (BLOCK_W + 8)
#define SLICES_PER_THREAD (BLOCK_L / THREADS_PER_PIXEL)
#define ROWS_PER_PASS (THREADS_PER_PIXEL * ROWS_PER_LOAD)
#define LOADS_PER_THREAD (BLOCK_W / ROWS_PER_PASS)
// Adding this constant to a float rounds it to the nearest integer.  The low bits of the sum are the integer.
#define ROUND_CONSTANT 12582912.0f
#define ROUND_CONSTANT_BITS 0x4B400000u

struct Arrays {
    const float *n_p; const int *centers; const float *w_p_c; const float *weight_scale;
    const float *m0; const float *w_p_r; const float *elevation_mag; const float *z_offset;
    const float *sino;
    int num_pixels, num_channels, row_stride;
    float slice_step_over_sdd, inv_sdd, slice_center;
};

// These values describe one pixel column in one view.  row0 is the first stored detector row.
struct ColumnView {
    float n_p, w_p_c, weight_scale, m0, w_p_r, elevation_mag, z_offset;
    int center, row0;
};

HOST_DEVICE ColumnView load_column(const Arrays &a, int v, int p, float k_first) {
    const int i = v * a.num_pixels + p;
    ColumnView c;
    c.n_p = a.n_p[i]; c.center = a.centers[i]; c.w_p_c = a.w_p_c[i];
    c.weight_scale = a.weight_scale[i]; c.m0 = a.m0[i]; c.w_p_r = a.w_p_r[i];
    c.elevation_mag = a.elevation_mag[i]; c.z_offset = a.z_offset[v];
    // The first slice needs the row below its center row.  The formula starts one more row below, so float
    // rounding cannot move a read out of the stored rows.
    const float x = (c.m0 + c.w_p_r * k_first - 2.0f) + ROUND_CONSTANT;
    c.row0 = (int)(float_bits(x) - ROUND_CONSTANT_BITS) & ~(ROW_ALIGN - 1);
    return c;
}

// Pass 1: add the three channels for the detector rows of thread j of a pixel column.
HOST_DEVICE void combine_channels(const Arrays &a, const ColumnView &c, const float *view, int j, float *row_values) {
    float4 sum[LOADS_PER_THREAD];
    bool row_ok[LOADS_PER_THREAD];
    const int first = c.row0 + ROWS_PER_LOAD * j;
#pragma unroll
    for (int i = 0; i < LOADS_PER_THREAD; ++i) {
        sum[i].x = sum[i].y = sum[i].z = sum[i].w = 0.0f;
        row_ok[i] = (unsigned)(first + i * ROWS_PER_PASS) < (unsigned)a.row_stride;
    }
    const float half = 0.5f * c.w_p_c + 0.5f;
    const float cap = fminf(c.w_p_c, 1.0f);
#pragma unroll
    for (int tap = -1; tap <= 1; ++tap) {
        const int n = c.center + tap;
        const float w = fminf(half - fabsf(c.n_p - (float)n), cap) * c.weight_scale;
        if (w > 0.0f && (unsigned)n < (unsigned)a.num_channels) {
            const float *src = view + (n * a.row_stride + first);
#pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD; ++i) {
                if (row_ok[i]) {
                    const float4 x = *(const float4 *)(src + i * ROWS_PER_PASS);
                    sum[i].x += w * x.x; sum[i].y += w * x.y; sum[i].z += w * x.z; sum[i].w += w * x.w;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < LOADS_PER_THREAD; ++i)
        *(float4 *)(row_values + ROWS_PER_LOAD * j + i * ROWS_PER_PASS) = sum[i];
}

// Pass 2: add this view to the slices of thread j.  k_j is the first slice of the thread.  row_values points
// to the stored rows of the whole block, and the rows of this pixel column start at column_offset.
HOST_DEVICE void add_slices(const Arrays &a, const ColumnView &c, float k_j, const float *row_values,
                            unsigned column_offset, float *acc) {
    const float pos0 = (c.m0 + c.w_p_r * k_j) - (float)c.row0;
    const float step = THREADS_PER_PIXEL * c.w_p_r;
    const float half = 0.5f * c.w_p_r - 0.5f;
    const unsigned base = 4u * column_offset - 4u * ROUND_CONSTANT_BITS;       // This is an offset in bytes.
    const float slope0 = c.elevation_mag * (a.slice_step_over_sdd * (k_j - a.slice_center) + c.z_offset * a.inv_sdd);
    const float slope1 = c.elevation_mag * (a.slice_step_over_sdd * THREADS_PER_PIXEL);
#pragma unroll
    for (int s = 0; s < SLICES_PER_THREAD; ++s) {
        const float pos = pos0 + step * (float)s;
        const float rounded = pos + ROUND_CONSTANT;
        const float d = pos - (rounded - ROUND_CONSTANT);
        const float *t = (const float *)((const char *)row_values + (4u * float_bits(rounded) + base));
        const float w_up = clamped_sum(half, d);
        const float w_down = clamped_sum(half, -d);
        const float w_mid = c.w_p_r - w_up - w_down;          // The three row weights sum to w_p_r.
        const float total = w_mid * t[0] + w_up * t[1] + w_down * t[-1];
        const float slope = slope0 + slope1 * (float)s;
        acc[s] += sqrtf(slope * slope + 1.0f) * total;
    }
}

#if defined(__CUDACC__) || defined(__HIP__)
extern "C" __global__ void shared_memory_back(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const float *m0, const float *w_p_r, const float *elevation_mag, const float *z_offset,
    const float *sino, float *out,
    int num_views, int num_pixels, int num_channels, int row_stride, int band_len, int slice_start,
    double delta_voxel_slice, double slice_center, double inv_sdd, int accumulate)
{
    __shared__ __align__(16) float row_values[BLOCK_P * PITCH];
    const Arrays a = {n_p, centers, w_p_c, weight_scale, m0, w_p_r, elevation_mag, z_offset, sino,
                      num_pixels, num_channels, row_stride,
                      (float)(delta_voxel_slice * inv_sdd), (float)inv_sdd, (float)slice_center};
    const int column = threadIdx.x / THREADS_PER_PIXEL;
    const int j = threadIdx.x % THREADS_PER_PIXEL;
    const int p_true = blockIdx.x * BLOCK_P + column;
    const int p = p_true < num_pixels ? p_true : num_pixels - 1;
    const int l_first = blockIdx.y * BLOCK_L;
    const float k_first = (float)(slice_start + l_first);
    const float k_j = (float)(slice_start + l_first + j);
    float acc[SLICES_PER_THREAD];
#pragma unroll
    for (int s = 0; s < SLICES_PER_THREAD; ++s) acc[s] = 0.0f;
    for (int v = 0; v < num_views; ++v) {
        const ColumnView c = load_column(a, v, p, k_first);
        combine_channels(a, c, sino + (long long)v * (num_channels * row_stride), j, row_values + column * PITCH);
        __syncthreads();                  // Pass 2 reads rows that other threads wrote.
        add_slices(a, c, k_j, row_values, column * PITCH, acc);
        __syncthreads();                  // The next view overwrites the rows.
    }
    if (p_true < num_pixels) {
        float *dst = out + (long long)p * band_len + l_first + j;
#pragma unroll
        for (int s = 0; s < SLICES_PER_THREAD; ++s)
            if (l_first + j + s * THREADS_PER_PIXEL < band_len)
                dst[s * THREADS_PER_PIXEL] = accumulate ? dst[s * THREADS_PER_PIXEL] + acc[s] : acc[s];
    }
}
#else
// This function runs the same two passes on the CPU, one pixel column and one thread at a time.
extern "C" void shared_memory_back_cpu(
    const float *n_p, const int *centers, const float *w_p_c, const float *weight_scale,
    const float *m0, const float *w_p_r, const float *elevation_mag, const float *z_offset,
    const float *sino, float *out,
    int num_views, int num_pixels, int num_channels, int row_stride, int band_len, int slice_start,
    double delta_voxel_slice, double slice_center, double inv_sdd, int accumulate)
{
    const Arrays a = {n_p, centers, w_p_c, weight_scale, m0, w_p_r, elevation_mag, z_offset, sino,
                      num_pixels, num_channels, row_stride,
                      (float)(delta_voxel_slice * inv_sdd), (float)inv_sdd, (float)slice_center};
    const int guard = PITCH - BLOCK_W;
    alignas(16) float stored[guard + PITCH];
    float *row_values = stored + guard;
    for (int p = 0; p < num_pixels; ++p)
        for (int l_first = 0; l_first < band_len; l_first += BLOCK_L) {
            float acc[THREADS_PER_PIXEL][SLICES_PER_THREAD] = {};
            for (int v = 0; v < num_views; ++v) {
                const ColumnView c = load_column(a, v, p, (float)(slice_start + l_first));
                // A read outside the stored rows gives NaN, even if its weight is zero.
                for (float &x : stored) x = NAN;
                for (int j = 0; j < THREADS_PER_PIXEL; ++j)
                    combine_channels(a, c, sino + (long long)v * (num_channels * row_stride), j, row_values);
                for (int j = 0; j < THREADS_PER_PIXEL; ++j)
                    add_slices(a, c, (float)(slice_start + l_first + j), row_values, 0, acc[j]);
            }
            for (int l = l_first; l < std::min(l_first + BLOCK_L, band_len); ++l) {
                float &dst = out[(long long)p * band_len + l];
                const float x = acc[(l - l_first) % THREADS_PER_PIXEL][(l - l_first) / THREADS_PER_PIXEL];
                dst = accumulate ? dst + x : x;
            }
        }
}
#endif
