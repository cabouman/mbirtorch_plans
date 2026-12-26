// This file holds the functions that both shared-memory kernels use.  It compiles as CUDA C++ for NVIDIA GPUs, as HIP
// for AMD GPUs, and as C++ for a test on the CPU.
#pragma once

#if defined(__HIP__) && !defined(__HIPCC_RTC__)
#include <hip/hip_runtime.h>
#endif
#if defined(__CUDACC__) || defined(__HIP__)
#define HOST_DEVICE static __device__ __forceinline__
// These functions return a + b and a * b + c, limited to the range 0 to 1.  Each is one instruction on an NVIDIA GPU.
#ifdef __HIP__
HOST_DEVICE float clamped_sum(float a, float b) { return fminf(fmaxf(a + b, 0.0f), 1.0f); }
HOST_DEVICE float clamped_fma(float a, float b, float c) { return fminf(fmaxf(fmaf(a, b, c), 0.0f), 1.0f); }
// On GPUs such as the MI250X, this is one instruction, and atomicAdd is a loop.  It is correct for normal GPU memory,
// but not for memory that the CPU can change at the same time.
HOST_DEVICE void add_atomically(float *address, float x) { unsafeAtomicAdd(address, x); }
#else
HOST_DEVICE float clamped_sum(float a, float b) {
    float r; asm("add.ftz.sat.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
HOST_DEVICE float clamped_fma(float a, float b, float c) {
    float r; asm("fma.rn.ftz.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r;
}
HOST_DEVICE void add_atomically(float *address, float x) { atomicAdd(address, x); }
#endif
HOST_DEVICE unsigned float_bits(float x) { return (unsigned)__float_as_int(x); }
#else
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#define HOST_DEVICE static inline
struct float4 { float x, y, z, w; };
HOST_DEVICE float clamped_sum(float a, float b) { return std::min(std::max(a + b, 0.0f), 1.0f); }
HOST_DEVICE float clamped_fma(float a, float b, float c) { return std::min(std::max(fmaf(a, b, c), 0.0f), 1.0f); }
HOST_DEVICE unsigned float_bits(float x) { unsigned i; std::memcpy(&i, &x, 4); return i; }
HOST_DEVICE void add_atomically(float *address, float x) { *address += x; }
#endif

// Adding this constant to a float rounds it to the nearest integer.  The low bits of the sum are the integer.
#define ROUND_CONSTANT 12582912.0f
#define ROUND_CONSTANT_BITS 0x4B400000u

// This function rounds x to the nearest integer.
HOST_DEVICE int nearest(float x) { return (int)(float_bits(x + ROUND_CONSTANT) - ROUND_CONSTANT_BITS); }
