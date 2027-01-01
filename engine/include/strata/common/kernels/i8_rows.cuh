// include/strata/common/kernels/i8_rows.cuh - how a kernel rounds a row to 255 steps (I8Rows, prefill/i8_gemm.hpp): the
// row's largest magnitude becomes 127 of them.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::kernels {

__device__ __forceinline__ float get_i8_scale(float top) { return top / 127.0f; }
__device__ __forceinline__ float get_i8_steps(float top) { return top > 0.0f ? 127.0f / top : 0.0f; }

/// Packs four values of a row whose steps are get_i8_steps'.
__device__ __forceinline__ uint32_t round_to_i8(float a, float b, float c, float d, float steps) {
    const auto round = [=](float v) { return (uint32_t) __float2int_rn(v * steps) & 0xffu; };
    return round(a) | round(b) << 8 | round(c) << 16 | round(d) << 24;
}

/// Gets the largest `v` of a block of 256 threads; `tops`: shared memory.
__device__ __forceinline__ float max_of_block(float v, float (&tops)[8]) {
#pragma unroll
    for (int lanes = 16; lanes > 0; lanes >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, lanes));
    if (threadIdx.x % 32 == 0)
        tops[threadIdx.x / 32] = v;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v = fmaxf(v, tops[i]);
    return v;
}

}  // namespace strata::kernels
