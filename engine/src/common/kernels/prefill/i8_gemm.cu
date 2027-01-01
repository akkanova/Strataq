// src/common/kernels/prefill/i8_gemm.cu - see include/strata/common/kernels/prefill/i8_gemm.hpp.
//
// A block computes a tile of kTokens by kRows sums.  It takes the rows' values kI8Step at a time, and the next ones
// are on their way while some are multiplied.  Each of its warps keeps the 32-bit sums of its part of the tile in
// registers, and scales them once at the end.
#include "strata/common/kernels/prefill/i8_gemm.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/dequant_bf16.hpp"
#include "strata/common/kernels/i8_rows.cuh"
#include "strata/common/kernels/int8_mma.cuh"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/mma_card.hpp"
#include "strata/common/kernels/mma_tiles.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace strata::prefill {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }

template <class T>
__global__ void __launch_bounds__(kThreads)
quantize_rows_kernel(const T* __restrict__ x, int64_t cols, I8Rows out) {
    __shared__ float tops[kThreads / 32];
    const size_t row = blockIdx.x;
    const T* const v = x + row * cols;
    float top = 0.0f;
    for (int64_t i = threadIdx.x; i < cols; i += kThreads)
        top = fmaxf(top, fabsf(to_float(v[i])));
    top = kernels::max_of_block(top, tops);
    const float steps = kernels::get_i8_steps(top);
    for (int64_t i = (int64_t) threadIdx.x * 4; i < cols; i += kThreads * 4)
        *reinterpret_cast<uint32_t*>(out.codes + row * cols + i) =
            kernels::round_to_i8(to_float(v[i]), to_float(v[i + 1]), to_float(v[i + 2]), to_float(v[i + 3]), steps);
    if (threadIdx.x == 0)
        out.scales[row] = kernels::get_i8_scale(top);
}

template <class T> void quantize_rows(const T* x, int64_t rows, int64_t cols, const I8Rows& out, void* stream) {
    kernels::check_arguments(x && out.codes && out.scales && rows > 0 && cols > 0 && cols % kI8Step == 0,
                             "quantize_rows_i8");
    quantize_rows_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(x, cols, out);
    kernels::check_launch("quantize_rows_i8");
}

constexpr int kTokens = 128, kRows = 128;   // of a block's tile
constexpr int kTokenWarps = 4, kRowWarps = 2;
constexpr int kTokenTiles = kTokens / kTokenWarps / 16, kRowTiles = kRows / kRowWarps / 8;   // of a warp's products
constexpr int kPieces = kI8Step / 16;
static_assert(kTokenWarps * kRowWarps * 32 == kThreads && (kTokens + kRows) * kPieces % kThreads == 0);

struct Memory {
    uint8_t x[2][kTokens][kI8Step], w[2][kRows][kI8Step];   // [stage]: a row's pieces are where get_piece says
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using namespace kernels::mma_tiles;

/// Gets where piece `piece` of 16 bytes of row `row` starts in the row.
__device__ __forceinline__ int get_byte(int row, int piece) { return get_piece(row, piece) * 2; }
#endif

__global__ void __launch_bounds__(kThreads)
multiply_i8_kernel(I8Rows x, I8Rows w, float* __restrict__ y, int n_tok, int64_t n_in, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t shared[];
    Memory& m = *reinterpret_cast<Memory*>(shared);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int first_token = blockIdx.x * kTokens, first_row = blockIdx.y * kRows;
    const auto fetch = [&](int stage, int64_t at) {
#pragma unroll
        for (int i = 0; i < (kTokens + kRows) * kPieces / kThreads; ++i) {
            const int id = i * kThreads + threadIdx.x, piece = id % kPieces;
            int row = id / kPieces;
            if (row < kTokens) {
                const bool exists = first_token + row < n_tok;
                copy_piece(m.x[stage][row] + get_byte(row, piece),
                           x.codes + (size_t) (exists ? first_token + row : 0) * n_in + at + piece * 16, exists);
            } else {
                row -= kTokens;
                copy_piece(m.w[stage][row] + get_byte(row, piece),
                           w.codes + (size_t) (first_row + row) * n_in + at + piece * 16, true);
            }
        }
        end_copies();
    };
    const int my_token = warp / kRowWarps * (kTokens / kTokenWarps), my_row = warp % kRowWarps * (kRows / kRowWarps);
    int sums[kTokenTiles][kRowTiles][4] = {};
    fetch(0, 0);
    int stage = 0;
    for (int64_t at = 0; at < n_in; at += kI8Step, stage ^= 1) {
        wait_for_copies();
        __syncthreads();   // the stage has landed, and no warp reads the other one any more
        if (at + kI8Step < n_in)
            fetch(stage ^ 1, at + kI8Step);
#pragma unroll
        for (int k = 0; k < kI8Step / 32; k += 2) {   // two products' depth
            uint32_t a[2][kTokenTiles][4];
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int t = 0; t < kTokenTiles; ++t) {
                    const int row = my_token + t * 16 + lane % 16;
                    load_tile(a[s][t], &m.x[stage][row][get_byte(row, (k + s) * 2 + lane / 16)]);
                }
#pragma unroll
            for (int r = 0; r < kRowTiles; ++r) {
                const int row = my_row + r * 8 + lane % 8;
                uint32_t b[4];   // 8 rows by 64 values
                load_tile(b, &m.w[stage][row][get_byte(row, k * 2 + lane / 8)]);
#pragma unroll
                for (int t = 0; t < kTokenTiles; ++t) {
                    kernels::add_mma_k32(sums[t][r], a[0][t], b[0], b[1]);
                    kernels::add_mma_k32(sums[t][r], a[1][t], b[2], b[3]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kTokenTiles; ++t)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int token = first_token + my_token + t * 16 + lane / 4 + i * 8;
            if (token >= n_tok)
                continue;
            const float scale = x.scales[token];
#pragma unroll
            for (int r = 0; r < kRowTiles; ++r) {
                const int row = first_row + my_row + r * 8 + lane % 4 * 2;
                const float2 scales = *reinterpret_cast<const float2*>(w.scales + row);
                *reinterpret_cast<float2*>(y + (size_t) token * ldy + row) =
                    make_float2((float) sums[t][r][i * 2] * scale * scales.x,
                                (float) sums[t][r][i * 2 + 1] * scale * scales.y);
            }
        }
#endif
}

}  // namespace

bool has_i8_gemm() { return kernels::get_mma_card().cc >= 80; }

void quantize_rows_i8(const uint16_t* x, int64_t rows, int64_t cols, const I8Rows& out, void* stream) {
    quantize_rows((const __half*) x, rows, cols, out, stream);
}
void quantize_rows_i8(const float* x, int64_t rows, int64_t cols, const I8Rows& out, void* stream) {
    quantize_rows(x, rows, cols, out, stream);
}

void multiply_i8(const I8Rows& x, const I8Rows& w, float* y, int64_t n_tok, int64_t n_out, int64_t n_in, int64_t ldy,
                 void* stream) {
    // (at most 127 * 127 a product: the sums of 133,000 values fit in 32 bits)
    kernels::check_arguments(x.codes && x.scales && w.codes && w.scales && y && n_tok > 0 && n_out > 0 &&
                             n_out % kRows == 0 && n_in > 0 && n_in % kI8Step == 0 && n_in <= 1 << 17 && ldy >= n_out &&
                             ldy % 2 == 0, "multiply_i8");
    // (the limit is the kernel's, per GPU)
    cudaFuncSetAttribute(multiply_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Memory));
    const dim3 blocks((unsigned) ((n_tok + kTokens - 1) / kTokens), (unsigned) (n_out / kRows));
    multiply_i8_kernel<<<blocks, kThreads, sizeof(Memory), (cudaStream_t) stream>>>(x, w, y, (int) n_tok, n_in, ldy);
    kernels::check_launch("multiply_i8");
}

I8Gemm::~I8Gemm() {
    const core::OnDevice on(device_);
    for (void* p : {(void*) weights_.codes, (void*) weights_.scales, (void*) halves_})
        core::gpu_free(p);
}

bool I8Gemm::init(void* stream, int64_t weights, std::string& err) {
    cudaGetDevice(&device_);
    stream_ = stream;
    size_ = weights;
    weights_ = {(int8_t*) core::gpu_alloc((size_t) weights),
                (float*) core::gpu_alloc((size_t) (weights / kI8Step) * sizeof(float))};
    halves_ = (uint16_t*) core::gpu_alloc((size_t) weights * sizeof(uint16_t));
    if (weights_.codes && weights_.scales && halves_)
        return true;
    err = "the GPU has no room for the buffers of a prompt's products";
    return false;
}

void I8Gemm::native(const I8Rows& x, int ggml_type, const void* blocks, float* y, int64_t n_tok, int64_t n_out,
                    int64_t n_in) {
    const core::OnDevice on(device_);
    const int64_t most = size_ / n_in / kI8Step * kI8Step;
    kernels::check_arguments(most > 0, "I8Gemm::native");
    for (int64_t first = 0; first < n_out; first += most) {
        const int64_t rows = std::min(most, n_out - first);
        if (!kernels::dequant_i8(ggml_type, blocks, first, rows, n_in, weights_.codes, weights_.scales, stream_)) {
            kernels::dequant_f16(ggml_type, blocks, first, rows, n_in, halves_, stream_);
            quantize_rows_i8(halves_, rows, n_in, weights_, stream_);
        }
        multiply_i8(x, weights_, y + first, n_tok, rows, n_in, n_out, stream_);
    }
}

}  // namespace strata::prefill
