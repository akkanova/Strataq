// src/models/glimmer/kernels/cuda/attend_prompt.cu - attend_prompt (layer.hpp): a prompt's attention on tensor cores.
//
// A block takes the 16 query heads of one key and value head, for kTokens tokens that follow one another, a warp a
// token.  They see nearly the same cells, so the block reads these once, kCells at a time, and the next ones are on
// their way while some are computed.  The warp keeps its queries, scores, weights and sums in registers, as
// FlashAttention-2 does.  The weights are relative to the highest score so far; a higher one scales the sums down.
//
// The cells are always cut at multiples of kCells, and cells that a token does not see change none of its bits while
// they are finite (their weight is 0), so how the tokens are cut into calls and blocks does not either.
#include "strata/common/kernels/launch_check.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"

#include <cuda_runtime.h>

#if defined(__HIPCC__)

namespace strata::glimmer {
bool has_attend_prompt() { return false; }
void attend_prompt(const models::KvRows&, int64_t, int64_t, const float*, float*, int, void*) {}
}  // namespace strata::glimmer

#else

#include "strata/common/kernels/mma_card.hpp"
#include "strata/common/kernels/mma_tiles.cuh"

#include <cuda_fp16.h>

#include <cfloat>

namespace strata::glimmer {
namespace {

using models::KvRows;
constexpr int H = kHeads / kKvHeads, D = kHeadDim;   // query heads of a key head, and the elements of each
constexpr int kThreads = 256, kTokens = kThreads / 32, kCells = 32;
constexpr int kPieces = D / 8;                       // 16-byte pieces of a key or a value
constexpr float kWeightScale = 32768.0f;             // so that FP16 holds weights down to 2e-9 of the highest
constexpr float kScoreScale = 0.0883883476f;         // 1 / sqrt(D)
static_assert(H == 16 && D == 128 && 2 * kPieces * kCells % kThreads == 0);

union Memory {
    uint16_t cells[2][2][kCells][D];   // [stage][keys, values]: a row's pieces are where get_piece says
    __half q[kTokens][H][D];           // before the first cells
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using namespace kernels::mma_tiles;

/// Starts to read the keys and values of key head `kv_head` in cells `first` .. into `stage`.
__device__ __forceinline__ void fetch(Memory& m, int stage, const KvRows& kv, int kv_head, int64_t first, int64_t end) {
#pragma unroll
    for (int i = 0; i < kCells * 2 * kPieces / kThreads; ++i) {
        const int id = i * kThreads + threadIdx.x, cell = id / (2 * kPieces), piece = id % (2 * kPieces);
        const int of_value = piece / kPieces, at = piece % kPieces;
        const bool exists = first + cell < end;
        const uint8_t* const row = kv.row(exists ? first + cell : first);
        copy_piece(m.cells[stage][of_value][cell] + get_piece(cell, at),
                   row + ((of_value * kKvHeads + kv_head) * D + at * 8) * sizeof(uint16_t), exists);
    }
    end_copies();
}

__device__ __forceinline__ uint32_t pack_halves(float low, float high) {
    const __half2 v = __floats2half2_rn(low, high);
    return *reinterpret_cast<const uint32_t*>(&v);
}

/// Gets the largest, or the sum, of `v` over the 4 lanes that have a row of a product's tile.
__device__ __forceinline__ float max_of_row(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float sum_of_row(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
#endif

__global__ void __launch_bounds__(kThreads)
attend_prompt_kernel(KvRows kv, int64_t window, int64_t first, int n_tok, const float* __restrict__ all_q,
                     float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t shared[];
    Memory& m = *reinterpret_cast<Memory*>(shared);
    const int kv_head = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int token = blockIdx.y * kTokens + warp, last_token = min((int) (blockIdx.y + 1) * kTokens, n_tok) - 1;
    const bool has_token = token < n_tok;   // (a warp without one goes along with the barriers)
    const float* const q_row = all_q + ((size_t) min(token, last_token) * kHeads + kv_head * H) * D;
#pragma unroll
    for (int i = 0; i < H * D / 32; ++i) {
        const int at = i * 32 + lane, h = at / D, e = at % D;
        m.q[warp][h][get_piece(h, e / 8) + e % 8] = __float2half_rn(q_row[at]);
    }
    __syncthreads();
    constexpr int kSteps = D / 16;
    uint32_t q[kSteps][4];
#pragma unroll
    for (int k = 0; k < kSteps; ++k)
        load_tile(q[k], &m.q[warp][lane % 16][get_piece(lane % 16, k * 2 + lane / 16)]);
    __syncthreads();

    // the token sees cells [begin, end), and the block reads those of all its tokens
    const int64_t end = first + token + 1, begin = max(end - window, (int64_t) 0);
    const int64_t last = first + last_token + 1;
    const int64_t start = max(first + (int64_t) blockIdx.y * kTokens + 1 - window, (int64_t) 0) / kCells * kCells;
    fetch(m, 0, kv, kv_head, start, last);

    // of rows lane / 4 and lane / 4 + 8
    float top[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {};
    float values[kPieces][4] = {};   // [tile of 8 elements]: multiply_tile's sums
    int stage = 0;
    for (int64_t cell = start; cell < last; cell += kCells, stage ^= 1) {
        wait_for_copies();
        __syncthreads();   // the stage has landed, and no warp reads the other one any more
        if (cell + kCells < last)
            fetch(m, stage ^ 1, kv, kv_head, cell + kCells, last);
        if (!has_token || cell >= end || cell + kCells <= begin)
            continue;

        float scores[kCells / 8][4] = {};
#pragma unroll
        for (int c = 0; c < kCells / 8; ++c) {
            const int row = c * 8 + (lane & 7);
#pragma unroll
            for (int k = 0; k < kSteps; k += 2) {
                uint32_t keys[4];   // 8 cells by 32 elements
                load_tile(keys, &m.cells[stage][0][row][get_piece(row, k * 2 + (lane >> 3))]);
                multiply_tile(scores[c], q[k], keys[0], keys[1]);
                multiply_tile(scores[c], q[k + 1], keys[2], keys[3]);
            }
        }
        float new_top[2] = {top[0], top[1]};
        const int from = (int) max(begin - cell, (int64_t) 0), to = (int) min(end - cell, (int64_t) kCells);
        const auto is_seen = [&](int c, int i) {
            const int column = c * 8 + lane % 4 * 2 + i % 2;
            return column >= from && column < to;
        };
#pragma unroll
        for (int c = 0; c < kCells / 8; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                scores[c][i] *= kScoreScale;
                if (is_seen(c, i))
                    new_top[i / 2] = fmaxf(new_top[i / 2], scores[c][i]);
            }
        float fade[2], added[2] = {};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            new_top[r] = max_of_row(new_top[r]);
            fade[r] = expf(top[r] - new_top[r]);
            top[r] = new_top[r];
        }
        uint32_t weights[kCells / 16][4];   // a product's tiles of 8 columns make the next one's of 16
#pragma unroll
        for (int c = 0; c < kCells / 8; ++c)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float w[2];
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    w[j] = is_seen(c, r * 2 + j) ? expf(scores[c][r * 2 + j] - top[r]) * kWeightScale : 0.0f;
                const uint32_t packed = pack_halves(w[0], w[1]);
                weights[c / 2][c % 2 * 2 + r] = packed;
                const __half2 rounded = *reinterpret_cast<const __half2*>(&packed);
                added[r] += __half2float(rounded.x) + __half2float(rounded.y);
            }
#pragma unroll
        for (int r = 0; r < 2; ++r)
            sum[r] = fmaf(sum[r], fade[r], sum_of_row(added[r]));
#pragma unroll
        for (int p = 0; p < kPieces; p += 2) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    values[p + i][j] *= fade[j / 2];
#pragma unroll
            for (int k = 0; k < kCells / 16; ++k) {
                const int row = k * 16 + (lane & 15);
                uint32_t v[4];   // 16 cells by 16 elements
                load_turned_tile(v, &m.cells[stage][1][row][get_piece(row, p + (lane >> 4))]);
                multiply_tile(values[p], weights[k], v[0], v[1]);
                multiply_tile(values[p + 1], weights[k], v[2], v[3]);
            }
        }
    }
    if (!has_token)
        return;
    const float scale[2] = {1.0f / sum[0], 1.0f / sum[1]};
#pragma unroll
    for (int p = 0; p < kPieces; ++p)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int h = kv_head * H + lane / 4 + r * 8, element = p * 8 + lane % 4 * 2;
            *reinterpret_cast<float2*>(out + ((size_t) token * kHeads + h) * D + element) =
                make_float2(values[p][r * 2] * scale[r], values[p][r * 2 + 1] * scale[r]);
        }
#endif
}

}  // namespace

bool has_attend_prompt() { return kernels::get_mma_card().cc >= 80; }

void attend_prompt(const KvRows& kv, int64_t window, int64_t first, const float* q, float* out, int n_tok,
                   void* stream) {
    kernels::check_arguments(kv && kv.bytes == kCellBytes && window > 0 && first >= 0 && q && out && n_tok > 0,
                             "attend_prompt");
    // (the limit is the kernel's, per GPU)
    cudaFuncSetAttribute(attend_prompt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Memory));
    const dim3 blocks(kKvHeads, (unsigned) ((n_tok + kTokens - 1) / kTokens));
    attend_prompt_kernel<<<blocks, kThreads, sizeof(Memory), (cudaStream_t) stream>>>(kv, window, first, n_tok, q, out);
    kernels::check_launch("attend_prompt");
}

}  // namespace strata::glimmer

#endif
