// include/strata/common/kernels/mma_tiles.cuh - matrix tiles on the tensor cores of NVIDIA cards from compute
// capability 8.0 on (mma_card.hpp): a warp loads tiles from shared memory and multiplies them with FP32 sums.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace strata::kernels::mma_tiles {

/// Gets where the 8 values of piece `piece` of row `row` start in the row, in shared memory: the pieces turn with the
/// row, so that the rows that a warp loads together lie in different banks.
__device__ __forceinline__ int get_piece(int row, int piece) { return (piece ^ (row & 7)) * 8; }

__device__ __forceinline__ unsigned get_shared_address(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

/// Loads the 8 FP16 (or 16 int8) values at each lane's `p`: four tiles of 8 rows of 16 bytes, of which lanes
/// 8 i .. 8 i + 7 name the rows of the i-th.
__device__ __forceinline__ void load_tile(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(p)));
}
/// The same with each tile transposed.
__device__ __forceinline__ void load_turned_tile(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(p)));
}
/// sums[16][8] += a[16][16] b[16][8]; lane l has rows l / 4 and l / 4 + 8, columns l % 4 * 2 and the next one.
__device__ __forceinline__ void multiply_tile(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Starts to copy 16 bytes of the GPU's memory to shared memory; `exists` false: writes zeros.
__device__ __forceinline__ void copy_piece(void* to, const void* from, bool exists) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(get_shared_address(to)), "l"(from),
                 "r"(exists ? 16 : 0) : "memory");
}
__device__ __forceinline__ void end_copies() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void wait_for_copies() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

}  // namespace strata::kernels::mma_tiles

#endif
