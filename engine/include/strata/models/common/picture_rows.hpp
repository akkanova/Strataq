// include/strata/models/common/picture_rows.hpp - a run's picture tokens, which read the rows of the picture reader in
// place of their embeddings.
#pragma once

#include "strata/base/gpu/runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::models {

/// The pictures of a run's tokens.  Each token has a pointer to the row of a picture that the run reads instead of the
/// token's embedding (n_embd floats in RAM, which must stay there until the queued work is done), or a null pointer if
/// it is no picture's.  Without pictures the whole array may be null.
using PictureRows = const float* const*;

/// Queues the copies of the pictures' rows over those of the run's `n` embeddings `out`, [n][n_embd] on the GPU.
inline void copy_picture_rows(PictureRows pictures, int n, int64_t n_embd, float* out, void* stream) {
    const size_t N = (size_t) n_embd;
    for (int first = 0, end = 0; pictures && first < n; first = end) {
        end = first + 1;
        if (!pictures[first])
            continue;
        while (end < n && pictures[end] == pictures[end - 1] + N)   // (a picture's rows follow one another)
            ++end;
        const size_t bytes = (size_t) (end - first) * N * sizeof(float);
        core::gpu_copy_2d_async(out + (size_t) first * N, bytes, pictures[first], bytes, bytes, 1, stream);
    }
}

}  // namespace strata::models
