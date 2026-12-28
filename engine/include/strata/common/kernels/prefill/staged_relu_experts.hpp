// include/strata/common/kernels/prefill/staged_relu_experts.hpp - a prompt's routed experts without a gate matrix
// (Mistral 5 NemoChonk's) on NVIDIA's int8 tensor cores, through llama.cpp's MMQ kernels (moe_mmq.hpp).
//
// Each expert that a prompt's piece uses goes once into a staging buffer on the GPU, from the GPU's pool or from RAM,
// and is multiplied there with all of its tokens.  The copies from RAM run beside the products of earlier experts.
// (native_expert_grouped reads an expert's weights again for every token, over PCIe when they are in RAM.)
#pragma once

#include "strata/common/kernels/iq_kernels.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::prefill {

/// Where the GPU can read an expert's weights.
struct ExpertPlace {
    const uint8_t* at = nullptr;   ///< null: nowhere
    bool in_ram = false;           ///< in page-locked host memory, over the GPU's link
};

class StagedReluExperts {
public:
    StagedReluExperts();
    ~StagedReluExperts();
    StagedReluExperts(const StagedReluExperts&) = delete;
    StagedReluExperts& operator=(const StagedReluExperts&) = delete;

    /// Tells whether this build and the GPUs have the kernels for experts of `layout`.
    static bool takes(const kernels::NativeExpertLayout& layout);

    /// Makes the buffers on the current GPU for up to `max_tokens` tokens of `k` experts each, whose layouts are
    /// `layouts` (alike in their widths).
    bool init(const std::vector<kernels::NativeExpertLayout>& layouts, int max_tokens, int k, std::string& err);
    uint64_t get_gpu_bytes() const;

    /// Queues the experts of `n_tok` tokens on `stream`.  Entry t * k + j is token t's j-th expert, ids[t * k + j] on
    /// the host; `places`: where each of the layer's `n_expert` experts is; `x`: [n_tok][n_embd] on the GPU.  Writes
    /// each entry's output to its row of `out`, [n_tok * k][n_embd], but leaves out the experts that are nowhere.
    void run(const kernels::NativeExpertLayout& layout, const int32_t* ids, int n_tok, int k, const ExpertPlace* places,
             int n_expert, const float* x, float* out, void* stream);

private:
    struct Buffers;
    std::unique_ptr<Buffers> b_;
};

}  // namespace strata::prefill
