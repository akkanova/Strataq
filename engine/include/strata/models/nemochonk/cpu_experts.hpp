// include/strata/models/nemochonk/cpu_experts.hpp - the routed experts that the GPU cannot read, computed on the CPU
// (strata/models/common/cpu_lane.hpp): the GPU publishes a layer's routing, computes the experts it can read, and waits
// for the sum of the others where it needs it.
#pragma once

#include "strata/common/kernels/cpu/relu_expert.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/models/common/cpu_lane.hpp"
#include "strata/models/nemochonk/weights.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

class CpuExperts {
public:
    CpuExperts() = default;
    ~CpuExperts() {
        for (const std::unique_ptr<Port>& port : ports_)
            if (port->box.ready())       // (not after a start that failed)
                port->box.release();     // or a GPU would wait forever for an answer still due, after an error
        lane_.stop();
    }
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    /// Starts the service for the experts of `weights`, read from `source`, for requests of up to `max_tokens` tokens
    /// of each of `devices`, the GPUs of a layer split (or the one GPU).  False (and `err`) when the CPU has no kernel
    /// for them or memory lacks.
    bool start(const Weights& weights, core::ExpertSource& source, int max_tokens, const std::vector<int>& devices,
               std::string& err);

    /// Queues layer `layer`'s request on `stream` of GPU `stage` (its place in `devices`): `x` (latent rows), the
    /// routing `ids` and `w`, and which experts are not the CPU's (`on_gpu`, per expert of the layer: at least 0).
    void publish(size_t stage, int layer, const float* x, const int32_t* ids, const float* w, const int32_t* on_gpu,
                 int n_tok, void* stream);
    /// Queues the wait for the answer to the GPU's last request, and adds each token's sum to its row of `out`.
    void add_answer(size_t stage, float* out, int n_tok, void* stream);

    /// Gets how many experts it has computed, each (layer, expert) once a request.
    int64_t get_computed() const { return computed_.load(std::memory_order_relaxed); }

private:
    void serve(const models::LaneRequest& request, models::LaneAnswer& answer);

    int n_expert_ = 0, k_ = 0, dim_ = 0;
    std::vector<kernels::cpu::CpuReluExpert> experts_;   ///< per layer
    core::ExpertSource* source_ = nullptr;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    std::vector<float> rows_;
    std::atomic<int64_t> computed_{0};
    /// One GPU's requests.
    struct Port {
        models::LaneMailbox box;
        uint32_t seq = 0;   ///< the last one's number
    };
    std::vector<std::unique_ptr<Port>> ports_;
    models::CpuExpertLane lane_;   ///< (last: its thread uses the others)
};

}  // namespace strata::nemochonk
