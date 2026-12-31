// include/strata/models/common/hand_offs.hpp - how the cards of a layer split run the same tokens one after another:
// each hands the residual to the next through page-locked memory.
#pragma once

#include "strata/base/gpu/runtime.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace strata::models {

struct FreeHostMemory {
    void operator()(float* p) const { core::gpu_host_free(p); }
};
using HostFloats = std::unique_ptr<float, FreeHostMemory>;

/// Makes page-locked memory for `count` floats; null without room.
inline HostFloats make_host_floats(size_t count) {
    void* on_gpu = nullptr;
    return HostFloats((float*) core::gpu_host_alloc_mapped(count * sizeof(float), &on_gpu));
}

/// The memory between the cards of a layer split, and the order in which they run.
class HandOffs {
public:
    /// Makes the memory between `cards` cards, for `floats` floats each; false without room.
    bool init(size_t cards, size_t floats) {
        while (memory_.size() + 1 < cards) {
            memory_.push_back(make_host_floats(floats));
            if (!memory_.back())
                return false;
        }
        return true;
    }
    /// Calls `run(k, from, to)` for each card in turn while it returns true: card k takes the residual from `from`
    /// (the first card: null) and leaves it at `to` (the last one: null), complete when `run` returns.  Gets the card
    /// that failed, or the number of cards.  The next call needs the last card to have finished: nothing then still
    /// reads the memory.
    template <class Run> size_t run_cards(Run run) const {
        for (size_t k = 0; k <= memory_.size(); ++k)
            if (!run(k, k > 0 ? memory_[k - 1].get() : nullptr, k < memory_.size() ? memory_[k].get() : nullptr))
                return k;
        return memory_.size() + 1;
    }

private:
    std::vector<HostFloats> memory_;
};

}  // namespace strata::models
