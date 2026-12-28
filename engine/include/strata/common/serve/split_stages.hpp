// include/strata/common/serve/split_stages.hpp - the start options that every engine with a layer split takes: which
// GPUs run its stages (one stage per card, or several on one GPU as a test) and where they cut the model's layers.  No
// GPU (split_stages_test.cpp); fill_split_cuts (paged_engine.hpp) finds the cuts of --layer-split auto.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::serve {

/// The options as given.
struct SplitOptions {
    std::string layer_split;    ///< --layer-split: "auto" or the first layer of each later stage; empty: one GPU
    std::string split_device;   ///< --split-device: the later stages' GPUs; empty: the ones after the first
};

/// The stages that the options ask for, in the order of their layers.
struct SplitStages {
    std::vector<int> devices;    ///< each stage's GPU; empty: every GPU the runtime finds (fill_split_devices)
    std::vector<int64_t> cuts;   ///< each later stage's first layer; empty: to be planned
};

/// Reads `o`, which names a split, into `stages`, before the GPU runtime starts; fill_split_devices then checks them.
/// `gpus` are the GPUs the user chose (empty: no choice).  Gets why it cannot, or "".
std::string read_split_stages(const SplitOptions& o, const std::vector<int>& gpus, SplitStages& stages);
/// Gives stages without devices all the runtime's `gpu_count` GPUs.  Gets why these stages cannot run, or "".
std::string fill_split_devices(SplitStages& stages, int gpu_count);
/// Gets why `cuts` do not share a model of `n_layers` layers among `n_stages` stages, or "".
std::string find_cuts_problem(const std::vector<int64_t>& cuts, size_t n_stages, int64_t n_layers);
/// Gets the layers [first, second) of card `k` when each later card starts at its entry of `cuts`.
inline std::pair<int64_t, int64_t> get_card_layers(const std::vector<int64_t>& cuts, size_t k, int64_t n_layers) {
    return {k == 0 ? 0 : cuts[k - 1], k < cuts.size() ? cuts[k] : n_layers};
}

/// Tells whether `cuts` are first layers that rise inside a model of `n_layers`, so that every card has a layer.
inline bool is_layer_cut(const std::vector<int64_t>& cuts, int64_t n_layers) {
    int64_t before = 0;
    for (const int64_t first : cuts) {
        if (first <= before || first >= n_layers)
            return false;
        before = first;
    }
    return true;
}

}  // namespace strata::serve
