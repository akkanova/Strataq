// src/common/serve/split_stages.cpp - see include/strata/common/serve/split_stages.hpp.
#include "strata/common/serve/split_stages.hpp"

#include "strata/common/serve/request.hpp"

namespace strata::serve {

std::string read_split_stages(const SplitOptions& o, const std::vector<int>& gpus, SplitStages& stages) {
    stages = {gpus, {}};
    std::string err;
    if (o.layer_split != "auto" && !parse_i64_list(o.layer_split.c_str(), stages.cuts, err))
        return "--layer-split: " + err;
    const int first = gpus.empty() ? 0 : gpus[0];
    if (!o.split_device.empty()) {
        std::vector<int64_t> later;
        if (!parse_i64_list(o.split_device.c_str(), later, err))
            return "--split-device: " + err;
        stages.devices = {first};
        stages.devices.insert(stages.devices.end(), later.begin(), later.end());
    } else if (gpus.size() < 2) {
        stages.devices.clear();
        if (!stages.cuts.empty())
            stages.devices.push_back(first);
        for (size_t i = 0; i < stages.cuts.size(); ++i)
            stages.devices.push_back((int) i + 1);
    }
    return {};
}

std::string fill_split_devices(SplitStages& stages, int gpu_count) {
    if (stages.devices.empty())
        for (int i = 0; i < gpu_count; ++i)
            stages.devices.push_back(i);
    if (stages.devices.size() < 2)
        return "a layer split needs at least two GPUs";
    if (!stages.cuts.empty() && stages.cuts.size() + 1 != stages.devices.size())
        return "the layer split needs one more stage than cuts";
    for (const int device : stages.devices)
        if (device < 0 || device >= gpu_count)
            return "the layer split names GPU " + std::to_string(device) + ", but the last one is GPU " +
                   std::to_string(gpu_count - 1);
    return {};
}

std::string find_cuts_problem(const std::vector<int64_t>& cuts, size_t n_stages, int64_t n_layers) {
    if (cuts.size() + 1 != n_stages)
        return "the planner found no cut for these stages";
    return is_layer_cut(cuts, n_layers) ? "" : "layer cuts must increase strictly inside the trunk";
}

}  // namespace strata::serve
