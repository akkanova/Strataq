// src/common/serve/split_stages_test.cpp - which GPUs and cuts --layer-split and --split-device ask for.
#include "strata/common/serve/split_stages.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::serve;

namespace {

void check(bool ok, const char* what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

/// Tells whether the options give these stages.
bool gives(const SplitOptions& o, const std::vector<int>& gpus, const std::vector<int>& devices,
           const std::vector<int64_t>& cuts) {
    SplitStages stages;
    return read_split_stages(o, gpus, stages).empty() && stages.devices == devices && stages.cuts == cuts &&
           fill_split_devices(stages, 4).empty();
}

bool is_refused(const SplitOptions& o, const std::vector<int>& gpus) {
    SplitStages stages;
    return !read_split_stages(o, gpus, stages).empty() || !fill_split_devices(stages, 4).empty();
}

}  // namespace

int main() {
    check(gives({"auto", ""}, {}, {}, {}), "auto alone: every GPU, cuts to be planned");
    check(gives({"auto", ""}, {2, 0}, {2, 0}, {}), "auto on the GPUs the user chose, in that order");
    check(gives({"12", ""}, {}, {0, 1}, {12}), "one cut: GPUs 0 and 1");
    check(gives({"12,24", ""}, {}, {0, 1, 2}, {12, 24}), "two cuts: GPUs 0 to 2");
    check(gives({"12", "0"}, {}, {0, 0}, {12}), "two stages on one GPU");
    check(gives({"12,24", "3,1"}, {2}, {2, 3, 1}, {12, 24}), "the later stages' GPUs after the chosen first one");
    check(is_refused({"12,24", "1"}, {}), "a cut too many");
    check(is_refused({"12", ""}, {0, 1, 2}), "a GPU too many");
    check(is_refused({"12", "4"}, {}) && is_refused({"12", "-1"}, {}) && is_refused({"12,24,30,36", ""}, {}),
          "GPUs that are not there");
    check(is_refused({"half", ""}, {}) && is_refused({"auto", "x"}, {}), "words that are no numbers");

    SplitStages stages;
    check(fill_split_devices(stages, 3).empty() && stages.devices == std::vector<int>{0, 1, 2}, "every GPU there is");
    stages = {};
    check(!fill_split_devices(stages, 1).empty(), "one GPU cannot share the layers");

    check(find_cuts_problem({12, 24}, 3, 40).empty(), "cuts inside the model");
    check(!find_cuts_problem({24, 12}, 3, 40).empty() && !find_cuts_problem({0}, 2, 40).empty() &&
              !find_cuts_problem({40}, 2, 40).empty(), "cuts that leave a stage no layer");
    check(!find_cuts_problem({}, 2, 40).empty(), "no cut found");
    using Layers = std::pair<int64_t, int64_t>;
    check(get_card_layers({12, 24}, 0, 40) == Layers{0, 12} && get_card_layers({12, 24}, 1, 40) == Layers{12, 24} &&
              get_card_layers({12, 24}, 2, 40) == Layers{24, 40} && get_card_layers({}, 0, 40) == Layers{0, 40},
          "each card's layers");
    std::puts("split_stages_test: PASS");
    return 0;
}
