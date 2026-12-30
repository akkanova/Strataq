// src/common/experts/expert_uses_test.cpp - the expert map's counts: which cell an expert belongs to, and what a
// call adds.
#include "strata/common/experts/expert_uses.hpp"

#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace {
void check(bool value, const char* description) {
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

int64_t get_sum(const std::vector<int64_t>& values) {
    return std::accumulate(values.begin(), values.end(), (int64_t) 0);
}
}  // namespace

int main() {
    const auto always = [](size_t) { return true; };
    strata::core::ExpertUses uses;
    uses.add_new(nullptr, always);
    check(uses.get_experts() == 0 && uses.get_totals().all.empty(), "nothing before open()");

    // a small model: a cell for each expert, and none for its layer without experts (2 to 4)
    uses.open({0, 1, 5});
    std::vector<uint32_t> counts = {2, 0, 0, 7, 0, 0xffffffffu};
    uses.add_new(counts.data(), [](size_t i) { return i == 0; });
    counts[5] += 3;   // wraps around
    uses.add_new(counts.data(), always);
    uses.add_new(counts.data(), always);
    check(uses.get_totals().all == std::vector<int64_t>{2, 0, 0xffffffffll + 3}, "only new uses are added");
    check(uses.get_totals().vram == std::vector<int64_t>{2, 0, 3}, "VRAM's part is counted apart");

    // 40 layers of 256 experts share the cells evenly, in order
    const size_t experts = 40 * 256;
    std::vector<size_t> numbers(experts);
    std::iota(numbers.begin(), numbers.end(), (size_t) 0);
    uses.open(numbers);
    counts.assign(experts, 1);
    uses.add_new(counts.data(), [&](size_t i) { return i < experts / 2; });
    const auto [all, vram] = uses.get_totals();
    check(all.size() == 576 && get_sum(all) == (int64_t) experts, "open() starts again, and every expert has a cell");
    for (size_t i = 0; i < all.size(); ++i) {
        check(all[i] == 17 || all[i] == 18, "the cells have as many experts, give or take one");
        check(vram[i] == (i < 288 ? all[i] : 0), "the cells follow the experts' order");
    }
    std::puts("expert_uses_test: passed");
    return 0;
}
