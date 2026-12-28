// tests/nemochonk/split_compare.cpp - checks the NemoChonk engine's layer split: the same tokens through a Model of
// every layer and through two that share the layers must give scores of the same bits.  Two GPUs read the prompt in
// steps of a few tokens: for longer pieces cuBLAS picks its kernels by the GPU, and they round differently.
// Then the first GPU lends the last one every other expert of its layers (LentExperts), whose outputs are added up in
// another order: the scores may differ by rounding.
//
//     split_compare MODEL.gguf CUT [FIRST_GPU LAST_GPU]
//
// The model's experts must fit on LAST_GPU twice (once when FIRST_GPU is another): a few layers of
// make_synthetic_model's, or a file cut down to a few layers.
#include "loaded_model.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/core/gpu_defaults.hpp"

#include <algorithm>
#include <deque>

using namespace nemochonk_test;
using namespace gpu_test;

namespace {

constexpr int kPrompt = 700, kSteps = 12, kPromptTokens = 512;
constexpr double kLentLimit = 5e-2;

/// A model on one GPU or two, with one conversation.
class Stages {
public:
    bool load(const std::string& path, const std::vector<LayerRange>& ranges, const std::vector<int>& devices,
              std::string& err) {
        for (size_t s = 0; s < ranges.size(); ++s) {
            const strata::core::OnDevice on(devices[s]);
            Model& m = models_.emplace_back();
            if (!m.load(path, "", kPromptTokens, kPrompt + 64, err, ranges[s]))
                return false;
            places_.push_back(load_experts(m.weights(), ranges[s], memory_.emplace_back(), [](auto&&...) {}, err));
            if (!m.set_expert_places(places_[s], err) ||
                (s > 0 && !models_[s - 1].set_next(m, err)))
                return false;
            states_.push_back(make_state(m.geometry(), ranges[s], kPrompt + 64, memory_[s]));
        }
        return true;
    }
    /// Takes the odd experts from the last model, for lend_odd_experts to give back.
    bool take_odd_experts(int lender, std::string& err) {
        Model& last = models_.back();
        std::vector<strata::kernels::NativeExpertLayout> layouts;
        for (const LayerWeights& w : last.weights().layers())
            layouts.push_back(w.moe.expert);
        const size_t n_expert = (size_t) last.geometry().n_expert;
        const LayerRange range = last.layers();
        std::vector<ExpertPlace> own = places_.back(), lent;
        {
            const strata::core::OnDevice on(lender);
            lent = lender == last.device() ? own : load_experts(last.weights(), range, memory_.emplace_back(),
                                                                [](auto&&...) {}, err);
        }
        std::vector<uint8_t> is_lent;
        for (size_t i = 0; i < own.size(); ++i) {
            is_lent.push_back(i % n_expert % 2 == 1 && own[i].at);
            lent_at_.push_back(is_lent[i] ? lent[i].at : nullptr);
            if (is_lent[i])
                own[i] = {};
        }
        const strata::core::OnDevice on(last.device());
        last.set_lenders({&lent_});
        return lent_.init(last.geometry(), layouts, lender, kPromptTokens, kWindowTokens, err) &&
               last.set_expert_places(own, err, is_lent);
    }
    bool take_back(std::string& err) { return lent_.set_addresses({}, err); }
    /// Lets the lender compute them.
    bool lend_odd_experts(std::string& err) { return lent_.set_addresses(lent_at_, err); }
    /// Runs `tokens`, which follow `first` others; the first `kept` stay.  Gets the scores after the last `rows`.
    std::vector<float> run(const std::vector<int32_t>& tokens, int64_t first, int kept, int rows) {
        const int n = (int) tokens.size();
        for (size_t s = 0; s < models_.size(); ++s)
            models_[s].run({{&states_[s], first, 0, n, kept == n}}, tokens.data());
        Model& last = models_.back();
        const float* const scores = last.compute_logits(n - rows, rows);
        last.wait();
        const strata::core::OnDevice on(last.device());
        const std::vector<float> host = download(scores, (size_t) (rows * last.geometry().n_vocab));
        for (size_t s = 0; kept < n && s < models_.size(); ++s)
            models_[s].keep_tokens(states_[s], kept);
        return host;
    }

private:
    std::deque<Uploads> memory_;   // (outlives the models that read it)
    std::vector<std::vector<ExpertPlace>> places_;
    LentExperts lent_;
    std::vector<const uint8_t*> lent_at_;
    std::deque<Model> models_;
    std::vector<ConversationState> states_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: split_compare MODEL.gguf CUT [FIRST_GPU LAST_GPU]\n");
        return 2;
    }
    const int64_t cut = std::atoll(argv[2]);
    const std::vector<int> devices = argc == 5 ? std::vector<int>{std::atoi(argv[3]), std::atoi(argv[4])}
                                               : std::vector<int>{0, 0};
    const int piece = devices[0] == devices[1] ? kPromptTokens : kWindowTokens;
    strata::core::apply_gpu_defaults();
    Stages whole, split;
    std::string err;
    if (!whole.load(argv[1], {{}}, {devices[1]}, err) || !split.load(argv[1], {{0, cut}, {cut}}, devices, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(3);
    const auto make_tokens = [&](int n) {
        std::vector<int32_t> tokens((size_t) n);
        std::generate(tokens.begin(), tokens.end(), [&] { return (int32_t) (1000 + rng() % 60000); });
        return tokens;
    };
    int64_t at = 0;
    const auto get_scores = [&](int n, int kept) {
        const std::vector<int32_t> tokens = make_tokens(n);
        const int rows = std::min(n, kWindowTokens);
        const auto scores = std::make_pair(split.run(tokens, at, kept, rows), whole.run(tokens, at, kept, rows));
        at += kept;
        return scores;
    };
    const auto have_same_bits = [&](int n, int kept) {
        const auto [got, want] = get_scores(n, kept);
        return same_bits(got, want);
    };
    bool ok = true;
    while (at < kPrompt) {
        const int n = (int) std::min<int64_t>(piece, kPrompt - at);
        ok = have_same_bits(n, n) && ok;
    }
    check(ok, "a prompt of " + std::to_string(kPrompt) + " tokens, " + std::to_string(piece) + " at a time");
    for (int step = 0; step < kSteps; ++step) {   // one token, or guesses of which some are taken back
        const int n = 1 + step % 4, kept = 1 + step % 2 * (n - 1) / 2;
        check(have_same_bits(n, kept), "a step of " + std::to_string(n) + " tokens, " + std::to_string(kept) + " kept");
    }
    check(split.take_odd_experts(devices[0], err) && split.lend_odd_experts(err), "the first GPU lends experts " + err);
    std::vector<int> sizes = {1, 4};
    if (piece > kWindowTokens)
        sizes.push_back(32);   // (read as a prompt)
    for (int n : sizes) {
        const auto [got, want] = get_scores(n, n);
        check_close(got, want, kLentLimit, std::to_string(n) + " tokens with lent experts");
    }
    check(split.take_back(err), "the lender stops " + err);
    const auto [got, want] = get_scores(1, 1);
    check(get_error(got, want) > 2 * kLentLimit, "without the lent experts the scores differ");
    return report("split_compare");
}
