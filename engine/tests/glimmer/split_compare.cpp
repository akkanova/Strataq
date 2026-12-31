// tests/glimmer/split_compare.cpp - checks the Muse Glimmer engine's layer split and its pictures with a real model: the
// same tokens through a Model of every layer and through two that share the layers must give scores of the same bits,
// also after the cut between them moved, and tokens whose embeddings arrive as a picture's rows must give the scores of
// the tokens themselves.  Everything runs in steps of a few tokens: for longer pieces cuBLAS picks its kernels by the
// GPU, and they round differently; those scores must only be close.
//
//     split_compare MODEL.gguf CUT [FIRST_GPU LAST_GPU]
//
// The model must fit on LAST_GPU, and its first CUT layers on FIRST_GPU.
#include "../gpu_test.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/common/serve/split_stages.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/common/hand_offs.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"
#include "strata/models/glimmer/model.hpp"

#include <algorithm>
#include <deque>

using namespace strata::glimmer;
using namespace gpu_test;

namespace {

using Floats = std::vector<float>;
constexpr int kPromptTokens = 256, kSteps = 6, kCells = kPromptTokens + kSteps * kStepTokens;
constexpr double kPromptLimit = 5e-2;

/// A model on one GPU or two, with one conversation.
class Stages {
public:
    /// `cuts`: the first layer of each model after the first.
    Stages(const std::string& path, const std::vector<int64_t>& cuts, const std::vector<int>& devices) {
        std::string err;
        for (size_t k = 0; k < devices.size(); ++k) {
            Model& m = models_.emplace_back();
            const bool is_open = m.open(path, err);
            const auto [lb, le] = strata::serve::get_card_layers(cuts, k, m.geometry().n_layers());
            if (!is_open || !m.load(lb, le, kPromptTokens, devices[k], err)) {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                std::exit(1);
            }
            const strata::core::OnDevice on(devices[k]);
            for (int64_t l = 0; l < m.geometry().n_layers(); ++l) {   // (all layers' cells, for move_cut)
                strata::models::KvRows rows;
                rows.base = memory_.add(std::vector<uint8_t>(kCells * kCellBytes));
                rows.bytes = kCellBytes;
                kv_.resize(models_.size());
                kv_[k].push_back(rows);
            }
        }
        check(hand_offs_.init(models_.size(), (size_t) (kPromptTokens * models_[0].geometry().n_embd)),
              "memory for the hand-off");
    }

    /// Gives the first model layers [0, cut) and the second one the others.
    bool move_cut(int64_t cut) {
        std::string err;
        return models_[0].set_layers(0, cut, err) && models_[1].set_layers(cut, models_[1].geometry().n_layers(), err);
    }

    /// Runs `tokens`, which follow `first` others.  Gets the scores after the last `rows`.
    Floats run(const std::vector<int32_t>& tokens, int64_t first, int rows, PictureRows pictures = nullptr) {
        const int n = (int) tokens.size();
        const size_t done = hand_offs_.run_cards([&](size_t k, const float* from, float* to) {
            return models_[k].run({{&kv_[k], first, n}}, tokens.data(), pictures, from, to);
        });
        if (done != models_.size())
            check(false, "a run");
        Model& last = models_.back();
        const float* const scores = last.compute_logits(n - rows, rows);
        last.wait();
        return download(scores, (size_t) (rows * last.geometry().n_vocab));
    }
    /// Runs the test's tokens in steps from an empty conversation.  Gets the scores after each.
    Floats run_steps(PictureRows pictures = nullptr) {
        Floats scores;
        for (int s = 0; s < kSteps; ++s) {
            const int first = s * kStepTokens;
            const Floats step = run(get_tokens(first, kStepTokens), first, kStepTokens,
                                    pictures ? pictures + first : nullptr);
            scores.insert(scores.end(), step.begin(), step.end());
        }
        return scores;
    }
    static std::vector<int32_t> get_tokens(int first, int n) {
        std::vector<int32_t> tokens;
        for (int i = first; i < first + n; ++i)
            tokens.push_back(1000 + i * 7919 % 50000);
        return tokens;
    }
    /// Gets the embeddings of `tokens`, before the model normalizes them.
    Floats get_embeddings(const std::vector<int32_t>& tokens) {
        const Weights& w = models_[0].weights();
        const int64_t N = models_[0].geometry().n_embd;
        std::vector<uint8_t> packed(tokens.size() * w.get_embedding_bytes());
        w.copy_embeddings(tokens.data(), (int) tokens.size(), packed.data());
        std::vector<int32_t> ids(tokens.size());
        for (size_t i = 0; i < ids.size(); ++i)
            ids[i] = (int32_t) i;
        Uploads memory;
        float* const out = memory.add(Floats(tokens.size() * (size_t) N));
        strata::kernels::iq_embed_rows(w.get_embedding_type(), memory.add(packed), w.get_embedding_bytes(),
                                       memory.add(ids), (int) ids.size(), N, out, nullptr);
        check_gpu(cudaDeviceSynchronize(), "the embeddings");
        return download(out, tokens.size() * (size_t) N);
    }

private:
    std::deque<Model> models_;
    Uploads memory_;
    std::vector<std::vector<strata::models::KvRows>> kv_;   ///< per model and layer
    strata::models::HandOffs hand_offs_;
};

double get_difference(const Floats& got, const Floats& want) {
    double squares = 0, size = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        squares += ((double) got[i] - want[i]) * ((double) got[i] - want[i]);
        size += (double) want[i] * want[i];
    }
    return std::sqrt(squares / size);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: split_compare MODEL.gguf CUT [FIRST_GPU LAST_GPU]\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string path = argv[1];
    const int64_t cut = std::atoll(argv[2]);
    const std::vector<int> devices = argc == 5 ? std::vector<int>{std::atoi(argv[3]), std::atoi(argv[4])}
                                               : std::vector<int>{0, 0};
    strata::core::apply_gpu_defaults();
    const strata::core::OnDevice on(devices.back());
    const std::vector<int32_t> prompt = Stages::get_tokens(0, kPromptTokens);
    Floats steps, long_run;
    {
        Stages one(path, {}, {devices.back()});
        steps = one.run_steps();
        const std::vector<int32_t> tokens = Stages::get_tokens(0, kSteps * kStepTokens);
        const Floats rows = one.get_embeddings(tokens);
        const size_t N = rows.size() / tokens.size();
        std::vector<const float*> pictures(tokens.size());
        for (size_t i = 3; i < tokens.size(); ++i)   // (a picture from the first step's middle on, with a gap)
            pictures[i] = i == 20 ? nullptr : &rows[i * N];
        check(same_bits(one.run_steps(pictures.data()), steps), "a picture of the tokens' embeddings: the same bits");
        const std::vector<const float*> other(tokens.size(), &rows[0]);
        check(!same_bits(one.run_steps(other.data()), steps), "another picture gives other scores");
        long_run = one.run(prompt, 0, 1);
    }
    Stages two(path, {cut}, devices);
    check(same_bits(two.run_steps(), steps), "two models share the layers: the same bits");
    const double difference = get_difference(two.run(prompt, 0, 1), long_run);
    std::printf("a prompt of %d tokens through both: the scores differ by %.1e\n", kPromptTokens, difference);
    check(difference < kPromptLimit, "a prompt through both");
    check(two.move_cut(cut - 1) && same_bits(two.run_steps(), steps), "after the cut moved: the same bits");
    check(two.move_cut(cut) && same_bits(two.run_steps(), steps), "and after it moved back");
    return report("glimmer_split_compare");
}
