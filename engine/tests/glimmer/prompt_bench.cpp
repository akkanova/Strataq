// tests/glimmer/prompt_bench.cpp - where the time goes when the Muse Glimmer engine reads a prompt: the whole run, then
// the matrix products and the attention of its layers on their own.
//
//     glimmer_prompt_bench MODEL.gguf [GPU] [POSITION] [TOKENS_A_RUN ...]
//
// It reads POSITION tokens, then times runs of each size there.
#include "../gpu_test.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/settings.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"
#include "strata/models/glimmer/model.hpp"

#include <algorithm>
#include <chrono>

using namespace strata::glimmer;
using namespace gpu_test;

namespace {

/// Gets the fastest of three calls of `run`, in ms, the GPU's work included.
template <class Run> double time_ms(Run run) {
    double best = 1e30;
    for (int i = 0; i < 3; ++i) {
        check_gpu(cudaDeviceSynchronize(), "wait");
        const auto start = std::chrono::steady_clock::now();
        run();
        check_gpu(cudaDeviceSynchronize(), "run");
        const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
        best = std::min(best, took.count());
    }
    return best;
}

/// Runs the attention that a prompt takes on this GPU.
void attend_cells(const strata::models::KvRows& kv, int64_t window, int64_t first, const float* q, float* out, int n,
                  void* scratch) {
    if (has_attend_prompt())
        attend_prompt(kv, window, first, q, out, n, nullptr);
    else
        attend(kv, window, first, q, out, n, scratch, nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: glimmer_prompt_bench MODEL.gguf [GPU] [POSITION] [TOKENS_A_RUN ...]\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int device = argc > 2 ? std::atoi(argv[2]) : 0, position = argc > 3 ? std::atoi(argv[3]) : 8192;
    std::vector<int> sizes;
    for (int i = 4; i < argc; ++i)
        sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty())
        sizes = {512, 1024, 2048};
    const int most = *std::max_element(sizes.begin(), sizes.end());
    strata::core::apply_gpu_defaults();
    const strata::core::OnDevice on(device);
    std::string err;
    Model model;
    if (!model.open(argv[1], err) || !model.load(0, model.geometry().n_layers(), most, device, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const Geometry& g = model.geometry();
    Uploads memory;
    std::vector<strata::models::KvRows> kv;
    for (int64_t l = 0; l < g.n_layers(); ++l) {
        strata::models::KvRows rows;
        rows.base = memory.add(std::vector<uint8_t>((size_t) (position + most) * kCellBytes));
        rows.bytes = kCellBytes;
        kv.push_back(rows);
    }
    std::vector<int32_t> tokens;
    for (int i = 0; i < position + most; ++i)
        tokens.push_back(1000 + (int32_t) ((int64_t) i * 7919 % 50000));
    for (int at = 0; at < position; at += most)
        model.run({{&kv, at, std::min(most, position - at)}}, &tokens[(size_t) at]);
    model.wait();

    strata::prefill::I8Gemm i8_products;
    strata::prefill::Gemm f16_products;
    const bool is_i8 = strata::prefill::has_i8_gemm() && strata::settings().is_on("prompt-i8", true);
    if (!(is_i8 ? i8_products.init(nullptr, 32 << 20, err) : f16_products.init(nullptr, 32 << 20, err)))
        return 1;
    const LayerWeights& w = model.weights().layers()[0];
    constexpr uint16_t kTenth = 0x2e66;   // 0.1 as FP16
    uint16_t* const x = memory.add(std::vector<uint16_t>((size_t) most * (size_t) g.n_ff, kTenth));
    const strata::prefill::I8Rows x_i8{memory.add(std::vector<int8_t>((size_t) most * (size_t) g.n_ff, 13)),
                                       memory.add(std::vector<float>((size_t) most, 0.01f))};
    float* const y = memory.add(std::vector<float>((size_t) most * 2 * (size_t) g.n_ff));
    float* const q = memory.add(std::vector<float>((size_t) most * kAttentionWidth, 0.01f));
    float* const out = memory.add(std::vector<float>((size_t) most * kAttentionWidth));
    uint8_t* const scratch = memory.add(std::vector<uint8_t>(get_attend_scratch_bytes(most)));
    const int64_t windowed = std::count(g.is_windowed.begin(), g.is_windowed.end(), true),
                  others = g.n_layers() - windowed;
    std::printf("at token %d, ms for all layers:\n", position);
    for (const int n : sizes) {
        const double all = time_ms([&] { model.run({{&kv, position, n}}, &tokens[(size_t) position]); });
        const double matrices = (double) g.n_layers() * time_ms([&] {
            for (const Matrix* m : {&w.attention_in, &w.attention_gate, &w.attention_out, &w.ff_in, &w.ff_out})
                if (is_i8)
                    i8_products.native(x_i8, m->type, m->rows, y, n, m->n_out, m->n_in);
                else
                    f16_products.native(x, m->type, m->rows, y, n, m->n_out, m->n_in);
        });
        const double near = (double) windowed * time_ms([&] {
            attend_cells(kv[0], g.window, position, q, out, n, scratch);
        });
        const double far = (double) others * time_ms([&] {
            attend_cells(kv[0], INT64_MAX, position, q, out, n, scratch);
        });
        std::printf("%5d tokens: %7.1f (%5.0f tokens/s): products %6.1f, attention windowed %6.1f, to all %6.1f, "
                    "the rest %6.1f\n", n, all, n / all * 1000, matrices, near, far, all - matrices - near - far);
    }
    return 0;
}
