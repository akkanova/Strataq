// src/common/kernels/prefill/i8_gemm_parity.cpp - the 8-bit products of a prompt (i8_gemm.hpp) against sums on the CPU:
// the same bits.  No model, needs a GPU.
//
//     i8_gemm_parity [bench]: also times a product as large as Muse Glimmer's against FP16's
#include "../../../../tests/gpu_test.hpp"
#include "strata/common/kernels/dequant_bf16.hpp"
#include "strata/common/kernels/f16_bits.hpp"
#include "strata/common/kernels/prefill/gemm.hpp"
#include "strata/common/kernels/prefill/i8_gemm.hpp"

#include <algorithm>
#include <chrono>

using namespace gpu_test;
using namespace strata::prefill;

namespace {

std::mt19937 rng(7);

float round_to_f16(float v) { return strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(v)); }

/// Rows on the CPU, and what they should be in 8 bits.
struct Rows {
    std::vector<float> values;   ///< that FP16 holds exactly
    std::vector<int8_t> codes;
    std::vector<float> scales;

    Rows(size_t rows, size_t cols) {
        std::normal_distribution<float> normal;
        std::vector<float> v;
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)   // (some rows are zeros)
                v.push_back(round_to_f16(normal(rng) * (float) (r % 5)));
        set(std::move(v), cols);
    }
    Rows(std::vector<float> v, size_t cols) { set(std::move(v), cols); }

    void set(std::vector<float> v, size_t cols) {
        values = std::move(v);
        for (size_t at = 0; at < values.size(); at += cols) {
            float top = 0.0f;
            for (size_t c = 0; c < cols; ++c)
                top = std::max(top, std::abs(values[at + c]));
            const float steps = top > 0.0f ? 127.0f / top : 0.0f;
            for (size_t c = 0; c < cols; ++c)
                codes.push_back((int8_t) std::nearbyint(values[at + c] * steps));
            scales.push_back(top / 127.0f);
        }
    }
    /// Gets x[t] . w[r] of 8-bit rows `cols` wide.
    static float multiply(const Rows& x, size_t t, const Rows& w, size_t r, size_t cols) {
        int sum = 0;
        for (size_t k = 0; k < cols; ++k)
            sum += x.codes[t * cols + k] * w.codes[r * cols + k];
        return (float) sum * x.scales[t] * w.scales[r];
    }
    I8Rows quantize(Uploads& gpu, size_t cols) const {
        const I8Rows out{gpu.add(std::vector<int8_t>(codes.size())), gpu.add(std::vector<float>(scales.size()))};
        quantize_rows_i8(gpu.add(values), (int64_t) scales.size(), (int64_t) cols, out, nullptr);
        return out;
    }
    bool equals(const I8Rows& got) const {
        return download(got.codes, codes.size()) == codes && same_bits(download(got.scales, scales.size()), scales);
    }
};

void test_products(size_t n_tok, size_t n_out, size_t n_in) {
    const Rows x(n_tok, n_in), w(n_out, n_in);
    const size_t ldy = n_out + 6;
    Uploads gpu;
    const I8Rows d_x = x.quantize(gpu, n_in), d_w = w.quantize(gpu, n_in);
    float* const y = gpu.add(std::vector<float>(n_tok * ldy, -1.0f));
    multiply_i8(d_x, d_w, y, (int64_t) n_tok, (int64_t) n_out, (int64_t) n_in, (int64_t) ldy, nullptr);
    std::vector<float> want(n_tok * ldy, -1.0f);
    for (size_t t = 0; t < n_tok; ++t)
        for (size_t r = 0; r < n_out; ++r)
            want[t * ldy + r] = Rows::multiply(x, t, w, r, n_in);
    const std::string what = std::to_string(n_tok) + " x " + std::to_string(n_out) + " x " + std::to_string(n_in);
    std::vector<uint16_t> halves;
    for (const float v : w.values)
        halves.push_back(strata::kernels::f16_from_f32(v));
    const I8Rows from_halves{gpu.add(std::vector<int8_t>(w.codes.size())), gpu.add(std::vector<float>(n_out))};
    quantize_rows_i8(gpu.add(halves), (int64_t) n_out, (int64_t) n_in, from_halves, nullptr);
    check(x.equals(d_x) && w.equals(from_halves), "quantize_rows_i8, " + what);
    check(same_bits(download(y, want.size()), want), "multiply_i8, " + what);
}

/// Checks I8Gemm with random weights of ggml type `type`, whose blocks of `block` values take `bytes` bytes and have
/// their FP16 scales at `scales_at`.  `is_direct`: dequant_i8 takes them; the others go through FP16.
void test_formats(const char* name, int type, size_t block, size_t bytes, const std::vector<size_t>& scales_at,
                  bool is_direct) {
    constexpr size_t kTok = 20, kOut = 384, kIn = 512;
    std::vector<uint8_t> blocks(kOut * kIn / block * bytes);
    std::generate(blocks.begin(), blocks.end(), [] { return (uint8_t) rng(); });
    for (size_t at = 0; at < blocks.size(); at += bytes)
        for (const size_t s : scales_at) {
            const uint16_t scale = strata::kernels::f16_from_f32((float) (rng() % 1000) * 1e-5f);
            std::memcpy(&blocks[at + s], &scale, sizeof scale);
        }
    Uploads gpu;
    const uint8_t* const d_blocks = gpu.add(blocks);
    float* const unpacked = gpu.add(std::vector<float>(kOut * kIn));
    strata::kernels::dequant_f32(type, d_blocks, 0, kOut, kIn, unpacked, nullptr);
    std::vector<float> values = download(unpacked, kOut * kIn);
    std::vector<int8_t> unused(kOut * kIn);
    check(strata::kernels::dequant_i8(type, d_blocks, 0, kOut, kIn, gpu.add(unused),
                                      gpu.add(std::vector<float>(kOut)), nullptr) == is_direct,
          std::string("dequant_i8 ") + (is_direct ? "takes " : "does not take ") + name);
    if (!is_direct)
        for (float& v : values)
            v = round_to_f16(v);
    const Rows x(kTok, kIn), w(std::move(values), kIn);
    I8Gemm products;
    std::string err;
    check(products.init(nullptr, 150 * kIn, err), "memory");   // (slices of 128 rows)
    float* const y = gpu.add(std::vector<float>(kTok * kOut));
    products.native(x.quantize(gpu, kIn), type, d_blocks, y, kTok, kOut, kIn);
    std::vector<float> want;
    for (size_t t = 0; t < kTok; ++t)
        for (size_t r = 0; r < kOut; ++r)
            want.push_back(Rows::multiply(x, t, w, r, kIn));
    check(same_bits(download(y, want.size()), want), std::string("I8Gemm with weights in ") + name);
}

template <class Run> double time_ms(Run run) {
    constexpr int kRuns = 200;   // (long enough for the GPU to reach its power limit)
    double total = 0;
    for (int i = 0; i < kRuns; ++i) {
        check_gpu(cudaDeviceSynchronize(), "wait");
        const auto start = std::chrono::steady_clock::now();
        run();
        check_gpu(cudaDeviceSynchronize(), "run");
        const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
        total += took.count();
    }
    return total / kRuns;
}

void time_products(int64_t n_out, int64_t n_in) {
    constexpr int64_t kTok = 2048;
    const auto make_codes = [](int64_t n) {   // (random, as the power that the GPU takes depends on the values)
        std::vector<int8_t> codes((size_t) n);
        std::generate(codes.begin(), codes.end(), [] { return (int8_t) ((int) (rng() % 255) - 127); });
        return codes;
    };
    const auto make_halves = [](int64_t n) {
        std::vector<uint16_t> bits((size_t) n);
        std::generate(bits.begin(), bits.end(), [] { return (uint16_t) (rng() % 0x3c00 | (rng() & 0x8000)); });
        return bits;
    };
    Uploads gpu;
    const I8Rows x{gpu.add(make_codes(kTok * n_in)), gpu.add(std::vector<float>(kTok, 1.0f))},
                 w{gpu.add(make_codes(n_out * n_in)), gpu.add(std::vector<float>((size_t) n_out, 1.0f))};
    uint16_t *const x16 = gpu.add(make_halves(kTok * n_in)), *const w16 = gpu.add(make_halves(n_out * n_in));
    float* const y = gpu.add(std::vector<float>((size_t) (kTok * n_out)));
    Gemm f16;
    std::string err;
    if (!f16.init(nullptr, 1 << 20, err))
        return;
    const double ops = 2e-9 * (double) (kTok * n_out * n_in);   // (T a ms)
    const double i8_ms = time_ms([&] { multiply_i8(x, w, y, kTok, n_out, n_in, n_out, nullptr); });
    const double f16_ms = time_ms([&] { f16.f16(x16, w16, y, kTok, n_out, n_in); });
    const double round_ms = time_ms([&] { quantize_rows_i8(w16, n_out, n_in, w, nullptr); });
    std::printf("2048 x %lld x %lld: int8 %.2f ms (%.0f T/s), FP16 %.2f ms (%.0f T/s); rounding the weights %.2f ms\n",
                (long long) n_out, (long long) n_in, i8_ms, ops / i8_ms, f16_ms, ops / f16_ms, round_ms);
}

}  // namespace

int main(int argc, char**) {
    if (!has_i8_gemm()) {
        std::printf("i8_gemm_parity: this GPU has no multiply_i8\n");
        return 0;
    }
    test_products(1, 128, 128);
    test_products(130, 256, 384);
    test_products(37, 128, 6656);
    test_formats("Q4_K", 12, 256, 144, {0, 2}, true);
    test_formats("Q5_K", 13, 256, 176, {0, 2}, true);
    test_formats("Q6_K", 14, 256, 210, {208}, true);
    test_formats("IQ4_XS", 23, 256, 136, {0}, true);
    test_formats("Q8_0", 8, 32, 34, {0}, false);
    if (argc > 1) {
        time_products(4992, 6656);
        time_products(1664, 19968);
    }
    return report("i8_gemm_parity");
}
