// include/strata/common/kernels/prefill/i8_gemm.hpp - the matrix products of a prompt in 8 bits, on the int8 tensor
// cores of NVIDIA cards, where an RTX 3080 did 1.35 times as many sums a second as in FP16.  Weights and activations
// are rounded to 255 steps a row, as Basalt-Ampere does on these cards (MIT;
// https://github.com/dunkman/Basalt-Ampere, i8_gemm.hpp).
#pragma once

#include <cstdint>
#include <string>

namespace strata::prefill {

/// Rows of 8-bit values, each with a scale: the value at [r][c] is codes[r * cols + c] * scales[r].
struct I8Rows {
    int8_t* codes = nullptr;   ///< 16-byte aligned
    float* scales = nullptr;
};

inline constexpr int kI8Step = 128;   ///< the widths of all rows, and the weights' rows, are multiples of it

/// Tells whether the current GPU has multiply_i8: an NVIDIA card of compute capability 8.0 or newer (RTX 30 on).
bool has_i8_gemm();

/// Rounds `rows` rows of `cols` FP16 or FP32 values to `out`.  A row's largest magnitude becomes 127 steps.
void quantize_rows_i8(const uint16_t* x, int64_t rows, int64_t cols, const I8Rows& out, void* stream);
void quantize_rows_i8(const float* x, int64_t rows, int64_t cols, const I8Rows& out, void* stream);

/// y[t][r] = sum_k x[t][k] w[r][k] for `n_tok` rows of `x` and `n_out` of `w`, both `n_in` wide, with `ldy` floats from
/// one row of `y` to the next.  The sums are exact, so how the rows are cut into calls does not change a bit.
void multiply_i8(const I8Rows& x, const I8Rows& w, float* y, int64_t n_tok, int64_t n_out, int64_t n_in, int64_t ldy,
                 void* stream);

/// Products with weights in a GGUF file's formats, which it rounds to 8 bits a slice at a time, as Gemm::native unpacks
/// them to FP16.
class I8Gemm {
public:
    I8Gemm() = default;
    ~I8Gemm();
    I8Gemm(const I8Gemm&) = delete;
    I8Gemm& operator=(const I8Gemm&) = delete;

    /// Makes the buffers on the current GPU, for slices of up to `weights` weights.  False (and `err`) without room.
    bool init(void* stream, int64_t weights, std::string& err);
    /// y[t][r] = sum_k x[t][k] w[r][k] for the `n_out` rows of `n_in` weights at `blocks`.
    void native(const I8Rows& x, int ggml_type, const void* blocks, float* y, int64_t n_tok, int64_t n_out,
                int64_t n_in);

private:
    int device_ = -1;
    void* stream_ = nullptr;
    int64_t size_ = 0;
    I8Rows weights_;
    uint16_t* halves_ = nullptr;   ///< the slice in FP16, for the formats that dequant_i8 does not take
};

}  // namespace strata::prefill
