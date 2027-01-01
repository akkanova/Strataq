// include/strata/models/glimmer/model.hpp - runs Muse Glimmer on one GPU, or the layers of one card of a layer split: a
// prompt's piece, or a step of a few tokens of one or more conversations.
#pragma once

#include "strata/common/kernels/prefill/gemm.hpp"
#include "strata/common/kernels/prefill/i8_gemm.hpp"
#include "strata/models/common/dense_weights.hpp"
#include "strata/models/common/kv_rows.hpp"
#include "strata/models/common/picture_rows.hpp"
#include "strata/models/glimmer/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::glimmer {

using models::Matrix;
using models::PictureRows;

/// The most tokens of a step.
inline constexpr int kStepTokens = 8;

struct LayerWeights {
    const float *attention_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *attention_update_norm = nullptr;
    Matrix attention_in;    ///< the rows of the queries, the keys and the values
    Matrix attention_gate;  ///< (a matrix of its own: Unsloth's files often store it in another format)
    Matrix attention_out;
    const float *ff_norm = nullptr, *ff_update_norm = nullptr;
    Matrix ff_in;           ///< the rows of the SwiGLU's gate, then of its other factor
    Matrix ff_out;
};

class Weights final : public models::LayeredWeights {
public:
    /// Opens the GGUF model at `path`, and loads nothing yet.  False (and `err`) when a weight is missing or no kernel
    /// takes it.
    bool open(const std::string& path, std::string& err);

    const Geometry& geometry() const { return geometry_; }
    /// Gets every layer's weights; only those that hold_layers named are on the GPU.
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const float* head_norm() const { return head_norm_; }
    const Matrix& head() const { return head_; }

private:
    void place_layer(size_t layer) override;
    /// Places the head.
    void place_end() override;

    Geometry geometry_;
    std::vector<LayerWeights> layers_;
    const float* head_norm_ = nullptr;
    Matrix head_;
};

/// `n` tokens of one conversation, from its position `first` on.
struct Window {
    /// Per layer: the conversation's cells, a row a token.  The entries of other cards' layers mean nothing.
    const std::vector<models::KvRows>* kv = nullptr;
    int64_t first = 0;
    int n = 0;
};

/// The members that use the GPU may be called with any GPU current.
class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Opens the GGUF model at `path`.  False (and `err`) when it cannot.
    bool open(const std::string& path, std::string& err) { return weights_.open(path, err); }
    /// Loads the weights of layers [lb, le), and makes the work buffers for runs of up to `max_tokens` tokens, all on
    /// GPU `device`.  False (and `err`) when it cannot.
    bool load(int64_t lb, int64_t le, int max_tokens, int device, std::string& err);
    /// Makes it run layers [lb, le) from now on.  False (and `err`), with the layers it had, when the GPU has no room
    /// for their weights.
    bool set_layers(int64_t lb, int64_t le, std::string& err);

    const Geometry& geometry() const { return weights_.geometry(); }
    const Weights& weights() const { return weights_; }
    uint64_t get_gpu_bytes() const { return weights_.get_gpu_bytes() + buffer_bytes_; }

    /// Runs `tokens`, those of `windows` one after the other, and stores their cells.  More than kStepTokens take
    /// kernels made for prompts, which round differently.  `pictures`: for the card that starts with the first layer.
    ///
    /// In a layer split (models::HandOffs), a card that does not start with the first layer takes the residual from
    /// `from` (n_embd floats a token), and one that does not end with the last writes it to `to` and returns once it is
    /// there.  False when the GPU failed at that.
    bool run(const std::vector<Window>& windows, const int32_t* tokens, PictureRows pictures = nullptr,
             const float* from = nullptr, float* to = nullptr);
    /// Gets the scores of every vocabulary token to follow token `token` + i of the last run, for i < `n` (at most
    /// kStepTokens): rows of Geometry::n_vocab floats on the GPU, valid until the next call.  Only the card with the
    /// last layer can.
    const float* compute_logits(int token, int n);

    /// Waits for the queued work.
    bool wait() const;
    void* stream() const { return stream_; }

    // the steps of run, for the comparison with llama.cpp (layer_compare.cpp)

    /// Starts a run: puts the tokens' embeddings into the residual, or what `from` holds.  False when the GPU failed.
    bool start(const std::vector<Window>& windows, const int32_t* tokens, PictureRows pictures = nullptr,
               const float* from = nullptr);
    void run_layer(const std::vector<Window>& windows, size_t layer);
    /// Gets the residual of the last run, [n][n_embd] on the GPU.
    float* get_residual() const { return residual_; }

private:
    /// Puts the normalized embeddings of the run's tokens, or of the pictures' rows in their place, into the residual.
    void embed(const int32_t* tokens, PictureRows pictures);
    /// Queues a copy of the residual of the run's tokens.
    bool copy_residual(float* to, const float* from);
    /// Tells whether the run is a prompt's, which takes the kernels for many tokens.
    static bool is_prompt(int n_tok) { return n_tok > kStepTokens; }
    void run_attention(const std::vector<Window>& windows, size_t layer);
    void run_feed_forward(const LayerWeights& w);
    /// y = m * x for the run's tokens.
    void multiply(const Matrix& m, const float* x, float* y, int n);
    /// Adds the normalized `update` to the residual.
    void add_update(const float* update, const float* norm);

    template <class T> bool add_buffer(T*& p, size_t count);
    /// Makes a page-locked buffer that the GPU reads at `on_gpu`.
    template <class T> bool add_host_buffer(T*& p, T*& on_gpu, size_t count);

    Weights weights_;
    int device_ = 0;
    int64_t lb_ = 0, le_ = 0;      ///< it runs layers [lb_, le_)
    /// A prompt's products: in 8 bits where the GPU has them (and the setting prompt-i8 is on), else in FP16.
    bool has_i8_products_ = false;
    prefill::I8Gemm i8_products_;
    prefill::Gemm f16_products_;
    void* stream_ = nullptr;
    int max_tokens_ = 0, n_ = 0;   ///< the most tokens of a run, and those of the last one
    std::vector<void*> buffers_, host_buffers_;
    uint64_t buffer_bytes_ = 0;
    uint8_t *host_embeddings_ = nullptr, *embeddings_ = nullptr;   ///< the rows of a run's tokens
    float *host_angles_ = nullptr, *angles_ = nullptr;             ///< append_angles' of a run's tokens
    int32_t* row_ids_ = nullptr;                                   ///< 0, 1, 2, ..

    // [max_tokens][..]
    float *residual_ = nullptr, *x_ = nullptr;   ///< [n_embd]: the latter normalized, or an update
    float* wide_ = nullptr;                      ///< what attention_in or ff_in gives
    float* inner_ = nullptr;                     ///< the queries, then the attention's gate; the SwiGLU's output
    float* attended_ = nullptr;
    uint8_t* x_q8_ = nullptr;                    ///< a product's input as q8_1 blocks, or
    uint16_t* x_f16_ = nullptr;                  ///< as FP16, or
    prefill::I8Rows x_i8_;                       ///< in the same place as 8-bit rows, for a prompt's piece
    uint8_t* attend_scratch_ = nullptr;
    float* logits_ = nullptr;
};

}  // namespace strata::glimmer
