// src/models/glimmer/model.cpp - see include/strata/models/glimmer/model.hpp.
#include "strata/models/glimmer/model.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/kernels/elementwise.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/common/kernels/native_mmvq.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"
#include "strata/models/glimmer/read_geometry.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace strata::glimmer {
namespace {

constexpr size_t kQ81Block = 36;               // bytes of 32 activations
constexpr int64_t kPromptScratch = 32 << 20;   // weights that a prompt's product unpacks at once

}  // namespace

bool Weights::open(const std::string& path, std::string& err) {
    try {
        err = read_geometry(DenseWeights::open(path), geometry_);
        if (!err.empty())
            return false;
        geometry_.n_vocab = find_rows("output.weight");
        set_embedding("token_embd.weight", geometry_.n_embd, geometry_.n_vocab);
        layers_.resize((size_t) geometry_.n_layers());   // (fill writes into it)
        measure_layers(geometry_.n_layers());
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Weights::place_layer(size_t layer) {
    const Geometry& g = geometry_;
    const int64_t N = g.n_embd, heads = g.n_head * g.head_dim, kv_heads = g.n_head_kv * g.head_dim;
    LayerWeights& w = layers_[layer] = {};
    const std::string p = "blk." + std::to_string(layer) + ".";
    place_floats(w.attention_norm, p + "attn_norm.weight", {N});
    place_floats(w.q_norm, p + "attn_q_norm.weight", {g.head_dim});
    place_floats(w.k_norm, p + "attn_k_norm.weight", {g.head_dim});
    place_floats(w.attention_update_norm, p + "post_attention_norm.weight", {N});
    place_matrix(w.attention_in, {{p + "attn_q.weight", heads}, {p + "attn_k.weight", kv_heads},
                                  {p + "attn_v.weight", kv_heads}}, N);
    place_matrix(w.attention_gate, {{p + "attn_gate.weight", heads}}, N);
    place_matrix(w.attention_out, {{p + "attn_output.weight", N}}, heads);
    place_floats(w.ff_norm, p + "ffn_norm.weight", {N});
    place_floats(w.ff_update_norm, p + "post_ffw_norm.weight", {N});
    place_matrix(w.ff_in, {{p + "ffn_gate.weight", g.n_ff}, {p + "ffn_up.weight", g.n_ff}}, N);
    place_matrix(w.ff_out, {{p + "ffn_down.weight", N}}, g.n_ff);
}

void Weights::place_end() {
    place_floats(head_norm_, "output_norm.weight", {geometry_.n_embd});
    place_matrix(head_, {{"output.weight", geometry_.n_vocab}}, geometry_.n_embd);
}

Model::~Model() {
    const core::OnDevice on(device_);
    for (void* p : buffers_)
        core::gpu_free(p);
    for (void* p : host_buffers_)
        core::gpu_host_free(p);
    if (stream_)
        core::gpu_stream_destroy(stream_);
}

bool Model::load(int64_t lb, int64_t le, int max_tokens, int device, std::string& err) {
    device_ = device;
    const core::OnDevice on(device_);
    stream_ = core::gpu_stream_create();
    if (!set_layers(lb, le, err))
        return false;
    const Geometry& g = geometry();
    max_tokens_ = std::max(max_tokens, kStepTokens);
    const size_t T = (size_t) max_tokens_, N = (size_t) g.n_embd, n_ff = (size_t) g.n_ff, attention = kAttentionWidth,
                 widest_in = std::max({N, n_ff, attention});
    const bool ok = stream_ && add_host_buffer(host_embeddings_, embeddings_, T * weights_.get_embedding_bytes()) &&
                    add_host_buffer(host_angles_, angles_, T * kHeadDim) && add_buffer(row_ids_, T) &&
                    add_buffer(residual_, T * N) && add_buffer(x_, T * N) &&
                    add_buffer(wide_, T * std::max((size_t) kAttentionInputs, 2 * n_ff)) &&
                    add_buffer(inner_, T * std::max(n_ff, attention)) && add_buffer(attended_, T * attention) &&
                    add_buffer(x_q8_, (size_t) kStepTokens * widest_in / 32 * kQ81Block) &&
                    add_buffer(x_f16_, T * widest_in) &&
                    add_buffer(attend_scratch_, get_attend_scratch_bytes(max_tokens_)) &&
                    add_buffer(logits_, (size_t) kStepTokens * (size_t) g.n_vocab);
    has_i8_products_ = prefill::has_i8_gemm() && settings().is_on("prompt-i8", true);
    x_i8_ = {(int8_t*) x_f16_, (float*) (x_f16_ + T * widest_in / 2)};
    if (ok && !(has_i8_products_ ? i8_products_.init(stream_, kPromptScratch, err)
                                 : f16_products_.init(stream_, kPromptScratch, err)))
        return false;
    std::vector<int32_t> ids(T);
    std::iota(ids.begin(), ids.end(), 0);
    if (ok && core::gpu_copy(row_ids_, ids.data(), T * sizeof(int32_t)))
        return true;
    err = "the GPU has no room for the working buffers of " + std::to_string(T) + " tokens";
    return false;
}

bool Model::set_layers(int64_t lb, int64_t le, std::string& err) {
    const core::OnDevice on(device_);
    if (!wait()) {
        err = "the GPU failed before its layers changed";
        return false;
    }
    if (!weights_.hold_layers(lb, le, err))
        return false;
    lb_ = lb;
    le_ = le;
    return true;
}

bool Model::run(const std::vector<Window>& windows, const int32_t* tokens, PictureRows pictures, const float* from,
                float* to) {
    const core::OnDevice on(device_);
    if (!start(windows, tokens, pictures, from))
        return false;
    for (int64_t l = lb_; l < le_; ++l)
        run_layer(windows, (size_t) l);
    return !to || (copy_residual(to, residual_) && wait());
}

bool Model::start(const std::vector<Window>& windows, const int32_t* tokens, PictureRows pictures, const float* from) {
    const core::OnDevice on(device_);
    if (!wait())   // queued work may still read the host buffers
        return false;
    std::vector<float> angles;
    n_ = 0;
    for (const Window& w : windows) {
        append_angles(geometry().rope_base, w.first, w.n, angles);
        n_ += w.n;
    }
    std::copy(angles.begin(), angles.end(), host_angles_);
    if (from)
        return copy_residual(residual_, from);
    embed(tokens, pictures);
    return true;
}

void Model::embed(const int32_t* tokens, PictureRows pictures) {
    weights_.copy_embeddings(tokens, n_, host_embeddings_);
    kernels::iq_embed_rows(weights_.get_embedding_type(), embeddings_, weights_.get_embedding_bytes(), row_ids_, n_,
                           geometry().n_embd, residual_, stream_);
    models::copy_picture_rows(pictures, n_, geometry().n_embd, residual_, stream_);
    normalize(residual_, nullptr, (float) geometry().rms_eps, (int) geometry().n_embd, residual_, false, n_, stream_);
}

bool Model::copy_residual(float* to, const float* from) {
    const size_t bytes = (size_t) n_ * (size_t) geometry().n_embd * sizeof(float);
    return core::gpu_copy_2d_async(to, bytes, from, bytes, bytes, 1, stream_);
}

void Model::run_layer(const std::vector<Window>& windows, size_t layer) {
    const core::OnDevice on(device_);
    run_attention(windows, layer);
    run_feed_forward(weights_.layers()[layer]);
}

void Model::run_attention(const std::vector<Window>& windows, size_t layer) {
    const Geometry& g = geometry();
    const LayerWeights& w = weights_.layers()[layer];
    normalize(residual_, w.attention_norm, (float) g.rms_eps, (int) g.n_embd, x_, false, n_, stream_);
    multiply(w.attention_in, x_, wide_, n_);
    size_t at = 0;
    for (const Window& c : windows) {
        const models::KvRows& kv = (*c.kv)[layer];
        float* const q = inner_ + at * kAttentionWidth;
        const bool is_windowed = g.is_windowed[layer];
        prepare_attention(wide_ + at * kAttentionInputs, w.q_norm, w.k_norm, (float) g.rms_eps,
                          is_windowed ? angles_ + at * kHeadDim : nullptr, kv, c.first, q, c.n, stream_);
        const int64_t window = is_windowed ? g.window : INT64_MAX;
        float* const out = attended_ + at * kAttentionWidth;
        if (is_prompt(n_) && has_attend_prompt())
            attend_prompt(kv, window, c.first, q, out, c.n, stream_);
        else
            attend(kv, window, c.first, q, out, c.n, attend_scratch_, stream_);
        at += (size_t) c.n;
    }
    multiply(w.attention_gate, x_, inner_, n_);   // (the queries are read)
    apply_gate(attended_, inner_, n_, stream_);
    multiply(w.attention_out, attended_, x_, n_);
    add_update(x_, w.attention_update_norm);
}

void Model::run_feed_forward(const LayerWeights& w) {
    const Geometry& g = geometry();
    normalize(residual_, w.ff_norm, (float) g.rms_eps, (int) g.n_embd, x_, false, n_, stream_);
    multiply(w.ff_in, x_, wide_, n_);
    apply_swiglu(wide_, inner_, (int) g.n_ff, n_, stream_);
    multiply(w.ff_out, inner_, x_, n_);
    add_update(x_, w.ff_update_norm);
}

void Model::add_update(const float* update, const float* norm) {
    normalize(update, norm, kUpdateEps, (int) geometry().n_embd, residual_, true, n_, stream_);
}

const float* Model::compute_logits(int token, int n) {
    const core::OnDevice on(device_);
    const Geometry& g = geometry();
    normalize(residual_ + (size_t) token * (size_t) g.n_embd, weights_.head_norm(), (float) g.rms_eps, (int) g.n_embd,
              x_, false, n, stream_);
    multiply(weights_.head(), x_, logits_, n);
    cap_scores(logits_, (int64_t) n * g.n_vocab, (float) g.logit_scale, (float) g.logit_cap, stream_);
    return logits_;
}

void Model::multiply(const Matrix& m, const float* x, float* y, int n) {
    if (is_prompt(n)) {
        if (has_i8_products_) {
            prefill::quantize_rows_i8(x, n, m.n_in, x_i8_, stream_);
            i8_products_.native(x_i8_, m.type, m.rows, y, n, m.n_out, m.n_in);
            return;
        }
        kernels::f32_to_f16_bulk(x, x_f16_, (int64_t) n * m.n_in, stream_);
        f16_products_.native(x_f16_, m.type, m.rows, y, n, m.n_out, m.n_in);
        return;
    }
    kernels::quantize_q8_1_rows(x, n, m.n_in, x_q8_, stream_);
    // (native_mmvq reads a row once for all tokens; it lacks a few of iq_mmvq's types)
    const auto product = kernels::native_mmvq_supported(m.type) ? kernels::native_mmvq : kernels::iq_mmvq;
    product(m.type, m.rows, x_q8_, y, m.n_in, m.n_out, n, stream_);
}

template <class T> bool Model::add_buffer(T*& p, size_t count) {
    p = (T*) core::gpu_alloc(count * sizeof(T));
    if (!p)
        return false;
    buffers_.push_back(p);
    buffer_bytes_ += count * sizeof(T);
    return true;
}

template <class T> bool Model::add_host_buffer(T*& p, T*& on_gpu, size_t count) {
    void* view = nullptr;
    p = (T*) core::gpu_host_alloc_mapped(count * sizeof(T), &view);
    on_gpu = (T*) view;
    if (p)
        host_buffers_.push_back(p);
    return p != nullptr;
}

bool Model::wait() const {
    const core::OnDevice on(device_);
    return core::gpu_stream_synchronize(stream_);
}

}  // namespace strata::glimmer
