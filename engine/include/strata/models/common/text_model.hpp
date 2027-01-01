// include/strata/models/common/text_model.hpp - what the PagedModels of Mistral 5 Nano and Muse Glimmer share.
// TextModel draws tokens, reads the file with a prompt's pictures and fills in the parts of PagedModel that they have
// no use for.
#pragma once

#include "strata/base/gpu/runtime.hpp"
#include "strata/common/serve/paged_model.hpp"
#include "strata/models/common/picture_rows.hpp"
#include "strata/models/common/prompt_images.hpp"
#include "strata/models/common/row_sampler.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::models {

class TextModel : public serve::PagedModel {
public:
    /// `vocab`: the scores of a row; `max_rows`: the most rows of a step; `image_token`: the token that the prompt has
    /// for each row of a picture, which is `n_embd` floats.
    TextModel(int64_t vocab, int max_rows, int64_t image_token, int64_t n_embd)
        : vocab_(vocab), image_token_(image_token), n_embd_(n_embd), sampler_(vocab, max_rows) {}

    void start_request(int session, const serve::RequestStart& r) override {
        sampler_.start_request(session, r.sampling);
    }
    void set_step_histories(const std::vector<const std::vector<int32_t>*>& histories) override {
        sampler_.set_histories(histories);
    }
    void set_draft_rule(kernels::DraftRule) override {}   // (a guess stays when the sampler picks the same token)

    bool attach_hop(serve::PagedCard&, std::string& err) override {
        err = "this engine's cards compute only their own layers' experts";
        return false;
    }
    void set_hop_holders(const int32_t*) override {}
    void report_hops() const override {}

    bool prepare_images(const serve::Command& request, const std::vector<int64_t>& ids,
                        std::vector<core::ConversationImageKey>& images, std::string& err) override {
        picture_rows_.clear();
        const std::string *const file = request.find("pictures"), *const keys = request.find("img_keys");
        return !file || read_prompt_images(*file, ids, image_token_, n_embd_,
                                           keys ? serve::parse_hex_list(*keys) : std::vector<uint64_t>{}, nullptr,
                                           picture_floats_, picture_rows_, images, err);
    }
    void attach_images(const serve::PagedParts&) override {}

protected:
    RowSampler& sampler() { return sampler_; }
    /// Gets the pictures of the prompt that is read, from its token `at` on.
    PictureRows get_pictures(int64_t at) const {
        return picture_rows_.empty() ? nullptr : &picture_rows_[(size_t) at];
    }
    /// Draws the token after each of `rows` from the step's scores at `logits` (on the GPU), into `picks`.
    bool pick_tokens(const std::vector<spec::StepRow>& rows, const float* logits, std::vector<int32_t>& picks,
                     void* stream, std::string& err) {
        if (!sampler_.pick(rows, logits, picks, stream, err))
            return false;
        const size_t vocab = (size_t) vocab_;
        for (size_t r = 0; r < rows.size(); ++r)
            note_logprobs(rows[r].session, rows[r].pos, picks[r], vocab_, [&](float* out) {
                return core::gpu_copy(out, logits + r * vocab, vocab * sizeof(float));
            });
        return true;
    }

private:
    const int64_t vocab_, image_token_, n_embd_;
    RowSampler sampler_;
    // prepare_images' of the last request, whose prompt is the one that is read
    std::vector<float> picture_floats_;
    std::vector<const float*> picture_rows_;   ///< per token of the prompt, as PictureRows; empty: no pictures
};

}  // namespace strata::models
