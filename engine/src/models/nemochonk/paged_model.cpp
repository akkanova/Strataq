// src/models/nemochonk/paged_model.cpp - see include/strata/models/nemochonk/paged_model.hpp.
#include "strata/models/nemochonk/paged_model.hpp"

#include "strata/base/gpu/device.hpp"
#include "strata/base/gpu/memory_info.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/platform/os.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/experts/card_rules.hpp"
#include "strata/common/kernels/routing_stats.hpp"
#include "strata/common/serve/paged_engine.hpp"
#include "strata/common/settings_list.hpp"
#include "strata/common/state/conversation_block_tables.hpp"
#include "strata/common/state/restore_points.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/common/adapt_decay.hpp"
#include "strata/models/common/one_gpu_model.hpp"
#include "strata/models/common/prompt_images.hpp"
#include "strata/models/nemochonk/model.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <numeric>
#include <optional>

namespace strata::nemochonk {
namespace {

using core::ExpertKey;
using core::StateLayout;
using serve::PagedCard;
using serve::PagedCards;
using serve::PagedParts;
using serve::PagedSettings;

const std::string kProgram = "strata-nemochonk";
constexpr uint64_t kRamHeadroom = 8ull << 30;   ///< the RAM that the RAM's pool leaves free at its largest
constexpr int kStagedExperts = 16;              ///< the RAM pool's buffers for experts read from the SSD
constexpr int kMaxRestorePoints = 16;

struct ProgramOptions {
    std::string model;
    std::string drafter;           ///< --mtp: the drafter's GGUF file; empty: none
    int64_t context = 32768;       ///< --max-context
    int prompt_tokens = 0;         ///< --prefill-chunk: the tokens of a prompt that the GPU reads at a time; 0: auto
    std::vector<int64_t> end_tokens{2};   ///< --eos-ids
    int batch = 0;                 ///< --batch
    int64_t gpu_experts = -1;      ///< --expert-cache: the most experts in the GPU's pool; -1: as many as fit
    // --adapt-every, --adapt-swaps, --adapt-min-gain, --adapt-decay; below 0: choose_adaption's
    int adapt_every = -1, adapt_swaps = -1;
    float adapt_min_gain = -1, adapt_decay = -1;
    bool swaps_across_layers = false;   ///< PagedModelFacts::swaps_across_layers, by choose_adaption
    /// Gets the factor by which each token lets the counts of the experts' uses fade.
    float get_use_decay() const { return std::pow(adapt_decay, 0.25f); }
    /// --layer-split: the first layer of each GPU after the first; or auto: the last GPU runs all layers and the others
    /// lend it experts, or if they cannot, a cut chosen by their memory; empty: one GPU
    std::string layer_split;
    std::string split_devices;     ///< --split-device: the GPUs after the first; empty: 1, 2, ..
};

/// The GPUs' models, in the order of their layers.
using Stages = std::deque<Model>;

/// Where a conversation's state of some layers is in a pool: one fixed region of every GDP layer's recurrent state and
/// convolution history and of the drafter's last hidden state, then the rows of each MQA layer and of the drafter's.
struct ConversationRegions {
    static constexpr size_t kRecurrent = 0;
    LayerRange layers;
    std::vector<uint64_t> gdp;   ///< per layer: where its state starts in the fixed region; the history follows it
    std::vector<size_t> kv;      ///< per layer, the drafter's last: the region of its K/V rows (or the next one's); its
                                 ///< index keys' follows
    uint64_t last_hidden = 0;    ///< where the drafter's hidden state starts in the fixed region
    uint64_t recurrent_bytes = 0;
    StateLayout layout;
};
uint64_t get_state_bytes(const Geometry& g) { return (uint64_t) g.gdp_state_floats() * sizeof(float); }
uint64_t get_history_bytes(const Geometry& g) {
    return (uint64_t) (g.gdp_conv_channels() * (g.gdp_taps - 1)) * sizeof(float);
}
/// `layers`: those of one GPU, the last ones with the drafter's when `has_drafter`.
ConversationRegions describe_conversation(const Geometry& g, LayerRange layers, bool has_drafter) {
    ConversationRegions r;
    r.layers = layers;
    has_drafter = has_drafter && layers.holds(g.n_layers() - 1);
    for (int64_t l = 0; l < g.n_layers(); ++l) {
        r.gdp.push_back(r.recurrent_bytes);
        if (layers.holds(l) && g.layers[(size_t) l].mixer == Mixer::Gdp)
            r.recurrent_bytes += get_state_bytes(g) + get_history_bytes(g);
    }
    r.last_hidden = r.recurrent_bytes;
    if (has_drafter)
        r.recurrent_bytes += (uint64_t) g.n_embd * sizeof(float);
    r.layout.add(core::RegionKind::fixed, r.recurrent_bytes, 1, 1, "Recurrent state");
    const auto add_rows = [&](bool has_rows, const char* kv, const char* index) {
        r.kv.push_back(r.layout.regions.size());
        if (!has_rows)
            return;
        r.layout.add(core::RegionKind::per_token, MqaCache::kKvBytes, 1, 1, kv);
        r.layout.add(core::RegionKind::per_token, MqaCache::kIndexBytes, 1, 1, index);
    };
    for (int64_t l = 0; l < g.n_layers(); ++l)
        add_rows(layers.holds(l) && g.layers[(size_t) l].mixer == Mixer::Mqa, "Keys and values", "Index keys");
    add_rows(has_drafter, "Drafter's keys and values", "Drafter's index keys");
    return r;
}

/// Tells whether one of `layers` is recurrent: without one, a GPU would have nothing for the fixed region of its
/// conversations.
bool has_recurrent_layer(const Geometry& g, LayerRange layers) {
    for (int64_t l = layers.first; l < layers.end; ++l)
        if (g.layers[(size_t) l].mixer == Mixer::Gdp)
            return true;
    return false;
}

/// Gets what each layer of `all` takes on its GPU, an expert in pages of `page` bytes.
core::LayerSizes get_layer_sizes(const Weights& all, uint64_t page = 1) {
    core::LayerSizes sizes;
    const Geometry& g = all.geometry();
    sizes.dense = all.get_layer_bytes();
    for (size_t l = 0; l < g.layers.size(); ++l) {
        const bool is_gdp = g.layers[l].mixer == Mixer::Gdp;
        sizes.expert.push_back((all.layers()[l].moe.expert.bytes + page - 1) / page * page);
        sizes.fixed_state.push_back(is_gdp ? get_state_bytes(g) + get_history_bytes(g) : 0);
        sizes.token_bytes.push_back(is_gdp ? 0 : MqaCache::kKvBytes + MqaCache::kIndexBytes);
    }
    return sizes;
}

/// The recurrent state of one GPU's layers after a conversation's first `pos` tokens, in RAM.  The rest of its state is
/// a row a token.
struct RestorePoint {
    int64_t pos = 0;
    bool shared = false;
    uint64_t used = 0;
    std::vector<uint8_t> state;
};

/// Which part of the vocabulary a conversation uses, so that the drafter scores no more than that: scoring all of it
/// takes more than half of a guess's time.  The first 65536 tokens are the common ones: 92 to 94% of the tokens of this
/// repository's documents and code, 86 to 89% of German, Spanish and French texts, 79% of Russian and Chinese ones and
/// 64% of Japanese ones.
class TokenCensus {
public:
    void count(const std::vector<int32_t>& tokens) {
        for (int32_t token : tokens)
            rare_share_ += ((float) (token >= kCommonTokens) - rare_share_) / kMemory;
    }
    /// Gets below which token the drafter should look for its guess.
    int get_vocabulary() const { return rare_share_ < kMostRare ? kCommonTokens : INT_MAX; }

private:
    static constexpr int kCommonTokens = 65536;
    static constexpr float kMemory = 100.0f;    ///< tokens that count for about two thirds of the share
    static constexpr float kMostRare = 0.15f;
    float rare_share_ = 0;
};

/// A conversation's state on one GPU: its regions in the GPU's pool and its restore points.  The conversation's parts
/// keep the same points.
struct Part final : serve::PagedPart {
    const Model& model;
    const ConversationRegions& regions;
    const int device;
    const int64_t context;
    core::ConversationBlockTables tables;
    ConversationState state;             ///< where the kernels find it
    int64_t pos = 0;                     ///< the tokens its recurrent state holds
    std::vector<RestorePoint> points;
    uint64_t clock = 0;                  ///< of the points' uses
    TokenCensus census;

    Part(const Model& m, const ConversationRegions& r, int dev, int64_t max_tokens)
        : model(m), regions(r), device(dev), context(max_tokens) {}

    bool is_ready() const override { return tables.is_ready(); }
    bool init(core::PagePool& pool, core::ConversationId id, std::string& err) override {
        std::vector<core::ConversationBlockTables::TableSize> sizes(regions.layout.regions.size());
        for (size_t r = 1; r < sizes.size(); ++r)
            sizes[r].entries = (int64_t) (context / get_rows_per_block(pool, r) + 2);
        if (!tables.attach(pool, id, device, sizes, 0, err))
            return false;
        pool.set_conversation_label(id, "Conversation " + std::to_string(id));
        return find_state(tables.grow(0, err));
    }
    bool reserve(int64_t tokens, std::string& err) override { return find_state(tables.grow(tokens, err)); }
    bool can_reserve_without_growth(int64_t tokens) const override { return tables.has_blocks_for(tokens); }
    void truncate(int64_t tokens) override { tables.truncate(tokens); }
    void release() override {
        points.clear();
        pos = 0;
        tables.release();
    }
    bool refresh(std::string& err) override { return find_state(tables.refresh(err)); }
    void clear_state() override {
        const core::OnDevice on(device);
        core::gpu_memset_async(tables.get_fixed_address(ConversationRegions::kRecurrent), 0,
                               (size_t) regions.recurrent_bytes, model.stream());
        model.wait();
        points.clear();
        pos = 0;
    }
    void set_layers(int64_t, int64_t) override {}
    uint64_t bytes() const override { return tables.bytes(); }
    core::ConversationId id() const override { return tables.id(); }
    int64_t get_pool_tokens(int64_t tokens) const override { return tokens; }

    /// Keeps the state at `pos` as a restore point, giving up an older one when there are `most`.
    bool keep_point(bool is_shared, int most, std::string& err) {
        RestorePoint* const p = core::make_restore_point_room(points, clock, pos, is_shared, most, core::mark_victim);
        if (!p)
            return true;   // (kept already, or not worth another's place)
        p->state.resize((size_t) regions.recurrent_bytes);
        const core::OnDevice on(device);
        if (model.wait() && core::gpu_copy(p->state.data(), get_recurrent(), p->state.size()))
            return true;
        points.pop_back();
        err = "the recurrent state could not be copied from the GPU";
        return false;
    }
    /// Goes back to the restore point at `tokens`, dropping those after it.
    bool go_back(int64_t tokens, std::string& err) {
        if (tokens == pos)
            return true;
        const RestorePoint* const p = core::touch_restore_point(points, clock, tokens);
        const core::OnDevice on(device);
        if (!p || !model.wait() || !core::gpu_copy(get_recurrent(), p->state.data(), p->state.size()) ||
            !core::gpu_stream_synchronize(nullptr)) {   // (the copy may still run when gpu_copy returns)
            err = "no restore point at token " + std::to_string(tokens);
            return false;
        }
        pos = tokens;
        std::erase_if(points, [&](const RestorePoint& x) { return x.pos > tokens; });
        return true;
    }

private:
    uint8_t* get_recurrent() const { return tables.get_fixed_address(ConversationRegions::kRecurrent); }
    int64_t get_rows_per_block(const core::PagePool& pool, size_t region) const {
        return (int64_t) (pool.block_bytes(region) / regions.layout.regions[region].unit_bytes);
    }
    MqaCache get_cache(size_t layer) const {
        return {get_rows(regions.kv[layer]), get_rows(regions.kv[layer] + 1)};
    }
    models::KvRows get_rows(size_t region) const {
        models::KvRows rows;
        rows.blocks = (uint8_t* const*) tables.table(region);
        rows.host_blocks = tables.blocks(region).data();
        rows.per_block = (uint32_t) get_rows_per_block(tables.pool(), region);
        rows.bytes = (uint32_t) regions.layout.regions[region].unit_bytes;
        return rows;
    }
    /// Notes where the state is after `ok`, a change of its blocks.
    bool find_state(bool ok) {
        if (!ok)
            return false;
        const Geometry& g = model.geometry();
        state.gdp.resize(g.layers.size());
        state.mqa.resize(g.layers.size());
        for (size_t l = 0; l < g.layers.size(); ++l)
            if (!regions.layers.holds((int64_t) l)) {
                continue;
            } else if (g.layers[l].mixer == Mixer::Gdp) {
                uint8_t* const at = get_recurrent() + regions.gdp[l];
                state.gdp[l] = {(float*) at, (float*) (at + get_state_bytes(g))};
            } else {
                state.mqa[l] = get_cache(l);
            }
        if (model.weights().drafter()) {
            state.drafter = get_cache(g.layers.size());
            state.last_hidden = (float*) (get_recurrent() + regions.last_hidden);
        }
        return true;
    }
};

/// A conversation's part on a GPU that runs no layers: an empty region, as the pool knows a conversation by its
/// regions.
struct EmptyPart final : serve::PagedPart {
    core::PagePool* pool = nullptr;
    core::ConversationId conversation = 0;

    static StateLayout get_layout() {
        StateLayout layout;
        layout.add(core::RegionKind::fixed, 1, 1, 1, "Nothing");
        return layout;
    }
    bool is_ready() const override { return pool != nullptr; }
    bool init(core::PagePool& p, core::ConversationId id, std::string& err) override {
        if (const std::string why = p.grow_conversation(id, 0); !why.empty()) {
            err = "the page pool: " + why;
            return false;
        }
        pool = &p;
        conversation = id;
        return true;
    }
    bool reserve(int64_t, std::string&) override { return true; }
    bool can_reserve_without_growth(int64_t) const override { return true; }
    void truncate(int64_t) override {}
    void release() override {
        if (pool)
            pool->remove_conversation(conversation);
        pool = nullptr;
    }
    bool refresh(std::string&) override { return true; }
    void clear_state() override {}
    void set_layers(int64_t, int64_t) override {}
    uint64_t bytes() const override { return pool ? pool->page_bytes() : 0; }
    core::ConversationId id() const override { return conversation; }
    int64_t get_pool_tokens(int64_t tokens) const override { return tokens; }
};

/// The model for the paged engine.  It runs on one GPU, or with its layers split over several (`stages`), or on one
/// with others that lend it experts: those come before it among the engine's cards, and run no layers.  A GPU computes
/// the experts of its pool.  The CPU computes those of no GPU's while the GPU runs the rest of the layer; a prompt's go
/// to the GPU instead.
class PagedNemoChonk final : public models::TextModel {
public:
    /// `all`: the description of the whole model, which outlives this object.
    /// `lent`: what computes the experts of each GPU that lends some; there is one stage then.
    /// `cpu_takes_ram`: as in Model::set_cpu_experts.
    PagedNemoChonk(Stages& stages, std::deque<LentExperts>& lent, const Weights& all, CpuExperts& cpu,
                   core::RamExperts& ram, bool cpu_takes_ram, PagedCards& cards, const ProgramOptions& o, bool drafting)
        : TextModel(all.geometry().n_vocab, kWindowTokens), stages_(stages), lent_(lent), all_(all), cpu_(cpu),
          ram_(ram), cpu_takes_ram_(cpu_takes_ram), cards_(cards), o_(o),
          regions_(describe_conversation(all.geometry(), {}, all.drafter() != nullptr)), drafting_(drafting) {
        const Geometry& g = all.geometry();
        facts.name = kProgram;
        facts.n_layers = g.n_layers();
        facts.n_expert = g.n_expert;
        facts.shared_experts = 1;
        facts.context = o.context;
        facts.max_rows = kWindowTokens;
        facts.end_tokens = o.end_tokens;
        facts.kv_quantization = "fp16";
        facts.draft_rule = {kernels::DraftRule::Exact};
        // Checking a guess takes a sixth of a step's time and making it a tenth.  Strix Halo wrote 36.5 tokens a second
        // with this limit and up to three guesses, 34.1 without a limit and 29.2 without guesses.
        facts.draft_limits.confidence = facts.draft_limits.cumulative = 0.2f;
        facts.restore_points = core::get_restore_point_cap(regions_.recurrent_bytes, kMaxRestorePoints);
        for (const LayerWeights& w : all.layers())
            facts.expert_bytes.push_back(w.moe.expert.bytes);
        facts.gpu_experts = o.gpu_experts;
        for (size_t s = 1; s < stages.size(); ++s)
            facts.layer_split += (s > 1 ? "," : "") + std::to_string(stages[s].layers().first);
        facts.adapt_every = o.adapt_every;
        facts.adapt_swaps = o.adapt_swaps;
        facts.adapt_min_gain = o.adapt_min_gain;
        facts.adapt_decay = o.adapt_decay;
        facts.row_bytes = (uint64_t) g.n_embd * sizeof(float);
        facts.lends_for_prompts = facts.adapts_lent_experts = true;
        std::vector<uint64_t> sizes = facts.expert_bytes;
        std::erase(sizes, 0);
        facts.swaps_across_layers = o.swaps_across_layers && stages.size() == 1 && !sizes.empty() &&
                                    std::count(sizes.begin(), sizes.end(), sizes[0]) == (ptrdiff_t) sizes.size();
        facts.adapts_while_guessing = facts.swaps_across_layers;
        if (!lent.empty())
            facts.split_ranking = get_pool_ranking();
        facts.drafter_start = "--mtp FILE.gguf";
        facts.drafter_label = "MTP";
        if (const DrafterWeights* const d = all.drafter()) {
            facts.has_drafter = true;
            facts.drafter_expert_bytes = d->layer.moe.expert.bytes * (uint64_t) g.n_expert;
        }
        const size_t experts = (size_t) ((g.n_layers() + facts.has_drafter) * g.n_expert);
        residency_.assign(experts, core::kNotResident);
        if (o.adapt_every > 0 && o.adapt_swaps > 0)
            usage_.assign(experts, 0.0f);
    }

    const StateLayout& get_layout() const { return regions_.layout; }
    /// Gets the bytes of an expert of each layer, the drafter's (when there is one) last.
    std::vector<uint64_t> get_all_expert_bytes() const {
        std::vector<uint64_t> bytes = facts.expert_bytes;
        if (facts.has_drafter)
            bytes.push_back(all_.drafter()->layer.moe.expert.bytes);
        return bytes;
    }
    /// Gets every expert of the model's layers, those of the same number in each layer together, so that a pool holds
    /// the same share of every layer.  (No profile of their use exists yet; the adaptive tier learns it.)
    std::vector<ExpertKey> get_ranking() const {
        std::vector<ExpertKey> ranking;
        for (int64_t e = 0; e < facts.n_expert; ++e)
            for (int64_t l = 0; l < facts.n_layers; ++l)
                if (facts.expert_bytes[(size_t) l] > 0)
                    ranking.push_back({(int32_t) l, (int32_t) e});
        return ranking;
    }
    /// Gets the first --expert-cache of them, which the GPUs' pools may hold.
    std::vector<ExpertKey> get_pool_ranking() const {
        std::vector<ExpertKey> ranking = get_ranking();
        if (o_.gpu_experts >= 0 && ranking.size() > (size_t) o_.gpu_experts)
            ranking.resize((size_t) o_.gpu_experts);
        return ranking;
    }

    // ---- per card

    PagedParts make_parts(PagedCard& card, size_t first, size_t count, std::string&) override {
        PagedParts parts;
        if (is_lender(card)) {
            for (size_t i = 0; i < count; ++i)
                parts.push_back(std::make_unique<EmptyPart>());
            return parts;
        }
        const size_t stage = card.index - lent_.size();
        const Model& model = stages_[stage];
        stage_regions_.resize(stages_.size());
        stage_regions_[stage] = describe_conversation(all_.geometry(), model.layers(), facts.has_drafter);
        sessions_.resize(std::max(sessions_.size(), first + count), std::vector<Part*>(stages_.size()));
        for (size_t i = 0; i < count; ++i) {
            auto part = std::make_unique<Part>(model, stage_regions_[stage], card.dev, facts.context);
            sessions_[first + i][stage] = part.get();
            parts.push_back(std::move(part));
        }
        return parts;
    }
    bool get_card_layout(const PagedCard&, int64_t lb, int64_t le, StateLayout& layout, std::string&) const override {
        layout = lb == le ? EmptyPart::get_layout()
                          : describe_conversation(all_.geometry(), {lb, le}, facts.has_drafter).layout;
        return true;
    }
    bool can_run_layers(int64_t lb, int64_t le) const override {
        return lb == le || has_recurrent_layer(all_.geometry(), {lb, le});
    }
    // (never called: facts.layer_split is no "auto")
    bool set_card_layers(const PagedCard&, std::string& err) override {
        err = "this engine's layer split is fixed while it runs";
        return false;
    }
    core::RegionSpan get_gpu_span(const PagedCard& card) const override {
        if (is_lender(card))
            return get_empty_span();
        const ConversationRegions r = describe_conversation(all_.geometry(), {card.lb, card.le}, facts.has_drafter);
        return get_span(r, 0, 1, SIZE_MAX);
    }
    core::RegionSpan get_ram_span(int64_t lb, int64_t le) const override {
        if (lb == le)
            return get_empty_span();
        const ConversationRegions r = describe_conversation(all_.geometry(), {lb, le}, facts.has_drafter);
        return get_span(r, regions_.gdp[(size_t) lb], regions_.kv[(size_t) lb], r.layout.regions.size() - 1);
    }
    std::vector<ExpertKey> get_card_ranking(int64_t lb, int64_t le, int64_t& max_experts) const override {
        std::vector<ExpertKey> ranking;   // the drafter's first: it goes without those that the GPU lacks
        for (int64_t e = 0; drafting_ && le == facts.n_layers && e < facts.n_expert; ++e)
            ranking.push_back({(int32_t) facts.n_layers, (int32_t) e});
        const std::vector<ExpertKey> trunk = get_pool_ranking();
        std::copy_if(trunk.begin(), trunk.end(), std::back_inserter(ranking), [&](const ExpertKey& key) {
            return key.layer >= lb && key.layer < le;
        });
        max_experts = (int64_t) ranking.size();
        return ranking;
    }
    std::vector<int32_t>& get_residency() override { return residency_; }
    bool attach_hop(PagedCard&, std::string&) override { return true; }   // (the start made what computes them)
    bool publish_residency(const PagedCard& card, const std::vector<const uint8_t*>& host, std::string& err) override {
        if (is_lender(card))   // (told with the last card, whose layers it lends to)
            return true;
        const bool is_last = card.le == facts.n_layers;
        std::vector<prefill::ExpertPlace> places(residency_.size());
        for (size_t i = 0; i < places.size(); ++i) {
            const int64_t layer = (int64_t) i / facts.n_expert;
            if (!(layer >= card.lb && layer < card.le) && !(is_last && layer == facts.n_layers))
                continue;
            if (residency_[i] != core::kNotResident)
                places[i] = {card.experts.pool().page_address((core::PageId) residency_[i]), false};
            else if (i < host.size())
                places[i] = {host[i], true};
        }
        std::vector<uint8_t> is_lent(is_last ? places.size() : 0);
        for (size_t s = 0; is_last && s < lent_.size(); ++s) {
            const PagedCard& lender = cards_[s];
            std::vector<const uint8_t*> at(lender.lent.size());
            for (size_t i = 0; i < at.size(); ++i)
                if (lender.lent[i] != core::kNotResident) {
                    at[i] = lender.experts.pool().page_address((core::PageId) lender.lent[i]);
                    is_lent[i] = 1;
                    places[i] = {};
                }
            if (!lent_[s].set_addresses(std::move(at), err))
                return false;
        }
        return stages_[card.index - lent_.size()].set_expert_places(std::move(places), err, std::move(is_lent));
    }
    /// (a prompt gets the experts' places in RAM itself, with RamPlaces, when a step does not need them)
    bool reads_ram_experts() const override { return !cpu_takes_ram_; }
    std::vector<float>& get_usage() override { return usage_; }
    int64_t get_cpu_experts() const override { return cpu_.get_computed(); }
    core::LayerSizes get_layer_sizes(uint64_t page) const override { return nemochonk::get_layer_sizes(all_, page); }

    // ---- per conversation

    bool save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string& err) const override;
    bool restore_state(const std::vector<uint8_t>& state, const PagedParts& parts, const std::vector<int32_t>& live,
                       int64_t kept, std::string& err) const override;
    bool get_session_identity(core::SessionFileIdentity& id, std::string& err) const override {
        std::vector<core::SessionModelFile> files;
        for (const std::string& path : all_.get_file_paths())
            files.push_back({"weights " + std::to_string(files.size()), path});
        core::SessionIdentityBuilder config(0x4e454d4f43484f4eull);
        config.i64("context", facts.context);
        config.i64("drafter", facts.has_drafter);
        id.config = config.digest();
        return core::session_model_fingerprint(files, id.model, err);
    }
    bool keep_restore_point(const PagedParts& parts, const std::vector<int64_t>&, int64_t tokens, bool shared,
                            std::string& err) override {
        return change_parts(parts, [&](Part& p) {
            if (p.pos == tokens)
                return p.keep_point(shared, facts.restore_points, err);
            err = "the recurrent state is at token " + std::to_string(p.pos) + ", not " + std::to_string(tokens);
            return false;
        });
    }
    std::vector<int64_t> get_rewind_points(const PagedParts& parts) const override {
        std::vector<int64_t> at;
        for (const RestorePoint& p : get_part(parts, 0).points)
            at.push_back(p.pos);
        return at;
    }
    uint64_t get_host_state_bytes(const PagedParts& parts) const override {
        uint64_t bytes = 0;
        for (size_t s = 0; s < stages_.size(); ++s)
            for (const RestorePoint& p : get_part(parts, s).points)
                bytes += p.state.capacity();
        return bytes;
    }
    bool rewind(const PagedParts& parts, int64_t tokens, std::string& err) override {
        return change_parts(parts, [&](Part& p) { return p.go_back(tokens, err); });
    }
    void forget_drafts(int) override {}   // (its state is in the pages)
    bool prepare_images(const serve::Command& request, const std::vector<int64_t>& ids,
                        std::vector<core::ConversationImageKey>& images, std::string& err) override;

    // ---- the prompt and the step

    int64_t get_prompt_chunk(int64_t, bool) const override { return o_.prompt_tokens; }
    bool read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool,
                     const PromptControl& control, int64_t& took, std::string& err) override;
    bool run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) override;
    bool keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool,
                   std::string& err) override;
    // The engine may pause a conversation or move its pages after a step, with copies that do not wait for the model's
    // streams
    bool wait_state(std::string& err) override { return wait_all("after a decode step", err); }
    int propose(serve::PagedPart& last, int session, int32_t token, int64_t pos, int n, int32_t* out,
                std::string& err, spec::DraftContext* draft) override;
    bool switch_drafter(bool on, std::string& err) override;
    void set_draft_rule(kernels::DraftRule rule) override { sampler().set_draft_rule(rule); }
    int get_experts_per_token() const override { return (int) all_.geometry().n_expert_used; }
    void describe(Json& info) const override {
        info.add("engine", STRATA_VERSION).add("kv", facts.kv_quantization)
            .add("converted_to_8_bit", all_.has_converted());
    }

private:
    /// Gets the regions of the part `r` of a conversation in a layout where its share of the recurrent state starts at
    /// `recurrent` and its `count` other regions at `first`.
    static core::RegionSpan get_span(const ConversationRegions& r, uint64_t recurrent, size_t first, size_t count) {
        core::RegionSpan span;
        span.first = first;
        span.count = count;
        span.ranges.push_back({ConversationRegions::kRecurrent, recurrent, r.recurrent_bytes});
        return span;
    }
    static core::RegionSpan get_empty_span() {
        core::RegionSpan span;
        span.count = 0;
        return span;
    }
    /// Tells whether `card` runs no layers, but computes experts of the last one's.
    bool is_lender(const PagedCard& card) const { return card.index < lent_.size(); }
    /// Gets a conversation's part of stage `s`.
    Part& get_part(const PagedParts& parts, size_t s) const { return static_cast<Part&>(*parts[lent_.size() + s]); }
    /// Runs `change(part)` on a conversation's part of every stage while it returns true.
    template <class Change> bool change_parts(const PagedParts& parts, Change change) const {
        for (size_t s = 0; s < stages_.size(); ++s)
            if (!change(get_part(parts, s)))
                return false;
        return true;
    }
    Model& get_last() { return stages_.back(); }
    /// Runs `tokens` through every GPU's layers; `make_windows(stage)` gets their windows there.
    template <class MakeWindows> void run_stages(const std::vector<int32_t>& tokens, MakeWindows make_windows,
                                                 PictureRows pictures = nullptr) {
        for (size_t s = 0; s < stages_.size(); ++s)
            stages_[s].run(make_windows(s), tokens.data(), pictures);
    }
    /// Waits for the queued work of every GPU; false (and `err`, which says `when`) when it failed.
    bool wait_all(const char* when, std::string& err) const {
        if (std::all_of(stages_.begin(), stages_.end(), [](const Model& m) { return m.wait(); }))
            return true;
        err = std::string("the GPU failed ") + when;
        return false;
    }
    void count_uses(size_t n_rows);
    /// Counts the experts that a prompt's last `n` tokens used, as if they had been decoded.
    void count_prompt_uses(int64_t n);
    /// While it lives, the GPUs know where RAM has the experts they lack, and these stay there.
    class RamPlaces;

    Stages& stages_;
    std::deque<LentExperts>& lent_;
    const Weights& all_;
    CpuExperts& cpu_;
    core::RamExperts& ram_;
    const bool cpu_takes_ram_;
    PagedCards& cards_;
    const ProgramOptions o_;
    const ConversationRegions regions_;               ///< the whole model's, as the RAM's pool has them
    std::deque<ConversationRegions> stage_regions_;   ///< each stage's
    bool drafting_;   ///< whether the pool should hold the drafter's experts
    std::vector<std::vector<Part*>> sessions_;        ///< per conversation and stage
    std::vector<int32_t> residency_;
    std::vector<float> usage_;
    std::vector<int32_t> routes_;   ///< copy_window_routes' of the last step
    // prepare_images' of the last request, whose prompt is the one that is read
    std::vector<float> picture_floats_;
    std::vector<const float*> picture_rows_;   ///< per token of the prompt, as PictureRows; empty: no pictures
};

class PagedNemoChonk::RamPlaces {
public:
    RamPlaces(PagedNemoChonk& model, std::string& err) : model_(model) {
        core::RamExperts& ram = model.ram_;
        ram.keep_places(true);
        const int64_t E = model.facts.n_expert;
        std::vector<const uint8_t*> host((size_t) (model.facts.n_layers * E));
        for (size_t i = 0; i < host.size(); ++i)
            if (model.residency_[i] == core::kNotResident && model.facts.expert_bytes[i / (size_t) E] > 0)
                host[i] = ram.device_alias((int64_t) i / E, (int64_t) i % E);
        ok_ = std::all_of(model.cards_.begin(), model.cards_.end(), [&](const PagedCard& card) {
            return model.publish_residency(card, host, err);
        });
    }
    ~RamPlaces() {
        model_.ram_.keep_places(false);
        model_.ram_.admit_staged();
    }
    RamPlaces(const RamPlaces&) = delete;
    RamPlaces& operator=(const RamPlaces&) = delete;
    bool ok() const { return ok_; }

private:
    PagedNemoChonk& model_;
    bool ok_ = false;
};

bool PagedNemoChonk::prepare_images(const serve::Command& request, const std::vector<int64_t>& ids,
                                    std::vector<core::ConversationImageKey>& images, std::string& err) {
    picture_rows_.clear();
    const std::string *const file = request.find("pictures"), *const keys = request.find("img_keys");
    return !file || models::read_prompt_images(*file, ids, kImageToken, all_.geometry().n_embd,
                                               keys ? serve::parse_hex_list(*keys) : std::vector<uint64_t>{}, nullptr,
                                               picture_floats_, picture_rows_, images, err);
}

bool PagedNemoChonk::read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n,
                                 bool, const PromptControl& control, int64_t& took, std::string& err) {
    Part& last = get_part(parts, stages_.size() - 1);
    took = 0;
    std::optional<RamPlaces> places;
    if (cpu_takes_ram_ && n > kWindowTokens && !places.emplace(*this, err).ok())
        return false;
    if (!rewind(parts, from, err))
        return false;
    while (took < n) {
        if (control.should_stop && control.should_stop()) {
            err = "cancelled";   // (between chunks: the state is where on_chunk last said)
            return false;
        }
        const int64_t at = from + took, now = std::min<int64_t>(n - took, o_.prompt_tokens);
        const std::vector<int32_t> tokens(ids.begin() + at, ids.begin() + at + now);
        const PictureRows pictures = picture_rows_.empty() ? nullptr : &picture_rows_[(size_t) at];
        run_stages(tokens, [&](size_t s) {
            return std::vector<Window>{{&get_part(parts, s).state, at, 0, (int) now, true}};
        }, pictures);
        if (facts.has_drafter) {   // (also while it is off, so that it can guess once it is on)
            get_last().note_tokens(last.state, tokens.data(), (int) now, at, 0, pictures);
            last.census.count(tokens);
        }
        if (!wait_all("while it read the prompt", err))
            return false;
        count_prompt_uses(now);
        change_parts(parts, [&](Part& p) {
            p.pos = at + now;
            return true;
        });
        took += now;
        if (control.on_progress)
            control.on_progress(at + now);
        if (!control.on_chunk(at, now, err))
            return false;
        if (took < n && control.should_yield && control.should_yield())
            return true;
    }
    // the conversation's next prompt leaves this one at its end or, when its last token is read again, before it
    return last.pos + 1 < (int64_t) ids.size() ||
           change_parts(parts, [&](Part& p) { return p.keep_point(false, facts.restore_points, err); });
}

bool PagedNemoChonk::run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) {
    picks.assign(rows.size(), -1);
    if ((int) rows.size() > kWindowTokens) {
        err = "a step of " + std::to_string(rows.size()) + " rows, of at most " + std::to_string(kWindowTokens);
        return false;
    }
    std::vector<std::vector<Window>> windows(stages_.size());
    std::vector<int32_t> tokens;
    for (const spec::StepRow& row : rows)
        tokens.push_back(row.token);
    const bool ok = spec::for_each_window(rows, [&](size_t first, size_t end) {
        for (size_t s = 0; s < stages_.size(); ++s) {
            Part& p = *sessions_[(size_t) rows[first].session][s];
            // a row without guesses is kept in any case, so its state moves on at once
            windows[s].push_back({&p.state, rows[first].pos, (int) first, (int) (end - first), end == first + 1});
            if (!p.go_back(rows[first].pos, err))
                return false;
        }
        return true;
    });
    if (!ok || rows.empty())
        return ok;
    run_stages(tokens, [&](size_t s) { return windows[s]; });
    for (const Window& w : windows[0])
        for (Part* p : sessions_[(size_t) rows[(size_t) w.row].session])
            p->pos += w.keep;
    const core::OnDevice on(get_last().device());
    const bool has_picks = pick_tokens(rows, get_last().compute_logits(0, (int) rows.size()), picks,
                                       get_last().stream(), err);
    count_uses(rows.size());
    return has_picks;
}

bool PagedNemoChonk::keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool,
                               std::string& err) {
    size_t window = 0;
    spec::for_each_window(rows, [&](size_t first, size_t end) {
        const int n = kept[window++];
        if (n == 0)
            return;
        const std::vector<Part*>& parts = sessions_[(size_t) rows[first].session];
        if (facts.has_drafter) {
            std::vector<int32_t> tokens;
            for (size_t r = first; r < first + (size_t) n; ++r)
                tokens.push_back(rows[r].token);
            get_last().note_tokens(parts.back()->state, tokens.data(), n, rows[first].pos, (int) first);
            parts.back()->census.count(tokens);
        }
        if (end == first + 1)   // (run_rows kept it)
            return;
        for (size_t s = 0; s < stages_.size(); ++s) {
            stages_[s].keep_tokens(parts[s]->state, n, (int) first);
            parts[s]->pos += n;
        }
    });
    return true;   // (wait_state waits)
}

int PagedNemoChonk::propose(serve::PagedPart& last, int session, int32_t token, int64_t pos, int n, int32_t* out,
                            std::string& err, spec::DraftContext* draft) {
    if (n <= 0)
        return 0;
    const Part& p = static_cast<Part&>(last);
    const auto keep = [&](int i, float probability) {
        if (draft && draft->probs)
            draft->probs[i] = probability;
        return !draft || draft->keep_draft(i, probability);
    };
    Model& m = get_last();
    const bool draws = sampler().wants_drawn_drafts(session);
    const int before = m.count_drafted();
    const int got = m.draft(p.state, token, pos, std::min(n, kWindowTokens - 1), p.census.get_vocabulary(), out, keep,
                            while_guessing, draws ? &sampler().get_sampling(session) : nullptr);
    if (got < 0) {
        err = "the GPU failed while the drafter guessed";
        return -1;
    }
    if (draws && got > 0)
        sampler().set_draft_lists(session, pos, {out, out + got}, m.get_draft_lists(before));
    return got;
}

bool PagedNemoChonk::switch_drafter(bool on, std::string&) {
    drafting_ = on;
    if (!on && !usage_.empty())   // (or the adaptive tier brings its experts back)
        std::fill(usage_.begin() + (ptrdiff_t) (facts.n_layers * facts.n_expert), usage_.end(), 0.0f);
    PagedCard& card = cards_.back();
    int64_t most = 0;
    std::vector<ExpertKey> ranking = get_card_ranking(card.lb, card.le, most);
    std::erase_if(ranking, [&](const ExpertKey& key) {   // (a lender has it already)
        return key.layer < facts.n_layers && std::any_of(cards_.begin(), cards_.end(), [&](const PagedCard& c) {
            return !c.lent.empty() && c.lent[(size_t) (key.layer * facts.n_expert + key.expert)] != core::kNotResident;
        });
    });
    card.experts.set_ranking(ranking, std::min((int64_t) ranking.size(), card.experts.count_fitting(ranking)));
    return true;
}

/// Counts the experts that the step's first `n_rows` rows and its guesses used, for the adaptive tier.
void PagedNemoChonk::count_uses(size_t n_rows) {
    if (!get_last().take_draft_routes(routes_) || usage_.empty())
        return;
    for (const int32_t expert : routes_)
        usage_[(size_t) (facts.n_layers * facts.n_expert + expert)] += 1.0f;
    const size_t K = (size_t) all_.geometry().n_expert_used;
    for (const Model& m : stages_) {
        if (!m.copy_window_routes(routes_))
            return;
        for (size_t l = (size_t) m.layers().first; l < (size_t) m.layers().end; ++l)
            for (size_t i = 0; i < n_rows * K; ++i) {
                const int32_t expert = routes_[l * (size_t) kWindowTokens * K + i];
                if (expert >= 0)
                    usage_[l * (size_t) facts.n_expert + (size_t) expert] += 1.0f;
            }
    }
}

void PagedNemoChonk::count_prompt_uses(int64_t n) {
    const float left = std::pow(o_.get_use_decay(), (float) n);
    for (Model& m : stages_) {
        const std::vector<float> uses = m.take_prompt_uses();
        const size_t E = (size_t) facts.n_expert, first = (size_t) m.layers().first * E,
                     end = std::min({(size_t) m.layers().end * E, uses.size(), usage_.size()});
        for (size_t i = first; i < end; ++i)
            usage_[i] = usage_[i] * left + uses[i];
    }
}

// The state beside the pages: the position and the restore points, each its position, whether it is shared, its last
// use and its bytes: every GPU's in the order of their layers, so that they do not depend on the layer cut.
bool PagedNemoChonk::save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string&) const {
    const Part& first = get_part(parts, 0);
    state.clear();
    const auto add = [&](int64_t v) { state.insert(state.end(), (const uint8_t*) &v, (const uint8_t*) (&v + 1)); };
    add(first.pos);
    add((int64_t) first.points.size());
    for (size_t i = 0; i < first.points.size(); ++i) {
        add(first.points[i].pos);
        add(first.points[i].shared);
        add((int64_t) first.points[i].used);
        for (size_t s = 0; s < stages_.size(); ++s) {
            const std::vector<uint8_t>& own = get_part(parts, s).points[i].state;
            state.insert(state.end(), own.begin(), own.end());
        }
    }
    return true;
}

bool PagedNemoChonk::restore_state(const std::vector<uint8_t>& state, const PagedParts& parts,
                                   const std::vector<int32_t>& live, int64_t, std::string& err) const {
    size_t at = 0;
    const auto take = [&](int64_t& v) {
        if (state.size() - at < sizeof v)
            return false;
        std::memcpy(&v, state.data() + at, sizeof v);
        at += sizeof v;
        return true;
    };
    int64_t pos = 0, count = 0;
    const size_t bytes = (size_t) regions_.recurrent_bytes;
    std::vector<std::vector<RestorePoint>> points(stages_.size());   // each stage's
    bool ok = take(pos) && take(count) && pos == (int64_t) live.size() && count >= 0 && count <= kMaxRestorePoints;
    for (int64_t i = 0; ok && i < count; ++i) {
        int64_t point = 0, shared = 0, used = 0;
        ok = take(point) && take(shared) && take(used) && state.size() - at >= bytes;
        for (size_t s = 0; ok && s < stages_.size(); ++s) {
            const auto from = state.begin() + (ptrdiff_t) at;
            const uint64_t own = get_part(parts, s).regions.recurrent_bytes;
            points[s].push_back({point, shared != 0, (uint64_t) used, {from, from + (ptrdiff_t) own}});
            at += own;
        }
    }
    if (!ok || at != state.size()) {
        err = "the paused conversation's restore points are damaged";
        return false;
    }
    for (size_t s = 0; s < stages_.size(); ++s) {
        Part& p = get_part(parts, s);
        p.pos = pos;
        p.points = std::move(points[s]);
        p.census = {};
        p.census.count(live);
    }
    return true;
}

/// Reads the program's own options from `argv`, which holds no others.  -1: go on, else the exit status.
int read_options(int argc, char** argv, ProgramOptions& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = get_primary_option(argv[i]);
        if (a == "--serve")
            continue;
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s: unknown option %s, or one without its value\n", kProgram.c_str(),
                         a.c_str());
            return 2;
        }
        const std::string v = argv[++i];
        if (a == "--model")
            o.model = v;
        else if (a == "--mtp")
            o.drafter = v;
        else if (a == "--max-context")
            o.context = std::atoll(v.c_str());
        else if (a == "--prefill-chunk")
            o.prompt_tokens = v == "auto" ? 0 : std::clamp(std::atoi(v.c_str()), kWindowTokens, 4096);
        else if (a == "--batch")
            o.batch = std::max(0, std::atoi(v.c_str()));
        else if (a == "--layer-split")
            o.layer_split = v;
        else if (a == "--split-device")
            o.split_devices = v;
        else if (a == "--expert-cache")
            o.gpu_experts = v == "auto" ? -1 : std::atoll(v.c_str());
        else if (a == "--adapt-every")
            o.adapt_every = std::atoi(v.c_str());
        else if (a == "--adapt-swaps")
            o.adapt_swaps = std::atoi(v.c_str());
        else if (a == "--adapt-min-gain")
            o.adapt_min_gain = (float) std::atof(v.c_str());
        else if (a == "--adapt-decay")
            o.adapt_decay = program::adapt_decay_checked(std::atof(v.c_str()));
        else if (a == "--eos-ids") {
            std::string err;
            if (!serve::parse_i64_list(v.c_str(), o.end_tokens, err)) {
                std::fprintf(stderr, "error: %s: --eos-ids: %s\n", kProgram.c_str(), err.c_str());
                return 2;
            }
        } else {
            std::fprintf(stderr, "error: %s: unknown option %s\n", kProgram.c_str(), a.c_str());
            return 2;
        }
    }
    if (!o.model.empty() && o.context > 0)
        return -1;
    std::fprintf(stderr, "error: %s: --model FILE.gguf is needed, and a --max-context above 0\n", kProgram.c_str());
    return 2;
}

/// Gets how many tokens of a prompt to read at a time: the most expensive part, copying the experts from RAM, costs
/// little more for 2048 tokens than for 512.
int choose_prompt_tokens(const std::vector<int>& devices) {
    constexpr uint64_t kLargeGpu = 11ull << 30;
    return std::all_of(devices.begin(), devices.end(), [](int device) {
        return core::device_info(device).total_bytes >= kLargeGpu;
    }) ? 2048 : 512;
}

/// Gets about what a GPU's work buffers for prompts of `tokens` tokens at a time take, the kernel libraries among them.
uint64_t get_buffer_bytes(int tokens) { return (uint64_t) tokens * (600ull << 10) + (600ull << 20); }

/// Finds the GPUs that --layer-split and --split-device name: the first one and one for each later part of the layers.
/// `cuts` gets the first layer of each later part; empty: to be planned.
bool find_devices(const ProgramOptions& o, std::vector<int>& devices, std::vector<int64_t>& cuts, std::string& err) {
    devices = {0};
    if (o.layer_split.empty())
        return true;
    std::vector<int64_t> later;
    if ((o.layer_split != "auto" && !serve::parse_i64_list(o.layer_split.c_str(), cuts, err)) ||
        (!o.split_devices.empty() && !serve::parse_i64_list(o.split_devices.c_str(), later, err))) {
        err = "--layer-split and --split-device: " + err;
        return false;
    }
    const size_t count = !cuts.empty() ? cuts.size() : (size_t) std::max(core::device_count() - 1, 0);
    for (size_t i = later.size(); o.split_devices.empty() && i < count; ++i)
        later.push_back((int64_t) i + 1);
    devices.insert(devices.end(), later.begin(), later.end());
    if (devices.size() >= 2 && (cuts.empty() || cuts.size() + 1 == devices.size()))
        return true;
    err = "a layer split needs a GPU more than it has cuts, and two at least; " + std::to_string(devices.size()) +
          " found";
    return false;
}

/// Chooses where to cut the layers of the model `all` for `devices`.  A GPU other than the last gets as many layers as
/// it has room for with every expert, so that nothing goes over its link while it writes an answer.  (An RTX 3060 on x4
/// was fastest beside an RTX 3080 that way with Qwen3.8, docs/ENGINE_NOTES_RTX_3000.md.)  `buffers`: the memory each
/// needs beside its layers.
std::vector<int64_t> plan_cuts(const Weights& all, const std::vector<int>& devices, const PagedSettings& s,
                               const core::LayerSizes& sizes, uint64_t buffers) {
    std::vector<int64_t> cuts;
    int64_t next = 0;
    for (size_t i = 0; i + 1 < devices.size(); ++i) {
        const int64_t mib = s.get_gpu_mib(i);
        const uint64_t free = serve::get_gpu_room(devices[i], s.get_vram_reserve_bytes()),
                       room = (mib < 0 ? free : std::min(free, (uint64_t) mib << 20));
        const int64_t first = next, most = all.geometry().n_layers() - (int64_t) (devices.size() - 1 - i);
        uint64_t used = buffers;
        for (; next < most; ++next) {
            used += sizes.get_range_bytes(next, next + 1, 1, s.tokens_min) +
                    sizes.expert[(size_t) next] * (uint64_t) all.geometry().n_expert;
            if (used > room && next > first)
                break;
        }
        cuts.push_back(next);
    }
    return cuts;
}

/// Gets each GPU's layers: as `cuts` says, or planned when it is empty.  Empty (and `err`) when a GPU cannot run its.
std::vector<LayerRange> split_layers(const Weights& all, const std::vector<int>& devices, std::vector<int64_t> cuts,
                                     const PagedSettings& s, const ProgramOptions& o, std::string& err) {
    const Geometry& g = all.geometry();
    if (cuts.empty())
        cuts = plan_cuts(all, devices, s, get_layer_sizes(all), get_buffer_bytes(o.prompt_tokens));
    std::vector<LayerRange> ranges;
    for (size_t i = 0; i < devices.size(); ++i) {
        const LayerRange r{i == 0 ? 0 : cuts[i - 1], i < cuts.size() ? cuts[i] : g.n_layers()};
        if (r.first < 0 || r.end > g.n_layers() || !has_recurrent_layer(g, r)) {
            err = "--layer-split: GPU " + std::to_string(i) + " cannot run layers " + std::to_string(r.first) + " to " +
                  std::to_string(r.end - 1) + "; it needs a recurrent one among them";
            return {};
        }
        ranges.push_back(r);
    }
    return ranges;
}

/// Opens the GPU's page pool for the conversations and the experts of its layers, whose dense weights take `weights`
/// bytes, or for every layer's experts when it only lends some.
bool open_card_pool(const PagedNemoChonk& model, uint64_t weights, const PagedSettings& s, int64_t context,
                    PagedCard& card, std::string& err) {
    const uint64_t keep = s.get_vram_reserve_bytes();
    int64_t most = 0;
    const std::vector<ExpertKey> ranking = model.get_card_ranking(card.lb, card.le, most);
    const std::vector<uint64_t> expert_bytes = model.get_all_expert_bytes();
    std::vector<uint64_t> experts = model.facts.expert_bytes;   // (those of the model's layers choose the page)
    std::erase(experts, 0);
    StateLayout layout;
    model.get_card_layout(card, card.lb, card.le, layout, err);
    const std::vector<ExpertKey> wanted = card.lb == card.le ? model.get_pool_ranking() : ranking;
    serve::CardPoolPlan plan = serve::plan_card_pool(card, s, layout, context, core::choose_expert_page_bytes(experts),
                                                     expert_bytes, wanted, (int64_t) wanted.size(), keep,
                                                     weights);
    if (plan.bytes < serve::kChunkBytes) {   // (layers without experts need less than the pool's least step)
        plan.bytes = std::min(plan.room, serve::kChunkBytes);
        plan.config.chunk_bytes = serve::get_chunk_bytes(plan.bytes, plan.config.page_bytes);
    }
    plan.config.label_expert = serve::get_expert_labels(model.facts.n_layers);
    const core::OnDevice on(card.dev);
    if (!card.experts.open(serve::get_gpu_chunk_memory(card.dev, plan.config.chunk_bytes), plan.bytes, layout,
                           plan.config, expert_bytes, model.facts.n_expert, most, ranking, {false, keep}, err)) {
        err = serve::get_gpu_pool_error(card, plan, err);
        return false;
    }
    card.experts.set_ranking(ranking, most);
    serve::say_gpu_pool(kProgram, card, plan);
    return true;
}

/// Chooses how the GPUs' pools follow the experts in use, where the options do not say.
void choose_adaption(bool counts_prompts, ProgramOptions& o) {
    // Beside a separate GPU each missing expert costs a step 0.12 ms, and a text uses its experts in bursts: the counts
    // halve every 16 steps, and every step up to 64 experts trade places, of any layers.  In eight chats on an RTX 3080
    // and 3060 the CPU so computed 37 to 118 of a step's 640 experts, and 97 to 251 when the counts halved every 197
    // steps and experts stayed within their layer.  The other values were a Strix Halo's.
    const int every = counts_prompts ? 1 : 4, swaps = counts_prompts ? 64 : 8;
    const float min_gain = counts_prompts ? 1.0f : 1.5f, decay = counts_prompts ? 0.841f : 0.7f;
    o.swaps_across_layers = counts_prompts;
    o.adapt_every = o.adapt_every < 0 ? every : o.adapt_every;
    o.adapt_swaps = o.adapt_swaps < 0 ? swaps : o.adapt_swaps;
    o.adapt_min_gain = o.adapt_min_gain < 0 ? min_gain : o.adapt_min_gain;
    o.adapt_decay = o.adapt_decay < 0 ? decay : o.adapt_decay;
}

/// Tells whether the CPU should compute the experts in RAM in a step (Model::set_cpu_experts): not beside GPUs that
/// share the RAM, which read them as fast as their own.
bool does_cpu_take_ram(const std::vector<int>& devices) {
    const bool shares = std::any_of(devices.begin(), devices.end(), [](int device) {
        std::string name;
        uint64_t total = 0, free = 0;
        bool is_integrated = false;
        core::read_gpu_memory(device, name, total, free, is_integrated);
        return is_integrated;
    });
    return settings().is_on("cpu-ram-experts", !shares);
}

int fail(const std::string& why, int status = 1) {
    std::fprintf(stderr, "error: %s: %s\n", kProgram.c_str(), why.c_str());
    return status;
}

}  // namespace

int run_paged_engine(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // each protocol line reaches the server as it is printed
    platform::fine_timer();
    PagedSettings settings;
    if (const int status = serve::take_paged_options(argc, argv, kProgram, settings); status >= 0)
        return status;
    ProgramOptions o;
    if (const int status = read_options(argc, argv, o); status >= 0)
        return status;
    const bool has_drafter = !o.drafter.empty();
    settings.drafter = settings.drafter && has_drafter;
    settings.drafter_auto = settings.drafter_auto && has_drafter;
    if (settings.step.concurrent < 0)
        settings.step.concurrent = serve::get_default_concurrent(o.batch, settings.step.rows);
    if (settings.step.lookahead < 0)
        settings.step.lookahead = has_drafter || settings.suffix_draft > 0 || settings.lookup_chain > 0 ? 3 : 0;
    if (const std::string why = serve::get_step_settings_problem(settings.step, kWindowTokens); !why.empty())
        return fail(why, 2);
    serve::set_paged_runtime_env(settings, !o.layer_split.empty());
    core::apply_gpu_defaults();

    std::string err;
    serve::get_protocol().start_status("Reading the model's weights");
    std::vector<int> devices;
    std::vector<int64_t> cuts;
    if (!find_devices(o, devices, cuts, err))
        return fail(err, 2);
    if (o.prompt_tokens == 0)
        o.prompt_tokens = choose_prompt_tokens(devices);
    Weights all;
    if (!all.describe(o.model, o.drafter, err))
        return fail(err);
    std::vector<kernels::NativeExpertLayout> layouts;
    for (const LayerWeights& w : all.layers())
        layouts.push_back(w.moe.expert);
    std::vector<int> lenders;   // the GPUs that run no layers
    if (devices.size() > 1 && cuts.empty() && settings.remote_experts != "off" &&
        core::get_hop_refusal(devices).empty() && LentExperts::takes(layouts)) {
        lenders.assign(devices.begin(), devices.end() - 1);
        devices = {devices.back()};
        settings.remote_experts = "on";   // (they do nothing else)
        if (settings.copy_back == "auto")   // (nobody waits for these copies, but for an expert only the SSD has)
            settings.copy_back = "on";
    }
    const std::vector<LayerRange> ranges = split_layers(all, devices, cuts, settings, o, err);
    if (ranges.empty())
        return fail(err, 2);
    Stages stages;
    for (size_t s = 0; s < devices.size(); ++s) {
        const core::OnDevice on(devices[s]);
        if (!stages.emplace_back().load(o.model, o.drafter, o.prompt_tokens, o.context, err, ranges[s]) ||
            (s > 0 && !stages[s - 1].set_next(stages[s], err)))
            return fail(err);
    }
    std::deque<LentExperts> lent;
    std::vector<LentExperts*> lent_experts;
    for (int lender : lenders) {
        const core::OnDevice on(devices.back());
        lent_experts.push_back(&lent.emplace_back());
        if (!lent.back().init(all.geometry(), layouts, lender, o.prompt_tokens, kWindowTokens, err))
            return fail(err);
    }
    stages.back().set_lenders(lent_experts);
    core::ExpertFiles files;
    core::RamExperts ram;
    CpuExperts cpu;
    if (!files.open(all.get_file_paths(), all.get_expert_files(), err))
        return fail(err);

    PagedCards cards;
    const bool cpu_takes_ram = !settings.gpu_experts_only && does_cpu_take_ram(devices);
    if (settings.popularity_decay > 0)   // (--expert-half-life: count_prompt_uses follows it too)
        o.adapt_decay = (float) std::pow(settings.popularity_decay, 4);
    choose_adaption(cpu_takes_ram && LentExperts::takes(layouts), o);
    PagedNemoChonk paged(stages, lent, all, cpu, ram, cpu_takes_ram, cards, o, settings.drafter);
    const std::vector<uint64_t> expert_bytes = paged.get_all_expert_bytes();
    kernels::init_routing_counts((int) paged.facts.n_layers, (int) paged.facts.n_expert, 1);
    std::vector<const uint8_t*> pages;   // each GPU's first page, where its copy back to RAM is timed
    const auto add_card = [&](int device, LayerRange layers, uint64_t weights) {
        PagedCard& card = serve::add_paged_card(cards, device, layers.first, layers.end, kProgram,
                                                *std::max_element(expert_bytes.begin(), expert_bytes.end()));
        if (!open_card_pool(paged, weights, settings, o.context, card, err))
            return false;
        pages.push_back(card.experts.pool().page_address(0));
        return true;
    };
    for (int lender : lenders)
        if (!add_card(lender, {0, 0}, 0))
            return fail(err);
    for (const Model& m : stages)
        if (!add_card(m.device(), m.layers(), m.weights().get_gpu_bytes()))
            return fail(err);
    if (!serve::open_ram_pool(kProgram, settings, files, kRamHeadroom, kStagedExperts, paged.get_layout(), cards,
                              paged.facts.expert_bytes, paged.facts.n_expert, paged.get_ranking(), pages, 0, ram,
                              err) ||
        !cpu.start(all, ram, std::max(o.prompt_tokens, kWindowTokens), devices, err))
        return fail(err);
    for (size_t s = 0; s < stages.size(); ++s) {
        stages[s].set_cpu_experts(&cpu, s, cpu_takes_ram);
        stages[s].set_use_decay(o.get_use_decay());
    }
    return serve::serve_paged_model(paged, cards, ram, settings);
}

}  // namespace strata::nemochonk
