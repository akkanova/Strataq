// src/models/glimmer/paged_model.cpp - see include/strata/models/glimmer/paged_model.hpp.
#include "strata/models/glimmer/paged_model.hpp"

#include "strata/base/gpu/device.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/platform/os.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/serve/paged_engine.hpp"
#include "strata/common/serve/split_stages.hpp"
#include "strata/common/settings_list.hpp"
#include "strata/common/state/conversation_block_tables.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/common/hand_offs.hpp"
#include "strata/models/common/text_model.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"
#include "strata/models/glimmer/model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>

namespace strata::glimmer {
namespace {

using core::StateLayout;
using serve::PagedCard;
using serve::PagedCards;
using serve::PagedParts;
using serve::PagedSettings;

const std::string kProgram = "strata-glimmer";
constexpr uint64_t kPageBytes = 256 << 10;      ///< of the pools: 256 tokens of a layer
constexpr uint64_t kRamHeadroom = 8ull << 30;   ///< the RAM that the RAM's pool leaves free at its largest
constexpr int kShortPiece = 512;                ///< of a prompt, in tokens, while other conversations wait for it
constexpr int64_t kRewindStep = 64;             ///< tokens between the positions a conversation offers to go back to

struct ProgramOptions {
    std::string model;
    int64_t context = 32768;       ///< --max-context
    int prompt_tokens = 0;         ///< --prefill-chunk: the tokens of a prompt that the GPU reads at a time; 0: auto
    std::vector<int64_t> end_tokens{200001, 200008};   ///< --eos-ids; default: the end of the text and of a turn
    int batch = 0;                 ///< --batch
    serve::SplitOptions split;
};

/// Gets what a conversation keeps on a card that runs layers [lb, le): a row a token in each layer.  (A windowed layer
/// needs only the last ones, but keeps all, so that a conversation can go back to any token.)
StateLayout describe_conversation(int64_t lb, int64_t le) {
    StateLayout layout;
    for (int64_t l = lb; l < le; ++l)
        layout.add(core::RegionKind::per_token, kCellBytes, 1, 1, "Keys and values");
    return layout;
}

/// Prices each layer for the layer split's planner.
core::LayerSizes get_split_sizes(const Weights& weights) {
    core::LayerSizes sizes;
    sizes.dense = weights.get_layer_bytes();
    sizes.expert.assign(sizes.dense.size(), 0);
    sizes.fixed_state.assign(sizes.dense.size(), 0);
    sizes.token_bytes.assign(sizes.dense.size(), kCellBytes);
    return sizes;
}

/// A conversation's cells in a card's pool: a region for each layer that the card runs.
struct Part final : serve::PagedPart {
    const PagedCard& card;
    const int64_t context;
    core::ConversationBlockTables tables;
    /// Per layer of the model: where the kernels find them.  The entries of other cards' layers mean nothing.
    std::vector<models::KvRows> kv;
    int64_t pos = 0;                  ///< the tokens whose cells it holds

    Part(const PagedCard& c, int64_t max_tokens) : card(c), context(max_tokens) {}

    bool is_ready() const override { return tables.is_ready(); }
    bool init(core::PagePool& pool, core::ConversationId id, std::string& err) override {
        std::vector<core::ConversationBlockTables::TableSize> sizes((size_t) (card.le - card.lb));
        for (size_t r = 0; r < sizes.size(); ++r)
            sizes[r].entries = context / get_rows_per_block(pool, r) + 2;
        if (!tables.attach(pool, id, card.dev, sizes, 0, err))
            return false;
        pool.set_conversation_label(id, "Conversation " + std::to_string(id));
        return find_cells(tables.grow(0, err));
    }
    bool reserve(int64_t tokens, std::string& err) override { return find_cells(tables.grow(tokens, err)); }
    bool can_reserve_without_growth(int64_t tokens) const override { return tables.has_blocks_for(tokens); }
    void truncate(int64_t tokens) override {
        pos = std::min(pos, tokens);
        tables.truncate(tokens);
    }
    void release() override {
        pos = 0;
        tables.release();
    }
    bool refresh(std::string& err) override { return find_cells(tables.refresh(err)); }
    void clear_state() override { pos = 0; }
    void set_layers(int64_t, int64_t) override {}   // (`card` has them)
    uint64_t bytes() const override { return tables.bytes(); }
    core::ConversationId id() const override { return tables.id(); }
    int64_t get_pool_tokens(int64_t tokens) const override { return tokens; }

private:
    int64_t get_rows_per_block(const core::PagePool& pool, size_t region) const {
        return (int64_t) (pool.block_bytes(region) / kCellBytes);
    }
    /// Notes where the cells are after `ok`, a change of the blocks.
    bool find_cells(bool ok) {
        if (!ok)
            return false;
        kv.resize((size_t) card.le);
        for (size_t r = 0; r < (size_t) (card.le - card.lb); ++r) {
            models::KvRows& rows = kv[(size_t) card.lb + r];
            rows.blocks = (uint8_t* const*) tables.table(r);
            rows.host_blocks = tables.blocks(r).data();
            rows.per_block = (uint32_t) get_rows_per_block(tables.pool(), r);
            rows.bytes = kCellBytes;
        }
        return true;
    }
};
Part& get_part(const PagedParts& parts, size_t card) { return static_cast<Part&>(*parts[card]); }

/// The model for the paged engine, on one GPU or on the cards of a layer split, each with a Model of its own that runs
/// its layers.  The GPUs hold all of the weights.  It has no experts, so the pools hold conversations only.
class PagedGlimmer final : public models::TextModel {
public:
    /// `models`: one for each of `cards`, which the start adds.
    PagedGlimmer(std::deque<Model>& models, const PagedCards& cards, const ProgramOptions& o)
        : TextModel(models[0].geometry().n_vocab, kStepTokens, kImageToken, models[0].geometry().n_embd),
          models_(models), last_(models.back()), cards_(cards), o_(o),
          layout_(describe_conversation(0, last_.geometry().n_layers())), sessions_(models.size()) {
        const Geometry& g = last_.geometry();
        facts.name = kProgram;
        facts.n_layers = g.n_layers();
        facts.context = o.context;
        facts.max_rows = kStepTokens;
        facts.end_tokens = o.end_tokens;
        facts.kv_quantization = "fp16";
        facts.draft_rule = {kernels::DraftRule::Exact};
        facts.expert_bytes.assign((size_t) g.n_layers(), 0);
        facts.row_bytes = (uint64_t) g.n_embd * sizeof(float);
        facts.layer_split = o.split.layer_split;
    }

    ~PagedGlimmer() override {
        // The streams also use the hand-offs and the pools, which are released before the models.
        std::string err;
        (void) wait_state(err);
    }

    /// Makes the memory through which each card hands the residual to the next one; false without room.
    bool make_hand_offs() {
        return hand_offs_.init(models_.size(), (size_t) o_.prompt_tokens * (size_t) last_.geometry().n_embd);
    }
    /// Gets the regions of a conversation in the RAM's pool: every layer's, whatever the layer cut is.
    const StateLayout& get_whole_layout() const { return layout_; }

    // ---- per card

    PagedParts make_parts(PagedCard& card, size_t, size_t count, std::string&) override {
        PagedParts parts;
        for (size_t i = 0; i < count; ++i) {
            parts.push_back(std::make_unique<Part>(card, facts.context));
            sessions_[card.index].push_back(static_cast<Part*>(parts.back().get()));
        }
        return parts;
    }
    bool get_card_layout(const PagedCard&, int64_t lb, int64_t le, StateLayout& layout, std::string&) const override {
        layout = describe_conversation(lb, le);
        return true;
    }
    bool set_card_layers(const PagedCard& card, std::string& err) override {
        return models_[card.index].set_layers(card.lb, card.le, err);
    }
    bool can_run_layers(int64_t lb, int64_t le) const override { return lb < le; }
    core::RegionSpan get_gpu_span(const PagedCard&) const override { return {}; }
    core::RegionSpan get_ram_span(int64_t lb, int64_t le) const override {
        core::RegionSpan span;
        span.first = (size_t) lb;
        span.count = (size_t) (le - lb);
        return span;
    }
    std::vector<core::ExpertKey> get_card_ranking(int64_t, int64_t, int64_t& max_experts) const override {
        max_experts = 0;
        return {};
    }
    std::vector<int32_t>& get_residency() override { return residency_; }
    bool publish_residency(const PagedCard&, const std::vector<const uint8_t*>&, std::string&) override { return true; }
    std::vector<float>& get_usage() override { return usage_; }
    int64_t get_cpu_experts() const override { return 0; }
    core::LayerSizes get_layer_sizes(uint64_t) const override { return get_split_sizes(last_.weights()); }

    // ---- per conversation

    bool save_state(const PagedParts&, std::vector<uint8_t>& state, std::string&) const override {
        state.clear();   // (all of it is in the pages)
        return true;
    }
    bool restore_state(const std::vector<uint8_t>&, const PagedParts& parts, const std::vector<int32_t>&, int64_t kept,
                       std::string&) const override {
        set_pos(parts, kept);
        return true;
    }
    bool get_session_identity(core::SessionFileIdentity& id, std::string& err) const override {
        std::vector<core::SessionModelFile> files;
        for (const std::string& path : last_.weights().get_file_paths())
            files.push_back({"weights " + std::to_string(files.size()), path});
        core::SessionIdentityBuilder config(0x474c494d4d455231ull);   // "GLIMMER1"
        config.i64("context", facts.context);
        id.config = config.digest();
        return core::session_model_fingerprint(files, id.model, err);
    }
    bool keep_restore_point(const PagedParts&, const std::vector<int64_t>&, int64_t, bool, std::string&) override {
        return true;   // (it can go back to any token)
    }
    std::vector<int64_t> get_rewind_points(const PagedParts& parts) const override {
        std::vector<int64_t> at;
        for (int64_t pos = kRewindStep; pos < get_part(parts, 0).pos; pos += kRewindStep)
            at.push_back(pos);
        return at;
    }
    bool rewind(const PagedParts& parts, int64_t tokens, std::string&) override {
        set_pos(parts, tokens);
        return true;
    }
    void forget_drafts(int) override {}

    // ---- the prompt and the step

    int64_t get_prompt_chunk(int64_t, bool alone) const override {
        return alone ? o_.prompt_tokens : std::min(o_.prompt_tokens, kShortPiece);
    }
    bool read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool,
                     const PromptControl& control, int64_t& took, std::string& err) override;
    bool run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) override;
    bool keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool, std::string&) override {
        size_t window = 0;
        spec::for_each_window(rows, [&](size_t first, size_t) {   // (a later run writes over the rows not kept)
            const int64_t pos = rows[first].pos + kept[window++];
            for (const std::vector<Part*>& parts : sessions_)
                parts[(size_t) rows[first].session]->pos = pos;
        });
        return true;
    }
    bool wait_state(std::string& err) override {
        bool ok = true;
        for (const Model& model : models_)
            ok = model.wait() && ok;
        if (!ok)
            err = "the GPU failed while waiting for the model's state";
        return ok;
    }
    int propose(serve::PagedPart&, int, int32_t, int64_t, int, int32_t*, std::string&, spec::DraftContext*) override {
        return 0;
    }
    bool switch_drafter(bool, std::string& err) override {
        err = "this engine has no drafter yet";
        return false;
    }
    void describe(Json& info) const override { info.add("engine", STRATA_VERSION).add("kv", facts.kv_quantization); }

private:
    static void set_pos(const PagedParts& parts, int64_t pos) {
        for (size_t k = 0; k < parts.size(); ++k)
            get_part(parts, k).pos = pos;
    }
    /// Runs `tokens` through every layer, card after card; `windows`: per card.
    bool run_cards(const std::vector<std::vector<Window>>& windows, const std::vector<int32_t>& tokens,
                   PictureRows pictures, std::string& err);

    std::deque<Model>& models_;                  ///< per card
    Model& last_;                                ///< the last card's, which has the head
    const PagedCards& cards_;
    const ProgramOptions o_;
    const StateLayout layout_;                   ///< of one GPU that runs every layer
    models::HandOffs hand_offs_;
    std::vector<std::vector<Part*>> sessions_;   ///< per card, then per session
    std::vector<int32_t> residency_;   ///< empty, as usage_: no experts
    std::vector<float> usage_;
};

bool PagedGlimmer::read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool,
                               const PromptControl& control, int64_t& took, std::string& err) {
    took = 0;
    while (took < n) {
        if (control.should_stop && control.should_stop()) {
            err = "cancelled";   // (between chunks: the state is where on_chunk last said)
            return false;
        }
        const int64_t at = from + took, now = std::min<int64_t>(n - took, o_.prompt_tokens);
        const std::vector<int32_t> tokens(ids.begin() + at, ids.begin() + at + now);
        std::vector<std::vector<Window>> windows;
        for (size_t k = 0; k < parts.size(); ++k)
            windows.push_back({{&get_part(parts, k).kv, at, (int) now}});
        if (!run_cards(windows, tokens, get_pictures(at), err))
            return false;
        if (!last_.wait()) {
            err = "the GPU failed while it read the prompt";
            return false;
        }
        set_pos(parts, at + now);
        took += now;
        if (control.on_progress)
            control.on_progress(at + now);
        if (!control.on_chunk(at, now, err))
            return false;
        if (took < n && control.should_yield && control.should_yield())
            return true;
    }
    return true;
}

/// Runs the rows of all conversations through the model together: a pass reads every weight, so another conversation
/// in it costs little.
bool PagedGlimmer::run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) {
    picks.assign(rows.size(), -1);
    if (rows.empty())
        return true;
    if ((int) rows.size() > kStepTokens) {
        err = "a step of " + std::to_string(rows.size()) + " rows, of at most " + std::to_string(kStepTokens);
        return false;
    }
    std::vector<int32_t> tokens;
    for (const spec::StepRow& row : rows)
        tokens.push_back(row.token);
    std::vector<std::vector<Window>> windows(models_.size());
    spec::for_each_window(rows, [&](size_t first, size_t end) {
        for (size_t k = 0; k < windows.size(); ++k)
            windows[k].push_back({&sessions_[k][(size_t) rows[first].session]->kv, rows[first].pos,
                                  (int) (end - first)});
    });
    if (!run_cards(windows, tokens, nullptr, err))
        return false;
    const core::OnDevice on(cards_.back().dev);   // (the sampler's)
    return pick_tokens(rows, last_.compute_logits(0, (int) rows.size()), picks, last_.stream(), err);
}

bool PagedGlimmer::run_cards(const std::vector<std::vector<Window>>& windows, const std::vector<int32_t>& tokens,
                             PictureRows pictures, std::string& err) {
    const size_t failed = hand_offs_.run_cards([&](size_t k, const float* from, float* to) {
        return models_[k].run(windows[k], tokens.data(), pictures, from, to);
    });
    if (failed == models_.size())
        return true;
    err = cards_[failed].id + " failed while it ran its layers";
    return false;
}

/// Reads the program's own options from `argv`, which holds no others.  -1: go on, else the exit status.
int read_options(int argc, char** argv, ProgramOptions& o) {
    const auto refuse = [](const std::string& why) {
        std::fprintf(stderr, "error: %s: %s\n", kProgram.c_str(), why.c_str());
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = get_primary_option(argv[i]);
        if (a == "--serve")
            continue;
        if (i + 1 >= argc)
            return refuse("unknown option " + a + ", or one without its value");
        const std::string v = argv[++i];
        std::string err;
        if (a == "--model")
            o.model = v;
        else if (a == "--max-context")
            o.context = std::atoll(v.c_str());
        else if (a == "--prefill-chunk")
            o.prompt_tokens = v == "0" || v.starts_with("auto") ? 0 :
                              std::clamp(std::atoi(v.c_str()), kStepTokens, 4096);
        else if (a == "--batch")
            o.batch = std::max(0, std::atoi(v.c_str()));
        else if (a == "--layer-split")
            o.split.layer_split = v;
        else if (a == "--split-device")
            o.split.split_device = v;
        else if (a != "--eos-ids")
            return refuse("unknown option " + a);
        else if (!serve::parse_i64_list(v.c_str(), o.end_tokens, err))
            return refuse("--eos-ids: " + err);
    }
    return !o.model.empty() && o.context > 0 ? -1 : refuse("--model FILE.gguf is needed, and a --max-context above 0");
}

/// Gets about what a GPU's work buffers for prompts of `tokens` tokens at a time take, the kernel libraries among them.
uint64_t get_buffer_bytes(int tokens) { return (uint64_t) tokens * (400ull << 10) + (400ull << 20); }

/// Chooses how many tokens of a prompt the GPUs read at a time.  Each piece unpacks the weights anew: on an RTX 3080
/// pieces of 2048 were read 26% faster than those of 512, and larger ones no faster.  They take 0.5 GiB more, so the
/// GPUs must have room for a conversation of kRoomyTokens tokens (or `context`, if less) beside that.  Cards without
/// attend_prompt, where nobody measured it and a piece takes longer, keep 512.
int choose_prompt_tokens(const std::vector<int>& devices, const Weights& weights, uint64_t reserve, int64_t context) {
    constexpr int kLongPiece = 2048;
    constexpr int64_t kRoomyTokens = 32768;
    const std::vector<uint64_t>& layers = weights.get_layer_bytes();
    uint64_t room = 0, needed = (uint64_t) std::min(context, kRoomyTokens) * layers.size() * kCellBytes;
    for (const uint64_t bytes : layers)
        needed += bytes;
    for (const int device : devices) {
        const core::OnDevice on(device);
        if (!has_attend_prompt())
            return kShortPiece;
        room += serve::get_gpu_room(device, reserve + get_buffer_bytes(kLongPiece)) /
                (uint64_t) std::count(devices.begin(), devices.end(), device);
    }
    return room >= needed ? kLongPiece : kShortPiece;
}

/// Opens the card's page pool for the conversations of the layers of its model `m`.
bool open_card_pool(const PagedGlimmer& model, const Model& m, const PagedSettings& s, PagedCard& card,
                    std::string& err) {
    const uint64_t keep = s.get_vram_reserve_bytes();
    const std::vector<uint64_t>& no_experts = model.facts.expert_bytes;
    const StateLayout layout = describe_conversation(card.lb, card.le);
    serve::CardPoolPlan plan = serve::plan_card_pool(card, s, layout, model.facts.context, kPageBytes, no_experts, {},
                                                     0, keep, m.weights().get_gpu_bytes());
    const core::OnDevice on(card.dev);
    if (!card.experts.open(serve::get_gpu_chunk_memory(card.dev, plan.config.chunk_bytes), plan.bytes, layout,
                           plan.config, no_experts, 0, 0, {}, {false, keep}, err)) {
        err = serve::get_gpu_pool_error(card, plan, err);
        return false;
    }
    serve::say_gpu_pool(kProgram, card, plan);
    return true;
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
    settings.drafter = settings.drafter_auto = false;
    if (settings.step.concurrent < 0)
        settings.step.concurrent = serve::get_default_concurrent(o.batch, settings.step.rows);
    if (settings.step.lookahead < 0)
        settings.step.lookahead = settings.suffix_draft > 0 || settings.lookup_chain > 0 ? 3 : 0;
    if (const std::string why = serve::get_step_settings_problem(settings.step, kStepTokens); !why.empty())
        return fail(why, 2);
    std::string err;
    serve::SplitStages stages{{0}, {}};
    const bool is_split = !o.split.layer_split.empty();
    if (is_split && !(err = serve::read_split_stages(o.split, {}, stages)).empty())
        return fail(err, 2);
    serve::set_paged_runtime_env(settings, false);
    if (is_split && !(err = serve::fill_split_devices(stages, core::device_count())).empty())
        return fail(err, 2);
    core::apply_gpu_defaults();

    serve::get_protocol().start_status("Reading the model's weights");
    std::deque<Model> models;
    while (models.size() < stages.devices.size())
        if (!models.emplace_back().open(o.model, err))
            return fail(err);
    const Weights& weights = models[0].weights();
    if (o.prompt_tokens == 0)
        o.prompt_tokens = choose_prompt_tokens(stages.devices, weights, settings.get_vram_reserve_bytes(), o.context);
    if (is_split) {
        const uint64_t keep = settings.get_vram_reserve_bytes() + get_buffer_bytes(o.prompt_tokens);
        err = serve::fill_split_cuts(stages, settings, keep, get_split_sizes(weights), {}, kProgram);
        if (!err.empty())
            return fail(err, 2);
    }
    PagedCards cards;
    PagedGlimmer paged(models, cards, o);
    for (size_t k = 0; k < models.size(); ++k) {
        const auto [lb, le] = serve::get_card_layers(stages.cuts, k, paged.facts.n_layers);
        if (!models[k].load(lb, le, o.prompt_tokens, stages.devices[k], err))
            return fail(err);
    }
    if (!paged.make_hand_offs())
        return fail("the RAM has no room for the buffers between the cards");
    // the RAM's pool holds paused conversations only: by default as much as one of --max-context tokens
    if (settings.ram_mib < 0)
        settings.ram_mib = (int64_t) (std::min(serve::get_ram_room(kRamHeadroom),
                                               serve::get_conversation_bytes(paged.get_whole_layout(), o.context,
                                                                             kPageBytes)) >> 20);
    core::ExpertFiles files;
    core::RamExperts ram;
    std::vector<const uint8_t*> pages;   // each card's first page, where its copy back to RAM is timed
    for (size_t k = 0; k < models.size(); ++k) {
        const auto [lb, le] = serve::get_card_layers(stages.cuts, k, paged.facts.n_layers);
        PagedCard& card = serve::add_paged_card(cards, stages.devices[k], lb, le, kProgram, kPageBytes);
        if (!open_card_pool(paged, models[k], settings, card, err))
            return fail(err);
        pages.push_back(card.experts.pool().page_address(0));
    }
    if (!files.open(weights.get_file_paths(), {}, err) ||
        !serve::open_ram_pool(kProgram, settings, files, kRamHeadroom, 1, paged.get_whole_layout(), cards,
                              paged.facts.expert_bytes, 0, {}, pages, 0, ram, err))
        return fail(err);
    return serve::serve_paged_model(paged, cards, ram, settings);
}

}  // namespace strata::glimmer
