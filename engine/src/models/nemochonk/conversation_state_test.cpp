// src/models/nemochonk/conversation_state_test.cpp - a conversation's state on the cards of a layer split: it goes to
// RAM at one layer cut and comes back at another, or on one GPU, with every byte.  No GPU, no model.
#include "strata/models/nemochonk/conversation_state.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

using namespace strata::nemochonk;
using namespace strata::core;

namespace {

constexpr int64_t kTokens = 100;

void check(bool ok, const std::string& what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::exit(1);
}

/// A model of 7 layers, small ones; layers 2 and 5 are MQA.
Geometry make_geometry() {
    Geometry g;
    g.n_embd = 16;
    g.gdp_heads = 2;
    g.gdp_key_dim = 4;
    g.gdp_value_dim = 2;
    for (int l = 0; l < 7; ++l)
        g.layers.push_back({l % 3 == 2 ? Mixer::Mqa : Mixer::Gdp, FeedForward::Moe});
    return g;
}

/// A pool in host memory with one conversation (id 1) of kTokens tokens in `regions`.
struct Pool {
    std::vector<std::unique_ptr<uint8_t[]>> chunks;
    std::unique_ptr<PagePool> pool;

    explicit Pool(const ConversationRegions& regions) {
        PagePoolConfig config;
        config.page_bytes = 1024;
        config.chunk_bytes = 4096 * 1024;
        PagePoolHooks hooks;
        hooks.alloc = [this](size_t bytes) { return chunks.emplace_back(new uint8_t[bytes]()).get(); };
        hooks.free = [](void*) {};
        pool = std::make_unique<PagePool>(regions.layout, config, hooks);
        pool->resize(config.chunk_bytes);
        check(pool->grow_conversation(1, kTokens).empty(), "the conversation gets its pages");
    }
    /// Calls `visit(region, byte's index in the region, byte)` for the bytes that the regions use.
    template <class Visit> void for_each_byte(Visit visit) const {
        const std::vector<StateRegion>& regions = pool->layout().regions;
        for (size_t r = 0; r < regions.size(); ++r) {
            uint64_t at = 0;
            for (PageId page : pool->conversation_blocks(1, r))
                for (uint64_t i = 0; i < pool->block_bytes(r) && at < regions[r].bytes_for(kTokens); ++i, ++at)
                    visit(r, at, pool->page_address(page)[i]);
        }
    }
    std::vector<uint8_t> get_bytes() const {
        std::vector<uint8_t> bytes;
        for_each_byte([&](size_t, uint64_t, uint8_t byte) { bytes.push_back(byte); });
        return bytes;
    }
};

using Cut = std::vector<int64_t>;   ///< the layers' bounds: 0, each later card's first layer, 7

std::vector<ConversationRegions> describe_cards(const Geometry& g, const Cut& cut) {
    std::vector<ConversationRegions> cards;
    for (size_t k = 0; k + 1 < cut.size(); ++k)
        cards.push_back(describe_conversation(g, cut[k], cut[k + 1], true));
    return cards;
}

void check_pages(const Geometry& g, const Cut& cut) {
    const ConversationRegions whole = describe_conversation(g, 0, g.n_layers(), true);
    Pool saved(whole), back(whole);
    uint32_t n = 1;
    saved.for_each_byte([&](size_t, uint64_t, uint8_t& byte) {
        n = n * 48271u % 2147483647u;
        byte = (uint8_t) (n >> 8);
    });
    std::string err;
    uint64_t recurrent = 0;
    for (const ConversationRegions& card : describe_cards(g, cut)) {
        Pool gpu(card);
        const std::string layers = "layers " + std::to_string(card.lb) + " to " + std::to_string(card.le - 1);
        bool ok = copy_conversation(*saved.pool, 1, *gpu.pool, 1, err, get_card_span(whole, card),
                                    get_card_span(card, card));
        check(ok, "the card of " + layers + " gets its part: " + err);
        ok = copy_conversation(*gpu.pool, 1, *back.pool, 1, err, get_card_span(card, card), get_card_span(whole, card));
        check(ok, "the card of " + layers + " gives its part back: " + err);
        recurrent += card.recurrent_bytes;
    }
    check(recurrent == whole.recurrent_bytes, "the cards' recurrent states add up to one GPU's");
    check(back.get_bytes() == saved.get_bytes(), "the parts of all cards are the whole state");
}

/// Gets the points that the cards of `cut` keep of the conversation whose whole states are `states`.
std::vector<RestorePoints> make_points(const Geometry& g, const Cut& cut,
                                       const std::vector<std::vector<uint8_t>>& states) {
    std::vector<RestorePoints> cards;
    size_t at = 0;
    for (const ConversationRegions& card : describe_cards(g, cut)) {
        RestorePoints& points = cards.emplace_back();
        for (size_t i = 0; i < states.size(); ++i) {
            const auto from = states[i].begin() + (ptrdiff_t) at;
            points.push_back({(int64_t) (10 * i + 5), i == 1, i + 3, {from, from + (ptrdiff_t) card.recurrent_bytes}});
        }
        at += card.recurrent_bytes;
    }
    return cards;
}

std::vector<uint8_t> pack(int64_t pos, const std::vector<RestorePoints>& cards) {
    std::vector<const RestorePoints*> all;
    for (const RestorePoints& points : cards)
        all.push_back(&points);
    return pack_restore_points(pos, all);
}

void check_points(const Geometry& g, const std::vector<Cut>& cuts) {
    std::vector<std::vector<uint8_t>> states(3);
    const uint64_t bytes = describe_conversation(g, 0, g.n_layers(), true).recurrent_bytes;
    for (size_t i = 0; i < states.size(); ++i)
        for (uint64_t b = 0; b < bytes; ++b)
            states[i].push_back((uint8_t) (b * 7 + b / 251 + i));
    const std::vector<uint8_t> packed = pack(42, make_points(g, cuts[0], states));
    for (const Cut& cut : cuts) {
        check(pack(42, make_points(g, cut, states)) == packed, "the packed points do not depend on the cut");
        std::vector<uint64_t> card_bytes;
        for (const ConversationRegions& card : describe_cards(g, cut))
            card_bytes.push_back(card.recurrent_bytes);
        int64_t pos = 0;
        std::vector<RestorePoints> cards;
        check(unpack_restore_points(packed, card_bytes, pos, cards) && pos == 42 && pack(pos, cards) == packed,
              "every cut takes them back");
        check(cards.back()[1].pos == 15 && cards.back()[1].shared && cards.back()[1].used == 4,
              "with each point's position, use and role");
        check(!unpack_restore_points({packed.begin(), packed.end() - 1}, card_bytes, pos, cards),
              "a damaged save is refused");
    }
}

}  // namespace

int main() {
    const Geometry g = make_geometry();
    // (each card has a GDP layer, as PagedNemoChonk::can_run_layers asks)
    const std::vector<Cut> cuts = {{0, 7}, {0, 3, 7}, {0, 2, 7}, {0, 1, 5, 7}, {0, 2, 4, 6, 7}};
    for (const Cut& cut : cuts)
        check_pages(g, cut);
    check_points(g, cuts);
    const ConversationRegions first = describe_conversation(g, 0, 2, true);
    check(first.layout.regions.size() == 1, "a card without MQA layers keeps no rows");
    std::puts("conversation_state_test: PASS");
    return 0;
}
