// src/models/nemochonk/conversation_state.cpp - see include/strata/models/nemochonk/conversation_state.hpp.
#include "strata/models/nemochonk/conversation_state.hpp"

#include "strata/models/nemochonk/kernels/attention.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <utility>

namespace strata::nemochonk {

uint64_t get_state_bytes(const Geometry& g) { return (uint64_t) g.gdp_state_floats() * sizeof(float); }

uint64_t get_history_bytes(const Geometry& g) {
    return (uint64_t) (g.gdp_conv_channels() * (g.gdp_taps - 1)) * sizeof(float);
}

ConversationRegions describe_conversation(const Geometry& g, int64_t lb, int64_t le, bool has_drafter) {
    ConversationRegions r;
    r.lb = lb;
    r.le = le;
    has_drafter &= le == g.n_layers();
    const auto is_here = [&](int64_t layer, Mixer mixer) {
        return layer >= lb && layer < le && g.layers[(size_t) layer].mixer == mixer;
    };
    for (int64_t l = 0; l < g.n_layers(); ++l) {
        r.gdp.push_back(r.recurrent_bytes);
        if (is_here(l, Mixer::Gdp))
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
        add_rows(is_here(l, Mixer::Mqa), "Keys and values", "Index keys");
    add_rows(has_drafter, "Drafter's keys and values", "Drafter's index keys");
    return r;
}

core::RegionSpan get_card_span(const ConversationRegions& whole, const ConversationRegions& card) {
    if (card.lb == 0 && card.le == (int64_t) card.gdp.size())
        return {};   // (one GPU's: every region as it is)
    return core::get_packed_span(whole.gdp[(size_t) card.lb], card.recurrent_bytes, whole.kv[(size_t) card.lb],
                                 card.layout.regions.size() - 1);
}

std::vector<uint8_t> pack_restore_points(int64_t pos, const std::vector<const RestorePoints*>& cards) {
    std::vector<uint8_t> packed;
    const auto add = [&](int64_t v) {
        packed.insert(packed.end(), (const uint8_t*) &v, (const uint8_t*) (&v + 1));
    };
    add(pos);
    add((int64_t) cards[0]->size());
    for (size_t i = 0; i < cards[0]->size(); ++i) {
        const RestorePoint& first = (*cards[0])[i];
        add(first.pos);
        add(first.shared);
        add((int64_t) first.used);
        for (const RestorePoints* points : cards)
            packed.insert(packed.end(), (*points)[i].state.begin(), (*points)[i].state.end());
    }
    return packed;
}

bool unpack_restore_points(const std::vector<uint8_t>& packed, const std::vector<uint64_t>& card_bytes, int64_t& pos,
                           std::vector<RestorePoints>& cards) {
    size_t at = 0;
    const auto take = [&](int64_t& v) {
        if (packed.size() - at < sizeof v)
            return false;
        std::memcpy(&v, packed.data() + at, sizeof v);
        at += sizeof v;
        return true;
    };
    const uint64_t bytes = std::accumulate(card_bytes.begin(), card_bytes.end(), (uint64_t) 0);
    cards.assign(card_bytes.size(), {});
    int64_t count = 0;
    if (!take(pos) || !take(count) || count < 0 || count > kMaxRestorePoints)
        return false;
    for (int64_t i = 0; i < count; ++i) {
        int64_t point = 0, shared = 0, used = 0;
        if (!take(point) || !take(shared) || !take(used) || packed.size() - at < bytes)
            return false;
        for (size_t k = 0; k < cards.size(); ++k) {
            const auto from = packed.begin() + (ptrdiff_t) at;
            cards[k].push_back({point, shared != 0, (uint64_t) used, {from, from + (ptrdiff_t) card_bytes[k]}});
            at += (size_t) card_bytes[k];
        }
    }
    return at == packed.size();
}

}  // namespace strata::nemochonk
