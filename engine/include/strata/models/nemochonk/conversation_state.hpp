// include/strata/models/nemochonk/conversation_state.hpp - where a conversation's state is on the card that runs layers
// [lb, le) of a Mistral 5 NemoChonk model, and how the parts of a layer split's cards make up the whole model's state,
// so that a conversation paused at one layer cut comes back at another.  No GPU (conversation_state_test.cpp).
#pragma once

#include "strata/common/state/pool_copy.hpp"
#include "strata/common/state/state_layout.hpp"
#include "strata/models/nemochonk/geometry.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::nemochonk {

inline constexpr int kMaxRestorePoints = 16;

/// Where a conversation's state is in a card's pool: one fixed region of every GDP layer's recurrent state and
/// convolution history and of the drafter's last hidden state, then the rows of each MQA layer and of the drafter's.
/// The drafter's state is on the card that runs the last layer.  The entries of other cards' layers mean nothing.
struct ConversationRegions {
    static constexpr size_t kRecurrent = 0;
    int64_t lb = 0, le = 0;
    std::vector<uint64_t> gdp;   ///< per layer: where its state starts in the fixed region; the history follows it
    std::vector<size_t> kv;      ///< per layer, the drafter's last: the region of its K/V rows; its index keys' follows
    uint64_t last_hidden = 0;    ///< where the drafter's hidden state starts in the fixed region
    uint64_t recurrent_bytes = 0;
    core::StateLayout layout;
};

uint64_t get_state_bytes(const Geometry& g);     ///< of one GDP layer's recurrent state
uint64_t get_history_bytes(const Geometry& g);   ///< of one GDP layer's convolution history

ConversationRegions describe_conversation(const Geometry& g, int64_t lb, int64_t le, bool has_drafter);

/// Gets the part of a pool of the regions `whole` (every layer's) that a card of the regions `card` holds; with `card`
/// itself as `whole`, everything in that card's own pool, in the same pieces.
core::RegionSpan get_card_span(const ConversationRegions& whole, const ConversationRegions& card);

/// A card's recurrent state after a conversation's first `pos` tokens, in RAM.  The rest of its state is a row a token.
struct RestorePoint {
    int64_t pos = 0;
    bool shared = false;
    uint64_t used = 0;
    std::vector<uint8_t> state;
};
using RestorePoints = std::vector<RestorePoint>;

/// Packs the position and the restore points of a conversation, whose cards (in the order of their layers) keep the
/// same points, each its layers' state.  The result does not depend on the layer cut.
std::vector<uint8_t> pack_restore_points(int64_t pos, const std::vector<const RestorePoints*>& cards);
/// Unpacks pack_restore_points' `packed` for cards that keep `card_bytes` of recurrent state each.  False when it is
/// damaged.
bool unpack_restore_points(const std::vector<uint8_t>& packed, const std::vector<uint64_t>& card_bytes, int64_t& pos,
                           std::vector<RestorePoints>& cards);

}  // namespace strata::nemochonk
