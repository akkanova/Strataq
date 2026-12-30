#pragma once
// How often the decode steps use each group of neighbouring experts, for the Activity page's expert map
// (docs/contracts/protocol.md, `expert_uses`).  Host-only.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

/// Running totals of the experts' uses, by cells: each counts a group of neighbouring experts.  One thread adds;
/// any thread may read meanwhile, and may then see a step half added.
class ExpertUses {
public:
    /// The most cells: enough to tell groups apart, and few enough to send twice a second.
    static constexpr size_t kMostCells = 576;

    /// Per cell, all uses, and those of experts that a GPU's memory held (never more).
    struct Totals {
        std::vector<int64_t> all, vram;
    };

    /// Starts counting the experts with these numbers (layer * n_expert + expert), in this order, from zero.  Call it
    /// before any thread reads.
    void open(std::vector<size_t> experts) {
        const size_t cells = std::min(experts.size(), kMostCells);
        experts_ = std::move(experts);
        seen_.assign(experts_.size(), 0);
        all_ = std::vector<std::atomic<int64_t>>(cells);
        vram_ = std::vector<std::atomic<int64_t>>(cells);
    }
    /// Adds what `counts`, the uses so far (which may wrap around) by expert number, gained since the last call;
    /// `is_in_vram(i)` tells whether a GPU's memory holds expert number `i`.  Nothing before open().
    template <class IsInVram>
    void add_new(const volatile uint32_t* counts, const IsInVram& is_in_vram) {
        for (size_t k = 0; k < experts_.size(); ++k) {
            const uint32_t count = counts[experts_[k]], added = count - seen_[k];
            if (added == 0)
                continue;
            seen_[k] = count;
            const size_t cell = k * all_.size() / experts_.size();
            all_[cell].fetch_add(added, std::memory_order_relaxed);
            if (is_in_vram(experts_[k]))
                vram_[cell].fetch_add(added, std::memory_order_release);
        }
    }
    /// Gets how many experts are counted; 0 before open().
    int64_t get_experts() const { return (int64_t) experts_.size(); }
    Totals get_totals() const {
        Totals totals;
        totals.vram.assign(vram_.begin(), vram_.end());   // (first: a use is added to `all_` before `vram_`)
        totals.all.assign(all_.begin(), all_.end());
        return totals;
    }

private:
    std::vector<size_t> experts_;   ///< open's
    std::vector<uint32_t> seen_;    ///< per one of these, the count add_new saw last
    std::vector<std::atomic<int64_t>> all_, vram_;
};

}  // namespace strata::core
