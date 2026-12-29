// src/common/spec/draft_policy.cpp - see include/strata/common/spec/draft_policy.hpp.
#include "strata/common/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>

namespace strata::spec {
namespace {

constexpr double kCostFade = 0.98;      // of a size's weight with each measurement of any size
constexpr double kOwnCostAfter = 8;     // measurements after which a size's own time counts as much as the line
constexpr double kRateFade = 0.97;      // of the drafter's tokens and ms with each step
constexpr double kGuessFade = 0.98, kLookupFade = 0.97;   // of the counted guesses with each window
constexpr double kForget = 0.99;         // of the same with each step, so that what failed is tried again
constexpr double kFirstGuessWeight = 6, kFirstLookupWeight = 4;
constexpr double kMargin = 0.03;        // by which a lookup must beat the drafter
constexpr double kNewSizeDiscount = 0.8;   // a window larger than all before is tried when it may pay
constexpr int kTrialSteps = 24, kPauseSteps = 128;   // of the drafter
// A repeat's guesses hold the more often the longer it is; these are the shares before any was checked.
constexpr double kFirstRepeatRate[] = {0.5, 0.75, 0.9, 0.96}, kFirstSeriesRate = 0.95;
constexpr double kFirstChainRate[] = {0.45, 0.65, 0.8, 0.9};
// Finest near 1, where long windows are decided (Basalt-Ampere's bins)
constexpr double kChanceEdges[] = {0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995};

}  // namespace

double CostLine::observe(int n, double ms) {
    n = std::clamp(n, 1, kMost);
    const size_t i = (size_t) n;
    if (is_measured()) {
        const double expected = get_ms(n);
        // (a size's first step captures its graph in some engines, which says nothing about its cost)
        ms = count_[i] == 0 ? std::min(ms, expected) : std::min(ms, 2 * expected);
    }
    for (double& w : weight_)
        w *= kCostFade;
    weight_[i] += 1;
    ms_[i] += (ms - ms_[i]) / std::min(weight_[i], 10.0);
    ++count_[i];
    return ms;
}

bool CostLine::is_measured() const {
    return std::any_of(count_.begin(), count_.end(), [](int n) { return n > 0; });
}

bool CostLine::is_beyond(int n) const {
    return std::none_of(count_.begin() + n, count_.end(), [](int count) { return count > 1; });
}

double CostLine::get_ms(int n) const {
    n = std::clamp(n, 1, kMost);
    const double w = weight_[(size_t) n], line = get_line_ms(n);
    return (w * ms_[(size_t) n] + kOwnCostAfter * line) / (w + kOwnCostAfter);
}

double CostLine::get_line_ms(double n) const {
    double w = 0, x = 0, y = 0, xx = 0, xy = 0;
    for (int i = 1; i <= kMost; ++i) {
        const double wi = std::min(weight_[(size_t) i], 16.0), yi = ms_[(size_t) i];
        w += wi;
        x += wi * i;
        y += wi * yi;
        xx += wi * i * i;
        xy += wi * i * yi;
    }
    if (w <= 0)
        return 1 + first_slope_ * (n - 1);
    x /= w;
    y /= w;
    const double spread = xx / w - x * x, first = first_slope_ * y / (1 + first_slope_ * (x - 1));
    const double slope = spread > 0.05 ? (xy / w - x * y) / spread : first;
    return std::max(y + std::max(slope, 0.1 * first) * (n - x), 0.05 * y);
}

bool DraftPolicy::keep_guess(Chain& chain, float p) const {
    if (chain.ended)
        return false;
    const double chance = chain.chance * get_guess_rate(p);
    const int rows = chain.guesses + 1;
    const double draft_ms = drafts_.is_measured() ? drafts_.get_next_ms(rows) : 0;
    if (rows >= kMaxT || chance * get_ms_per_token() < steps_.get_next_ms(rows) + draft_ms) {
        chain.ended = true;
        return false;
    }
    chain.chance = chance;
    ++chain.guesses;
    return true;
}

bool DraftPolicy::choose_drafting() {
    if (pause_ == 0 && drafting_.steps >= kTrialSteps &&
        drafting_.get_ms_per_token() > (1 + kMargin) * steps_.get_ms(1)) {
        pause_ = kPauseSteps;
        drafting_ = {};
    }
    if (pause_ == 0)
        return true;
    --pause_;
    return false;
}

int DraftPolicy::choose_lookup(int n, GuessSource source, int match) const {
    const double q = get_lookup_rate(source, match);
    double tokens = 1, chance = 1, best_rate = (1 + kMargin) / get_ms_per_token();
    int best = 0;
    for (int k = 1; k <= std::min(n, kMaxT - 1); ++k) {
        chance *= q;
        tokens += chance;
        const double rate = tokens / (steps_.get_ms(k + 1) * (steps_.is_beyond(k + 1) ? kNewSizeDiscount : 1));
        if (rate > best_rate) {
            best_rate = rate;
            best = k;
        }
    }
    return best;
}

int DraftPolicy::choose_chain(int guesses, double chance, int n, int match) const {
    const size_t i = get_match_class(match);
    const double c = chains_[i].get(kFirstChainRate[i], kFirstLookupWeight), alone = steps_.get_ms(guesses + 1);
    double tokens = 0, best_gain = kMargin * alone;
    int best = 0;
    for (int k = 1; k <= std::min(n, kMaxT - 1 - guesses); ++k) {
        chance *= c;
        tokens += chance;
        const double gain = tokens * get_ms_per_token() - (steps_.get_ms(guesses + 1 + k) - alone);
        if (gain > best_gain) {
            best_gain = gain;
            best = k;
        }
    }
    return best;
}

void DraftPolicy::observe(const WindowOutcome& o) {
    for (Share& s : guesses_)
        s.add(0, false, kForget);
    for (Share& s : lookups_)
        s.add(0, false, kForget);
    if (o.step_ms > 0) {
        double ms = steps_.observe(o.rows, o.step_ms);
        if (o.drafted > 0)
            ms += drafts_.observe(o.drafted, o.draft_ms);
        if (o.source == GuessSource::Drafter) {
            rate_.add(o.accepted + 1, ms);
            if (o.drafted > 0)
                drafting_.add(o.accepted + 1, ms);
        }
    }
    if (o.source != GuessSource::Drafter) {
        const size_t i = o.source == GuessSource::Series ? kMatches : get_match_class(o.match);
        lookups_[i].add(o.accepted, o.accepted < o.rows - 1, kLookupFade);
        return;
    }
    // a guess was put to the test when all before it were kept
    const int own = std::min((int) o.confidence.size(), o.rows - 1 - o.chained);
    for (int j = 0; j < own && j <= o.accepted; ++j)
        guesses_[get_chance_class(o.confidence[(size_t) j])].add(j < o.accepted, j >= o.accepted, kGuessFade);
    if (o.chained > 0 && o.accepted >= own)
        chains_[get_match_class(o.chain_match)].add(o.accepted - own, o.accepted < own + o.chained, kLookupFade);
}

void DraftPolicy::change_text() {
    const auto fade = [](auto& shares, double most) {
        for (Share& s : shares)
            if (const double n = s.kept + s.lost; n > most)
                s.add(0, false, most / n);
    };
    fade(guesses_, 6);
    fade(lookups_, 1);
    fade(chains_, 1);
    drafting_ = {};
    pause_ = 0;
}

double DraftPolicy::get_ms_per_token() const { return rate_.steps > 0 ? rate_.get_ms_per_token() : steps_.get_ms(1); }

void DraftPolicy::Rate::add(int more_tokens, double more_ms) {
    tokens = kRateFade * tokens + more_tokens;
    ms = kRateFade * ms + more_ms;
    ++steps;
}

double DraftPolicy::get_guess_rate(double p) const {
    return guesses_[get_chance_class(p)].get(std::clamp(p, 0.0, 1.0), kFirstGuessWeight);
}

double DraftPolicy::get_lookup_rate(GuessSource source, int match) const {
    const size_t i = source == GuessSource::Series ? kMatches : get_match_class(match);
    return lookups_[i].get(i == kMatches ? kFirstSeriesRate : kFirstRepeatRate[i], kFirstLookupWeight);
}

void DraftPolicy::Share::add(int more_kept, bool is_lost, double fade) {
    kept = fade * kept + more_kept;
    lost = fade * lost + is_lost;
}

size_t DraftPolicy::get_match_class(int match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }

size_t DraftPolicy::get_chance_class(double p) {
    return (size_t) (std::upper_bound(std::begin(kChanceEdges), std::end(kChanceEdges), p) - std::begin(kChanceEdges));
}

}  // namespace strata::spec
