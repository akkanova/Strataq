// src/common/kernels/prefill/staged_relu_experts.cu - see
// include/strata/common/kernels/prefill/staged_relu_experts.hpp.
#include "strata/common/kernels/prefill/staged_relu_experts.hpp"

#if defined(STRATA_PREFILL_MMQ) && !defined(__HIPCC__)

#include "strata/base/gpu/pinned_ring.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/prefill/moe_mmq.hpp"
#include "strata/common/kernels/relu_square.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>

namespace strata::prefill {
namespace {

using kernels::NativeExpertLayout;

constexpr int kMxfp4 = 39;                          // ggml's type id
constexpr int kGroupExperts = mmq::kGatherGroupMax;  // whose products share a launch
constexpr int kStages = 4;                          // staging buffers, each for a group: one computes, others fill
constexpr int kLeastGroupRows = 4096;               // the entries of a group: more need a larger `inner`

/// Experts that are computed together: places [first, end) in the order of a call's experts.
struct Group {
    int first, end;
    int row, rows;   // of the call's entries, sorted by expert
};

/// How a call's entries are laid out for the products: a row each, sorted by expert.
struct Plan {
    std::vector<int> count;      ///< per expert: its entries
    std::vector<int> experts;    ///< those that are computed
    std::vector<int> first_row;  ///< per expert
    std::vector<Group> groups;
};

/// Groups the experts that `ids` name, each group with at most `group_rows` entries.
Plan plan_groups(const int32_t* ids, int n, const ExpertPlace* places, int n_expert, int group_rows) {
    Plan p{std::vector<int>(n_expert), {}, std::vector<int>(n_expert), {}};
    for (int i = 0; i < n; ++i)
        ++p.count[ids[i]];
    // the GPU's experts first: the copies from RAM get a head start
    for (const bool in_ram : {false, true})
        for (int e = 0; e < n_expert; ++e)
            if (p.count[e] > 0 && places[e].at && places[e].in_ram == in_ram)
                p.experts.push_back(e);
    int row = 0;
    for (int i = 0; i < (int) p.experts.size(); ++i) {
        const int rows = p.count[p.experts[i]];
        if (p.groups.empty() || i - p.groups.back().first == kGroupExperts || p.groups.back().rows + rows > group_rows)
            p.groups.push_back({i, i, row, 0});
        p.first_row[p.experts[i]] = row;
        ++p.groups.back().end;
        p.groups.back().rows += rows;
        row += rows;
    }
    for (int e = 0; e < n_expert; ++e)
        if (p.count[e] > 0 && !places[e].at) {   // (rows after all groups', which no product reads)
            p.first_row[e] = row;
            row += p.count[e];
        }
    return p;
}

__global__ void activate_kernel(float* x, int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = kernels::get_relu_square(x[i], limit);
}

/// Gets the bytes from one staged expert to the next: whole blocks of both matrices, and 16-byte aligned.
size_t get_stride(const NativeExpertLayout& l) {
    const size_t unit = std::lcm(std::lcm(mmq::matrix_bytes(l.gu_type, 1, 256), mmq::matrix_bytes(l.d_type, 1, 256)),
                                 (size_t) 16);
    return (l.bytes + unit - 1) / unit * unit;
}

}  // namespace

struct StagedReluExperts::Buffers {
    int group_rows = 0;
    size_t stage_bytes = 0;
    uint64_t gpu_bytes = 0;
    std::vector<void*> allocated;
    uint8_t* stage[kStages] = {};
    void* filled[kStages] = {};    ///< events: the copies from RAM into the stage are done
    void* computed[kStages] = {};  ///< the products that read the stage are done
    int next = 0;
    void* copies = nullptr;        ///< the stream of the copies from RAM
    void *x_q8 = nullptr, *inner_q8 = nullptr;
    float* inner = nullptr;
    int32_t* tables = nullptr;
    core::PinnedRing uploads;
    std::unique_ptr<mmq::Context> context;

    ~Buffers() {
        for (void* p : allocated)
            core::gpu_free(p);
        for (int i = 0; i < kStages; ++i) {
            core::gpu_event_destroy(filled[i]);
            core::gpu_event_destroy(computed[i]);
        }
        if (copies)
            core::gpu_stream_destroy(copies);
    }
    template <class T> bool add(T*& p, size_t bytes) {
        p = (T*) core::gpu_alloc(bytes, "Prompt's experts");
        allocated.push_back(p);
        gpu_bytes += bytes;
        return p != nullptr;
    }
    /// Copies the experts of `at` into stage `s`, those in RAM on the stream of their own.
    void fill(int s, size_t stride, uint64_t bytes, const std::vector<ExpertPlace>& at, void* stream) {
        bool any_in_ram = false, ok = true;
        for (size_t i = 0; i < at.size(); ++i) {
            void* on = stream;
            if (at[i].in_ram) {
                if (!std::exchange(any_in_ram, true))
                    ok = ok && core::gpu_stream_wait_event(copies, computed[s]);
                on = copies;
            }
            ok = ok && core::gpu_copy_2d_async(stage[s] + i * stride, bytes, at[i].at, bytes, bytes, 1, on);
        }
        if (any_in_ram)
            ok = ok && core::gpu_event_record(filled[s], copies) && core::gpu_stream_wait_event(stream, filled[s]);
        kernels::check_arguments(ok, "StagedReluExperts: copying experts");
    }
};

StagedReluExperts::StagedReluExperts() = default;
StagedReluExperts::~StagedReluExperts() = default;

bool StagedReluExperts::takes(const NativeExpertLayout& l) {
    const auto has_kernel = [](int type, int64_t rows) {
        return type == kMxfp4 ? mmq::has_tile(type, rows) : mmq::fits(type, rows);
    };
    return l.relu_limit > 0 && l.up_off == 0 && has_kernel(l.gu_type, l.n_ff) && has_kernel(l.d_type, l.n_embd);
}

uint64_t StagedReluExperts::get_gpu_bytes() const { return b_ ? b_->gpu_bytes : 0; }

bool StagedReluExperts::init(const std::vector<NativeExpertLayout>& layouts, int max_tokens, int k, std::string& err) {
    b_ = std::make_unique<Buffers>();
    Buffers& b = *b_;
    const NativeExpertLayout& l = layouts.front();
    const int64_t entries = (int64_t) max_tokens * k;
    b.group_rows = std::max(kLeastGroupRows, max_tokens);   // (an expert can have every token)
    for (const NativeExpertLayout& each : layouts)
        b.stage_bytes = std::max(b.stage_bytes, kGroupExperts * get_stride(each) + mmq::kSlotGuard);
    b.copies = core::gpu_stream_create();
    b.context = std::make_unique<mmq::Context>();
    bool ok = b.copies && b.add(b.x_q8, mmq::q8_bytes(entries, l.n_embd)) &&
              b.add(b.inner, (size_t) (b.group_rows * l.n_ff) * sizeof(float)) &&
              b.add(b.inner_q8, mmq::q8_bytes(b.group_rows, l.n_ff)) &&
              // per entry its place, token, row in the group and output row; per group the bounds twice
              b.add(b.tables, (size_t) (4 * entries + 4 * (entries + kGroupExperts)) * sizeof(int32_t));
    for (int s = 0; ok && s < kStages; ++s)
        // (zeroed: a matrix's last tile reads past its end, where a random scale could be NaN)
        ok = b.add(b.stage[s], b.stage_bytes) && core::gpu_memset_async(b.stage[s], 0, b.stage_bytes, b.copies) &&
             (b.filled[s] = core::gpu_event_create()) && (b.computed[s] = core::gpu_event_create());
    if (ok && core::gpu_stream_synchronize(b.copies))
        return true;
    err = "the GPU has no room for the buffers of a prompt's experts";
    return false;
}

void StagedReluExperts::run(const NativeExpertLayout& l, const int32_t* ids, int n_tok, int k,
                            const ExpertPlace* places, int n_expert, const float* x, float* out, void* stream) {
    Buffers& b = *b_;
    const int n = n_tok * k;
    const Plan plan = plan_groups(ids, n, places, n_expert, b.group_rows);
    const auto& [count, experts, first_row, groups] = plan;
    std::vector<int> next_row = first_row;

    const size_t bounds_size = groups.size() * (kGroupExperts + 1);
    std::vector<int32_t> tables(4 * (size_t) n + 2 * bounds_size);
    int32_t *const row_of = tables.data(), *const token = row_of + n, *const in_group = token + n,
            *const entry = in_group + n, *const bounds = entry + n, *const own_bounds = bounds + bounds_size;
    for (int i = 0; i < n; ++i) {
        const int at = next_row[ids[i]]++;
        row_of[i] = at;
        token[at] = i / k;
        entry[at] = i;
    }
    for (size_t g = 0; g < groups.size(); ++g) {
        const Group& group = groups[g];
        int at = group.row;
        for (int i = 0; i <= kGroupExperts; ++i) {
            bounds[g * (kGroupExperts + 1) + i] = at;
            own_bounds[g * (kGroupExperts + 1) + i] = at - group.row;
            if (group.first + i < group.end)
                at += count[experts[group.first + i]];
        }
        for (int r = 0; r < group.rows; ++r)
            in_group[group.row + r] = r;
    }
    const auto on_gpu = [&](const int32_t* host) { return b.tables + (host - tables.data()); };
    const cudaError_t uploaded =
        b.uploads.h2d(b.tables, tables.data(), tables.size() * sizeof(int32_t), (cudaStream_t) stream);
    kernels::check_arguments(uploaded == cudaSuccess, "StagedReluExperts: uploading tables");
    mmq::quantize_scatter(x, on_gpu(row_of), on_gpu(token), b.x_q8, l.gu_type, l.n_embd, l.n_embd, n_tok, k, stream);

    const size_t stride = get_stride(l);
    for (size_t g = 0; g < groups.size(); ++g) {
        const Group& group = groups[g];
        const int s = std::exchange(b.next, (b.next + 1) % kStages);
        std::vector<ExpertPlace> at;
        mmq::Product up;
        for (int i = group.first; i < group.end; ++i) {
            at.push_back(places[experts[i]]);
            up.max_rows = std::max<int64_t>(up.max_rows, count[experts[i]]);
        }
        b.fill(s, stride, l.bytes, at, stream);
        up.w = b.stage[s];
        up.type = l.gu_type;
        up.w_rows = l.n_ff;
        up.w_cols = l.n_embd;
        up.expert_bytes = stride;
        up.n = group.end - group.first;
        up.xq = b.x_q8;
        up.bounds = on_gpu(bounds + g * (kGroupExperts + 1));
        up.ids = on_gpu(in_group);
        up.total_rows = n;
        up.dst = b.inner;
        up.ld_dst = l.n_ff;
        b.context->run(up, stream);
        const int64_t values = group.rows * l.n_ff;
        activate_kernel<<<(unsigned) ((values + 255) / 256), 256, 0, (cudaStream_t) stream>>>(b.inner, values,
                                                                                            l.relu_limit);
        kernels::check_launch("StagedReluExperts: activation");
        mmq::quantize(b.inner, nullptr, b.inner_q8, l.d_type, l.n_ff, l.n_ff, group.rows, stream);
        mmq::Product down = up;
        down.w = b.stage[s] + l.down_off;
        down.type = l.d_type;
        down.w_rows = l.n_embd;
        down.w_cols = l.n_ff;
        down.xq = b.inner_q8;
        down.bounds = on_gpu(own_bounds + g * (kGroupExperts + 1));
        down.ids = on_gpu(entry + group.row);
        down.total_rows = group.rows;
        down.dst = out;
        down.ld_dst = l.n_embd;
        b.context->run(down, stream);
        kernels::check_arguments(core::gpu_event_record(b.computed[s], stream), "StagedReluExperts: event");
    }
}

}  // namespace strata::prefill

#else

namespace strata::prefill {

struct StagedReluExperts::Buffers {};
StagedReluExperts::StagedReluExperts() = default;
StagedReluExperts::~StagedReluExperts() = default;
bool StagedReluExperts::takes(const kernels::NativeExpertLayout&) { return false; }
uint64_t StagedReluExperts::get_gpu_bytes() const { return 0; }
bool StagedReluExperts::init(const std::vector<kernels::NativeExpertLayout>&, int, int, std::string& err) {
    err = "this build has no prompt kernels for these experts";
    return false;
}
void StagedReluExperts::run(const kernels::NativeExpertLayout&, const int32_t*, int, int, const ExpertPlace*, int,
                            const float*, float*, void*) {}

}  // namespace strata::prefill

#endif
