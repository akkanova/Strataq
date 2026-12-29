// include/strata/base/platform/large_vector.hpp - vectors of tens of MiB and more without the cost of small pages.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::platform {

/// Reserves room for `bytes` bytes in `v` and asks Linux for 2 MiB pages behind it.  A new vector's first write takes a
/// page fault for each page: a copy of 236 MiB took 125 ms with pages of 4 KiB and 32 ms so (Ryzen 9 5900XT).
inline void reserve_large(std::vector<uint8_t>& v, size_t bytes) {
    if (v.capacity() >= bytes)
        return;
    v.reserve(bytes);
#if defined(__linux__)
    constexpr uintptr_t kPage = 4096;
    const uintptr_t first = ((uintptr_t) v.data() + v.size() + kPage - 1) / kPage * kPage;
    const uintptr_t end = ((uintptr_t) v.data() + v.capacity()) / kPage * kPage;
    if (end > first)
        (void) madvise((void*) first, end - first, MADV_HUGEPAGE);   // (a hint)
#endif
}

}  // namespace strata::platform
