// src/base/platform/memory_test.cpp - plan v0.3 P0.1: lock_resident on a 256 MiB region, and anon_alloc's huge pages
// (CPU only, no GPU, no model).
#include "strata/base/platform/memory.hpp"
#include "strata/base/platform/os.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

bool asks_for_huge_pages(bool huge);

int main() {
    const uint64_t bytes = 256ull << 20;
    void* p = std::malloc(bytes);
    if (p == nullptr) return 2;
    std::memset(p, 1, bytes);
    const strata::platform::LockResult r = strata::platform::lock_resident(p, bytes);
    std::printf("lock_resident: ok=%d locked=%llu MiB (%s)\n", (int) r.ok, (unsigned long long) (r.locked_bytes >> 20),
                r.note.c_str());
    int fail = !(r.ok && r.locked_bytes == bytes);
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
    std::printf("working set %llu MiB\n", (unsigned long long) (pmc.WorkingSetSize >> 20));
    fail |= pmc.WorkingSetSize < bytes;
#endif
    strata::platform::unlock_resident(p, bytes);
    std::free(p);
#if defined(__linux__)
    if (asks_for_huge_pages(false)) {
        std::printf("anon_alloc asked for huge pages, which stalls an engine that serves\n");
        fail = 1;
    }
    if (std::ifstream("/sys/kernel/mm/transparent_hugepage/enabled") && !asks_for_huge_pages(true)) {
        std::printf("anon_alloc did not ask for huge pages\n");
        fail = 1;
    }
#endif
    std::printf("platform_memory_test: %s\n", fail ? "FAILED" : "OK");
    return fail;
}

/// Tells whether anon_alloc asked Linux for huge pages ("hg" among the area's flags in smaps).
bool asks_for_huge_pages(bool huge) {
    const size_t bytes = 8u << 20;
    void* p = strata::platform::anon_alloc(bytes, -1, 1, huge);
    const auto at = (unsigned long long) (uintptr_t) p;
    std::ifstream maps("/proc/self/smaps");
    std::string line;
    bool is_inside = false, asks = false;
    while (std::getline(maps, line)) {
        unsigned long long from = 0, to = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx ", &from, &to) == 2)
            is_inside = from <= at && at < to;   // (Linux may have joined it to the area before it)
        else if (is_inside && line.rfind("VmFlags:", 0) == 0)
            asks = (line + " ").find(" hg ") != std::string::npos;
    }
    strata::platform::anon_free(p, bytes);
    return asks;
}
