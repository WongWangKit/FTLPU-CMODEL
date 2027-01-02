// Diagnostic build only. Count direct C++ allocation calls from linked
// objects. GNU ld --wrap leaves shared libraries and malloc outside scope.
// Never collect timings from this runner.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <execinfo.h>

// Optional hook used by profile_edge_alloc.py on an extracted, single-thread
// CModel build. Each event encloses precisely CModelRuntime's physical tick.
// In this mode setup, trace export and package work do not enter the histogram.
namespace {
thread_local bool device_tick = false;
thread_local std::uint64_t edge_calls{}, edge_bytes{};
std::uint64_t edges{}, allocating_edges{}, peak_calls{}, peak_bytes{};
}

extern "C" void simbench_tick_mark(bool entering) {
    if (entering == device_tick) std::abort();
    if (entering) {
        edge_calls = edge_bytes = 0;
    } else {
        ++edges;
        allocating_edges += (edge_calls != 0);
        if (edge_calls > peak_calls) peak_calls = edge_calls;
        if (edge_bytes > peak_bytes) peak_bytes = edge_bytes;
    }
    device_tick = entering;
}

namespace {
struct Count {
    std::atomic<std::uintptr_t> key{};
    std::atomic<std::uint64_t> calls{}, bytes{};
};

constexpr std::size_t slots = 1u << 16;
constinit Count counts[slots];
constinit std::atomic<bool> overflow{false};

// Optional diagnostic for sites inside generic allocators and string helpers.
// Sampling avoids walking the stack for millions of identical allocations.
// This never changes the exact per-PC counter above.
constexpr std::size_t sample_limit = 1u << 16;
struct Sample {
    void* stack[12];
    int depth;
};
constinit Sample samples[sample_limit];
constinit std::atomic<std::size_t> sampled{};

__attribute__((noinline)) void sample_callers()
{
    static thread_local std::size_t ticks;
    if (++ticks % 1021 || !std::getenv("SIMBENCH_ALLOC_STACKS")) return;
    auto i = sampled.fetch_add(1, std::memory_order_relaxed);
    if (i < sample_limit) samples[i].depth = backtrace(samples[i].stack, 12);
}

void record(void* ip, std::size_t bytes) {
    static const bool tick_only = std::getenv("SIMBENCH_TICKS_ONLY") != nullptr;
    if (tick_only) {
        if (!device_tick) return;
        ++edge_calls;
        edge_bytes += bytes;
    }
    const auto pc = reinterpret_cast<std::uintptr_t>(ip);
    auto h = (pc * UINT64_C(11400714819323198485)) >> 48;
    for (std::size_t i = 0; i < slots; ++i) {
        auto& c = counts[(h+i) & (slots-1)];
        auto key = c.key.load(std::memory_order_relaxed);
        if (!key && c.key.compare_exchange_strong(key, pc, std::memory_order_relaxed))
            key = pc;
        if (key == pc) {
            sample_callers();
            c.calls.fetch_add(1, std::memory_order_relaxed);
            c.bytes.fetch_add(bytes, std::memory_order_relaxed);
            return;
        }
    }
    overflow.store(true, std::memory_order_relaxed);
}

__attribute__((destructor)) void write_histogram() {
    const char* file = std::getenv("SIMBENCH_ALLOCS");
    if (!file) return;
    if (std::getenv("SIMBENCH_TICKS_ONLY")) {
        if (!edges || device_tick) std::abort();
        std::fprintf(stderr, "Device ticks=%llu allocating=%llu peak_calls=%llu peak_bytes=%llu\n",
                     static_cast<unsigned long long>(edges),
                     static_cast<unsigned long long>(allocating_edges),
                     static_cast<unsigned long long>(peak_calls),
                     static_cast<unsigned long long>(peak_bytes));
    }
    if (overflow.load()) std::abort();
    auto* out = std::fopen(file, "wx");
    if (!out) std::abort();
    std::fprintf(out, "pc,calls,bytes\n");
    for (auto& c : counts) {
        if (auto pc = c.key.load())
            std::fprintf(out, "%#llx,%llu,%llu\n", static_cast<unsigned long long>(pc-1),
                         static_cast<unsigned long long>(c.calls.load()),
                         static_cast<unsigned long long>(c.bytes.load()));
    }
    if (std::fclose(out)) std::abort();
    if (const char* path = std::getenv("SIMBENCH_ALLOC_STACKS")) {
        out = std::fopen(path, "wx");
        if (!out) std::abort();
        auto n = sampled.load();
        if (n > sample_limit) n = sample_limit;
        for (std::size_t i = 0; i < n; ++i) {
            for (int j = 0; j < samples[i].depth; ++j)
                std::fprintf(out, "%p ", samples[i].stack[j]);
            std::fputc('\n', out);
        }
        if (std::fclose(out)) std::abort();
    }
}
}

#define WRAP(NAME)                                                            \
    extern "C" void* __real_##NAME(std::size_t);                              \
    extern "C" void* __wrap_##NAME(std::size_t n) {                            \
        record(__builtin_return_address(0), n);                                \
        return __real_##NAME(n);                                               \
    }
#define ALIGNED(NAME)                                                         \
    extern "C" void* __real_##NAME(std::size_t, std::align_val_t);            \
    extern "C" void* __wrap_##NAME(std::size_t n, std::align_val_t a) {        \
        record(__builtin_return_address(0), n);                                \
        return __real_##NAME(n, a);                                            \
    }
WRAP(_Znwm)
WRAP(_Znam)
ALIGNED(_ZnwmSt11align_val_t)
ALIGNED(_ZnamSt11align_val_t)
