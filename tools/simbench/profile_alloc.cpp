// Diagnostic build only. Count direct C++ allocation calls from linked
// objects. GNU ld --wrap leaves shared libraries and malloc outside scope.
// Never collect timings from this runner.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {
struct Count {
    std::atomic<std::uintptr_t> key{};
    std::atomic<std::uint64_t> calls{}, bytes{};
};

constexpr std::size_t slots = 1u << 16;
constinit Count counts[slots];
constinit std::atomic<bool> overflow{false};

void record(void* ip, std::size_t bytes) {
    const auto pc = reinterpret_cast<std::uintptr_t>(ip);
    auto h = (pc * UINT64_C(11400714819323198485)) >> 48;
    for (std::size_t i = 0; i < slots; ++i) {
        auto& c = counts[(h+i) & (slots-1)];
        auto key = c.key.load(std::memory_order_relaxed);
        if (!key && c.key.compare_exchange_strong(key, pc, std::memory_order_relaxed))
            key = pc;
        if (key == pc) {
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
