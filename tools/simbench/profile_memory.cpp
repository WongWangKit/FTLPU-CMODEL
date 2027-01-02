// GNU ld --wrap instrumentation for a separate non-PIE Linux executable.
// Count libc traffic (not compiler-inlined copies) by return address. These
// atomics are deliberately not in any benchmark or production build.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <new>
#include <execinfo.h>

namespace {
struct Site {
    std::atomic<std::uintptr_t> key{};
    std::atomic<std::uint64_t> calls{}, bytes{};
};
constexpr unsigned capacity = 1u << 16;
Site sites[capacity];
std::atomic<unsigned> lost{};
constexpr const char* operations[]{"memset","memcpy","memmove","new","new[]","sample2","sample3","sample4","sample5","sample6"};
inline void note(unsigned code, void* addr, std::size_t n) noexcept {
    // Sample allocation callers only. Hooking every allocator frame would
    // turn this into an unwinder benchmark. Only the profiling process links
    // this file. Linux backtrace() can itself enter the dynamic loader.
    if (code == 3 || code == 4) {
        static thread_local bool unwinding = false;
        static thread_local unsigned counter;
        if (!unwinding && (n >= 128*1024 || (++counter % 8191) == 0)) {
            unwinding = true;
            void* stack[12];
            const auto frames = backtrace(stack, 12);
            for (int level = 2; level < frames && level <= 6; ++level)
                note(3 + level, stack[level], n);
            unwinding = false;
        }
    }
    const auto pc = reinterpret_cast<std::uintptr_t>(addr);
    const auto key = (pc << 4) | code;
    auto i = (pc * 0x9e3779b97f4a7c15ULL) >> 48;
    for (unsigned j=0; j<capacity; ++j, i=(i+1)%capacity) {
        auto& dst = sites[i];
        auto seen = dst.key.load(std::memory_order_relaxed);
        if (seen == 0 && dst.key.compare_exchange_strong(seen,key,std::memory_order_relaxed))
            seen = key;
        if (seen != key) continue;
        dst.calls.fetch_add(1,std::memory_order_relaxed);
        dst.bytes.fetch_add(n,std::memory_order_relaxed);
        return;
    }
    ++lost;
}
__attribute__((destructor)) void dump() {
    if (auto path = std::getenv("SIMBENCH_MEMORY")) {
        auto* log = std::fopen(path,"w");
        if (!log) return;
        std::fprintf(log,"# lost %u\n",lost.load());
        for (const auto& s: sites) {
            auto key = s.key.load();
            if (!key) continue;
            std::fprintf(log,"%llu %llu %s %llx\n",
                (unsigned long long)s.bytes.load(), (unsigned long long)s.calls.load(),
                operations[key&15], (unsigned long long)((key>>4)-1));
        }
        std::fclose(log);
    }
}
}
extern "C" {
void* __real_memset(void*,int,std::size_t);
void* __real_memcpy(void*,const void*,std::size_t);
void* __real_memmove(void*,const void*,std::size_t);
void* __real__Znwm(std::size_t);
void* __real__Znam(std::size_t);
void* __wrap_memset(void* d,int c,std::size_t n) {
    note(0,__builtin_return_address(0),n);
    return __real_memset(d,c,n);
}
void* __wrap_memcpy(void* d,const void* s,std::size_t n) {
    note(1,__builtin_return_address(0),n);
    return __real_memcpy(d,s,n);
}
void* __wrap_memmove(void* d,const void* s,std::size_t n) {
    note(2,__builtin_return_address(0),n);
    return __real_memmove(d,s,n);
}
void* __wrap__Znwm(std::size_t n) {
    note(3,__builtin_return_address(0),n);
    return __real__Znwm(n);
}
void* __wrap__Znam(std::size_t n) {
    note(4,__builtin_return_address(0),n);
    return __real__Znam(n);
}
}
