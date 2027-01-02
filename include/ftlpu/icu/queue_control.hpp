#pragma once

#include "ftlpu/icu/queue_control_pool.hpp"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace ftlpu {

// One queue's finite control frontend, backed by private RAM or a shared pool.
// Fetch responses reserve cache credit at request time, including while the
// queue waits. Ready controls may retire from the cache in the same dispatch.
class IcuQueueControlFrontend {
public:
    void configure(std::vector<IcuQueueControl> entries, std::size_t capacity,
                   std::size_t cache_depth, std::size_t read_latency)
    {
        if (!capacity || !cache_depth || cache_depth > capacity || !read_latency
            || entries.size() > capacity)
            throw StaticScheduleError("invalid or overflowing queue control RAM geometry");
        for (std::size_t i=0; i<entries.size(); ++i) {
            const auto& e=entries[i];
            if ((i && e.cycle < entries[i-1].cycle)
                || (e.opcode != IcuControlOpcode::Sync
                    && e.opcode != IcuControlOpcode::WaitEvent
                    && e.opcode != IcuControlOpcode::Notify
                    && e.opcode != kQueueControlMemPacket)
                || (e.opcode != IcuControlOpcode::WaitEvent
                    && e.opcode != kQueueControlMemPacket && e.operand)
                || (e.opcode == kQueueControlMemPacket && !e.operand))
                throw StaticScheduleError("invalid queue control entry or order");
        }
        *this=IcuQueueControlFrontend{};
        entries_ = std::move(entries);
        slots_.resize(std::min(cache_depth, entries_.size()));
        latency_ = read_latency;
    }
    void configure_shared(IcuQueueControlPool& pool, std::vector<IcuQueueControl> entries, std::size_t limit)
    {
        *this=IcuQueueControlFrontend{};
        handle_=pool.add_partition(entries,limit);pool_=&pool;
    }
    void begin_cycle()
    {
        if(pool_) return;
        if (live() > slots_.size())
            throw StaticScheduleError("queue control response has no reserved credit");
        while (ready_ < live() && !slot(ready_).remaining)
            ++ready_;
    }
    void end_cycle()
    {
        if (pool_) return;
        if (fetch_ < entries_.size() && live() < slots_.size()) {
            slot(live()) = {entries_[fetch_], latency_};
            ++fetch_;
        }
        for (std::size_t i = ready_; i < live(); ++i) {
            auto& pending = slot(i);
            if (pending.remaining) --pending.remaining;
        }
    }
    void prime_cycle() { begin_cycle(); end_cycle(); }
    bool primed() const noexcept
    { return pool_ ? pool_->primed(handle_) : ready_ == slots_.size(); }
    bool done() const noexcept { return pool_ ? pool_->done(handle_) : retired_ == entries_.size(); }
    std::size_t retired() const noexcept { return pool_ ? pool_->retired(handle_) : retired_; }
    std::size_t size() const noexcept { return pool_ ? pool_->size(handle_) : entries_.size(); }
    const IcuQueueControl* due(std::size_t cycle) const
    {
        if(pool_) return pool_->due(handle_,cycle);
        if (done()) return nullptr;
        // Only a head-cache miss is diagnosed; the backing vector is never
        // used to execute or bypass the modeled RAM port/latency.
        if (entries_[retired_].cycle < cycle)
            throw StaticScheduleError("queue control boundary was missed");
        if (entries_[retired_].cycle != cycle) return nullptr;
        if (!ready_)
            throw StaticScheduleError("queue control cache underflow at dispatch boundary");
        return &slots_[first_].entry;
    }
    const IcuQueueControl* cached_due(std::size_t cycle) const noexcept
    { return pool_ ? pool_->cached_due(handle_,cycle) : (ready_ && slots_[first_].entry.cycle == cycle ? &slots_[first_].entry : nullptr); }
    // Shared fetch progresses independently. Private caches still need
    // this queue's begin/end edges until they have retired all controls.
    std::size_t quiet_edges(std::size_t cycle, std::size_t limit) const {
        if (done()) return limit;
        return pool_ ? std::min(limit, pool_->cached_gap(handle_, cycle)) : 0;
    }
    void retire()
    {
        if(pool_) {pool_->retire(handle_);return;}
        if (!ready_) throw StaticScheduleError("queue control retired without a fetched entry");
        if (++first_ == slots_.size()) first_ = 0;
        --ready_;
        ++retired_;
    }
private:
    IcuQueueControlPool* pool_{nullptr};
    IcuQueueControlPool::Handle handle_{};
    struct Pending { IcuQueueControl entry; std::size_t remaining; };
    std::vector<IcuQueueControl> entries_{};
    // Private control RAM only. A fetch reserves one cache slot through
    // retirement, even during the RAM response latency. The ready prefix
    // grows at begin_cycle; zero-latency bypass at end_cycle is forbidden.
    // Shared or empty partitions allocate no private cache storage.
    std::vector<Pending> slots_;
    std::size_t first_{}, ready_{}, latency_{}, fetch_{}, retired_{};

    std::size_t live() const noexcept { return fetch_ - retired_; }
    Pending& slot(std::size_t offset) noexcept
    {
        const auto index = first_ + offset;
        return slots_[index < slots_.size() ? index : index - slots_.size()];
    }
};

} // namespace ftlpu
