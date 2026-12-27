#pragma once
#include "ftlpu/c2c/axi_profile.hpp"
#include "ftlpu/mem/mem_array.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <optional>
#include <string>

namespace ftlpu {
// Manifest sideband; neither the packet nor its reserved bits are extended.
struct NativeWindow {
    std::uint64_t generation{};
    std::uint32_t phase{}, sequence{};
    std::size_t port{}, slice{}, bank{}, first{}, limit{}, quota{};
    std::size_t distance() const {
        return hw::kMemEastBoundaryStreamRegisterColumn - (slice/hw::kMemSlicesPerGroup + 1);
    }
    std::size_t capacity(bool store=false) const {
        const auto tail=AxiProfile::last_use(store,distance());
        return first<limit && limit-first>tail?limit-first-tail:0;
    }
};
class NativeLoads {
public:
    struct Receipt {
        NativeWindow window;
        std::size_t admitted{},launched{},committed{};
        std::optional<std::size_t> first_native, last_native, last_tile, retired;
    };
    // Ownership ends at retirement, independent of when the host reads the CQ.
    bool owns_port(std::size_t port) const {
        return std::any_of(pending_.begin(), pending_.end(),
            [port](const Receipt& r) { return r.window.port == port; });
    }
    void validate(const NativeWindow& w, std::size_t now) const {
        if(!w.generation || !w.sequence || w.port>=8 || w.slice>=hw::kMemSliceColumns ||
            w.bank>=hw::kMemBanksPerSlice || w.first>=w.limit || w.quota==0 ||
            w.capacity()<w.quota || w.limit<=now || w.generation<generation_)
            throw std::invalid_argument("invalid native load window");
        if(generation_ && w.generation!=generation_ && !pending_.empty())
            throw std::logic_error("old generation not drained");
        unsigned count=0;
        for(const auto& r:pending_) {
            const auto& a=r.window;
            if(a.port==w.port) ++count;
            if(a.slice==w.slice && a.bank==w.bank && w.first<a.limit && a.first<w.limit)
                throw std::invalid_argument("overlapping windows on one MEM bank");
        }
        if(count>=2 || pending_.size()>=16) throw std::logic_error("load window table full");
        if(w.generation==generation_ && w.sequence<=watermark_)
            throw std::invalid_argument("non-monotone load sequence");
    }
    void arm(const NativeWindow& w,std::size_t cycle) {
        validate(w,cycle);
        generation_=w.generation; watermark_=w.sequence;
        pending_.push_back({w,cycle});
    }
    void set_phase(std::uint32_t phase) {phase_=phase;}
    // A full program switch releases launch IDs, not unread receipts or counters.
    // Compute-only iMEM reloads must not call this.
    void reset_program() {
        if (!pending_.empty()) throw std::logic_error("native loads not drained");
        generation_ = phase_ = watermark_ = 0;
    }
    bool grant(std::size_t port, std::size_t slice, std::size_t bank, std::size_t time,
               std::uint64_t vector_tag, std::uint64_t program_generation) {
        std::size_t waves=0;
        for(auto& r:pending_) if(r.window.port==port)
            waves+=r.launched-r.committed/hw::kTileRows;
        for(auto& r:pending_) {
            const auto& w=r.window;
            if(w.port!=port || r.launched==w.quota) continue;
            if(w.slice!=slice || w.bank!=bank)
                throw std::logic_error("RX target does not match Bank grant");
            // The descriptor owns this port until retirement. Verify its
            // vector order as well, before consuming the physical FIFO head.
            if ((program_generation && w.generation != program_generation) ||
                w.generation != generation_ ||
                vector_tag != (std::uint64_t(w.sequence) << 32) + r.launched)
                throw std::logic_error("native RX generation or vector order mismatch");
            if(w.phase!=phase_ || time<w.first || waves>=pins::d_waves) {
                ++wait_;return false;
            }
            if(!r.launched) r.first_native=time;
            ++r.launched; r.last_native=time;return true;
        }
        if (owns_port(port)) throw std::logic_error("extra RX after native load quota");
        return true; // Unwindowed, statically scheduled native program.
    }
    void commit(const MemArrayModel& mem,std::size_t cycle) {
        for(auto& r:pending_) {
            auto& w=r.window;
            // Check the half-open interval every physical tick, including
            // cycles with no R data, a blocked MEM queue, or a compute HOLD.
            // A committed window can still be waiting for ordered retirement.
            if (!r.last_tile && (cycle >= w.limit || (r.launched < w.quota &&
                    w.limit - cycle <= AxiProfile::last_use(false, w.distance()))))
                throw std::runtime_error("native window expired on D" + std::to_string(w.port)
                    + " generation=" + std::to_string(w.generation)
                    + " sequence=" + std::to_string(w.sequence)
                    + " cycle=" + std::to_string(cycle));
            r.committed=mem.transport_committed_segments(w.generation,w.sequence,w.slice,w.bank);
            if(r.committed>r.launched*hw::kTileRows) throw std::logic_error("unissued load commit");
            if(!r.last_tile && r.committed==w.quota*hw::kTileRows) r.last_tile=cycle;
        }
        while(!pending_.empty() && pending_.front().last_tile) {
            pending_.front().retired=cycle;
            cq_.push_back(pending_.front());pending_.pop_front();
        }
    }
    const auto& pending() const {return pending_;}
    const auto& receipts() const {return cq_;}
    std::size_t wait_cycles() const {return wait_;}
    void acknowledge() {
        if(cq_.empty()) throw std::logic_error("empty native CQ");
        cq_.pop_front();
    }
private:
    std::deque<Receipt> pending_,cq_;
    std::uint64_t generation_{};
    std::uint32_t phase_{},watermark_{};
    std::size_t wait_{};
};
} // namespace ftlpu
