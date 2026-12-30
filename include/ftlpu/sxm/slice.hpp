#pragma once
#include "ftlpu/sxm/fifo_transpose.hpp"
#include "ftlpu/sxm/mem_buffered.hpp"
#include <memory>

namespace ftlpu {
// Both architectures keep local T and P instructions. A complete matrix
// either travels through MEM under program control or through the SL FIFOs.
// There is one local shift array per SL, including on FIFO targets.
class SxmSlice {
    std::size_t idle_edges_{};
    void wake() {
        local_.cycle_ += idle_edges_;
        idle_edges_ = 0;
    }
    SxmMemBuffered local_;
    std::unique_ptr<SxmFifoTranspose> fifo_;

public:
    static constexpr auto kTransposeBytePlanes = sxm_config::byte_planes;
    explicit SxmSlice(SxmStreamPortMap ports,
                      SxmTransposeArchitecture architecture = kDefaultSxmArchitecture)
        : local_(std::move(ports)) {
        if (architecture == SxmTransposeArchitecture::Fifo)
            fifo_ = std::make_unique<SxmFifoTranspose>();
        else if (architecture != SxmTransposeArchitecture::MemBuffered)
            throw std::invalid_argument("unknown SXM transpose architecture");
    }
    SxmTransposeArchitecture transpose_architecture() const noexcept {
        return fifo_ ? SxmTransposeArchitecture::Fifo : SxmTransposeArchitecture::MemBuffered;
    }
    const SxmStreamPortMap& ports() const noexcept { return local_.ports(); }
    std::size_t cycle() const noexcept { return local_.cycle() + idle_edges_; }
    bool idle() const noexcept { return idle_edges_ || (local_.idle() && (!fifo_ || fifo_->idle())); }
    void advance_idle(std::size_t n) {
        if (!idle()) throw std::logic_error("cannot skip active SXM");
        idle_edges_ += n;
    }
    void reset() {
        idle_edges_ = 0;
        local_.reset();
        if (fifo_) fifo_ = std::make_unique<SxmFifoTranspose>();
    }
    bool can_issue(const SxmInstruction& op) const {
        if (op.opcode == SxmOpcode::FifoTranspose)
            return fifo_ && local_.idle() && fifo_->can_issue(op, cycle());
        return (!fifo_ || fifo_->idle()) && local_.can_issue(op);
    }
    void issue(const SxmInstruction& op) {
        wake();
        if (op.opcode == SxmOpcode::FifoTranspose) {
            if (!fifo_) throw std::invalid_argument("FifoTranspose requires sxm.transpose_architecture=fifo");
            if (!local_.idle()) throw std::logic_error("SXM local pipeline still active");
            fifo_->issue(op, cycle());
        } else {
            if (fifo_ && !fifo_->idle()) throw std::logic_error("SXM FIFO still active");
            local_.issue(op);
        }
    }
    void evaluate(StreamRegisterFabric& fabric) {
        wake();
        if (fifo_ && !fifo_->idle()) {
            ports().validate_for(fabric);
            if (!fabric.cycle_open()) throw std::logic_error("SXM requires an open SR cycle");
            fifo_->clock(fabric, ports(), cycle(), local_.transpose_arrays_);
            ++local_.cycle_;
        } else {
            local_.evaluate(fabric);
        }
    }
    void log_cycle(std::ostream& os) const {
        os << "sxm " << (fifo_ ? "fifo" : "mem-buffered") << " cycle "
           << cycle() << (idle() ? " idle" : " active") << '\n';
    }
};
} // namespace ftlpu
