#pragma once
#include "ftlpu/sxm/mem_buffered.hpp"
#include "ftlpu/sxm/fifo_transpose.hpp"
#include "ftlpu/sxm/legacy_slice.hpp"
#include <memory>
#include <ostream>

namespace ftlpu {
// The production/default path contains only a local single-array transpose
// and a bounded vector-rotation pipeline. FIFO mode also allocates the
// full-matrix pipeline; the two paths share the same SR ports and clock.
class SxmSlice {
    SxmStreamPortMap ports_;
    SxmTransposeArchitecture architecture_;
    std::unique_ptr<SxmMemBuffered> stream_;
    std::unique_ptr<LegacySxmSlice> legacy_;
    std::unique_ptr<SxmFifoTranspose> fifo_;
public:
    static constexpr auto kTransposeBytePlanes = sxm_config::byte_planes;
    explicit SxmSlice(SxmStreamPortMap ports,
        SxmTransposeArchitecture architecture = kDefaultSxmArchitecture)
        : ports_(ports), architecture_(architecture) {
        if (architecture == SxmTransposeArchitecture::LocalBlocks ||
            architecture == SxmTransposeArchitecture::WideStreaming) {
            legacy_ = std::make_unique<LegacySxmSlice>(ports, architecture);
        } else {
            stream_ = std::make_unique<SxmMemBuffered>(ports);
            if (architecture == SxmTransposeArchitecture::Fifo)
                fifo_ = std::make_unique<SxmFifoTranspose>();
        }
    }
    const SxmStreamPortMap& ports() const noexcept { return ports_; }
    SxmTransposeArchitecture transpose_architecture() const noexcept { return architecture_; }
    std::size_t cycle() const noexcept { return stream_ ? stream_->cycle() : legacy_->cycle(); }
    bool idle() const noexcept {
        if (legacy_) return legacy_->idle();
        return stream_->idle() && (!fifo_ || fifo_->idle());
    }
    bool can_issue(const SxmInstruction& op) const {
        if (legacy_) return legacy_->can_issue(op);
        if (fifo_ && !op.is_stream_operation())
            return stream_->idle() && fifo_->can_issue(op, cycle());
        return (!fifo_ || fifo_->idle()) && stream_->can_issue(op);
    }
    void issue(const SxmInstruction& op) {
        if (legacy_) return legacy_->issue(op);
        if (fifo_ && !op.is_stream_operation()) {
            if (!stream_->idle()) throw std::logic_error("SXM local pipeline still active");
            return fifo_->issue(op, cycle());
        }
        if (fifo_ && !fifo_->idle()) throw std::logic_error("SXM FIFO still active");
        stream_->issue(op);
    }
    void evaluate(StreamRegisterFabric& fabric) {
        if (legacy_) return legacy_->evaluate(fabric);
        if (fifo_ && !fifo_->idle()) {
            ports_.validate_for(fabric);
            if (!fabric.cycle_open()) throw std::logic_error("SXM requires an open SR cycle");
            fifo_->clock(fabric, ports_, cycle());
        }
        stream_->evaluate(fabric);
    }
    void reset() {
        if (legacy_) return legacy_->reset();
        stream_ = std::make_unique<SxmMemBuffered>(ports_);
        if (fifo_) fifo_ = std::make_unique<SxmFifoTranspose>();
    }
    void set_trace_enabled(bool on) { if (legacy_) legacy_->set_trace_enabled(on); }
    void log_cycle(std::ostream& os) const {
        if (legacy_) legacy_->log_cycle(os);
        else os << (fifo_ ? "sxm FIFO cycle " : "sxm MEM-buffered single-array cycle ") << cycle() << (idle() ? " idle" : " active") << '\n';
    }
    const std::optional<SxmInstruction>& transpose_instruction_at(std::size_t sl) const {
        if (sl >= hw::kTileRows) throw std::out_of_range("SXM superlane");
        if (legacy_) return legacy_->transpose_instruction_at(sl);
        static const std::optional<SxmInstruction> empty;
        return empty;
    }
    // Pure functional helpers retained for reference tests; no state/hardware.
    template<class T> using TileVector = typename LegacySxmSlice::TileVector<T>;
    template<class T> using StreamVector = typename LegacySxmSlice::StreamVector<T>;
    template<class T> using Matrix16 = typename LegacySxmSlice::Matrix16<T>;
    template<class T> static auto transpose(const Matrix16<T>& x) { return LegacySxmSlice::transpose(x); }
    template<class T> static auto distribute(const TileVector<T>& x, const Distribute16::Map& m, T z = T{}) { return LegacySxmSlice::distribute(x,m,z); }
    template<class T> static auto shift_select(const StreamVector<T>& x, SxmShiftSource s, std::size_t d=1, T z=T{}) { return LegacySxmSlice::shift_select(x,s,d,z); }
    template<class T> static auto permute(const StreamVector<T>& x, const Permute320::Map& m) { return LegacySxmSlice::permute(x,m); }
};
} // namespace ftlpu
