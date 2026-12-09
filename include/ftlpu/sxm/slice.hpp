#pragma once
#include "ftlpu/sxm/mem_buffered.hpp"
#include "ftlpu/sxm/legacy_slice.hpp"
#include <memory>
#include <ostream>

namespace ftlpu {
// The production/default path contains only a local single-array transpose
// and a bounded vector-rotation pipeline. Historical engines are allocated
// solely when a caller explicitly requests a legacy reference architecture.
class SxmSlice {
    SxmStreamPortMap ports_;
    SxmTransposeArchitecture architecture_;
    std::unique_ptr<SxmMemBuffered> stream_;
    std::unique_ptr<LegacySxmSlice> legacy_;
public:
    static constexpr auto kTransposeBytePlanes = sxm_config::byte_planes;
    explicit SxmSlice(SxmStreamPortMap ports,
        SxmTransposeArchitecture architecture = SxmTransposeArchitecture::MemBuffered)
        : ports_(ports), architecture_(architecture) {
        if (architecture == SxmTransposeArchitecture::MemBuffered)
            stream_ = std::make_unique<SxmMemBuffered>(ports);
        else legacy_ = std::make_unique<LegacySxmSlice>(ports, architecture);
    }
    const SxmStreamPortMap& ports() const noexcept { return ports_; }
    SxmTransposeArchitecture transpose_architecture() const noexcept { return architecture_; }
    std::size_t cycle() const noexcept { return stream_ ? stream_->cycle() : legacy_->cycle(); }
    bool idle() const noexcept { return stream_ ? stream_->idle() : legacy_->idle(); }
    bool can_issue(const SxmInstruction& op) const { return stream_ ? stream_->can_issue(op) : legacy_->can_issue(op); }
    void issue(const SxmInstruction& op) { if (stream_) stream_->issue(op); else legacy_->issue(op); }
    void evaluate(StreamRegisterFabric& fabric) { if (stream_) stream_->evaluate(fabric); else legacy_->evaluate(fabric); }
    void reset() { if (stream_) stream_ = std::make_unique<SxmMemBuffered>(ports_); else legacy_->reset(); }
    void set_trace_enabled(bool on) { if (legacy_) legacy_->set_trace_enabled(on); }
    void log_cycle(std::ostream& os) const {
        if (legacy_) legacy_->log_cycle(os);
        else os << "sxm MEM-buffered single-array cycle " << cycle() << (idle() ? " idle" : " active") << '\n';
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
