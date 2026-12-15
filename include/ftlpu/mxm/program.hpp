#pragma once
#include "ftlpu/rtl/mxm_core.hpp"
#include <limits>

namespace ftlpu {
// The five hardware queues are independent. Times below are launch edges;
// the ICU enqueues each word one edge earlier, without a hidden data stall.
enum class MxmStream : std::uint32_t { Compute, Load, Parameter, Dequant, Backend };
struct MxmCommandRun {
  MxmStream stream{};
  std::uint32_t start{1}, count{1}, interval{1}, word{};
  std::int32_t address_step{};
  bool per_token{}, task_weight_buffer{};
};
inline constexpr std::uint32_t kMxmProgramMaxRuns = 4096;
struct MxmProgram {
  std::uint32_t unit{}, result_stream{48}; // W16; packed E/W byte stream
  std::uint32_t weight_q_stream{};
  std::array<std::uint32_t, 5> parameter_streams{1, 2, 3, 4, 5};
  std::vector<MxmCommandRun> runs;
};
inline rtl::Config mxm_program_config(const MxmProgram &p) {
  rtl::Config c;
  c.weight_q_stream = p.weight_q_stream;
  std::copy(p.parameter_streams.begin(), p.parameter_streams.end(),
            c.weight_parameter_streams.begin());
  c.validate();
  return c;
}
inline std::uint32_t mxm_run_word(const MxmCommandRun &r, std::uint32_t i,
                                bool buffer, const rtl::Config &c) {
  auto word = r.word;
  if (r.stream == MxmStream::Backend) {
    auto b = rtl::BackendInstruction::decode(word, c);
    const auto address = std::int64_t(b.address) + std::int64_t(i) * r.address_step;
    if (address < 0 || address >= std::int64_t(c.accumulator_depth))
      throw std::invalid_argument("native MXM backend address induction overflow");
    b.address = static_cast<std::uint16_t>(address);
    return b.encode(c);
  }
  if (r.address_step || word > 255)
    throw std::invalid_argument("native MXM word/address induction");
  if (r.task_weight_buffer) {
    if (r.stream != MxmStream::Compute && r.stream != MxmStream::Load)
      throw std::invalid_argument("task weight buffer only applies to compute/load");
    const unsigned bit = r.stream == MxmStream::Load ? 1 : 0;
    word = (word & ~(1u << bit)) | (unsigned(buffer) << bit);
  }
  switch (r.stream) {
  case MxmStream::Compute: {
    const auto cmd = rtl::ComputeInstruction::decode(word);
    if (cmd.activation_stream % 32 == 31)
      throw std::invalid_argument("MXM BF16 activation needs two consecutive streams");
    break;
  }
  case MxmStream::Load: rtl::LoadInstruction::decode(word); break;
  case MxmStream::Parameter: {
    const auto cmd = rtl::ParamLoadInstruction::decode(word);
    if (unsigned(cmd.zero_mode) > 1 ||
        (cmd.scale_mode == rtl::WeightScaleMode::NvFp4 && cmd.zero_mode != rtl::WeightZeroMode::Implicit))
      throw std::invalid_argument("unsupported MXM parameter mode");
    break;
  }
  case MxmStream::Dequant:
    rtl::DequantInstruction::decode(word);
    break;
  default: throw std::invalid_argument("native MXM command stream");
  }
  return word;
}
inline void validate_mxm_program(const MxmProgram &p, std::uint32_t rows = 32,
                                 bool buffer = false) {
  const auto c = mxm_program_config(p);
  if (p.unit >= hw::kMxmCount || p.result_stream >= 64 ||
      p.result_stream % 32 > 28 || p.runs.empty() || p.runs.size() > kMxmProgramMaxRuns ||
      !rows || rows > 32)
    throw std::invalid_argument("native MXM program capacity/stream");
  // Reject two commands on the same queue/edge at installation, not after
  // modifying the hardware. Runs may interleave, so compare progressions.
  for (std::size_t n = 0; n < p.runs.size(); ++n) {
    const auto &r = p.runs[n];
    const std::uint64_t count = std::uint64_t(r.count) * (r.per_token ? rows : 1);
    if (!r.start || !count || count > 1048576 || !r.interval ||
        std::uint64_t(r.start) + (count - 1) * r.interval > UINT32_MAX ||
        (r.task_weight_buffer && r.stream == MxmStream::Backend))
      throw std::invalid_argument("native MXM run range");
    mxm_run_word(r, 0, buffer, c);
    mxm_run_word(r, static_cast<std::uint32_t>(count - 1), buffer, c);
    for (std::size_t j = 0; j < n; ++j) {
      const auto &q = p.runs[j];
      // Raw BF16 uses parameter stream 0 for the high byte on every beat.
      const auto raw = [](const MxmCommandRun &run) {
        return run.stream == MxmStream::Dequant &&
               rtl::DequantInstruction::decode(run.word).format == rtl::WeightFormat::RawBf16;
      };
      if (q.stream != r.stream && !(q.stream == MxmStream::Parameter && raw(r)) &&
          !(r.stream == MxmStream::Parameter && raw(q))) continue;
      const auto qcount = std::uint64_t(q.count) * (q.per_token ? rows : 1);
      const auto qend = std::uint64_t(q.start) + (qcount - 1) * q.interval;
      for (std::uint64_t i = 0; i < count; ++i) {
        const auto t = std::uint64_t(r.start) + i * r.interval;
        if (t >= q.start && t <= qend && (t - q.start) % q.interval == 0)
          throw std::invalid_argument("overlapping native MXM command runs");
      }
    }
  }
}
class MxmProgramQueue {
public:
  void reset() { *this = {}; }
  bool done() const { return !active_; }
  void install(MxmProgram p, std::uint32_t rows = 1, bool buffer = false) {
    if (active_) throw std::logic_error("native MXM program is busy");
    validate_mxm_program(p, rows, buffer);
    program_ = std::move(p); rows_ = rows; buffer_ = buffer; ready_ = true;
  }
  void launch() {
    if (!ready_ || active_) throw std::logic_error("native MXM program is not prepared");
    cycle_ = 0; active_ = true; ready_ = false;
  }
  const MxmProgram &program() const { return program_; }
  rtl::MxmCore::Input tick() {
    rtl::MxmCore::Input in;
    if (!active_) return in;
    bool future = false;
    const auto c = mxm_program_config(program_);
    for (const auto &r : program_.runs) {
      const auto count = std::uint64_t(r.count) * (r.per_token ? rows_ : 1);
      const auto end = std::uint64_t(r.start) + (count - 1) * r.interval;
      future |= end > cycle_;
      if (cycle_ + 1 >= r.start && cycle_ + 1 <= end &&
          (cycle_ + 1 - r.start) % r.interval == 0) {
        const auto word = mxm_run_word(r, (cycle_ + 1 - r.start) / r.interval, buffer_, c);
        switch (r.stream) {
        case MxmStream::Compute: in.compute_enqueue = rtl::ComputeInstruction::decode(word); break;
        case MxmStream::Load: in.load_enqueue = rtl::LoadInstruction::decode(word); break;
        case MxmStream::Parameter: in.parameter_enqueue = rtl::ParamLoadInstruction::decode(word); break;
        case MxmStream::Dequant: in.dequant_enqueue = rtl::DequantInstruction::decode(word); break;
        case MxmStream::Backend: in.backend_enqueue = rtl::BackendInstruction::decode(word, c); break;
        }
      }
      if (cycle_ >= r.start && cycle_ <= end && (cycle_ - r.start) % r.interval == 0) {
        switch (r.stream) {
        case MxmStream::Compute: in.compute_launch = true; break;
        case MxmStream::Load: in.load_launch = true; break;
        case MxmStream::Parameter: in.parameter_launch = true; break;
        case MxmStream::Dequant: in.dequant_launch = true; break;
        case MxmStream::Backend: in.backend_launch = true; break;
        }
      }
    }
    ++cycle_; active_ = future;
    return in;
  }
private:
  MxmProgram program_;
  std::uint32_t rows_{1};
  std::uint64_t cycle_{};
  bool buffer_{}, ready_{}, active_{};
};
// ProgramLoader payload, little-endian 32-bit words. These are scheduling
// records around native command words, not the retired three-queue ISA.
struct MxmProgramImage {
  MxmProgram program;
  std::uint32_t rows{1};
  bool weight_buffer{};
};
inline std::vector<std::uint32_t> encode_mxm_program_image(const MxmProgramImage &image) {
  const auto &p = image.program;
  validate_mxm_program(p, image.rows, image.weight_buffer);
  std::vector<std::uint32_t> w{0x31584d4eu, image.rows, unsigned(image.weight_buffer),
    p.unit, p.result_stream, p.weight_q_stream};
  w.insert(w.end(), p.parameter_streams.begin(), p.parameter_streams.end());
  w.push_back(static_cast<std::uint32_t>(p.runs.size()));
  for (const auto &r : p.runs)
    w.insert(w.end(), {unsigned(r.stream), r.start, r.count, r.interval, r.word,
      static_cast<std::uint32_t>(r.address_step), unsigned(r.per_token) | (unsigned(r.task_weight_buffer) << 1)});
  return w;
}
inline MxmProgramImage decode_mxm_program_image(const std::vector<std::uint32_t> &w) {
  std::size_t at = 0;
  const auto get = [&]() {
    if (at >= w.size()) throw std::invalid_argument("truncated native MXM program image");
    return w[at++];
  };
  if (get() != 0x31584d4eu) throw std::invalid_argument("native MXM program image version");
  MxmProgramImage image;
  image.rows = get();
  const auto buffer = get();
  if (buffer > 1) throw std::invalid_argument("native MXM weight buffer");
  image.weight_buffer = buffer;
  auto &p = image.program;
  p.unit = get(); p.result_stream = get(); p.weight_q_stream = get();
  for (auto &s : p.parameter_streams) s = get();
  const auto count = get();
  if (count > kMxmProgramMaxRuns) throw std::invalid_argument("native MXM program capacity");
  for (std::uint32_t i = 0; i < count; ++i) {
    MxmCommandRun r;
    r.stream = static_cast<MxmStream>(get()); r.start = get(); r.count = get();
    r.interval = get(); r.word = get(); r.address_step = static_cast<std::int32_t>(get());
    const auto flags = get();
    if (flags > 3) throw std::invalid_argument("native MXM program flags");
    r.per_token = flags & 1; r.task_weight_buffer = flags & 2;
    p.runs.push_back(r);
  }
  if (at != w.size()) throw std::invalid_argument("native MXM program trailing words");
  validate_mxm_program(p, image.rows, image.weight_buffer);
  return image;
}
} // namespace ftlpu
