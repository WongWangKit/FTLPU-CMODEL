#pragma once
#include "ftlpu/mxm/native_core.hpp"
#include <algorithm>
#include <limits>
#include <numeric>

namespace ftlpu {
// The five hardware queues are independent. Times below are launch edges;
// the ICU enqueues each word one edge earlier, without a hidden data stall.
enum class MxmStream : std::uint32_t {
  Compute,
  Load,
  Parameter,
  Dequant,
  Backend
};
// South-edge launch offsets from Compute for a square array. The backend
// launches two cycles before the returning partial sum is available.
inline constexpr unsigned mxm_backend_offset =
    hw::kTileRows * (rtl::Config::compute_hop + rtl::Config::result_hop)
    + rtl::Config::dot_stages - 2;
inline constexpr unsigned mxm_first_result_offset = mxm_backend_offset + rtl::Config::backend_latency;

struct MxmCommandRun {
  MxmStream stream{};
  std::uint32_t start{1}, count{1}, interval{1}, word{};
  std::int32_t address_step{};
  bool per_token{}, task_weight_buffer{};
  // Outer strides are measured between the first issues of adjacent tiles.
  // The task binding, when present, applies before the per-tile XOR.
  std::uint32_t outer_count{1}, outer_interval{};
  std::int32_t outer_address_step{};
  bool outer_buffer_toggle{};
};
inline std::uint64_t mxm_inner_count(const MxmCommandRun &r, unsigned rows) {
  return std::uint64_t(r.count) * (r.per_token ? rows : 1);
}
inline std::uint64_t mxm_issue_count(const MxmCommandRun &r, unsigned rows) {
  return mxm_inner_count(r, rows) * r.outer_count;
}
// The following helpers take validated runs. Index is the flattened issue
// ordinal, not the elapsed cycle (outer rows can have gaps).
inline std::uint64_t mxm_issue_edge(const MxmCommandRun &r, std::uint32_t i,
                                    unsigned rows) {
  const auto n = mxm_inner_count(r, rows);
  return r.start + (i / n) * r.outer_interval + (i % n) * r.interval;
}
inline std::uint64_t mxm_run_end(const MxmCommandRun &r, unsigned rows) {
  return mxm_issue_edge(r, static_cast<std::uint32_t>(mxm_issue_count(r, rows)-1), rows);
}
inline bool mxm_issue_index(const MxmCommandRun &r, std::uint64_t edge,
                            unsigned rows, std::uint32_t &index) {
  if (edge < r.start) return false;
  const auto delta = edge - r.start;
  const auto outer = r.outer_interval ? delta / r.outer_interval : 0;
  const auto offset = delta - outer * r.outer_interval;
  const auto n = mxm_inner_count(r, rows);
  if (outer >= r.outer_count || offset % r.interval || offset / r.interval >= n)
    return false;
  index = static_cast<std::uint32_t>(outer * n + offset / r.interval);
  return true;
}
inline constexpr std::uint32_t kMxmProgramMaxRuns = 4096;
struct MxmProgram {
  std::uint32_t unit{}, result_stream{48}; // W16; packed E/W byte stream
  // NMX2 carries these six IDs explicitly. New programs inherit the compiled wiring.
  std::uint32_t weight_q_stream = hw::config::kMxmQuantizedWeightStream;
  std::array<std::uint32_t, 5> parameter_streams = hw::config::kMxmParameterStreams<std::uint32_t>;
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
                                  bool buffer, const rtl::Config &c, unsigned rows = 1) {
  auto word = r.word;
  const auto outer = r.outer_count > 1 ? i / mxm_inner_count(r, rows) : 0;
  if (r.stream == MxmStream::Backend) {
    auto b = rtl::BackendInstruction::decode(word, c);
    const auto address =
        std::int64_t(b.address) + std::int64_t(i - outer * mxm_inner_count(r, rows)) * r.address_step
        + std::int64_t(outer) * r.outer_address_step;
    if (address < 0 || address >= std::int64_t(c.accumulator_depth))
      throw std::invalid_argument(
          "native MXM backend address induction overflow");
    b.address = static_cast<std::uint16_t>(address);
    return b.encode(c);
  }
  if (r.address_step || r.outer_address_step || word > 255)
    throw std::invalid_argument("native MXM word/address induction");
  if (r.task_weight_buffer) {
    if (r.stream != MxmStream::Compute && r.stream != MxmStream::Load)
      throw std::invalid_argument(
          "task weight buffer only applies to compute/load");
    const unsigned bit = r.stream == MxmStream::Load ? 1 : 0;
    word = (word & ~(1u << bit)) | (unsigned(buffer) << bit);
  }
  if (r.outer_buffer_toggle && (outer & 1))
    word ^= r.stream == MxmStream::Load ? 2u : 1u;
  switch (r.stream) {
  case MxmStream::Compute: {
    const auto cmd = rtl::ComputeInstruction::decode(word);
    if (cmd.activation_stream % 32 == 31)
      throw std::invalid_argument(
          "MXM BF16 activation needs two consecutive streams");
    break;
  }
  case MxmStream::Load:
    rtl::LoadInstruction::decode(word);
    break;
  case MxmStream::Parameter: {
    const auto cmd = rtl::ParamLoadInstruction::decode(word);
    if (unsigned(cmd.zero_mode) > 1 ||
        (cmd.zero_mode == rtl::WeightZeroMode::Int8 && !c.weight_zero_point_enable) ||
        (cmd.scale_mode == rtl::WeightScaleMode::NvFp4 &&
         cmd.zero_mode != rtl::WeightZeroMode::Implicit))
      throw std::invalid_argument("unsupported MXM parameter mode");
    break;
  }
  case MxmStream::Dequant:
    rtl::DequantInstruction::decode(word);
    break;
  default:
    throw std::invalid_argument("native MXM command stream");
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
  // modifying the hardware. Most descriptors are chronological on their
  // own queue. A start after that queue's greatest end cannot collide.
  // For interleaving/unsorted descriptors check the exact common interval.
  std::array<std::uint64_t,5> last{};
  for (std::size_t n = 0; n < p.runs.size(); ++n) {
    const auto &r = p.runs[n];
    const auto inner = mxm_inner_count(r, rows);
    if (!r.start || !inner || !r.outer_count || inner > 1048576 / r.outer_count ||
        !r.interval || (r.outer_count == 1 && (r.outer_interval || r.outer_address_step ||
                                              r.outer_buffer_toggle)) ||
        (r.outer_count > 1 && r.outer_interval <= (inner - 1) * r.interval) ||
        (r.outer_buffer_toggle && r.stream != MxmStream::Load && r.stream != MxmStream::Compute) ||
        (r.task_weight_buffer && r.stream == MxmStream::Backend))
      throw std::invalid_argument("native MXM run range");
    const auto count = static_cast<std::uint32_t>(mxm_issue_count(r, rows));
    const auto end = mxm_run_end(r, rows);
    if (end > UINT32_MAX) throw std::invalid_argument("native MXM run edge overflow");
    // Check all four extrema, including opposite-signed address steps.
    mxm_run_word(r, 0, buffer, c, rows);
    mxm_run_word(r, count - 1, buffer, c, rows);
    if (r.outer_count > 1) {
      mxm_run_word(r, static_cast<std::uint32_t>(inner - 1), buffer, c, rows);
      mxm_run_word(r, static_cast<std::uint32_t>(count - inner), buffer, c, rows);
    }
    auto& through = last.at(static_cast<unsigned>(r.stream));
    if (r.start > through) {
      through = end;
      continue;
    }
    through = std::max(through, end);
    for (std::size_t j = 0; j < n; ++j) {
      const auto &q = p.runs[j];
      if (q.stream != r.stream)
        continue;
      const auto qend = mxm_run_end(q, rows);
      if (r.start > qend || q.start > end) continue;
      if (r.outer_count > 1 || q.outer_count > 1)
        throw std::invalid_argument("interleaved native MXM 2D run");
      // Both descriptors have already passed range and nonzero-II checks.
      const auto lo = std::uint64_t(std::max(q.start, r.start));
      const auto hi = std::min(qend, end);
      const auto stride = std::gcd(r.interval, q.interval);
      if ((lo - std::min(q.start, r.start)) % stride) continue;
      const auto skip = (lo - r.start + r.interval - 1) / r.interval;
      for (auto t = std::uint64_t(r.start) + skip*r.interval; t <= hi; t += r.interval) {
        if ((t - q.start) % q.interval == 0)
          throw std::invalid_argument("overlapping native MXM command runs");
      }
    }
  }
}
// A macro stores its first launch edge and one native template. Optional
// fields encode repetition, issue interval and signed backend address
// induction. Bit 31 was reserved in every valid native word. When set,
// append outer count (bit 31 toggle, bit 30 signed step present), start-to-
// start interval, then the optional signed outer step. Old bytes stay intact.
inline void append_mxm_macro(std::vector<std::uint32_t> &w,
                             const MxmCommandRun &r) {
  w.push_back(unsigned(r.stream) | (unsigned(r.per_token) << 3) |
              (unsigned(r.task_weight_buffer) << 4) |
              (unsigned(r.count != 1) << 5) | (unsigned(r.interval != 1) << 6) |
              (unsigned(r.address_step != 0) << 7) | (r.word << 8) |
              (std::uint32_t(r.outer_count > 1) << 31));
  w.push_back(r.start);
  if (r.count != 1)
    w.push_back(r.count);
  if (r.interval != 1)
    w.push_back(r.interval);
  if (r.address_step)
    w.push_back(static_cast<std::uint32_t>(r.address_step));
  if (r.outer_count > 1) {
    w.push_back(r.outer_count | (std::uint32_t(r.outer_buffer_toggle) << 31) |
                (std::uint32_t(r.outer_address_step != 0) << 30));
    w.push_back(r.outer_interval);
    if (r.outer_address_step)
      w.push_back(static_cast<std::uint32_t>(r.outer_address_step));
  }
}
inline MxmCommandRun read_mxm_macro(const std::vector<std::uint32_t> &words,
                                    std::size_t &pc) {
  auto get = [&] {
    if (pc >= words.size())
      throw std::invalid_argument("truncated MXM macro");
    return words[pc++];
  };
  MxmCommandRun r;
  const auto header = get();
  r.stream = static_cast<MxmStream>(header & 7);
  r.word = (header & 0x7fffffffu) >> 8;
  r.start = get();
  r.per_token = header & 8;
  r.task_weight_buffer = header & 16;
  if (header & 32)
    r.count = get();
  if (header & 64)
    r.interval = get();
  if (header & 128)
    r.address_step = static_cast<std::int32_t>(get());
  if (header >> 31) {
    const auto ext = get();
    r.outer_count = ext & 0x3fffffffu;
    r.outer_buffer_toggle = (ext >> 31) != 0;
    r.outer_interval = get();
    if (ext & 0x40000000u)
      r.outer_address_step = static_cast<std::int32_t>(get());
    if (r.outer_count < 2 || ((ext & 0x40000000u) && !r.outer_address_step))
      throw std::invalid_argument("invalid native MXM outer descriptor");
  }
  return r;
}
class MxmProgramQueue {
public:
  void reset() { *this = {}; }
  bool done() const { return !active_; }
  void install(MxmProgram p, std::uint32_t rows = 1, bool buffer = false) {
    if (active_)
      throw std::logic_error("native MXM program is busy");
    validate_mxm_program(p, rows, buffer);
    std::vector<std::size_t> order(p.runs.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
      return p.runs[a].start < p.runs[b].start;
    });
    std::array<std::vector<std::uint64_t>, 5> occupied_until;
    for (auto index : order) {
      const auto &r = p.runs[index];
      auto &live = occupied_until.at(static_cast<unsigned>(r.stream));
      std::erase_if(live, [&](auto until) { return until < r.start; });
      if (live.size() >= hw::kIcuMxmMacroContextDepth)
        throw std::invalid_argument("MXM macro active context capacity");
      live.push_back(mxm_run_end(r, rows));
    }
    std::vector<std::uint32_t> ram;
    for (auto index : order)
      append_mxm_macro(ram, p.runs[index]);
    macro_words_ = std::move(ram);
    program_ = std::move(p);
    config_ = mxm_program_config(program_);
    rows_ = rows;
    buffer_ = buffer;
    ready_ = true;
  }
  void launch() {
    if (!ready_ || active_)
      throw std::logic_error("native MXM program is not prepared");
    cycle_ = wake_ = 0;
    cursor_ = decoded_ = 0;
    active_ = true;
    ready_ = false;
  }
  std::size_t quiet_edges(std::size_t limit) const {
    if (!active_) return limit;
    if (std::any_of(launch_.begin(), launch_.end(), [](bool b) { return b; })) return 0;
    auto bound = [&](std::uint64_t edge) {
      limit = edge > cycle_ + 1 ? std::min<std::size_t>(limit, edge - cycle_ - 1) : 0;
    };
    if (cursor_ < macro_words_.size()) bound(macro_words_[cursor_ + 1]);
    for (const auto &slots : contexts_)
      for (const auto &ctx : slots) if (ctx.remaining) bound(ctx.next);
    return limit;
  }
  // Cache the first non-quiet edge in this queue's enabled clock domain.
  // A compute HOLD freezes this clock; an entire chip jump advances it.
  bool sleep_edge() {
    if (cycle_ >= wake_) {
      const auto gap = quiet_edges(SIZE_MAX);
      if (!gap) return false;
      wake_ = cycle_ + gap;
    }
    ++cycle_;
    return true;
  }
  void advance_quiet(std::size_t n) { if (active_) cycle_ += n; }
  std::size_t decoded_macros() const noexcept { return decoded_; }
  const MxmProgram &program() const { return program_; }
  rtl::MxmCore::Input tick() {
    wake_ = 0;
    rtl::MxmCore::Input in;
    if (!active_)
      return in;
    in.compute_launch = launch_[0];
    in.load_launch = launch_[1];
    in.parameter_launch = launch_[2];
    in.dequant_launch = launch_[3];
    in.backend_launch = launch_[4];
    launch_.fill(false);
    const auto edge = cycle_ + 1;
    // Fetch each descriptor once at admission. Independent streams may
    // arm contexts on the same edge. Repeats only access the live context.
    while (cursor_ < macro_words_.size() && macro_words_[cursor_ + 1] == edge) {
      const auto run = read_mxm_macro(macro_words_, cursor_);
      ++decoded_;
      auto &slots = contexts_[static_cast<unsigned>(run.stream)];
      auto it = std::find_if(slots.begin(), slots.end(),
                             [](const Context &c) { return !c.remaining; });
      if (it == slots.end())
        throw std::logic_error("MXM active context overflow");
      *it = {run, edge, 0, static_cast<std::uint32_t>(mxm_issue_count(run, rows_))};
    }
    const auto& c = config_;
    bool live = false;
    for (auto &slots : contexts_)
      for (auto &ctx : slots) {
        if (!ctx.remaining)
          continue;
        if (ctx.next == edge) {
          const auto &r = ctx.macro;
          const auto word = mxm_run_word(r, ctx.iteration++, buffer_, c, rows_);
          launch_[static_cast<unsigned>(r.stream)] = true;
          switch (r.stream) {
          case MxmStream::Compute:
            in.compute_enqueue = rtl::ComputeInstruction::decode(word);
            break;
          case MxmStream::Load:
            in.load_enqueue = rtl::LoadInstruction::decode(word);
            break;
          case MxmStream::Parameter:
            in.parameter_enqueue = rtl::ParamLoadInstruction::decode(word);
            break;
          case MxmStream::Dequant:
            in.dequant_enqueue = rtl::DequantInstruction::decode(word);
            break;
          case MxmStream::Backend:
            in.backend_enqueue = rtl::BackendInstruction::decode(word, c);
            break;
          }
          --ctx.remaining;
          if (ctx.remaining)
            ctx.next = mxm_issue_edge(r, ctx.iteration, rows_);
        }
        live |= ctx.remaining != 0;
      }
    ++cycle_;
    active_ =
        live || cursor_ < macro_words_.size() ||
        std::any_of(launch_.begin(), launch_.end(), [](bool v) { return v; });
    return in;
  }

private:
  struct Context {
    MxmCommandRun macro{};
    std::uint64_t next{};
    std::uint32_t iteration{}, remaining{};
  };
  std::array<std::array<Context, hw::kIcuMxmMacroContextDepth>, 5> contexts_{};
  std::array<bool, 5> launch_{};
  rtl::Config config_;
  std::vector<std::uint32_t> macro_words_;
  std::size_t cursor_{}, decoded_{};
  MxmProgram program_;
  std::uint32_t rows_{1};
  std::uint64_t cycle_{}, wake_{};
  bool buffer_{}, ready_{}, active_{};
};
// ProgramLoader payload, little-endian 32-bit words. These are scheduling
// records around native command words.
struct MxmProgramImage {
  MxmProgram program;
  std::uint32_t rows{1};
  bool weight_buffer{};
};
inline std::vector<std::uint32_t>
encode_mxm_program_image(const MxmProgramImage &image) {
  const auto &p = image.program;
  validate_mxm_program(p, image.rows, image.weight_buffer);
  std::vector<std::uint32_t> w{
      0x32584d4eu, image.rows,      unsigned(image.weight_buffer),
      p.unit,      p.result_stream, p.weight_q_stream};
  w.insert(w.end(), p.parameter_streams.begin(), p.parameter_streams.end());
  w.push_back(static_cast<std::uint32_t>(p.runs.size()));
  for (const auto &r : p.runs)
    append_mxm_macro(w, r);
  return w;
}
inline MxmProgramImage
decode_mxm_program_image(const std::vector<std::uint32_t> &w) {
  std::size_t at = 0;
  const auto get = [&]() {
    if (at >= w.size())
      throw std::invalid_argument("truncated native MXM program image");
    return w[at++];
  };
  if (get() != 0x32584d4eu)
    throw std::invalid_argument("native MXM program image version");
  MxmProgramImage image;
  image.rows = get();
  const auto buffer = get();
  if (buffer > 1)
    throw std::invalid_argument("native MXM weight buffer");
  image.weight_buffer = buffer;
  auto &p = image.program;
  p.unit = get();
  p.result_stream = get();
  p.weight_q_stream = get();
  for (auto &s : p.parameter_streams)
    s = get();
  const auto count = get();
  if (count > kMxmProgramMaxRuns)
    throw std::invalid_argument("native MXM program capacity");
  for (std::uint32_t i = 0; i < count; ++i) {
    p.runs.push_back(read_mxm_macro(w, at));
  }
  if (at != w.size())
    throw std::invalid_argument("native MXM program trailing words");
  validate_mxm_program(p, image.rows, image.weight_buffer);
  return image;
}
} // namespace ftlpu
