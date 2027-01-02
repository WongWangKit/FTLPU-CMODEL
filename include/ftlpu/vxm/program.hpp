#pragma once
#include <algorithm>
#include <map>
#include "ftlpu/vxm/program_limits.hpp"
#include "ftlpu/vxm/resident_controller.hpp"
#include "ftlpu/vxm/group_program.hpp"

#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/column_program.hpp"
#endif

namespace ftlpu {
// Resident native configuration, with scalar ports held for the whole command.
struct VxmCommand {
  rtl::VxmController::Command resident;
  std::array<std::optional<std::uint32_t>, 8> immediate{};
  // MoE contributions share accumulators across separately weighted launches.
  std::optional<rtl::VxmTile::Phase> phase;
  std::optional<VxmGroupProgram> groups{};
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  std::optional<VxmColumnProgram> columns{};
#endif
};
inline void validate_vxm_command(const VxmCommand &c) {
  const auto &r = c.resident;
  const auto &g = r.config.global;
  if (c.groups) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (c.columns) throw std::invalid_argument("mixed unplaced and placed VXM configuration");
#endif
    if (c.phase || r.accumulate || !r.output || r.output_each || g.encode())
      throw std::invalid_argument("NVX3 mixed local controls");
    for (unsigned q = 0; q < 8; ++q)
      if (r.config.active[q] || r.config.words[q] || c.immediate[q])
        throw std::invalid_argument("NVX3 mixed local columns");
    validate_vxm_groups(*c.groups, r.count, r.interval);
    return;
  }
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  if (c.columns) throw std::invalid_argument("unplaced VXM schedule candidate");
#endif
  g.encode();
  if ((r.output_each && (r.accumulate || !r.output || c.phase)) ||
      (c.phase && c.phase->output_each))
    throw std::invalid_argument("output_each requires non-accumulating resident output without phase override");
  if (!r.count || r.count > kVxmResidentMaxCount || !r.interval || r.interval > 255 ||
      g.lhs_bits != unsigned(g.lhs == rtl::Format::Fp32) ||
      g.rhs_bits != unsigned(g.rhs == rtl::Format::Fp32))
    throw std::invalid_argument("native VXM repeat/format fields");
  if (g.right_to_left || g.active_width)
    throw std::invalid_argument(
        "native VXM tile currently supports forward full-width chains only");
  const unsigned length = 2u << g.chain;
  bool any = false;
  for (unsigned head = 0; head < 8; head += length) {
    bool active = r.config.active[head];
    for (unsigned q = head; q < head + length; ++q) {
      if (r.config.active[q] != active)
        throw std::invalid_argument("native VXM needs a complete active chain");
      if (!active)
        continue;
      any = true;
      const auto d = rtl::VxmLocal::decode(q, g.chain, r.config.words[q]);
      if ((d.lhs == rtl::OperandSource::Immediate ||
           d.rhs == rtl::OperandSource::Immediate) &&
          !c.immediate[q])
        throw std::invalid_argument("native VXM immediate port is not bound");
    }
  }
  if (!any || (c.phase && r.count != 1))
    throw std::invalid_argument(
        "native VXM empty chain or repeated phase override");
}
struct VxmCommandRun {
  std::uint32_t start{}; // Command acceptance edge, relative to program launch.
  VxmCommand command;
  bool per_token{}; // Multiply the resident repeat count by valid task rows.
};
struct VxmProgram {
  std::vector<VxmCommandRun> runs;
};
inline void validate_vxm_program(const VxmProgram &p, std::uint32_t rows = 1) {
  if (p.runs.empty() || p.runs.size() > kVxmProgramMaxRuns || !rows || rows > 32)
    throw std::invalid_argument("native VXM program capacity");
  std::size_t group_words = 3;
  WaveTable templates;
  for (std::size_t i = 0; i < p.runs.size(); ++i) {
    auto c = p.runs[i].command;
    if (p.runs[i].per_token) {
      if (c.resident.count > kVxmResidentMaxCount / rows)
        throw std::invalid_argument("native VXM task repeat overflow");
      c.resident.count *= rows;
    }
    validate_vxm_command(c);
    if (bool(c.groups) != bool(p.runs.front().command.groups))
      throw std::invalid_argument("NVX3 requires a homogeneous program");
    if (c.groups) {
      const auto &p3 = *c.groups;
      if (p3.wave) {
        WaveWords record;
        encode_wave(record,templates,*p3.wave,c.resident.count,c.resident.interval,false);
        group_words+=1+record.size();
      } else group_words += 3 + p3.length + (p3.length + 1) / 2;
      for (const auto &a : p3.q) group_words += a.rhs == GroupSource::Immediate;
      if (group_words > hw::kIcuVxmImemDepth * hw::kIcuVxmInstructionBits / 32)
        throw std::invalid_argument("NVX3 physical program capacity");
      const std::uint64_t last = std::uint64_t(p.runs[i].start) +
          VxmGroupTiming::last(*c.groups, c.resident.count, c.resident.interval) +
          hw::kTileRows - 1;
      if (last > UINT32_MAX ||
          (i+1 < p.runs.size() && p.runs[i+1].start < last+2))
        throw std::invalid_argument("NVX3 command has not drained");
    }
    if (i && p.runs[i].start <= p.runs[i - 1].start)
      throw std::invalid_argument("native VXM command starts must increase");
  }
}
// Bit 31 of the logical count selects a local template table. A call owns
// its entire repeat window. An outer iteration re-enters the controller,
// including the original first/last and reduction boundaries.
inline constexpr std::uint32_t kVxmDictionary = 1u << 31;
struct VxmCall {
  std::uint32_t start, id, count, period;
};
struct VxmDictionary {
  VxmProgram templates;
  std::vector<VxmCall> calls;
};
class VxmProgramQueue {
public:
  void reset() { *this = {}; }
  bool done() const { return !active_; }
  bool has_wave_program() const {
    if (!program_.runs.empty()) {
      for (const auto &run : program_.runs)
        if (!run.command.groups || !run.command.groups->wave) return false;
      return true;
    }
    return false;
  }
  void install(VxmProgram p, std::uint32_t rows = 1) {
    if (active_)
      throw std::logic_error("native VXM program busy");
    validate_vxm_program(p, rows);
    dictionary_ = {};
    program_ = std::move(p);
    rows_ = rows;
    prepared_ = true;
  }
  void install_image(const std::vector<std::uint32_t>& words);
  void launch() {
    if (!prepared_ || active_)
      throw std::logic_error("native VXM program not prepared");
    prepared_ = false;
    active_ = true;
    cycle_ = wake_ = index_ = outer_ = 0;
  }
  std::size_t quiet_edges(std::size_t limit) const {
    if (!active_) return limit;
    const auto due = dictionary_.calls.empty() ? std::uint64_t(program_.runs[index_].start)
        : dictionary_.calls[index_].start + std::uint64_t(outer_) * dictionary_.calls[index_].period;
    return due > cycle_ ? std::min<std::size_t>(limit, due - cycle_) : 0;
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
  std::optional<VxmCommand> tick(bool ready) {
    wake_ = 0;
    if (!active_)
      return {};
    std::optional<VxmCommand> command;
    if (!dictionary_.calls.empty()) {
      const auto& call = dictionary_.calls[index_];
      if (cycle_ == std::uint64_t(call.start) + std::uint64_t(outer_) * call.period) {
        if (!ready) throw std::logic_error("VXM template call before previous command drained");
        // The call index is held until the last acceptance. Select one
        // resident configuration on the same edge as a plain NVX3 local command.
        const auto& t = dictionary_.templates.runs[call.id];
        command = t.command;
        if (t.per_token) command->resident.count *= rows_;
        if (++outer_ == call.count) {
          outer_ = 0;
          if (++index_ == dictionary_.calls.size()) active_ = false;
        }
      }
    } else if (cycle_ == program_.runs[index_].start) {
      if (!ready)
        throw std::logic_error(
            "native VXM scheduled command before previous command drained");
      const auto &run = program_.runs[index_++];
      command = run.command;
      if (run.per_token)
        command->resident.count *= rows_;
      if (index_ == program_.runs.size())
        active_ = false;
    }
    ++cycle_;
    return command;
  }

private:
  VxmDictionary dictionary_;
  std::uint32_t outer_{};
  VxmProgram program_;
  std::uint64_t cycle_{}, wake_{};
  std::size_t index_{};
  std::uint32_t rows_{1};
  bool active_{}, prepared_{};
};
// NVX3 local stream. The header selects four paired group descriptors,
// mirrored across the two halves of the lane. An SFU opcode occupies the
// second issue position and leaves the second basic ALU idle.
inline constexpr unsigned kLocalStream = 1u << 31;
inline constexpr unsigned kLocalWords = 12;
inline constexpr unsigned kVxmImageWords =
    hw::kIcuVxmImemDepth * hw::kIcuVxmInstructionBits / 32;

inline void encode_local_stream(std::vector<std::uint32_t> &w, const VxmCommandRun &run) {
  const auto &c = run.command;
  const auto &r = c.resident;
  unsigned header = kLocalStream | (unsigned(run.per_token) << 30) |
                    r.count | (r.interval << 10);
  unsigned flags = r.config.global.encode() | (unsigned(r.accumulate) << 16) |
                   (unsigned(r.output) << 17) | (unsigned(r.output_each) << 18);
  if (c.phase)
    flags |= (16u | unsigned(c.phase->first) | (unsigned(c.phase->last) << 1) |
              (unsigned(c.phase->accumulate) << 2) | (unsigned(c.phase->output) << 3)) << 19;
  std::array<unsigned, 2> groups{};
  for (unsigned q = 0; q < 8; ++q) {
    if (c.immediate[q]) header |= 1u << (22 + q);
    if (!r.config.active[q]) continue;
    header |= 1u << (18 + q / 2);
    const auto slot = rtl::LocalSlot::bind(q, r.config.global.chain, r.config.words[q]);
    groups[q / 4] |= slot.encode() << (8 * (q % 4));
  }
  w.insert(w.end(), {header, flags, groups[0], groups[1]});
  for (const auto &v : c.immediate) w.push_back(v.value_or(0));
}

template<class Read>
inline void decode_local_stream(Read &get, VxmCommandRun &run) {
  const auto header = get(), flags = get(0xffffff);
  if (!(header & kLocalStream) || (flags & 0x8000))
    throw std::invalid_argument("invalid NVX3 local header");
  auto &c = run.command;
  auto &r = c.resident;
  run.per_token = (header >> 30) & 1;
  r.count = header & 1023;
  r.interval = (header >> 10) & 255;
  r.config.global = rtl::VxmGlobalConfig::decode(flags & 32767);
  r.accumulate = flags & (1u << 16);
  r.output = flags & (1u << 17);
  r.output_each = flags & (1u << 18);
  const auto phase = flags >> 19;
  if (phase & 16)
    c.phase = rtl::VxmTile::Phase{bool(phase & 1), bool(phase & 2),
                                  bool(phase & 4), bool(phase & 8)};
  else if (phase) throw std::invalid_argument("NVX3 phase flags");
  const unsigned groups[] = {get(), get()};
  for (unsigned q = 0; q < 8; ++q) {
    const auto op = (groups[q / 4] >> (8 * (q % 4))) & 255;
    r.config.active[q] = (header >> (18 + q / 2)) & 1;
    if (r.config.active[q])
      r.config.words[q] = rtl::LocalSlot::control(q, r.config.global.chain, op);
    else if (op) throw std::invalid_argument("disabled NVX3 group with active slots");
    const auto imm = get();
    if (header & (1u << (22 + q))) c.immediate[q] = imm;
    else if (imm) throw std::invalid_argument("unbound NVX3 immediate");
  }
}

inline std::vector<std::uint32_t>
encode_plain_vxm_image(const VxmProgram &p, std::uint32_t rows = 1) {
  validate_vxm_program(p, rows);
  std::vector<std::uint32_t> w{kVxmGroupMagic, rows, std::uint32_t(p.runs.size())};
  WaveTable templates;
  for (const auto &run : p.runs) {
    const auto &c = run.command;
    const auto &r = c.resident;
    if (c.groups) {
      w.push_back(run.start);
      if (c.groups->wave)
        encode_wave(w,templates,*c.groups->wave,r.count,r.interval,run.per_token);
      else encode_vxm_groups(w, *c.groups, r.count, r.interval, run.per_token);
      continue;
    }
    w.push_back(run.start);
    encode_local_stream(w, run);
  }
  return w;
}
inline std::pair<VxmProgram, std::uint32_t>
decode_plain_vxm_image(const std::vector<std::uint32_t> &w) {
  std::size_t at = 0;
  auto get = [&](std::uint32_t max = UINT32_MAX) {
    if (at == w.size() || w[at] > max)
      throw std::invalid_argument("native VXM image field/truncation");
    return w[at++];
  };
  if (!w.empty() && w.front() == kVxmGroupMagic) {
    get();
    if (w.size()>kVxmImageWords)
      throw std::invalid_argument("NVX3 physical image capacity");
    std::vector<VxmWave> templates;
    const auto rows = get(32), n = get(kVxmProgramMaxRuns);
    VxmProgram p;
    for (unsigned i = 0; i < n; ++i) {
      auto &run = p.runs.emplace_back();
      run.start = get();
      auto &r = run.command.resident;
      if (at < w.size() && (w[at] & kLocalStream))
        decode_local_stream(get, run);
      else run.command.groups = decode_vxm_groups(get, r.count, r.interval, run.per_token, &templates);
    }
    if (at != w.size()) throw std::invalid_argument("NVX3 image trailing words");
    validate_vxm_program(p, rows);
    return {p, rows};
  }
  throw std::invalid_argument("expected NVX3 image");
}

inline std::vector<std::uint32_t>
encode_vxm_program_image(const VxmProgram& p, std::uint32_t rows = 1) {
  auto plain = encode_plain_vxm_image(p, rows);
  if (p.runs.front().command.groups || p.runs.size() < 2) return plain;
  using Payload = std::array<std::uint32_t, kLocalWords>;
  std::map<Payload, std::uint32_t> ids;
  std::vector<std::uint32_t> image{plain[0], rows, plain[2] | kVxmDictionary, 0};
  std::vector<std::uint32_t> seq;
  for (std::size_t pos = 3; pos < plain.size(); pos += 1 + kLocalWords) {
    Payload key{};
    std::copy_n(plain.begin() + pos + 1, key.size(), key.begin());
    auto [it, inserted] = ids.emplace(key, static_cast<std::uint32_t>(ids.size()));
    if (inserted) image.insert(image.end(), key.begin(), key.end());
    seq.push_back(it->second);
  }
  image[3] = static_cast<std::uint32_t>(ids.size());
  for (std::size_t i = 0; i < seq.size();) {
    const auto start = p.runs[i].start;
    std::size_t end = i + 1;
    std::uint32_t step = 0;
    if (end < seq.size() && seq[end] == seq[i]) {
      step = p.runs[end].start - start;
      while (end < seq.size() && seq[end] == seq[i] &&
             p.runs[end].start - p.runs[end-1].start == step) ++end;
    }
    image.push_back(start);
    image.push_back(seq[i] | (static_cast<std::uint32_t>(end-i-1) << 12));
    if (end > i+1) image.push_back(step);
    i = end;
  }
  if (std::min(image.size(), plain.size()) > kVxmImageWords)
    throw std::invalid_argument("NVX3 local program exceeds iMEM");
  return image.size() < plain.size() ? image : plain;
}

inline VxmDictionary decode_vxm_dictionary(const std::vector<std::uint32_t>& w) {
  if (w.size() < 4 || w[0] != kVxmGroupMagic || !(w[2] & kVxmDictionary))
    throw std::invalid_argument("invalid VXM dictionary header");
  const auto n = w[2] & ~kVxmDictionary;
  const auto k = w[3];
  if (!k || k > n || n > kVxmProgramMaxRuns || w.size() < 4 + kLocalWords*k ||
      w.size() > kVxmImageWords)
    throw std::invalid_argument("invalid VXM dictionary geometry");
  // Reuse the native payload validator once per distinct template.
  std::vector<std::uint32_t> table{w[0], w[1], k};
  std::size_t at = 4;
  for (unsigned i = 0; i < k; ++i, at += kLocalWords) {
    if (!(w[at] & kLocalStream)) throw std::invalid_argument("expected local stream template");
    table.push_back(i);
    table.insert(table.end(), w.begin()+at, w.begin()+at+kLocalWords);
  }
  VxmDictionary dict;
  dict.templates = decode_plain_vxm_image(table).first;
  std::uint64_t last = 0;
  for (unsigned seen = 0; seen < n;) {
    if (at + 2 > w.size()) throw std::invalid_argument("truncated VXM call");
    const auto start = w[at++], tag = w[at++];
    const auto id = tag & 4095u, count = 1u + (tag >> 12);
    if (id >= k || count > n-seen || (seen && start <= last) ||
        (count > 1 && (at == w.size() || !w[at])))
      throw std::invalid_argument("invalid VXM template call");
    const auto period = count > 1 ? w[at++] : 0;
    const auto& t = dict.templates.runs[id];
    const auto& r = t.command.resident;
    const auto span = (r.count * (t.per_token ? w[1] : 1u) - 1u) * r.interval;
    last = start + std::uint64_t(period)*(count-1) + span;
    if ((count > 1 && period <= span) || last > UINT32_MAX)
      throw std::invalid_argument("overlapping or overflowing VXM template call");
    dict.calls.push_back({start,id,count,period});
    seen += count;
  }
  if (at != w.size()) throw std::invalid_argument("trailing VXM template data");
  return dict;
}

inline std::pair<VxmProgram, std::uint32_t>
decode_vxm_program_image(const std::vector<std::uint32_t>& w) {
  if (w.size() < 3 || !(w[2] & kVxmDictionary)) return decode_plain_vxm_image(w);
  const auto dict = decode_vxm_dictionary(w);
  VxmProgram p;
  for (const auto& call : dict.calls)
    for (unsigned i = 0; i < call.count; ++i) {
      auto run = dict.templates.runs[call.id];
      run.start = call.start + i * call.period;
      p.runs.push_back(std::move(run));
    }
  return {std::move(p),w[1]};
}

inline void VxmProgramQueue::install_image(const std::vector<std::uint32_t>& words) {
  if (active_) throw std::logic_error("native VXM program busy");
  if (words.size() >= 3 && (words[2] & kVxmDictionary)) {
    dictionary_ = decode_vxm_dictionary(words);
    program_ = {};
    rows_ = words[1];
    prepared_ = true;
  } else {
    auto [p,rows] = decode_plain_vxm_image(words);
    install(std::move(p),rows);
  }
}
} // namespace ftlpu
