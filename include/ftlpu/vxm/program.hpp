#pragma once
#include <algorithm>
#include <map>
#include "ftlpu/vxm/program_limits.hpp"
#include "ftlpu/vxm/resident_controller.hpp"
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
#include "ftlpu/vxm/group_program.hpp"
#endif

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
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  std::optional<VxmGroupProgram> groups{};
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  std::optional<VxmColumnProgram> columns{};
#endif
};
inline void validate_vxm_command(const VxmCommand &c) {
  const auto &r = c.resident;
  const auto &g = r.config.global;
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  if (c.groups) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (c.columns) throw std::invalid_argument("mixed NVX2/NVX3 configuration");
#endif
    if (c.phase || r.accumulate || !r.output || r.output_each || g.encode())
      throw std::invalid_argument("NVX3 mixed legacy controls");
    for (unsigned q = 0; q < 8; ++q)
      if (r.config.active[q] || r.config.words[q] || c.immediate[q])
        throw std::invalid_argument("NVX3 mixed legacy columns");
    validate_vxm_groups(*c.groups, r.count, r.interval);
    return;
  }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  if (c.columns) {
    if (c.phase || r.accumulate || !r.output || !r.output_each || g.encode())
      throw std::invalid_argument("NVX2 mixed legacy control fields");
    for (unsigned q = 0; q < 8; ++q)
      if (r.config.active[q] || r.config.words[q] || c.immediate[q])
        throw std::invalid_argument("NVX2 mixed legacy columns");
    validate_vxm_columns(*c.columns, r.count, r.interval);
    return;
  }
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
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  std::size_t words = 0;
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  std::size_t group_words = 3;
  WaveTable templates;
#endif
  for (std::size_t i = 0; i < p.runs.size(); ++i) {
    auto c = p.runs[i].command;
    if (p.runs[i].per_token) {
      if (c.resident.count > kVxmResidentMaxCount / rows)
        throw std::invalid_argument("native VXM task repeat overflow");
      c.resident.count *= rows;
    }
    validate_vxm_command(c);
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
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
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    words += c.columns ? vxm_column_record_words(*c.columns) : 25;
    if (words > 25 * kVxmProgramMaxRuns)
      throw std::invalid_argument("NVX2 physical program capacity");
    if (c.columns) {
      const std::uint64_t last = std::uint64_t(p.runs[i].start) +
          vxm_column_last_result(*c.columns, c.resident.count, c.resident.interval) +
          hw::kTileRows - 1;
      if (last > UINT32_MAX ||
          (i+1 < p.runs.size() && p.runs[i+1].start < last+2))
        throw std::invalid_argument("NVX2 command has not drained");
    }
#endif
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
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (!program_.runs.empty()) {
      for (const auto &run : program_.runs)
        if (!run.command.groups || !run.command.groups->wave) return false;
      return true;
    }
#endif
    return false;
  }
  bool has_column_program() const {
    for (const auto &run : program_.runs)
      if (uses_columns(run.command)) return true;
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
        // resident configuration on the same edge as a plain NVX1 command.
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
  template <class Command>
  static bool uses_columns(const Command &cmd) {
    if constexpr (requires { cmd.columns; }) return cmd.columns.has_value();
    return false;
  }
  VxmDictionary dictionary_;
  std::uint32_t outer_{};
  VxmProgram program_;
  std::uint64_t cycle_{}, wake_{};
  std::size_t index_{};
  std::uint32_t rows_{1};
  bool active_{}, prepared_{};
};
inline std::vector<std::uint32_t>
encode_plain_vxm_image(const VxmProgram &p, std::uint32_t rows = 1) {
  validate_vxm_program(p, rows);
  std::vector<std::uint32_t> w{0x3158564eu, rows, std::uint32_t(p.runs.size())};
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  WaveTable templates;
#endif
  for (const auto &run : p.runs) {
    const auto &c = run.command;
    const auto &r = c.resident;
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    if (c.groups) {
      w[0] = kVxmGroupMagic;
      w.push_back(run.start);
      if (c.groups->wave)
        encode_wave(w,templates,*c.groups->wave,r.count,r.interval,run.per_token);
      else encode_vxm_groups(w, *c.groups, r.count, r.interval, run.per_token);
      continue;
    }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (c.columns) {
      w[0] = 0x3258564eu;
      w.insert(w.end(), {run.start, 2u | unsigned(run.per_token), r.count, r.interval});
      encode_vxm_columns(w, *c.columns);
      continue;
    }
#endif
    unsigned active = 0, immediate = 0;
    for (unsigned q = 0; q < 8; ++q) {
      active |= unsigned(r.config.active[q]) << q;
      immediate |= unsigned(c.immediate[q].has_value()) << q;
    }
    w.insert(w.end(),
             {run.start, unsigned(run.per_token), r.config.global.encode(),
              active, r.count, r.interval,
              unsigned(r.accumulate) | (unsigned(r.output) << 1) |
                  (unsigned(r.output_each) << 2), immediate});
    for (auto word : r.config.words)
      w.push_back(word);
    for (auto v : c.immediate)
      w.push_back(v.value_or(0));
    w.push_back(c.phase ? 16u | unsigned(c.phase->first) |
                              (unsigned(c.phase->last) << 1) |
                              (unsigned(c.phase->accumulate) << 2) |
                              (unsigned(c.phase->output) << 3)
                        : 0u);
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
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
  if (!w.empty() && w.front() == kVxmGroupMagic) {
    get();
    if (w.size()>hw::kIcuVxmImemDepth*hw::kIcuVxmInstructionBits/32)
      throw std::invalid_argument("NVX3 physical image capacity");
    std::vector<VxmWave> templates;
    const auto rows = get(32), n = get(kVxmProgramMaxRuns);
    VxmProgram p;
    for (unsigned i = 0; i < n; ++i) {
      auto &run = p.runs.emplace_back();
      run.start = get();
      auto &r = run.command.resident;
      run.command.groups = decode_vxm_groups(get, r.count, r.interval, run.per_token, &templates);
    }
    if (at != w.size()) throw std::invalid_argument("NVX3 image trailing words");
    validate_vxm_program(p, rows);
    return {p, rows};
  }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  const auto version = get();
  const bool extended = version == 0x3258564eu;
  bool has_columns = false;
  if (w.size() > 3 + 25 * kVxmProgramMaxRuns)
    throw std::invalid_argument("native VXM physical program capacity");
  if (!extended && version != 0x3158564eu)
#else
  if (get() != 0x3158564eu)
#endif
    throw std::invalid_argument("native VXM image version");
  const auto rows = get(32), count = get(kVxmProgramMaxRuns);
  VxmProgram p;
  for (unsigned n = 0; n < count; ++n) {
    VxmCommandRun run;
    auto &c = run.command;
    auto &r = c.resident;
    run.start = get();
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    const auto tag = get(extended ? 3 : 1);
    run.per_token = tag & 1;
    if (tag & 2) {
      has_columns = true;
      r.count = get(kVxmResidentMaxCount);
      r.interval = get(255);
      r.output_each = true;
      c.columns = decode_vxm_columns(get);
      p.runs.push_back(run);
      continue;
    }
#else
    run.per_token = get(1);
#endif
    r.config.global = rtl::VxmGlobalConfig::decode(get(32767));
    const auto active = get(255);
    r.count = get(kVxmResidentMaxCount);
    r.interval = get(255);
    const auto flags = get(7), immediate = get(255);
    r.accumulate = flags & 1;
    r.output = flags & 2;
    r.output_each = flags & 4;
    for (unsigned q = 0; q < 8; ++q) {
      r.config.active[q] = (active >> q) & 1;
      r.config.words[q] = get(255);
    }
    for (unsigned q = 0; q < 8; ++q) {
      auto v = get();
      if (immediate & (1u << q))
        c.immediate[q] = v;
      else if (v)
        throw std::invalid_argument("unbound VXM immediate payload");
    }
    const auto phase = get(31);
    if (phase & 16)
      c.phase = rtl::VxmTile::Phase{bool(phase & 1), bool(phase & 2),
                                    bool(phase & 4), bool(phase & 8)};
    else if (phase)
      throw std::invalid_argument("VXM phase flags");
    p.runs.push_back(run);
  }
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  if (extended != has_columns)
    throw std::invalid_argument("NVX2 image without column records");
#endif
  if (at != w.size())
    throw std::invalid_argument("native VXM image trailing words");
  validate_vxm_program(p, rows);
  return {p, rows};
}

inline std::vector<std::uint32_t>
encode_vxm_program_image(const VxmProgram& p, std::uint32_t rows = 1) {
  auto plain = encode_plain_vxm_image(p, rows);
  if (plain.front() != 0x3158564eu || p.runs.size() < 2) return plain;
  using Payload = std::array<std::uint32_t, 24>;
  std::map<Payload, std::uint32_t> ids;
  std::vector<std::uint32_t> image{plain[0], rows, plain[2] | kVxmDictionary, 0};
  std::vector<std::uint32_t> seq;
  for (std::size_t pos = 3; pos < plain.size(); pos += 25) {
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
  return image.size() < plain.size() ? image : plain;
}

inline VxmDictionary decode_vxm_dictionary(const std::vector<std::uint32_t>& w) {
  if (w.size() < 4 || w[0] != 0x3158564eu || !(w[2] & kVxmDictionary))
    throw std::invalid_argument("invalid VXM dictionary header");
  const auto n = w[2] & ~kVxmDictionary;
  const auto k = w[3];
  if (!k || k > n || n > kVxmProgramMaxRuns || w.size() < 4 + 24*k ||
      w.size() > 3 + 25*kVxmProgramMaxRuns)
    throw std::invalid_argument("invalid VXM dictionary geometry");
  // Reuse the native payload validator once per distinct template.
  std::vector<std::uint32_t> table{w[0], w[1], k};
  std::size_t at = 4;
  for (unsigned i = 0; i < k; ++i, at += 24) {
    table.push_back(i);
    table.insert(table.end(), w.begin()+at, w.begin()+at+24);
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
