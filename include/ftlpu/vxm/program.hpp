#pragma once
#include "ftlpu/vxm/program_limits.hpp"
#include "ftlpu/vxm/resident_controller.hpp"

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
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  std::optional<VxmColumnProgram> columns{};
#endif
};
inline void validate_vxm_command(const VxmCommand &c) {
  const auto &r = c.resident;
  const auto &g = r.config.global;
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
  for (std::size_t i = 0; i < p.runs.size(); ++i) {
    auto c = p.runs[i].command;
    if (p.runs[i].per_token) {
      if (c.resident.count > kVxmResidentMaxCount / rows)
        throw std::invalid_argument("native VXM task repeat overflow");
      c.resident.count *= rows;
    }
    validate_vxm_command(c);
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
class VxmProgramQueue {
public:
  void reset() { *this = {}; }
  bool done() const { return !active_; }
  bool has_column_program() const {
    for (const auto &run : program_.runs)
      if (uses_columns(run.command)) return true;
    return false;
  }
  void install(VxmProgram p, std::uint32_t rows = 1) {
    if (active_)
      throw std::logic_error("native VXM program busy");
    validate_vxm_program(p, rows);
    program_ = std::move(p);
    rows_ = rows;
    prepared_ = true;
  }
  void launch() {
    if (!prepared_ || active_)
      throw std::logic_error("native VXM program not prepared");
    prepared_ = false;
    active_ = true;
    cycle_ = index_ = 0;
  }
  std::optional<VxmCommand> tick(bool ready) {
    if (!active_)
      return {};
    std::optional<VxmCommand> command;
    if (cycle_ == program_.runs[index_].start) {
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
  VxmProgram program_;
  std::uint64_t cycle_{};
  std::size_t index_{};
  std::uint32_t rows_{1};
  bool active_{}, prepared_{};
};
inline std::vector<std::uint32_t>
encode_vxm_program_image(const VxmProgram &p, std::uint32_t rows = 1) {
  validate_vxm_program(p, rows);
  std::vector<std::uint32_t> w{0x3158564eu, rows, std::uint32_t(p.runs.size())};
  for (const auto &run : p.runs) {
    const auto &c = run.command;
    const auto &r = c.resident;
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
decode_vxm_program_image(const std::vector<std::uint32_t> &w) {
  std::size_t at = 0;
  auto get = [&](std::uint32_t max = UINT32_MAX) {
    if (at == w.size() || w[at] > max)
      throw std::invalid_argument("native VXM image field/truncation");
    return w[at++];
  };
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
} // namespace ftlpu
