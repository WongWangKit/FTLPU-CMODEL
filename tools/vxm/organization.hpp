#pragma once
#include "ftlpu/vxm/slice.hpp"
#include <bit>
#include <map>
#include <string>
#include <tuple>

namespace study {
using namespace ftlpu;
using namespace ftlpu::rtl;
using std::string;
using std::vector;
using Word = std::uint32_t;
inline Word bits(float v) { return std::bit_cast<Word>(v); }
inline void check(bool ok, const string &message) {
  if (!ok)
    throw std::logic_error(message);
}

enum class Arch { Native, A, B, A4, B4, Broadcast };
inline constexpr const char *architectures[] = {"native", "A",  "B",
                                                "A4",     "B4", "B+"};
inline constexpr bool broadcast(Arch a) { return a == Arch::Broadcast; }
// B+ repeats one local configuration across four independent 4-column
// regions. Native and the comparison baselines retain their mirrored halves.
inline constexpr unsigned kBroadcastMaxLength = 4;
inline constexpr unsigned min_chain_length(Arch a) {
  return broadcast(a) ? 1u : 2u;
}
inline constexpr unsigned max_chain_length(Arch a) {
  return broadcast(a) ? kBroadcastMaxLength : 8u;
}
inline constexpr bool valid_chain_length(Arch a, unsigned length) {
  return std::has_single_bit(length) && length >= min_chain_length(a) &&
         length <= max_chain_length(a);
}
inline bool separate(Arch a) {
  return broadcast(a) || a == Arch::B || a == Arch::B4;
}
inline unsigned positions(Arch a) { return separate(a) ? 24u : 16u; }
inline bool shared(Arch a) { return a == Arch::A4 || a == Arch::B4; }
enum class Goal { Slots, Time };
enum Kind { Pass, Add, Sub, Mul, Neg, Max, Exp, Inv, Rsqrt, Log };
inline constexpr const char *names[] = {"BYP", "ADD", "SUB", "MUL",   "NEG",
                                        "MAX", "EXP", "RCP", "RSQRT", "LOG"};
struct Op {
  Kind kind;
  // Tensor name, "#" immediate, "@" accumulator, or empty for unary.
  string arg{};
  Word imm{};
  bool special() const { return kind >= Exp; }
  bool tensor() const {
    return !arg.empty() && arg != "@" && arg != "#" && arg != "=";
  }
  VxmOperation opcode() const {
    if (kind == Inv)
      return VxmOperation::Special0;
    if (kind == Rsqrt)
      return VxmOperation::Special1;
    if (kind == Log)
      return VxmOperation::Log;
    return VxmOperation(kind);
  }
  unsigned latency() const { return vxm_operation_cycles(opcode()); }
};
inline Op scalar(Kind k, float n) { return {k, "#", bits(n)}; }
struct Path {
  string out, x;
  vector<Op> ops;
  bool bf16 = false;
  // Format of any temporary the mapper spills between resident commands.
  // This is distinct from the chain's internal FP32 arithmetic.
  bool spill_bf16 = false;
};
struct Tensor {
  vector<Word> data; // widened FP32 bits, one representative lane per vector
  bool bf16 = false;
  Word at(unsigned i, unsigned n) const {
    check(n >= data.size() && n % data.size() == 0, "invalid row broadcast");
    return data.at(i / (n / data.size()));
  }
};
using Values = std::map<string, Tensor>;
struct Stage {
  Op op;
  unsigned
      column; // For an inserted B stage, the odd column identifies its pair.
  bool inserted = false;
  string unit() const {
    return inserted ? "S" + std::to_string(column / 2)
                    : "C" + std::to_string(column);
  }
  unsigned slot(unsigned head) const {
    return inserted ? 16 + (head + column) / 2 : head + column;
  }
};
struct Frame {
  Arch arch = Arch::Native;
  unsigned length{}, begin{}, end{}, items{}, rows{}, copies = 1;
  string lhs, rhs, extra;
  // First command accepts the original four-cycle setup. A pending decoded
  // command may launch after the preceding SLs and output ports have drained.
  unsigned startup = 4;
  // Both basic ALUs own their FP32 feedback. Only the SFU is shared.
  bool l1_with_sfu() const {
    return length == 1 && std::ranges::any_of(stages, [](const Stage &s) {
             return s.inserted;
           });
  }
  bool sfu_only() const {
    return length == 1 && stages.size() == 1 && stages[0].inserted;
  }
  unsigned read_start() const { return startup; }
  bool lb{}, rb{}, ob{}, reduce{};
  vector<Stage> stages;
  vector<unsigned> heads;
  unsigned count{}, waves{}, ii{}, input{}, output{}, cycles{};
  // With one LUT copy per four columns, two SFUs using the same bank
  // may only share it if their issue edges do not overlap.
  bool ports_fit() const {
    struct Read {
      unsigned first, end;
    };
    std::map<unsigned, Read> bank;
    unsigned offset = 0, span = (count - 1) * ii;
    for (auto &s : stages) {
      if (s.op.arg == "@") {
        offset += span;
        span = 0;
      }
      if (s.op.special()) {
        auto [it, inserted] = bank.emplace((s.column / 4) * 4 + s.op.kind - Exp,
                                           Read{offset, offset + span});
        if (!inserted && offset <= it->second.end &&
            (offset - it->second.first) % ii == 0)
          return false;
      }
      offset += s.op.latency() + 1;
    }
    return true;
  }
  unsigned result_stream(unsigned h) const {
    return vxmFirstOutputStream(vxmOutputBlock(h + length - 1));
  }
  unsigned jobs() const { return reduce ? rows : items; }
  unsigned index(unsigned w, unsigned h, unsigned i) const {
    unsigned job = w * heads.size() + h;
    return reduce ? job * count + i : i * heads.size() + h;
  }
  unsigned ready() const {
    unsigned t = read_start() + input;
    for (auto &s : stages)
      t += s.op.latency() + 1;
    return t - 1;
  }
  // A frame owns one aligned chain length and one repeat counter across both
  // mirrors.
  void schedule() {
    check(valid_chain_length(arch, length), "unsupported chain length");
    // Every basic / multifunction column is traversed once. Only B can
    // have additional stages, at most one independent SFU per pair.
    unsigned occupied = 0;
    for (const auto &s : stages) {
      check(s.column < length &&
                (!s.op.special() || (s.column & 1) || l1_with_sfu()) &&
                s.inserted == (separate(arch) && s.op.special()),
            "operation assigned to the wrong physical unit");
      const unsigned bit = 1u << s.slot(0);
      check(!(occupied & bit), "physical unit reused within one chain");
      occupied |= bit;
    }
    check(sfu_only() || (occupied & 0xffffu) == (1u << length) - 1,
          "chain skipped a physical column");
    input = lb && rb ? 1 : 2;
    output = ob ? 1 : 2;
    ii = reduce ? input : std::max(input, output);
    const unsigned width = heads.size();
    count = reduce ? items / rows : (items + width - 1) / width;
    waves = reduce ? (rows + width - 1) / width : 1;
    check(count && count <= kVxmResidentMaxCount,
          "repeat count outside resident field");
    cycles =
        waves * (ready() + (count - 1) * ii + output + VxmSlice::kTileCount);
  }
};
struct Stats {
  long long cycles{}, rounds{}, commands{}, basic{}, special{}, bypass{}, pad{},
      masked{}, gaps{}, post_idle{}, disabled{}, sr_words{};
  long long useful() const { return basic + special; }
  auto score(Goal g) const {
    // Break equal slot/bypass costs by avoiding extra full-tensor SR passes.
    return g == Goal::Slots ? std::tuple(rounds, bypass, sr_words, cycles)
                            : std::tuple(cycles, rounds, bypass, sr_words);
  }
  void add(const Frame &f) {
    const long long waves = 1LL * f.copies * f.waves;
    cycles += 1LL * f.copies * f.cycles;
    commands += waves;
    const long long repeats = f.count * waves, n = f.heads.size();
    rounds += repeats;
    const unsigned width = positions(f.arch);
    // L1 shares a single SFU across the pair. Count each physical slot once.
    const unsigned chain = f.length == 1
                               ? (f.l1_with_sfu() ? (f.sfu_only() ? 1 : 2) : 1)
                           : separate(f.arch) ? f.length * 3 / 2
                                              : f.length;
    const long long spare_sfu = f.length == 1 && !f.l1_with_sfu() ? 8 : 0;
    masked += (width - n * chain - spare_sfu) * repeats;
    disabled += spare_sfu * repeats;
    gaps += width * (f.count - 1) * (f.ii - 1) * waves;
    const bool imm_head = f.stages.front().op.arg == "#" && f.rhs.empty();
    sr_words +=
        n * (repeats * ((f.lb ? 1 : 2) +
                        ((imm_head || (broadcast(f.arch) && f.rhs.empty()))
                             ? 0
                             : (f.rb ? 1 : 2)) +
                        !f.extra.empty()) +
             (f.reduce ? waves : repeats) * f.output);
    bool post = false;
    unsigned ns = 0;
    for (auto &s : f.stages) {
      long long live = 1LL * f.copies * (post ? f.rows : f.items);
      long long issued = n * (post ? waves : repeats);
      if (post)
        post_idle += n * (repeats - waves);
      pad += issued - live;
      if (s.op.kind == Pass)
        bypass += live;
      else if (s.op.special()) {
        special += live;
        ++ns;
      } else
        basic += live;
      post |= s.op.arg == "@";
    }
    disabled += (chain - f.stages.size()) * n * repeats;
    check(ns <= (f.length + 1) / 2 &&
              useful() + bypass + pad + post_idle + masked + disabled ==
                  rounds * width,
          "slot accounting");
  }
};
struct Plan {
  vector<Frame> frames;
  Stats stats;
};

// In A an odd ALU selects either basic or special arithmetic. Only B has
// an optional, independent SFU before, between or after the two basic ALUs.
class Placement {
  Arch arch;
  const Path &path;
  bool single_run, tiled;
  Frame f;
  std::optional<Frame> best;
  void accept() {
    // Native forwards the selected RHS (immediate OR SR). A and B keep
    // the second fixed SR pair in the sideband before the immediate mux.
    if (arch == Arch::Native && f.stages.front().op.arg == "#" &&
        !f.rhs.empty())
      return;
    auto &first = f.stages.front().op;
    if (!broadcast(arch) && first.tensor() && first.arg == f.lhs &&
        !f.rhs.empty())
      return;
    if (broadcast(arch) && !f.extra.empty()) {
      for (const auto &s : f.stages)
        if (s.op.arg == f.extra && !(s.column & 1))
          return;
    }
    f.heads.clear();
    const bool single_bank = shared(arch) && f.length == 2 &&
                             std::ranges::any_of(f.stages, [](const Stage &s) {
                               return s.op.special();
                             });
    for (unsigned h = 0; h < 8; h += f.length) {
      if (f.l1_with_sfu() && !(h & 1))
        continue;
      if (single_bank && h % 4)
        continue;
      bool valid = true;
      if (arch == Arch::Native)
        for (auto &s : f.stages)
          if (s.op.special() &&
              (((h + s.column) % 4 == 1) != (s.op.kind == Exp)))
            valid = false;
      if (valid) {
        f.heads.push_back(h);
        f.heads.push_back(h + 8);
      }
    }
    if (f.heads.empty())
      return;
    // Mask unneeded pairs, never just one half of a mirrored pair.
    f.heads.resize(std::min<size_t>(f.heads.size(), 2 * ((f.jobs() + 1) / 2)));
    // In a resident pass all independent reductions must fit concurrently.
    // Skip illegal placements so the planner can try a shorter chain or cut.
    if (single_run && f.reduce && f.rows > f.heads.size())
      return;
    const unsigned launches =
        f.reduce ? f.items / f.rows
                 : (f.items + f.heads.size() - 1) / f.heads.size();
    if (launches > kVxmResidentMaxCount)
      return;
    f.schedule();
    if (shared(arch) && !f.ports_fit())
      return;
    if (!best || f.cycles < best->cycles)
      best = f;
    else if (f.cycles == best->cycles && f.reduce) {
      Stats a, b;
      a.add(f);
      b.add(*best);
      if (a.bypass < b.bypass)
        best = f;
    }
  }
  void search(unsigned col, unsigned i, bool used = false) {
    if (col == f.length) {
      if (i == f.end)
        accept();
      return;
    }
    bool next = i < f.end;
    if (separate(arch) && !used && next && path.ops[i].special()) {
      f.stages.push_back({path.ops[i], col | 1u, true});
      search(col, i + 1, true);
      f.stages.pop_back();
    }
    auto advance = [&](Op op, unsigned j) {
      f.stages.push_back({op, col});
      // The SFU can also follow the second basic, before crossing the pair
      // boundary.
      if (separate(arch) && (col & 1) && !used && j < f.end &&
          path.ops[j].special()) {
        f.stages.push_back({path.ops[j], col, true});
        search(col + 1, j + 1, false);
        f.stages.pop_back();
      }
      search(col + 1, j, (col & 1) ? false : used);
      f.stages.pop_back();
    };
    if (next) {
      const auto &op = path.ops[i];
      if ((!op.special() || (!separate(arch) && (col & 1))) &&
          (op.arg != "@" || broadcast(arch) || (col & 1)))
        advance(op, i + 1);
    }
    advance({Pass}, i);
  }

public:
  Placement(Arch a, const Path &p, bool resident = false, bool large = false)
      : arch(a), path(p), single_run(resident), tiled(large) {}
  std::optional<Frame> find(const Values &v, unsigned rows, unsigned start,
                            unsigned end, unsigned len) {
    if (!valid_chain_length(arch, len))
      return {};
    f = {};
    f.arch = arch;
    best.reset();
    f.length = len;
    f.begin = start;
    f.end = end;
    f.lhs = start ? "$" : path.x;
    f.lb = start ? path.spill_bf16 : v.at(path.x).bf16;
    f.ob = end == path.ops.size() ? path.bf16 : path.spill_bf16;
    f.rows = rows;
    f.items = v.at(path.x).data.size();
    unsigned basic = 0, sfu = 0;
    for (unsigned i = 0; i < end; ++i) {
      auto &op = path.ops[i];
      if (i < start) {
        if (op.arg == "@")
          f.items = rows;
        continue;
      }
      if (op.special())
        ++sfu;
      else
        ++basic;
      if (op.arg == "@") {
        if (op.kind != Add && op.kind != Max)
          return {};
        f.reduce = true;
      }
      if (op.arg == "=" && !broadcast(arch))
        return {};
      if (!op.tensor() || op.arg == f.lhs)
        continue;
      if (!f.rhs.empty() && f.rhs != op.arg) {
        if (!broadcast(arch) || len == 1 ||
            (!f.extra.empty() && op.arg != f.extra))
          return {};
        f.extra = op.arg;
      } else
        f.rhs = op.arg;
    }
    if ((len == 1 && basic == 0 && !sfu) ||
        sfu > (len == 1 ? 1 : len / 2) || basic > len ||
        (!separate(arch) && basic + sfu > len))
      return {};
    // Search the wiring on one row per head. The full size is costed
    // separately for every candidate, including the final partial command.
    if (tiled && !f.reduce)
      f.items = rows;
    f.rb = f.rhs.empty() ? f.lb : v.at(f.rhs).bf16;
    if (len == 1) {
      for (unsigned i = start; i < end; ++i)
        f.stages.push_back({path.ops[i], 0, path.ops[i].special()});
      accept();
    } else
      search(0, start);
    return best;
  }
};
inline Plan plan(Arch arch, Goal goal, const Path &path, const Values &values,
                 unsigned rows, bool single_run = false, unsigned full_rows = 0,
                 bool fixed_boundaries = false) {
  vector<std::optional<Plan>> dp(path.ops.size() + 1);
  dp[0] = Plan{};
  Placement search(arch, path, single_run, full_rows != 0);
  for (unsigned end = 1; end < dp.size(); ++end)
    for (unsigned start = 0; start < end; ++start)
      if (dp[start] &&
          (!fixed_boundaries || (start == 0 && end == path.ops.size())))
        for (unsigned len = min_chain_length(arch); len <= max_chain_length(arch);
             len *= 2)
          if (auto f = search.find(values, rows, start, end, len)) {
            Plan candidate = *dp[start];
            auto append = [&](const Frame &frame) {
              candidate.stats.add(frame);
              candidate.frames.push_back(frame);
            };
            if (!full_rows) {
              append(*f);
            } else {
              // A reduction keeps one row per chain until its final sum.
              // Pointwise stages may stream across row boundaries.
              const bool reduced = std::any_of(path.ops.begin(), path.ops.begin() + start,
                  [](const Op &op) { return op.arg == "@"; });
              const unsigned span = reduced ? 1 : values.at(path.x).data.size() / rows;
              const unsigned jobs = f->reduce ? full_rows : full_rows * span;
              const unsigned capacity = f->heads.size() *
                  (f->reduce ? 1 : kVxmResidentMaxCount);
              bool legal = true;
              auto tile = [&](unsigned count, unsigned copies) {
                if (!copies) return;
                Frame chunk = *f;
                chunk.copies = copies;
                chunk.rows = count;
                chunk.items = count * (f->reduce ? span : 1);
                chunk.heads.resize(std::min<size_t>(chunk.heads.size(),
                                                    2 * ((count + 1) / 2)));
                chunk.schedule();
                if (shared(arch) && !chunk.ports_fit()) legal = false;
                append(chunk);
              };
              tile(capacity, jobs / capacity);
              tile(jobs % capacity, jobs % capacity != 0);
              if (!legal) continue;
            }
            if (!dp[end] || candidate.stats.score(goal) < dp[end]->stats.score(goal))
              dp[end] = std::move(candidate);
          }
  check(dp.back().has_value(), "unmappable path " + path.out);
  return *dp.back();
}
} // namespace study
