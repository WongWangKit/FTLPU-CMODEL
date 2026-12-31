#pragma once
#include "organization.hpp"
#include <optional>

// The architecture study has its own command format. NVX1 and the RTL oracle
// keep their original semantics. The two halves of the SR fabric are identified
// by source hemisphere, independently of the direction of propagation.
namespace study {
enum class Source : unsigned {
  None,
  StreamA,
  Previous,
  Original,
  Auxiliary,
  Immediate,
  Accumulator,
  Extra
};
enum class Route : unsigned { West, East, CrossWest, CrossEast };
inline Route h3_route(const Frame &f) {
  // Two independent binary lanes in L1 use one hemisphere each. In
  // a longer chain mirror halves consume matching West/East operands.
  return f.length == 1 ? Route::West : Route::CrossWest;
}
struct BroadcastCommand {
  struct Global {
    unsigned length{}, count{}, interval{}, heads{};
    Route input = Route::CrossWest;
    bool swap_output = false;
    bool lhs_bf16{}, rhs_bf16{}, out_bf16{};
  } g;
  struct Local {
    Kind op{};
    Source a{}, b{};
    Word imm{};
  };
  struct Sfu {
    Kind op{};
    unsigned position{};
  }; // 0 disabled, 1 before, 2 between, 3 after
  static constexpr unsigned kSfuSelectors = kBroadcastMaxLength / 2;
  std::array<Local, kBroadcastMaxLength> q{};
  std::array<Sfu, kSfuSelectors> sf{};
  bool direct_sfu = false;
  struct Ports {
    unsigned a, b, z, out;
  };
  Ports ports(unsigned h) const {
    check(h < 16 && (g.heads & (1u << h)) && h % g.length == 0,
          "invalid broadcast chain head");
    const unsigned base = 4 * (h / 2);
    const bool reverse = g.input == Route::East || g.input == Route::CrossEast;
    const bool l1 = g.length == 1;
    const bool east = reverse ^ (l1 && (h & 1));
    const bool opposite =
        g.input == Route::CrossEast || g.input == Route::CrossWest;
    const bool eastB = east ^ opposite;
    // L1 pairs use opposite output hemispheres, including simultaneous C0/C1.
    const bool outEast = g.swap_output ^ (l1 ? (h & 1) : (h >= 8));
    return {base + 32u * east, base + 2 + 32u * eastB, base + 32u * !east,
            2 * ((h + g.length - 1) / 2) + 32u * outEast};
  }
  static Source source(const Frame &f, const Stage &s) {
    const auto &a = s.op.arg;
    if (a.empty())
      return Source::None;
    if (a == "@")
      return Source::Accumulator;
    if (a == "#")
      return Source::Immediate;
    if (a == "=")
      return Source::Previous;
    if (a == f.lhs)
      return Source::Original;
    if (a == f.rhs)
      return Source::Auxiliary;
    check(a == f.extra && (s.column & 1), "invalid external operand");
    return Source::Extra;
  }
  // Global header followed by exactly L local words and ceil(L/2) SFU
  // selectors. Only immediate-bearing words have a scalar payload.
  static vector<Word> encode(const Frame &f, Route mode, bool swap) {
    check(broadcast(f.arch) && valid_chain_length(f.arch, f.length) &&
              f.count && f.count <= kVxmResidentMaxCount && f.ii && f.ii <= 255,
          "unencodable broadcast shape");
    unsigned mask = 0;
    for (auto h : f.heads) {
      check(h < 16 && h % f.length == 0 && !(mask & (1u << h)),
            "duplicate or invalid chain head");
      mask |= 1u << h;
    }
    vector<Word> image{Word(std::countr_zero(f.length)) | (f.count << 2) |
                           (f.ii << 12) | (Word(mode) << 20) |
                           (Word(swap) << 22) | (Word(f.lb) << 23) |
                           (Word(f.rb) << 24) | (Word(f.ob) << 25) |
                           (Word(f.sfu_only()) << 26),
                       mask};
    std::array<Word, kSfuSelectors> special{};
    std::array<Word, kBroadcastMaxLength> local{}, imm{};
    unsigned q = 0;
    for (const auto &s : f.stages) {
      check(s.column < f.length, "stage outside broadcast chain");
      if (s.inserted) {
        const unsigned group = s.column / 2;
        const unsigned pos = f.length == 1 ? (q ? 3 : 1) : q - 2 * group + 1;
        check(!special.at(group) && pos <= 3 && pos, "SFU placement collision");
        special[group] = (Word(s.op.kind) << 2) | pos;
      } else {
        check(s.column == q, "unwired basic column");
        local.at(q) = Word(s.op.kind) |
                      (Word(q ? Source::Previous : Source::StreamA) << 4) |
                      (Word(source(f, s)) << 8);
        imm[q++] = s.op.imm;
      }
    }
    check(q == f.length || f.sfu_only(), "incomplete Q configuration");
    for (unsigned i = 0; i < f.length; ++i) {
      image.push_back(local[i]);
      if ((local[i] >> 8) == Word(Source::Immediate))
        image.push_back(imm[i]);
    }
    image.insert(image.end(), special.begin(),
                 special.begin() + (f.length + 1) / 2);
    return image;
  }
  explicit BroadcastCommand(const vector<Word> &words) {
    unsigned cursor = 0;
    auto pop = [&] { return words.at(cursor++); };
    const Word w = pop();
    // Keep the original two-bit field. Reject reserved 11 before reading
    // any payload or indexing the reduced local configuration arrays.
    const unsigned length = 1u << (w & 3);
    check(valid_chain_length(Arch::Broadcast, length),
          "unsupported broadcast chain length");
    g = {length,               (w >> 2) & 1023,
         (w >> 12) & 255,      pop(),
         Route((w >> 20) & 3), bool((w >> 22) & 1),
         bool((w >> 23) & 1),  bool((w >> 24) & 1),
         bool((w >> 25) & 1)};
    direct_sfu = (w >> 26) & 1;
    check(g.heads && g.heads <= 65535 && g.count && g.interval && !(w >> 27),
          "invalid broadcast header");
    for (unsigned i = 0; i < g.length; ++i) {
      const Word v = pop();
      auto &d = q[i];
      d = {Kind(v & 15), Source((v >> 4) & 15), Source(v >> 8), 0};
      check(d.op <= Max && d.b <= Source::Extra &&
                (direct_sfu || d.a == (i ? Source::Previous : Source::StreamA)),
            "invalid local configuration");
      if (d.b == Source::Accumulator) {
        check(!direct_sfu && (d.op == Add || d.op == Max),
              "only SUM and MAX can select local feedback");
        check(g.count == 1 ||
                  g.interval >= vxm_operation_cycles(Op{d.op}.opcode()),
              "feedback is not ready for the next input");
      }
      if (d.b == Source::Immediate)
        d.imm = pop();
    }
    for (unsigned i = 0; i < (g.length + 1) / 2; ++i) {
      const Word v = pop();
      sf[i] = {Kind(v >> 2), v & 3};
      check(!v || ((v >> 2) >= Exp && (v >> 2) <= Log && (v & 3) &&
                   (g.length != 1 || (v & 3) != 2)),
            "invalid SFU word");
    }
    check(cursor == words.size() &&
              (!direct_sfu || (g.length == 1 && sf[0].position == 1)),
          "invalid command size or SFU path");
    unsigned claimed = 0, outputs = 0;
    for (unsigned h = 0; h < 16; ++h)
      if (g.heads & (1u << h)) {
        auto p = ports(h);
        unsigned bit = 1u << (p.out / 2);
        check(!(outputs & bit), "output group conflict");
        outputs |= bit;
        for (unsigned i = 0; i < g.length; ++i) {
          if (q[i].b == Source::Extra)
            check((i & 1) && g.length >= 2, "third input requires odd column");
          if ((i & 1) || !sf[i / 2].position)
            continue;
          unsigned s = 1u << ((h + i) / 2);
          check(!(claimed & s), "shared SFU requested twice");
          claimed |= s;
        }
      }
  }
  // Expand the shared words in dataflow order. An inserted S consumes the
  // preselected input or the preceding result, never a separate SR read.
  vector<Stage> expand(const Frame &f, unsigned h) const {
    vector<Stage> path;
    auto insert = [&](unsigned i, unsigned position) {
      const auto &s = sf[i / 2];
      if (s.position == position)
        path.push_back({{s.op}, g.length == 1 ? 0u : (i | 1u), true});
    };
    for (unsigned i = 0; i < g.length; ++i) {
      unsigned index = (h + i) % g.length;
      if (!(i & 1))
        insert(i, 1);
      if (i & 1)
        insert(i, 2);
      const auto &d = q[index];
      string b;
      switch (d.b) {
      case Source::Immediate:
        b = "#";
        break;
      case Source::Accumulator:
        b = "@";
        break;
      case Source::Previous:
        b = "=";
        break;
      case Source::Original:
        b = f.lhs;
        break;
      case Source::Auxiliary:
        b = f.rhs;
        break;
      case Source::Extra:
        b = f.extra;
        break;
      case Source::None:
        break;
      default:
        check(false, "invalid B selection");
      }
      if (!direct_sfu)
        path.push_back({{d.op, b, d.imm}, i});
      if ((i & 1) || g.length == 1)
        insert(i, 3);
    }
    return path;
  }
};

// One in-order command stream. Decode is allowed to run ahead by one
// configuration. Dispatch is atomic at SL0 and waits for the last SL's
// output, even when the next command would use a different set of heads.
class BroadcastQueue {
  using Time = long long;
  std::optional<BroadcastCommand> active, pending;
  Time fetch = 0, ready = 0, launch = -1, drained = 0;

public:
  struct Event {
    Time fetch, ready, launch, end; // exclusive end of the first copy
  };
  Time end() const { return drained; }
  Time available() const { return launch + 1; }
  bool enqueue(const BroadcastCommand &command, Time t) {
    if (pending || t < available())
      return false;
    pending = command;
    fetch = t;
    ready = t + 3; // receive, load, prepare
    return true;
  }
  bool can_launch(Time t) const {
    return pending && t >= ready && t >= drained;
  }
  Event dispatch(Frame &f) {
    check(pending.has_value(), "empty configuration queue");
    launch = std::max(ready, drained);
    check(can_launch(launch) && f.waves == 1, "invalid broadcast dispatch");
    active = std::move(pending);
    pending.reset();
    const auto &g = active->g;
    check(g.length == f.length && g.count == f.count && g.interval == f.ii,
          "queued configuration does not match command");
    // Reads start one cycle after EXEC. The last write takes f.output
    // beats and propagates to the last superlane before the next EXEC.
    const Time last_read = launch + 1 + (g.count - 1) * g.interval;
    const Time last_write = last_read + f.ready() - f.read_start();
    const auto next = last_write + f.output + VxmSlice::kTileCount;
    const auto setup = unsigned(launch - drained + 1);
    if (f.startup != setup) {
      f.startup = setup;
      f.schedule();
    }
    check(next == drained + f.cycles, "queue and ALU trace disagree");
    drained = next;
    return {fetch, ready, launch, drained};
  }
  Event schedule(Frame &f) {
    const BroadcastCommand command(
        BroadcastCommand::encode(f, h3_route(f), false));
    check(f.copies > 0, "empty broadcast run");
    Event first{};
    for (unsigned i = 0; i < f.copies; ++i) {
      check(enqueue(command, available()), "configuration queue full");
      const auto event = dispatch(f);
      if (!i)
        first = event;
      else
        check(event.end == first.end + Time(i) * f.cycles,
              "different startup timings in a compressed trace");
    }
    return first;
  }
};
} // namespace study
