#include "video_decode.hpp"
#include "broadcast.hpp"
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

namespace study {
void luts(VxmSlice &v) {
  for (unsigned i = 0; i < 64; ++i) {
    const double x = -0.5 + double(i) / 64, m = 1. + double(i) / 64;
    v.configure_native_lut(0, i, std::llround(std::exp(x) * (1ull << 25)),
                           0xb800, 0x2400);
    v.configure_native_lut(
        1, i,
        (std::uint64_t(std::llround(32768 / (m * m))) << 16) |
            std::uint64_t(std::llround(32768 / m)));
    const double n = 1. + double(i % 32) / 32, odd = i / 32 ? 2. : 1.;
    v.configure_native_lut(
        2, i,
        (std::uint64_t(
             std::llround(32768 / (2 * std::sqrt(odd) * n * std::sqrt(n))))
         << 16) |
            std::uint64_t(std::llround(32768 / std::sqrt(odd * n))));
    v.configure_native_lut(
        3, i,
        (std::uint64_t(std::llround(std::log(m) * (1ull << 28))) << 22) |
            std::uint64_t(std::llround((1ull << 21) / m)));
  }
}

constexpr Format F = Format::Fp32, BF = Format::Bf16;
Word init_acc(const Op &op) { return op.kind == Max ? 0xff800000u : 0u; }
Word packed(Word x, bool bf) { return bf ? fp::activation_bf16(x) : x; }
Word unpacked(Word x, bool bf) {
  return bf ? vxmath::convert(true, BF, F, x).bits : x;
}

// Scalar oracle: evaluate the unscheduled graph without physical slots or
// bypass.
Tensor reference(const Path &p, const Values &values, unsigned rows,
                 const LaneLuts &lut) {
  auto data = values.at(p.x).data;
  for (auto &op : p.ops) {
    const unsigned n = data.size(), k = n / rows;
    for (unsigned i = 0; i < n; ++i) {
      auto &x = data[i];
      bool fault = false;
      if (op.kind == Exp)
        x = VxmArithmetic::exp(F, x, lut[0], fault);
      else if (op.kind == Log)
        x = VxmArithmetic::log(F, x, lut[3], fault);
      else if (op.special())
        x = VxmArithmetic::reciprocal_or_rsqrt(
            op.kind == Rsqrt, F, x, lut[op.kind == Rsqrt ? 2 : 1], fault);
      else {
        Word rhs = op.arg == "=" ? x : op.arg == "@" ? (i % k ? data[i - 1] : init_acc(op))
                   : op.tensor() ? values.at(op.arg).at(i, n)
                                 : op.imm;
        x = vxmath::basic(op.opcode(), F, x, rhs);
      }
      check(!fault, "reference LUT fault");
    }
    if (op.arg == "@") {
      for (unsigned j = 0; j < rows; ++j)
        data[j] = data[(j + 1) * k - 1];
      data.resize(rows);
    }
  }
  if (p.bf16)
    for (auto &a : data)
      a = unpacked(packed(a, true), true);
  return {data, p.bf16};
}

struct Wave {
  using Input = std::array<std::uint8_t, 64>; // West and East
  using Output = std::map<unsigned, std::uint16_t>;
  vector<Input> inputs;
  vector<std::uint64_t> driven;
  vector<Output> outputs;
  // One representative lane. Each physical basic ALU has its own state,
  // even when all 16 columns execute the same broadcast Q0.
  std::array<Word, 16> accumulator{};
  vector<unsigned> issue, arithmetic, lut_reads;
  unsigned collisions = 0;
  explicit Wave(unsigned n)
      : inputs(n), driven(n), outputs(n), issue(n), arithmetic(n), lut_reads(n) {}
  void put(unsigned t, unsigned s, Word x, bool bf) {
    x = packed(x, bf);
    for (unsigned j = 0; j < (bf ? 2 : 4); ++j) {
      auto &mask = driven.at(t+j/2);
      const auto bit = 1ULL << (s+j%2);
      check(!(mask&bit), "SR input collision");
      mask |= bit;
      inputs.at(t + j / 2).at(s + j % 2) = x >> (8 * j);
    }
  }
  Word get(unsigned t, unsigned s, bool bf) const {
    Word x = 0;
    for (unsigned j = 0; j < (bf ? 2 : 4); ++j) {
      check(driven.at(t + j / 2) & (1ULL << (s + j % 2)),
            "read unconnected SR");
      x |= Word(inputs.at(t + j / 2).at(s + j % 2)) << (8 * j);
    }
    return unpacked(x, bf);
  }
};
struct Token {
  Word x, original, aux, extra;
  unsigned tag;
};

// A bit per physical column is ambiguous in B: the odd basic ALU and its
// independent SFU may both issue on the same edge. Record each stage at
// the ALU boundary. Compress only after checking every tag and edge.
struct IssueRun {
  unsigned first{}, tag{}, count{}, completed{};
  void issue(unsigned t, unsigned id, unsigned ii) {
    if (!count) {
      first = t;
      tag = id;
    }
    check(t == first + count * ii && id == tag + count,
          "non-uniform stage issue trace");
    ++count;
  }
  void result(unsigned t, unsigned id, unsigned ii, unsigned latency) {
    check(t + 1 == first + completed * ii + latency && id == tag + completed,
          "stage result trace disagrees with issue edge");
    ++completed;
  }
  bool operator==(const IssueRun &) const = default;
};
using Trace = vector<IssueRun>;

// One lane per physical chain. A token arrives two edges after the preceding
// ALU returns it (retire, then issue). All heads share one resident clock.
void simulate_chain(const Frame &f, unsigned head, Wave &wave,
                    const LaneLuts &lut, Trace &trace,
                    const BroadcastCommand *cmd) {
  const auto ports = cmd ? cmd->ports(head)
                         : BroadcastCommand::Ports{2 * head, 2 * head + 2, 0,
                                                   f.result_stream(head)};
  const auto path = cmd ? cmd->expand(f, head) : f.stages;
  check(path.size() == f.stages.size(), "decoded path length");
  for (unsigned i = 0; i < path.size(); ++i) {
    const auto &a = path[i], &b = f.stages[i];
    check(a.slot(head) == b.slot(head) && a.op.kind == b.op.kind &&
              a.op.arg == b.op.arg && a.op.imm == b.op.imm,
          "decoded path mismatch");
  }
  unsigned n = wave.inputs.size();
  vector<std::optional<Token>> in(n);
  for (unsigned i = 0; i < f.count; ++i) {
    unsigned t = f.read_start() + i * f.ii;
    Word x = wave.get(t, ports.a, f.lb);
    // Capture the fixed auxiliary stream independently of the head's
    // immediate. Native cannot forward an SR when the head selects imm.
    const auto &first = path.front().op;
    const Word aux = f.arch == Arch::Native && first.arg == "#" ? first.imm
                     : cmd && f.rhs.empty() ? x
                                            : wave.get(t, ports.b, f.rb);
    const Word z = f.extra.empty() ? 0 : wave.get(t, ports.z, true);
    in.at(t + f.input) = Token{x, x, aux, z, i};
  }
  bool post = false;
  for (unsigned j = 0; j < path.size(); ++j) {
    auto &s = path[j];
    auto &op = s.op;
    bool last = j + 1 == path.size();
    // The production arithmetic library uses 1/3 as function selectors.
    // This is one ALU per scheduled stage, including A's odd ALUs in
    // special mode. Its physical identity always comes from Stage::slot.
    VxmAlu alu(op.special() ? (op.kind == Exp ? 1 : 3) : head + s.column);
    std::deque<Token> side;
    vector<std::optional<Token>> next(n);
    const bool accumulate = op.arg == "@";
    const unsigned column = head + s.column;
    if (accumulate) {
      check(!s.inserted && (cmd || (column & 1)) &&
                (op.kind == Add || op.kind == Max),
            "invalid accumulator path");
      wave.accumulator.at(column) = init_acc(op);
    }
    IssueRun run;
    for (unsigned t = 0; t < n; ++t) {
      std::optional<VxmAlu::Request> req;
      if (in[t]) {
        Token a = *in[t];
        auto rhs = op.arg == "="                           ? a.x
                   : !f.extra.empty() && op.arg == f.extra ? a.extra
                   : accumulate                    ? wave.accumulator.at(column)
                   : op.arg == "#"                 ? op.imm
                   : (j || cmd) && op.arg == f.lhs ? a.original
                                                   : a.aux;
        req = VxmAlu::Request{op.opcode(), F, a.x, rhs, std::uint16_t(a.tag)};
        side.push_back(a);
        check(alu.ready() &&
                  side.size() <= hw::config::kVxmSpecialMetadataDepth,
              "pipeline capacity exceeded");
        const auto bit = 1u << s.slot(head);
        check(!(wave.issue[t] & bit), "multiple issues on one ALU");
        wave.issue[t] |= bit;
        if (op.kind != Pass)
          wave.arithmetic[t] |= bit;
        if (op.special()) {
          unsigned mask = 1u << (((head + s.column) / 4) * 4 + op.kind - Exp);
          if (wave.lut_reads[t] & mask)
            ++wave.collisions;
          wave.lut_reads[t] |= mask;
        }
        run.issue(t, a.tag, f.ii);
      }
      auto y = alu.tick(req, lut);
      if (!y)
        continue;
      check(!y->fault && !side.empty() && y->tag == side.front().tag,
            "wrong FIFO tag or LUT fault");
      run.result(t, y->tag, f.ii, op.latency());
      auto b = side.front();
      side.pop_front();
      b.x = y->bits;
      if (accumulate) {
        // Retain FP32 until the last element. Only the final result can
        // reach the following stage or the BF16 output converter.
        wave.accumulator.at(column) = b.x;
        if (b.tag + 1 < f.count)
          continue;
      }
      if (!last)
        next.at(t + 2) = b;
      else {
        check(t + 1 == f.ready() + b.tag * f.ii,
              "predicted tail edge disagrees with replay");
        Word raw = packed(b.x, f.ob);
        for (unsigned k = 0; k < f.output; ++k)
          check(wave.outputs.at(t + 1 + k)
                    .emplace(ports.out,
                             std::uint16_t(raw >> (16 * k)))
                    .second,
                "SR write collision");
      }
    }
    check(alu.idle() && side.empty() && run.completed == run.count &&
              run.count == (post ? 1 : f.count),
          "incomplete ALU drain");
    if (trace.size() == j)
      trace.push_back(run);
    else
      check(trace.at(j) == run, "chain or wave timing diverged");
    post |= op.arg == "@";
    in.swap(next);
  }
}

VxmCommand encode_native(const Frame &f) {
  VxmCommand cmd;
  auto &r = cmd.resident;
  auto &c = r.config;
  r.count = f.count;
  r.interval = f.ii;
  r.accumulate = f.reduce;
  r.output_each = !f.reduce;
  c.global.chain = f.length == 8 ? 2 : f.length == 4 ? 1 : 0;
  c.global.compute = F;
  c.global.lhs = f.lb ? BF : F;
  c.global.rhs = f.rb ? BF : F;
  c.global.lhs_bits = !f.lb;
  c.global.rhs_bits = !f.rb;
  c.global.bf16_output = f.ob;
  for (auto h : f.heads)
    for (auto &s : f.stages) {
      unsigned q = (h + s.column) % 8;
      auto &op = s.op;
      unsigned word = unsigned(op.opcode());
      if (op.kind == Log)
        word = 0x26;
      else if (op.arg == "#") {
        word |= !s.column ? 32 : (q & 1) ? 16 : 64;
        cmd.immediate[q] = op.imm;
      } else if (op.arg == "@")
        word |= 24;
      else if (s.column && op.tensor() && op.arg != f.lhs)
        word |= (q & 1) ? 8 : 32;
      c.active[q] = true;
      c.words[q] = word;
    }
  return cmd;
}

// Independently run the production resident controller, SR ports and tiles.
// Every issue mask, arithmetic mask, output pair, data beat and idle edge must
// match.
void check_native(VxmSlice &v, const Frame &f, const Wave &wave) {
  v.issue_native(encode_native(f));
  for (unsigned t = 0; t < wave.inputs.size(); ++t) {
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      if (t < sl + 4)
        continue;
      auto u = t - sl - 4;
      if (u / f.ii >= f.count || u % f.ii >= f.input)
        continue;
      VxmSlice::StreamMatrix bus{};
      for (auto &lane : bus)
        std::copy_n(wave.inputs[t - sl].begin(), 32, lane.begin());
      v.set_stream_inputs(sl, bus);
    }
    v.tick();
    for (unsigned sl = 0; sl < VxmSlice::kTileCount; ++sl) {
      if (t < sl)
        continue;
      unsigned u = t - sl;
      if (v.issued_stages(sl) != wave.issue[u] ||
          v.arithmetic_stages(sl) != wave.arithmetic[u])
        throw std::logic_error("native issue mask at t=" + std::to_string(u) +
                               " got " + std::to_string(v.issued_stages(sl)) +
                               " expected " + std::to_string(wave.issue[u]));
      const auto &out = v.outputs_at(sl);
      check(out.size() == wave.outputs[u].size(),
            "native SR pair count at " + std::to_string(u));
      for (auto &o : out)
        for (auto &lane : o.byte_values)
          check(o.byte_count == 2 &&
                    (lane[0] | (lane[1] << 8)) == wave.outputs[u].at(o.stream),
                "native SR output bits");
    }
    check(v.idle() == (t + 1 == wave.inputs.size()),
          "native idle edge at " + std::to_string(t));
  }
}
Tensor replay(const Frame &f, const Tensor &x, const Values &values,
              const LaneLuts &lut, VxmSlice *native, unsigned &collisions,
              Trace &trace, Route route = Route::CrossWest, bool swap = false) {
  std::optional<BroadcastCommand> cmd;
  if (broadcast(f.arch)) {
    cmd.emplace(BroadcastCommand::encode(f, route, swap));
    check(cmd->g.count == f.count && cmd->g.interval == f.ii &&
              cmd->g.length == f.length && cmd->g.lhs_bf16 == f.lb &&
              cmd->g.rhs_bf16 == f.rb && cmd->g.out_bf16 == f.ob,
          "broadcast global round trip");
  }
  Tensor result{vector<Word>(f.reduce ? f.rows : f.items), f.ob};
  for (unsigned w = 0; w < f.waves; ++w) {
    Wave wave(f.cycles / f.waves);
    for (unsigned j = 0; j < f.heads.size(); ++j) {
      auto h = f.heads[j];
      auto ports = cmd ? cmd->ports(h)
                       : BroadcastCommand::Ports{2 * h, 2 * h + 2, 0,
                                                 f.result_stream(h)};
      const unsigned repeats = cmd ? cmd->g.count : f.count;
      for (unsigned i = 0; i < repeats; ++i) {
        auto id = f.index(w, j, i) % f.items;
        Word a = x.data.at(id);
        Word b = f.rhs.empty() ? a : values.at(f.rhs).at(id, f.items);
        const auto t = f.read_start() + i * (cmd ? cmd->g.interval : f.ii);
        wave.put(t, ports.a, a, f.lb);
        if (!cmd || !f.rhs.empty())
          wave.put(t, ports.b, b, f.rb);
        if (!f.extra.empty())
          wave.put(t, ports.z, values.at(f.extra).at(id, f.items), true);
      }
      simulate_chain(f, h, wave, lut, trace, cmd ? &*cmd : nullptr);
      for (unsigned i = f.reduce ? f.count - 1 : 0; i < f.count; ++i) {
        auto id = f.index(w, j, i);
        if (id >= f.items)
          continue;
        Word y = 0;
        for (unsigned k = 0; k < f.output; ++k)
          y |= Word(wave.outputs.at(f.ready() + i * f.ii + k).at(ports.out))
               << (16 * k);
        result.data.at(f.reduce ? id / f.count : id) = unpacked(y, f.ob);
      }
    }
    collisions += wave.collisions;
    if (native)
      check_native(*native, f, wave);
  }
  return result;
}

// Each run is local to SL0 and one command. All heads and waves have the
// same issue times, but different SR ports and vector numbers.
void write_trace(std::ostream &out, const Frame &f, const Trace &trace) {
  out << "," << VxmSlice::kTileCount << "," << VxmSlice::kLanes << ","
      << f.items << "," << f.ii << "," << f.reduce << "," << f.lb << "," << f.rb
      << "," << f.ob << ",";
  for (auto h : f.heads)
    out << h << " ";
  out << "," << std::setprecision(9);
  for (unsigned j = 0; j < f.stages.size(); ++j) {
    const auto &s = f.stages[j];
    const auto &r = trace.at(j);
    out << s.unit() << ":" << names[s.op.kind] << ":" << s.op.arg;
    if (s.op.arg == "#")
      out << std::bit_cast<float>(s.op.imm);
    out << ":" << r.first << ":" << r.tag << ":" << r.count << ":"
        << s.op.latency() << " ";
  }
  out << "\n";
}

string describe(const Frame &f) {
  std::ostringstream s;
  s << "L" << f.length << " ";
  for (auto h : f.heads)
    s << h << "/";
  s << " " << f.waves << "x" << f.count << " II" << f.ii << " ";
  for (auto &stage : f.stages) {
    auto &op = stage.op;
    s << names[op.kind] << "." << stage.unit();
    if (op.arg == "#")
      s << "(" << std::bit_cast<float>(op.imm) << ")";
    else if (!op.arg.empty())
      s << "(" << op.arg << ")";
    s << " ";
  }
  return s.str();
}

// Exhaust all unary basic / special orderings. This is a coverage test, not a
// workload distribution. A's odd ALUs and B's SFUs accept all four functions.
void coverage(const string &dir, bool quick) {
  std::ofstream out;
  if (!quick) {
    out.open(dir + "/coverage.csv");
    out << "pattern,arch,min_length,chains,bypass,fit2,fit4,fit8\n";
  }
  Values v{{"x", {vector<Word>(128), false}}};
  for (unsigned size = 1; size <= 6; ++size)
    for (unsigned mask = 0; mask < (1u << size); ++mask) {
      Path p{"y", "x", {}};
      string pattern;
      for (unsigned i = 0; i < size; ++i) {
        bool special = mask & (1u << i);
        p.ops.push_back({special ? Exp : Neg});
        pattern += special ? 'S' : 'M';
      }
      unsigned min_a = 0;
      for (auto arch : {Arch::A, Arch::B}) {
        Placement search(arch, p);
        unsigned length = 0, chains = 0, bypass = 0;
        string flags;
        for (unsigned len : {2, 4, 8}) {
          auto f = search.find(v, 8, 0, size, len);
          flags += f ? ",1" : ",0";
          if (!length && f) {
            length = len;
            chains = f->heads.size();
            bypass = f->stages.size() - size;
          }
        }
        if (arch == Arch::A)
          min_a = length;
        else
          check(!min_a || (length && length <= min_a),
                "B cannot reproduce A shape " + pattern);
        if (!quick)
          out << pattern << "," << architectures[unsigned(arch)] << ","
              << length << "," << chains << "," << bypass << flags << "\n";
      }
    }
  if (!quick) {
    out.flush();
    check(bool(out), "coverage output write failed");
  }
}
const string frame_header =
    "element_base,path_start,reduced_input,path,src,aux,input_beats,output_beats,head_count,length,count,"
    "waves,cycles,conflicts_4copies,placement,sl,lanes,items,ii,"
    "reduce,lhs_bf16,rhs_bf16,out_bf16,heads,issue_runs\n";
const string summary_header =
    "cycles,commands,rounds,basic,special,bypass,masked,disabled_sfu,"
    "post_idle,pad,beat_gap_slots,setup_drain_slots,sr_pairs,"
    "conflicts_4copies,checks,positions\n";

void write_frame(std::ostream &out, const Path &p, const Frame &f,
                 unsigned conflicts, const Trace &trace,
                 unsigned long long element_base = 0) {
  // Base is in scalar elements of this pass, before arranging the rows
  // into chains, superlanes and lanes. A post-reduction pass has fewer rows.
  const bool reduced = std::any_of(p.ops.begin(), p.ops.begin() + f.begin,
                                   [](const Op &op) { return op.arg == "@"; });
  out << element_base << "," << f.begin << "," << reduced << ","
      << p.out << "," << f.lhs << "," << f.rhs << "," << f.input << ","
      << f.output << "," << f.heads.size() << "," << f.length << "," << f.count
      << "," << f.waves << "," << f.cycles << "," << conflicts << ","
      << describe(f);
  write_trace(out, f, trace);
}

void write_stats(std::ostream &out, const Stats &s, Arch arch,
                 unsigned conflicts, unsigned long long checks) {
  out << s.cycles << "," << s.commands << "," << s.rounds << "," << s.basic
      << "," << s.special << "," << s.bypass << "," << s.masked << ","
      << s.disabled << "," << s.post_idle << "," << s.pad << "," << s.gaps
      << "," << positions(arch) * (s.cycles - s.rounds) - s.gaps << ","
      << s.sr_words << "," << conflicts << "," << checks << ","
      << positions(arch) << "\n";
}

// Replay complete rows across the actual SR cuts selected by the planner.
// Independent double-precision formulas measure cumulative error from the
// LUT arithmetic and the extra BF16 boundaries. No checkpoint activations.
struct H3Samples {
  const LaneLuts &lut;
  unsigned tokens;
  std::ostream &out;
  string id;
  string variant="selected";
  Values v{};
  string current{};
  static double num(Word x) { return std::bit_cast<float>(x); }
  // Matched Q/K samples for the two possible locations of 1/sqrt(d).
  // This scalar dot is for numerical validation only. MXM timing is external.
  struct Scores { Tensor raw, scaled; vector<double> exact; };
  const Scores &attention_rows(unsigned n) const {
    static std::map<unsigned,Scores> cache;
    if (cache.contains(n)) return cache.at(n);
    auto &s=cache[n];
    s.raw.bf16=s.scaled.bf16=true;
    unsigned state=0x253F1u;
    auto bf=[](float value) {return unpacked(packed(bits(value),true),true);};
    auto random=[&]() {
      state=1664525u*state+1013904223u;
      return bf(1.75f*((state>>8)/8388608.f-1));
    };
    Tensor q{{},true};
    for (unsigned i=0;i<4*128;++i) q.data.push_back(random());
    const auto scaled=reference({"scaleQ","Q",{scalar(Mul,1.f/std::sqrt(128.f))},true},
                                {{"Q",q}},4*128,lut);
    for (unsigned row=0;row<4;++row)
      for (unsigned key=0;key<n;++key) {
        float dot=0,pre=0;
        double exact=0;
        for (unsigned d=0;d<128;++d) {
          const unsigned j=row*128+d;
          const float x=num(q.data[j]), xpre=num(scaled.data[j]);
          const float k=row==0 ? 0.f : (row==1 && !key) ? x : float(num(random()));
          dot+=x*k;
          pre+=xpre*k;
          exact+=double(x)*k;
        }
        s.raw.data.push_back(bf(dot));
        s.scaled.data.push_back(bf(pre));
        s.exact.push_back(exact/std::sqrt(128.));
      }
    return s;
  }
  void run(const string &block, const Path &p, unsigned span, const Plan &mapped) {
    const bool ada=block.starts_with("RMS-"), norm=ada || block=="QK-Norm";
    const bool rope=block=="RoPE", residual=block.starts_with("Residual-");
    const unsigned n = block=="Softmax" ? tokens : block=="QK-Norm" ? 128 :
                       rope ? 96 : block=="SwiGLU-H3" ? 14336 : 5376;
    constexpr unsigned rows = 4;
    if (current != block) {
      current = block;
      v.clear();
      unsigned state = 0x51fcb2u;
      auto input = [&](string name, float scale, float bias = 0) {
        Tensor t{vector<Word>(rows * n), true};
        for (auto &x : t.data) {
          state = 1664525u * state + 1013904223u;
          const float a = (state >> 8) / 8388608.f - 1;
          x = unpacked(packed(bits(a * scale + bias), true), true);
        }
        v[name] = std::move(t);
      };
      if (block == "Softmax") {
        const auto &scores=attention_rows(n);
        v["scores"]=scores.raw;
        v["scaledScores"]=scores.scaled;
      } else if (norm) {
        input("x", 4);
        input("gamma", .25f, 1);
        input("gain", .25f, 1);
        input("shift", .25f);
        for (unsigned row=1;row<rows;++row)
          std::copy_n(v["gamma"].data.begin(),n,v["gamma"].data.begin()+row*n);
        for (auto name : {"gain","shift"})
          std::copy_n(v[name].data.begin(),n,v[name].data.begin()+3*n);
      } else if (residual) {
        input("residual",4);
        input("proj",3);
        input("gate",1);
      } else if (rope) {
        input("QK",4);
        auto &q=v["QK"].data;
        auto &trig=v["trig"];
        trig.bf16=true;
        trig.data.resize(2*rows*n);
        q.resize(2*rows*n);
        for (unsigned j=0;j<rows*n;++j) {
          const float theta=(j%n%(n/2)+1)*.07f;
          q[rows*n+j]=q[j/n*n+(j%n+n/2)%n];
          trig.data[j]=unpacked(packed(bits(std::cos(theta)),true),true);
          trig.data[j+rows*n]=unpacked(packed(bits(std::sin(theta)*(j%n<n/2?-1:1)),true),true);
        }
      } else {
        input("x", 8);
        input("z", 2);
      }
    }
    if (p.out=="scaleQ") return; // included above when building the matched dot products
    const bool partial=p.out.starts_with("partMax") || p.out.starts_with("partSum");
    const bool tail=p.out.ends_with("Tail");
    const bool ragged=partial && (tail || n%span);
    Tensor saved;
    if (ragged) {
      saved=v.at(p.x);
      auto &input=v.at(p.x).data;
      input.clear();
      for (unsigned row=0;row<rows;++row) {
        auto begin=saved.data.begin()+row*n;
        input.insert(input.end(),begin+(tail?n-span:0),begin+(tail?n:n-n%span));
      }
    }
    unsigned next = 0;
    for (const auto &f : mapped.frames) {
      if (f.begin < next) continue; // same operations on the tail tile
      check(f.begin == next, "missing H3 sample segment");
      Path step{p.out, f.lhs, vector<Op>(p.ops.begin()+f.begin,p.ops.begin()+f.end), f.ob};
      const unsigned k = f.reduce ? span : 1;
      auto t = reference(step, v, v.at(step.x).data.size() / k, lut);
      v[f.end == p.ops.size() ? p.out : "$"] = std::move(t);
      next = f.end;
    }
    check(next == p.ops.size(), "truncated H3 sample path");
    if (ragged) v[p.x]=std::move(saved);
    if (tail) {
      auto &prefix=v.at(p.out.substr(0,p.out.size()-4)).data;
      const unsigned parts=prefix.size()/rows;
      vector<Word> full;
      for (unsigned i=0;i<rows;++i) {
        full.insert(full.end(),prefix.begin()+i*parts,prefix.begin()+(i+1)*parts);
        full.push_back(v.at(p.out).data.at(i));
      }
      prefix=std::move(full);
    }
    if (p.out=="prod") {
      auto &prod=v.at("prod").data;
      v["cosProd"]={vector<Word>(prod.begin(),prod.begin()+rows*n),true};
      v["sinProd"]={vector<Word>(prod.begin()+rows*n,prod.end()),true};
    }
    if (p.out == "max" || p.out == "inv") {
      auto &data = v.at(p.out).data;
      check(data.size() == rows, "wrong number of H3 row summaries");
      vector<Word> full;
      for (auto x : data) full.insert(full.end(), n, x);
      data.swap(full);
    }
    if (p.out!="prob" && p.out!="y" && p.out!="add" && p.out!="rot" &&
        p.out!="shifted" && !(p.out=="out" && !ada)) return;
    const auto &a = v.at(rope?"QK":residual?"proj":p.out=="prob"?"scores":"x").data;
    const auto &y = v.at(p.out).data;
    check(y.size() == rows*n, "wrong H3 sample shape");
    const auto *exact = block=="Softmax" ? &attention_rows(n).exact : nullptr;
    double err = 0, power = 0, peak = 0, mass = 0;
    for (unsigned i = 0; i < rows; ++i) {
      double den = 0, total = 0;
      for (unsigned j = i*n; j < (i+1)*n; ++j) {
        const double x = num(a[j]);
        if (norm) den += x*x;
        if (p.out == "prob") den += std::exp(exact->at(j));
      }
      for (unsigned j = i*n; j < (i+1)*n; ++j) {
        const double x = num(a[j]), actual = num(y[j]);
        const auto value=[&](string name){return num(v.at(name).data.at(j));};
        double expected;
        if (norm) {
          expected=x*value("gamma")/std::sqrt(den/n+1e-5);
          if (ada) expected=expected*value("gain")+value("shift");
        } else if (rope)
          expected=x*value("trig")+num(a[rows*n+j])*num(v.at("trig").data[rows*n+j]);
        else if (residual) expected=x*value("gate")+value("residual");
        else if (p.out=="y") expected=x*value("z")/(1+std::exp(-x));
        else expected=std::exp(exact->at(j))/den;
        const double d = std::abs(actual - expected);
        peak = std::max(peak, d);
        err += d*d;
        power += expected*expected;
        total += actual;
      }
      if (p.out == "prob") mass = std::max(mass, std::abs(total - 1));
    }
    const double relative = std::sqrt(err / power);
    check(relative < .02 && mass < .02, id + block + " sample drift " +
          std::to_string(relative) + " mass " + std::to_string(mass));
    out << id << block << "," << variant << "," << p.out << "," << rows << "," << n << ","
        << std::setprecision(10) << relative << "," << peak << ",";
    if (p.out == "prob") out << mass;
    out << "\n";
  }
};

// A pass consumes all vectors under one configuration, including all partial
// reductions. Only the next pass may load a different configuration.
void write_routes(std::ostream &out, const string &id, const string &block,
                  const string &path, const Frame &f, long long start,
                  const BroadcastQueue::Event &event) {
  const auto image = BroadcastCommand::encode(f, h3_route(f), false);
  BroadcastCommand command(image);
  out << id << block << ',' << path << ',' << start << ',' << f.startup << ','
      << f.length << ',';
  for (auto w : image)
    out << std::hex << w << ' ';
  out << std::dec << ',';
  auto pair = [](unsigned s) {
    return string(s >= 32 ? "E.P" : "W.P") + std::to_string(s % 32 / 2);
  };
  for (auto h : f.heads) {
    auto r = command.ports(h);
    out << h << ':' << pair(r.a) << ':' << (f.rhs.empty() ? "-" : pair(r.b))
        << ':' << (f.extra.empty() ? "-" : pair(r.z)) << ':' << pair(r.out)
        << ' ';
  }
  out << ',' << f.copies << ',' << event.fetch << ',' << event.ready << ','
      << event.launch << ',' << event.end << ','
      << start + 1LL * f.copies * f.cycles << '\n';
}

struct DecodeRun {
  static constexpr unsigned width = VxmSlice::kTileCount * VxmSlice::kLanes;
  Arch arch;
  Goal goal;
  const LaneLuts &lut;
  std::ostream &detail;
  string id;
  Stats stats{};
  unsigned conflicts = 0;
  unsigned long long checks = 0;
  bool matched = false;
  std::ostream *routes = nullptr;
  bool predecode = false;
  BroadcastQueue queue{};

  void check_exp(const string &block, const Path &p, const Frame &f) const {
    if (block != "Softmax" || p.out != "exp")
      return;
    if (p.x == "scaledScores") {
      check(f.length == 2 && f.stages.front().op.kind == Sub &&
                f.rhs == "max" && f.begin == 0 && f.end == 2,
            "invalid prescaled-query mapping");
      check(f.heads.size() ==
                std::min<size_t>(shared(arch) ? 4 : 8, 2 * ((f.items + 1) / 2)),
            "underfilled prescaled-query EXP");
      return;
    }
    if (separate(arch)) {
      check(f.begin == 0 && f.end == 3, "split B Softmax EXP");
      check(f.length == 2 && f.stages.size() == 3 &&
                f.stages[0].unit() == "C0" && f.stages[1].unit() == "C1" &&
                f.stages[2].unit() == "S0" && f.rhs == "max",
            "B must pack scale, subtract and EXP into one group");
    } else {
      // Two L2 passes can tie an L4 pass in rounds while shortening
      // the pipeline drain per tile. Charge both passes and SR transfers.
      check(f.length == (f.end - f.begin == 3 ? 4u : 2u), "A EXP chain length");
    }
    const unsigned parallel =
        (f.length == 4 || (shared(arch) && f.end == 3)) ? 4 : 8;
    if (f.items >= parallel)
      check(f.heads.size() == parallel, "underfilled Softmax EXP");
  }

  // Use the complete tensor cardinality to select the mapping. Identical
  // resident commands have data-independent latency. Replay one lane for
  // each distinct command shape (including tails), never allocate N*N.
  void large(const string &block, const Path &p, unsigned long long elements,
             unsigned span, H3Samples &samples) {
    auto mapped = h3_plan(arch, goal, {p, elements, span}, matched);
    if (matched)
      for (const auto &f : mapped.frames)
        check(!f.begin && f.end == p.ops.size(),
              "changed H3 rounding boundary");
    vector<BroadcastQueue::Event> events;
    if (predecode) {
      // Only the first configuration is cold. One pending command commits
      // on the cycle after all superlanes have drained.
      if (!stats.commands && mapped.frames.front().copies > 1) {
        auto cold = mapped.frames.front();
        cold.copies = 1;
        --mapped.frames.front().copies;
        mapped.frames.insert(mapped.frames.begin(), cold);
      }
      for (auto &f : mapped.frames)
        events.push_back(queue.schedule(f));
    }
    samples.run(block, p, span, mapped);
    unsigned long long consumed = 0, expected = (elements + width - 1) / width;
    for (size_t i = 0; i < mapped.frames.size(); ++i) {
      const auto &f = mapped.frames[i];
      check_exp(block, p, f);
      check(f.lb && f.rb && f.ob && f.input == 1 && f.output == 1 && f.ii == 1,
            "H3 includes a non-BF16 SR transfer");
      check(f.waves == 1 && f.copies && f.count <= kVxmResidentMaxCount,
            "invalid H3 command");
      auto tensor = [&](bool b, unsigned offset) {
        Tensor t{vector<Word>(f.items), b};
        for (unsigned i = 0; i < f.items; ++i) {
          Word x = bits(0.125f + float((i * 47 + offset) % 251) / 257.f);
          t.data[i] = unpacked(packed(x, b), b);
        }
        return t;
      };
      Values inputs{{f.lhs, tensor(f.lb, 11)}};
      if (!f.rhs.empty()) inputs[f.rhs] = tensor(f.rb, 59);
      if (!f.extra.empty()) inputs[f.extra] = tensor(true, 71);
      Path path{p.out, f.lhs, vector<Op>(p.ops.begin() + f.begin, p.ops.begin() + f.end), f.ob};
      auto ref = reference(path, inputs, f.rows, lut);
      Trace trace;
      unsigned count = 0;
      auto y = replay(f, inputs.at(f.lhs), inputs, lut, nullptr, count, trace, h3_route(f));
      check(ref.data == y.data && ref.bf16 == y.bf16,
            id + block + "/" + p.out + " H3 sample mismatch");
      check(!shared(arch) || !count, "H3 LUT collision");
      checks += y.data.size();
      conflicts += count * f.copies;
      const auto actualRows = std::min<unsigned long long>(f.rows*width,
          (elements-consumed*width)/(f.items/f.rows));
      detail << id << block << "," << actualRows << ","
             << f.items / f.rows << "," << f.copies << ",";
      write_frame(detail, p, f, count, trace, consumed * width);
      if (routes)
        write_routes(*routes, id, block, p.out, f, stats.cycles, events.at(i));
      stats.add(f);
      consumed += 1ULL * f.items * f.copies;
      if (i + 1 == mapped.frames.size() || mapped.frames[i + 1].begin != f.begin) {
        check(consumed == expected, "H3 vector coverage");
        if (f.reduce) expected /= span;
        consumed = 0;
      }
    }
  }

  Tensor apply(const string &block, const Path &p, const Values &dense,
               unsigned k) {
    const auto &input = dense.at(p.x);
    check(input.data.size() % k == 0, "decode shape");
    const unsigned rows = input.data.size() / k,
                   groups = (rows + width - 1) / width;
    const auto expected = reference(p, dense, rows, lut);
    Values shape;
    shape[p.x] = {vector<Word>(groups * k), input.bf16};
    for (auto &op : p.ops)
      if (op.tensor() && op.arg != p.x) {
        const auto &a = dense.at(op.arg);
        check(a.data.size() == input.data.size(), "decode auxiliary shape");
        shape[op.arg].bf16 = a.bf16;
      }
    const auto mapped = plan(arch, goal, p, shape, groups, true);
    const unsigned lanes = std::min(width, rows);
    // Pack independent reduction rows across the physical lanes. A short
    // final group is zero-padded, and its invalid lanes are never committed.
    vector<Values> operands(lanes);
    vector<Tensor> data(lanes);
    for (unsigned l = 0; l < lanes; ++l) {
      for (auto &[name, type] : shape) {
        const auto &source = dense.at(name);
        Tensor t{vector<Word>(groups * k), type.bf16};
        for (unsigned row = l; row < rows; row += width)
          std::copy_n(source.data.begin() + row * k, k,
                      t.data.begin() + row / width * k);
        operands[l][name] = std::move(t);
      }
      data[l] = operands[l].at(p.x);
    }
    unsigned span = k;
    for (const auto &f : mapped.frames) {
      check_exp(block, p, f);
      check(f.waves == 1 && f.items == groups * span,
            "decode pass must stay resident");
      Trace trace;
      unsigned collisions = 0;
      // All lanes advance together. Check the same edge trace on each
      // lane before exposing any results to the following configuration.
      for (unsigned l = 0; l < lanes; ++l) {
        unsigned count = 0;
        data[l] = replay(f, data[l], operands[l], lut, nullptr, count, trace);
        if (!l)
          collisions = count;
        check(count == collisions, "inconsistent per-lane LUT usage");
      }
      if (shared(arch))
        check(!collisions, "decode LUT conflict");
      detail << id << block << "," << rows << "," << span << ",1,";
      write_frame(detail, p, f, collisions, trace);
      conflicts += collisions;
      stats.add(f);
      if (f.reduce)
        span = 1;
    }
    Tensor out{vector<Word>(rows * span), data[0].bf16};
    for (unsigned row = 0; row < rows; ++row)
      std::copy_n(data[row % width].data.begin() + row / width * span, span,
                  out.data.begin() + row * span);
    check(out.data == expected.data && out.bf16 == expected.bf16,
          id + "decode bit mismatch at " + block + "/" + p.out);
    checks += out.data.size();
    return out;
  }
};

void decode_study(const string &dir, const LaneLuts &lut, bool quick) {
  std::ofstream detail, totals, accuracy, audit;
  if (!quick) {
    detail.open(dir + "/decode_mapping.csv");
    totals.open(dir + "/decode_summary.csv");
    accuracy.open(dir + "/h3_accuracy.csv");
    audit.open(dir + "/h3_search.csv");
    check(detail && totals && accuracy && audit, "cannot create decode CSVs");
  }
  std::ostringstream scratch;
  std::ostream &frames = quick ? static_cast<std::ostream &>(scratch) : detail;
  const string header = "rows,k,io,goal,arch,workload,probe,";
  frames << header << "block,logical_rows,span,copies," << frame_header;
  if (!quick) {
    totals << header << summary_header;
    accuracy << header << "block,variant,path,sample_rows,width,relative_l2,max_abs,max_mass_error\n";
    audit << header << "block,variant,cumulative_edges,cycles,rounds,bypass,sr_pairs,basic,special\n";
  }
  unsigned cases = 0;
  unsigned long long checks = 0;
  for (unsigned k : {2304u, 4096u, 11840u, 16640u}) {
    const bool h3 = k > 4096;
    for (bool newton : {false, true}) {
      if (newton && !h3) continue;
      for (auto goal : {Goal::Slots, Goal::Time})
        for (auto arch : {Arch::A, Arch::B, Arch::A4, Arch::B4}) {
          if (quick && (goal != Goal::Slots ||
                        (h3 ? k != 16640 || shared(arch) : k != 4096 || !shared(arch))))
            continue;
          std::ostringstream key;
          key << "1," << k << (h3 ? ",bf16," : ",mixed,")
              << (goal == Goal::Slots ? "slots" : "time") << ","
              << architectures[unsigned(arch)] << ","
              << (newton ? "Decode-H3-NR" : h3 ? "Decode-H3" : "Decode") << ",0,";
          DecodeRun run{arch, goal, lut, frames, key.str()};
          if (h3) {
            H3Samples samples{lut, k, quick ? frames : accuracy, key.str()};
            H3Samples old{lut,k,quick ? frames : accuracy,key.str(),"baseline"};
            H3Search search{arch,goal,k,quick ? frames : audit,key.str()};
            string current;
            H3Graph graph;
            auto flush = [&]() {
              if (graph.empty()) return;
              for (auto &step : graph)
                old.run(current,step.path,step.span,h3_plan(arch,goal,step));
              const auto chosen=search.choose(current,graph);
              const auto before=run.stats.cycles;
              long long expected=0;
              for (auto &step : chosen) {
                expected+=h3_plan(arch,goal,step).stats.cycles;
                run.large(current,step.path,step.elements,step.span,samples);
              }
              check(run.stats.cycles-before==expected,"selected H3 cost mismatch");
              graph.clear();
            };
            h3_layer(k,newton,[&](const string &block,const Path &p,
                                  unsigned long long n,unsigned span) {
              if (block!=current) flush();
              current=block;
              graph.push_back({p,n,span});
            });
            flush();
          } else
            video_layer(k, [&](const string &block, const Path &p, const Values &v,
                              unsigned span) { return run.apply(block, p, v, span); });
          if (!quick)
            write_stats(totals << run.id, run.stats, arch, run.conflicts,
                        run.checks);
          ++cases;
          checks += run.checks;
        }
    }
  }
  if (!quick) {
    detail.flush();
    totals.flush();
    accuracy.flush();
    audit.flush();
    check(detail && totals && accuracy && audit, "decode CSV write failed");
  }
  std::cout << "Qwen decode + H3 DiT: " << cases << " schedules, " << checks
            << " scalar checks PASS\n";
}

struct Study {
  VxmSlice native;
  unsigned long long checked = 0, commands = 0, cases = 0;
  std::ofstream detail, totals;
  Study() { luts(native); }
  void open(const string &dir) {
    std::filesystem::create_directories(dir);
    detail.open(dir + "/mapping.csv");
    totals.open(dir + "/summary.csv");
    check(detail && totals, "cannot create study CSVs");
    string header = "rows,k,io,goal,arch,workload,probe,";
    detail << header << frame_header;
    totals << header << summary_header;
  }
  void run(unsigned rows, unsigned k, bool bf, Goal g, Arch arch,
           const Work &w) {
    Values v = inputs(w, rows * k, bf);
    const auto &lut = native.native_tile(0).lane_luts(0);
    auto before = checked;
    Stats stats;
    unsigned conflicts = 0;
    std::ostringstream id;
    id << rows << "," << k << "," << (bf ? "bf16" : "fp32")
       << "," << (g == Goal::Slots ? "slots" : "time") << ","
       << architectures[unsigned(arch)] << "," << w.name << "," << w.probe
       << ",";
    Values unfused;
    if (w.h3() && w.probe) {
      unfused = v;
      for (auto &original : workloads(k, bf))
        if (original.h3() && !original.probe)
          for (auto &path : original.paths)
            unfused[path.out] = reference(path, unfused, rows, lut);
    }
    for (auto &p : w.paths) {
      auto expected = reference(p, v, rows, lut);
      auto path = plan(arch, g, p, v, rows);
      auto data = v.at(p.x);
      for (auto &f : path.frames) {
        unsigned count = 0;
        Trace trace;
        try {
          data = replay(f, data, v, lut,
                        arch == Arch::Native ? &native : nullptr, count, trace);
        } catch (const std::exception &e) {
          throw std::logic_error(id.str() + p.out + " " + describe(f) + " " +
                                 e.what());
        }
        if (arch == Arch::Native) {
          commands += f.waves;
        }
        if (arch == Arch::Native || shared(arch))
          check(!count, "four-copy LUT read collision");
        if (detail.is_open()) {
          detail << id.str();
          write_frame(detail, p, f, count, trace);
        }
        conflicts += count;
        stats.add(f);
      }
      check(data.data == expected.data && data.bf16 == expected.bf16,
            id.str() + "bit mismatch at " + p.out);
      if (!unfused.empty())
        check(data.data == unfused.at(p.out).data,
              "H3 fusion differs at " + p.out);
      checked += data.data.size();
      v[p.out] = std::move(data);
    }
    ++cases;
    if (totals.is_open())
      write_stats(totals << id.str(), stats, arch, conflicts, checked - before);
    if (w.name == "MUL_ADD_RCP" && rows * k >= 8 && g == Goal::Time) {
      if (arch == Arch::B)
        check(!stats.bypass && stats.commands == 1,
              "B must fit MUL ADD RCP on L2");
      if (arch == Arch::A)
        check(stats.bypass >= rows * k, "A cannot fit MUL ADD RCP on L2");
    }
    if (w.name == "MUL_EXP" && arch == Arch::A)
      check(!stats.bypass, "A must pack MUL EXP");
  }
  void experiment(bool quick) {
    for (auto [rows, k] : {std::pair{1u, 8u}, {8u, 16u}, {8u, 128u}}) {
      if (quick && k > 16)
        continue;
      for (bool bf : {false, true})
        for (auto &w : workloads(k, bf)) {
          // The packed H3 projection supplies both Gate and Up in BF16.
          if (w.h3() && !bf)
            continue;
          for (auto g : {Goal::Time, Goal::Slots})
            for (auto arch :
                 {Arch::Native, Arch::A, Arch::B, Arch::A4, Arch::B4})
              run(rows, k, bf, g, arch, w);
        }
    }
    if (!quick) {
      detail.flush();
      totals.flush();
      check(detail && totals, "study output write failed");
    }
    std::cout << "SL=" << VxmSlice::kTileCount << " lanes=" << VxmSlice::kLanes
              << " cases=" << cases << " bit checks=" << checked
              << " native commands=" << commands << " PASS\n";
  }
};
void test_broadcast(const LaneLuts &lut) {
  Values v;
  for (const auto &name : {"x", "y", "z"}) {
    Tensor t{{}, true};
    for (unsigned i = 0; i < 256; ++i)
      t.data.push_back(unpacked(
          packed(bits(float(i % 13 + name[0] - 119) / 16), true), true));
    v[name] = std::move(t);
  }
  auto test = [&](unsigned length, vector<Op> ops, unsigned rows = 8) {
    Path p{"o", "x", ops, true, true};
    auto f = Placement(Arch::Broadcast, p).find(v, rows, 0, ops.size(), length);
    check(bool(f), "broadcast placement");
    auto ref = reference(p, v, rows, lut);
    for (auto mode :
         {Route::West, Route::East, Route::CrossEast, Route::CrossWest})
      for (bool swap : {true, false}) {
        Trace trace;
        unsigned conflicts = 0;
        auto ans = replay(*f, v.at("x"), v, lut, nullptr, conflicts, trace,
                          mode, swap);
        check(ans.data == ref.data, "broadcast routing/ALU result");
      }
    return *f;
  };
  auto l1 = test(1, {{Sub, "y"}});
  check(l1.heads.size() == 16, "L1 width");
  auto ports =
      BroadcastCommand(BroadcastCommand::encode(l1, Route::West, false));
  check(ports.ports(0).a == 0 && ports.ports(1).a == 32 &&
            ports.ports(0).out == 0 && ports.ports(1).out == 32,
        "L1 direction");
  auto reduced = test(1, {{Add, "@"}, {Inv}});
  check(reduced.heads.size() == 8, "accumulator/SFU sharing");
  BroadcastQueue queue;
  auto first = queue.schedule(l1);
  const BroadcastCommand sum(
      BroadcastCommand::encode(reduced, Route::East, true));
  check(first.launch == 3 && queue.enqueue(sum, first.launch + 1) &&
            !queue.enqueue(ports, first.launch + 2) &&
            !queue.can_launch(first.end - 1) && queue.can_launch(first.end),
        "configuration overwritten or switched before drain");
  auto second = queue.dispatch(reduced);
  check(second.launch == first.end && reduced.startup == 1,
        "pending command missed the next EXEC");
  check(queue.enqueue(ports, second.end + 1) &&
            !queue.can_launch(second.end + 3),
        "late fetch skipped decode");
  auto late = queue.dispatch(l1);
  check(late.launch == second.end + 4 && l1.startup == 5,
        "late fetch did not stall the queue");
  auto invalid = BroadcastCommand::encode(reduced, Route::West, false);
  invalid[1] |= 1; // The pair still has only one RCP.
  bool rejected = false;
  try {
    BroadcastCommand c(invalid);
  } catch (const std::logic_error &) {
    rejected = true;
  }
  check(rejected, "SUM followed by RCP claimed the same SFU twice");
  auto only = test(1, {{Log}});
  auto bad = BroadcastCommand::encode(only, Route::West, false);
  bad[1] |= 1;
  rejected = false;
  try {
    BroadcastCommand c(bad);
  } catch (const std::logic_error &) {
    rejected = true;
  }
  check(rejected, "two requests on one SFU accepted");
  check(BroadcastCommand::encode(l1, Route::West, false).size() == 4,
        "L1 word replication");
  test(1, {{Exp}, {Mul, "y"}});
  test(2, {{Mul, "y"}, {Add, "z"}});
  test(2, {{Add, "y"}, {Mul, "="}});
  test(2, {{Exp}, {Mul, "y"}, {Add, "x"}});
  test(2, {{Mul, "y"}, {Exp}, {Add, "x"}});
  test(2, {{Mul, "y"}, {Add, "x"}, {Exp}});
  test(4, {{Mul, "x"}, {Add, "y"}, {Neg}, {Max, "x"}});
  // Exercise the largest B+ payload on all four regions, including the
  // second SFU selector and every immediate slot.
  const auto l4 = test(4, {scalar(Mul, 0.25f), {Exp}, scalar(Add, 1.f),
                           {Inv}, scalar(Mul, 2.f), scalar(Add, 0.5f)});
  const auto image = BroadcastCommand::encode(l4, Route::West, false);
  const BroadcastCommand four(image);
  static_assert(four.q.size() == 4 && four.sf.size() == 2);
  check(image.size() == 12 && (image.front() & 3) == 2 &&
            four.g.heads == 0x1111 && four.sf[0].op == Exp &&
            four.sf[1].op == Inv && four.q[3].imm == bits(0.5f),
        "L4 broadcast configuration");

  // Distinguish explicit rejection from an incidental out-of-range read.
  auto expect_error = [](const string &expected, auto exercise) {
    try {
      exercise();
    } catch (const std::logic_error &e) {
      if (expected != e.what())
        throw;
      return;
    }
    throw std::logic_error("expected error: " + expected);
  };
  // The former length code must fail at the header, even without a payload.
  expect_error("unsupported broadcast chain length", [&] {
    BroadcastCommand reserved(vector<Word>{image.front() | 3u});
  });
  // Use a complete legacy frame so no other validation error masks L8.
  const Path long_path{"o", "x", vector<Op>(8, scalar(Add, 0.25f))};
  auto legacy = Placement(Arch::B, long_path).find(v, 8, 0, 8, 8);
  check(legacy.has_value(), "baseline B lost L8 support");
  legacy->arch = Arch::Broadcast;
  expect_error("unencodable broadcast shape", [&] {
    BroadcastCommand::encode(*legacy, Route::West, false);
  });

  // A long path can only split where the caller permits an SR write.
  check(!Placement(Arch::Broadcast, long_path).find(v, 8, 0, 8, 8),
        "B+ placement accepted L8");
  const auto split = plan(Arch::Broadcast, Goal::Slots, long_path, v, 8);
  check(split.frames.size() == 2 && split.frames[0].length == 4 &&
            split.frames[1].length == 4,
        "eight basic operations must use two L4 commands");
  Tensor data = v.at("x");
  for (const auto &frame : split.frames) {
    Trace trace;
    unsigned conflicts = 0;
    data = replay(frame, data, v, lut, nullptr, conflicts, trace);
  }
  check(data.data == reference(long_path, v, 8, lut).data,
        "incorrect result across L4 commands");
  expect_error("unmappable path " + long_path.out, [&] {
    plan(Arch::Broadcast, Goal::Slots, long_path, v, 8, false, 0, true);
  });

  // Distinct negative rows catch both a stale MAX and an incorrect zero seed.
  auto &x = v.at("x").data;
  for (unsigned i = 0; i < x.size(); ++i)
    x[i] = bits(-float(i + 1));
  auto maximum = test(1, {{Max, "@"}}, 16);
  check(maximum.heads.size() == 16 && maximum.waves == 1 && maximum.ii == 1,
        "L1 MAX did not use all accumulators");
  // A 1 added to 256 would be lost if the feedback were rounded to BF16.
  // Different values per row exercise both sides and reset across two waves.
  for (unsigned i = 0; i < 32; ++i) {
    x[8 * i] = bits(256.f);
    x[8 * i + 1] = bits(1.f);
    x[8 * i + 2] = bits(-256.f);
    x[8 * i + 3] = bits(float(i));
    std::fill_n(x.begin() + 8 * i + 4, 4, bits(0.f));
  }
  auto full = test(1, {{Add, "@"}}, 32);
  check(full.heads.size() == 16 && full.waves == 2 && full.ii == 1,
        "L1 SUM did not use all accumulators");
  auto even = test(2, {{Add, "@"}, scalar(Mul, 0.5f)});
  check(even.stages.front().op.arg == "@" && even.stages.front().column == 0,
        "even accumulator cannot feed the next ALU");
  auto illegal = BroadcastCommand::encode(full, Route::West, false);
  illegal[2] = (illegal[2] & ~Word(15)) | Word(Mul);
  rejected = false;
  try {
    BroadcastCommand c(illegal);
  } catch (const std::logic_error &) {
    rejected = true;
  }
  check(rejected, "MUL incorrectly accepted accumulation");
}

void compare_broadcast(const string &dir, const LaneLuts &lut) {
  std::filesystem::create_directories(dir);
  std::ofstream detail(dir + "/decode_mapping.csv"),
      totals(dir + "/decode_summary.csv"), accuracy(dir + "/h3_accuracy.csv"),
      routes(dir + "/routing.csv");
  const string header = "rows,k,io,goal,arch,workload,probe,";
  detail << header << "block,logical_rows,span,copies," << frame_header;
  totals << header << summary_header;
  accuracy << header
           << "block,variant,path,sample_rows,width,relative_l2,max_abs,max_"
              "mass_error\n";
  routes << header
         << "block,path,start,startup,locals,config_hex,ports,copies,"
            "fetch,decode_ready,exec,first_end_exclusive,end_exclusive\n";
  for (unsigned k : {16640u, 11840u})
    for (bool nr : {false, true}) {
      std::map<string, vector<Word>> ref;
      for (auto arch : {Arch::B, Arch::Broadcast}) {
        string id = "1," + std::to_string(k) + ",bf16,slots," +
                    architectures[unsigned(arch)] + ",Decode-H3" +
                    (nr ? "-NR" : "") + ",0,";
        DecodeRun run{arch, Goal::Slots, lut, detail, id};
        run.matched = true;
        run.predecode = broadcast(arch);
        if (run.predecode)
          run.routes = &routes;
        H3Samples samples{lut, k, accuracy, id, "matched"};
        unsigned long long matched = 0;
        h3_layer(k, nr,
                 [&](const string &block, const Path &p, unsigned long long n,
                     unsigned span) {
                   run.large(block, p, n, span, samples);
                   const auto &y = samples.v.at(p.out).data;
                   const auto key = block + "/" + p.out;
                   if (arch == Arch::B)
                     ref[key] = y;
                   else
                     check(y == ref.at(key), "sample mismatch " + key);
                   matched += y.size();
                 });
        if (broadcast(arch))
          check(run.stats.commands > 1 && run.stats.cycles > run.stats.rounds &&
                    run.queue.end() == run.stats.cycles,
                "missing command drain");
        if (k == 16640 && !nr && arch == Arch::B && h3_width == 32 &&
            VxmSlice::kTileCount == 4)
          check(run.stats.cycles == 259314058, "matched B reference changed");
        write_stats(totals << id, run.stats, arch, run.conflicts, run.checks);
        std::cout << id << " cycles=" << run.stats.cycles
                  << " replay=" << run.checks << " sample values=" << matched
                  << " PASS\n";
      }
    }
  check(detail.flush() && totals.flush() && accuracy.flush() && routes.flush(),
        "CSV write failure");
}
} // namespace study
int main(int argc, char **argv) try {
  if (argc == 3 && std::string(argv[1]) == "--broadcast") {
    auto s = std::make_unique<study::Study>();
    const auto &lut = s->native.native_tile(0).lane_luts(0);
    study::test_broadcast(lut);
    study::compare_broadcast(argv[2], lut);
    return 0;
  }
  if (argc != 2)
    throw std::invalid_argument("usage: vxm_organization_study --check | "
                                "[--broadcast] output-directory");
  auto s = std::make_unique<study::Study>();
  bool quick = std::string(argv[1]) == "--check";
  if (!quick)
    s->open(argv[1]);
  study::test_broadcast(s->native.native_tile(0).lane_luts(0));
  study::coverage(argv[1], quick);
  s->experiment(quick);
  study::decode_study(argv[1], s->native.native_tile(0).lane_luts(0), quick);
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
