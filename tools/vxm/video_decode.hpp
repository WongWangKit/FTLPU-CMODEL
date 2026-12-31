#pragma once
#include "workloads.hpp"
#include <cmath>

namespace study {
// Qwen2.5-VL-7B text decoder dimensions. A single new token attends the
// existing video/text prefix. Projections are external to the VXM study.
// https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json
template <class Execute>
void video_layer(unsigned context, Execute execute) {
  constexpr unsigned hidden = 3584, inner = 18944, qheads = 28, kvheads = 4;
  constexpr unsigned dim = hidden / qheads, blocks = 8;
  const Op sum{Add, "@"}, maximum{Max, "@"};
  const auto scale = scalar(Mul, 1.f / std::sqrt(float(dim)));
  unsigned state = 0x98247;
  auto input = [&](unsigned n, bool bf = true, float center = 0,
                   float span = 2) {
    Tensor t{vector<Word>(n), bf};
    for (auto &v : t.data) {
      state = 1664525u * state + 1013904223u;
      v = bits(center + span * ((state >> 8) / 16777216.f - .5f));
      if (bf)
        v = vxmath::widen(fp::activation_bf16(v), Format::Bf16);
    }
    return t;
  };
  auto broadcast = [](const Tensor &t, unsigned repeat) {
    Tensor out{{}, t.bf16};
    for (auto x : t.data)
      out.data.insert(out.data.end(), repeat, x);
    return out;
  };
  auto rms = [&](string block, const Tensor &x) {
    // One independent row per lane. Between reductions the completed
    // partial sums are regrouped at the SR boundary.
    Values v{{"x", x}, {"gamma", input(hidden, true, 1.f, .25f)}};
    v["sum2"] =
        execute(block, {"sum2", "x", {{Mul, "x"}, sum}}, v, hidden / 64);
    auto inv = execute(
        block,
        {"inv",
         "sum2",
         {sum, scalar(Mul, 1.f / hidden), scalar(Add, 1.e-6f), {Rsqrt}}},
        v, 64);
    v["inv"] = broadcast(inv, hidden);
    v["norm"] = execute(block, {"norm", "x", {{Mul, "inv"}}}, v, 1);
    return execute(block, {"out", "norm", {{Mul, "gamma"}}, true}, v, 1);
  };
  auto residual = [&](string name, const Tensor &x) {
    Values v{{"x", x}, {"proj", input(hidden)}};
    return execute(name, {"add", "x", {{Add, "proj"}}, true}, v, 1);
  };
  auto x = input(hidden);
  rms("RMS-Attn", x);
  {
    // Prepacked x*cos and rotated(x)*signed_sin share one MUL configuration.
    constexpr unsigned elements = (qheads + kvheads) * dim;
    auto qk = input(elements);
    Tensor paired = qk, coeff{vector<Word>(2 * elements), true};
    for (unsigned j = 0; j < elements; ++j) {
      float angle = 0.01f * (j % (dim / 2) + 1);
      paired.data.push_back(qk.data[j ^ (dim / 2)]);
      auto bf = [](float v) {
        return vxmath::widen(fp::activation_bf16(bits(v)), Format::Bf16);
      };
      coeff.data[j] = bf(std::cos(angle));
      coeff.data[j + elements] =
          bf((j & (dim / 2) ? 1.f : -1.f) * std::sin(angle));
    }
    Values v{{"QK", paired}, {"trig", coeff}};
    auto products = execute("RoPE", {"prod", "QK", {{Mul, "trig"}}}, v, 1);
    v["cosProd"].data.assign(products.data.begin(),
                             products.data.begin() + elements);
    v["sinProd"].data.assign(products.data.begin() + elements,
                             products.data.end());
    execute("RoPE", {"rot", "cosProd", {{Add, "sinProd"}}, true}, v, 1);
  }
  {
    check(context % blocks == 0, "attention partition");
    Values v{{"scores", input(qheads * context, false, 0, 12)}};
    auto pass = [&](Path path, unsigned k = 1) {
      auto y = execute("Softmax", path, v, k);
      v[path.out] = std::move(y);
    };
    pass({"max8", "scores", {scale, maximum}}, context / blocks);
    pass({"max", "max8", {maximum}}, blocks);
    v["max"] = broadcast(v["max"], context);
    pass({"exp", "scores", {scale, {Sub, "max"}, {Exp}}});
    pass({"sum8", "exp", {sum}}, context / blocks);
    pass({"inv", "sum8", {sum, {Inv}}}, blocks);
    v["inv"] = broadcast(v["inv"], context);
    pass({"prob", "exp", {{Mul, "inv"}}, true});
    for (unsigned head = 0; head < qheads; ++head) {
      double total = 0;
      for (unsigned j = 0; j < context; ++j)
        total += std::bit_cast<float>(v["prob"].data[head * context + j]);
      check(std::abs(total - 1.) < .02, "decode softmax normalization");
    }
  }
  x = residual("Residual-Attn", x);
  rms("RMS-FFN", x);
  {
    Values v{{"x", input(inner)}, {"z", input(inner)}};
    const string name = "SwiGLU";
    for (auto &w : workloads(inner, true))
      if (w.name == name)
        for (const auto &p : w.paths)
          v[p.out] = execute(name, p, v, 1);
    check(v.at("y").data.size() == inner, "FFN shape");
  }
  residual("Residual-FFN", x);
}


// H3 graph search. A path materializes just its tail. Earlier values can
// be inlined into one or more consumers, or kept live in SR. Use the same
// two-input placement, full tiles and final partial commands as the replay.
struct H3Step {
  Path path;
  unsigned long long elements;
  unsigned span = 1;
};
using H3Graph = vector<H3Step>;
inline constexpr unsigned h3_width = VxmSlice::kTileCount * VxmSlice::kLanes;
inline Plan h3_plan(Arch arch, Goal goal, const H3Step &step, bool fixed_boundaries = false) {
  const auto &[path, n, span] = step;
  check(n && n % span == 0 && (span == 1 || n % (span*h3_width) == 0) &&
        n / h3_width <= UINT32_MAX, "H3 row layout");
  const unsigned probe = broadcast(arch) ? 16u : 8u;
  Values operands{{path.x, {vector<Word>(probe * span), true}}};
  for (auto &op : path.ops)
    if (op.tensor()) operands[op.arg].bf16 = true;
  return plan(arch, goal, path, operands, probe, false,
              (n/span + h3_width - 1) / h3_width, fixed_boundaries);
}
struct H3Schedule {
  H3Graph steps;
  Stats stats{};
  void add(const H3Step &step, const Plan &mapping) {
    steps.push_back(step);
    for (const auto &frame : mapping.frames) stats.add(frame);
  }
  // A recomputed op must not win simply by filling an empty slot.
  auto score(Goal goal) const {
    const auto &s = stats;
    return goal == Goal::Time
        ? std::tuple(s.cycles, s.rounds, s.useful(), s.bypass, s.sr_words)
        : std::tuple(s.rounds, s.useful(), s.bypass, s.sr_words, s.cycles);
  }
};

class H3Search {
  Arch arch;
  Goal goal;
  unsigned tokens;
  std::ostream &audit;
  string id, block;
  unsigned attempts = 0;
  H3Schedule fixed(const H3Graph &g) const {
    H3Schedule s;
    for (auto &step : g) s.add(step, h3_plan(arch, goal, step));
    return s;
  }

  // Cover the set of required results backwards. Take the last required
  // node, enumerate chains ending there, then solve for their live inputs.
  // Other consumers can still demand an inlined node, charging recompute.
  H3Schedule pointwise(const H3Graph &g) {
    check(!g.empty() && g.size()<31, "H3 DAG size");
    std::map<string,unsigned> nodes;
    std::map<unsigned,H3Schedule> memo;
    struct Edge { H3Step step; unsigned needs; Plan mapped; };
    vector<vector<Edge>> edges(g.size());
    for (unsigned i=0; i<g.size(); ++i) {
      auto expand = [&](auto &&self, H3Step step) -> void {
        auto &p = step.path;
        auto dependency = [&](const string &arg) {
          return nodes.contains(arg) ? 1u << nodes.at(arg) : 0u;
        };
        unsigned needs=dependency(p.x);
        for (auto &op : p.ops) if (op.tensor()) needs |= dependency(op.arg);
        edges[i].push_back({step,needs,h3_plan(arch,goal,step)});
        ++attempts;
        auto prepend = [&](Path tail) {
          if (!nodes.contains(tail.x)) return;
          const auto &parent=g[nodes.at(tail.x)];
          // SiLU must be rounded before multiplying Up. Broadcast,
          // transposition and reduction boundaries have separate layouts.
          if (tail.x=="s" || parent.span!=1 || parent.elements!=step.elements)
            return;
          for (auto &op : tail.ops)
            if (op.tensor() && op.arg==tail.x) return; // needs the stored value
          tail.x=parent.path.x;
          tail.ops.insert(tail.ops.begin(),parent.path.ops.begin(),parent.path.ops.end());
          self(self,{std::move(tail),step.elements});
        };
        prepend(p);
        const auto &first=p.ops.front();
        if (first.tensor() && first.arg!=p.x &&
            (first.kind==Add || first.kind==Mul)) {
          Path swapped=p;
          std::swap(swapped.x,swapped.ops.front().arg);
          prepend(std::move(swapped));
        }
      };
      expand(expand,g[i]);
      check(nodes.emplace(g[i].path.out,i).second,"duplicate H3 output");
    }
    auto solve = [&](auto &&self,unsigned need) -> H3Schedule {
      if (!need) return {};
      if (memo.contains(need)) return memo.at(need);
      const unsigned i=std::bit_width(need)-1;
      std::optional<H3Schedule> best;
      for (auto &edge : edges[i]) {
        auto s=self(self,(need ^ (1u<<i)) | edge.needs);
        s.add(edge.step,edge.mapped);
        if (!best || s.score(goal)<best->score(goal)) best=std::move(s);
      }
      return memo[need]=*best;
    };
    return solve(solve,1u<<(g.size()-1));
  }
public:
  H3Search(Arch a,Goal g,unsigned k,std::ostream &out,string key)
      : arch(a),goal(g),tokens(k),audit(out),id(std::move(key)) {}
  H3Graph choose(const string &name, const H3Graph &original) {
    block=name;
    attempts=0;
    auto baseline=fixed(original), best=baseline;
    string winner="baseline";
    auto consider=[&](string tag,const H3Schedule &s) {
      const auto &v=s.stats;
      audit << id << block << "," << tag << "," << attempts << ","
            << v.cycles << "," << v.rounds << "," << v.bypass << ","
            << v.sr_words << "," << v.basic << "," << v.special << "\n";
      if (s.stats.cycles<=baseline.stats.cycles && s.score(goal)<best.score(goal)) {
        best=s;
        winner=tag;
      }
    };
    consider("baseline",baseline);
    const auto n=original.front().elements;
    if (block=="SwiGLU-H3" || block.starts_with("Residual")) {
      consider("dag",pointwise(original));
      if (block=="SwiGLU-H3" && original.front().path.out=="h") {
        for (const auto &w : workloads(14336,true)) if (w.name=="SwiGLU-H3-fused") {
          H3Graph redo;
          for (auto path : w.paths) {
            path.bf16=path.spill_bf16=true;
            redo.push_back({path,n});
          }
          consider("square-add-rcp-recompute",fixed(redo));
          consider("recompute-dag",pointwise(redo));
        }
      }
    } else if (block.starts_with("RMS-") || block=="QK-Norm") {
      H3Graph body(original.begin()+2,original.end());
      auto compose=[&](const H3Graph &prefix,const H3Graph &tail) {
        auto result=fixed(prefix);
        for (const auto &s : pointwise(tail).steps) result.add(s,h3_plan(arch,goal,s));
        return result;
      };
      H3Graph prefix(original.begin(),original.begin()+2);
      consider("dag",compose(prefix,body));
      if (block=="QK-Norm") {
        auto merged=prefix[0];
        merged.path.out="inv";
        const auto &tail=prefix[1].path.ops;
        merged.path.ops.insert(merged.path.ops.end(),tail.begin(),tail.end());
        consider("reduce-rsqrt",compose({merged},body));
        // Multiply gamma by the row inverse before applying x.
        auto alternative=body;
        alternative[0].path.x="gamma";
        alternative[1].path.ops[0].arg="x";
        consider("gamma-first",compose(prefix,alternative));
      } else {
        // One (timestep, modality) entry for each of video, audio and
        // text in this single-step sample. Charge the gain preparation.
        H3Graph folded{body[0],{{"mod","norm",{{Mul,"coeff"}},true,true},n},body.back()};
        H3Graph withTable{prefix[0],prefix[1],
              {{"coeff","gamma",{{Mul,"gain"}},true,true},3ULL*5376}};
        consider("fold-gamma-gain",compose(withTable,folded));
      }
    } else if (block=="RoPE") {
      // Pack [x, rotated(x)] and [cos, signed_sin] as length-two dots.
      // The accumulator only emits one result per resident command.
      ++attempts;
      consider("pair-dot",fixed({{{"rot","QK",{{Mul,"trig"},{Add,"@"}},true,true},n,2}}));
    } else if (block=="Softmax") {
      const auto rows=n/tokens;
      auto test=[&](unsigned chunk) {
        const unsigned tail=tokens%chunk, parts=tokens/chunk+(tail!=0);
        H3Graph g;
        for (const auto &step : original) {
          const auto &path=step.path;
          if (path.out=="partMax" || path.out=="partSum") {
            g.push_back({path,n-rows*tail,chunk});
            if (tail) {
              Path last=path;
              last.out+="Tail";
              g.push_back({std::move(last),rows*tail,tail});
            }
          } else if (path.out=="max" || path.out=="inv")
            g.push_back({path,rows*parts,parts});
          else g.push_back(step);
        }
        ++attempts;
        consider("chunk-"+std::to_string(chunk),fixed(g));
        // QK^T/sqrt(d) = (Q/sqrt(d))K^T. Charge a complete BF16 query
        // pass (all 128 channels) before the external projection. The
        // unmodified score interface remains a separately costed choice.
        H3Graph prescaled=g;
        for (auto &s : prescaled)
          if (s.path.x=="scores") {
            s.path.x="scaledScores";
            s.path.ops.erase(s.path.ops.begin());
          }
        prescaled.insert(prescaled.begin(),
            {{"scaleQ","Q",{scalar(Mul,1.f/std::sqrt(128.f))},true,true},rows*128});
        ++attempts;
        consider("prescale-Q-"+std::to_string(chunk),fixed(prescaled));
        // Compare saving logits and replaying EXP for the final multiply
        // with writing EXP once. No side write from a non-tail ALU.
        for (auto &s : g) {
          auto &p=s.path;
          if (p.out=="exp") {p.out="shiftedScore";p.ops.pop_back();}
          if (p.x=="exp") {
            p.x="shiftedScore";
            p.ops.insert(p.ops.begin(),Op{Exp});
          }
        }
        ++attempts;
        consider("exp-sum-recompute-"+std::to_string(chunk),fixed(g));
      };
      test(original.front().span);
      test(kVxmResidentMaxCount);
      const unsigned minParts=(tokens+kVxmResidentMaxCount-1)/kVxmResidentMaxCount;
      test((tokens+minParts-1)/minParts);
    } else check(false,"unknown H3 block");
    consider("selected-"+winner,best);
    return best.steps;
  }
};

// One MiniMax-H3 DiT block, batch 1. Both axes of non-causal attention
// cover the packed sequence. MXM projections and SR layout are external.
// https://github.com/MiniMax-AI/MiniMax-H3/blob/main/transformer/config.json
// https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py
template <class Execute>
void h3_layer(unsigned tokens, bool newton, Execute emit) {
  // One 16-bit transfer per SR pair, also for partial reductions, spills
  // and broadcasts. There is no BF16 conversion within a live chain.
  auto execute = [&](const string &block, Path path, unsigned long long n,
                     unsigned span = 1) {
    path.bf16 = path.spill_bf16 = true;
    emit(block, path, n, span);
  };
  constexpr unsigned hidden = 5376, inner = 14336, heads = 56, dim = 128;
  const auto features = 1ULL * tokens * hidden;
  const auto qk = 2ULL * tokens * heads * dim;
  // Three 16-frequency axes, rotated in pairs. Channels 96..127 pass
  // through unchanged outside the arithmetic path.
  const auto rotary = 2ULL * tokens * heads * (2 * 3 * 16);
  const auto scores = 1ULL * tokens * heads * tokens;
  const Op sum{Add, "@"}, maximum{Max, "@"};
  // Same reduction order on both architectures. Keep each independent
  // chunk within the controller count, with the fewest equal chunks.
  auto partitions = [](unsigned n) {
    unsigned parts = (n + kVxmResidentMaxCount - 1) / kVxmResidentMaxCount;
    while (n % parts) ++parts;
    return parts;
  };
  auto norm = [&](string block, unsigned size, unsigned long long count, bool ada) {
    const unsigned parts = partitions(size);
    execute(block, {"sum2", "x", {{Mul, "x"}, sum}}, count, size / parts);
    vector<Op> tail{scalar(Mul, 1.f / size), scalar(Add, 1e-5f), {Rsqrt}};
    if (parts > 1) tail.insert(tail.begin(), sum);
    execute(block, {"inv", "sum2", tail}, count / (size / parts), parts);
    execute(block, {"norm", "x", {{Mul, "inv"}}}, count);
    execute(block, {"out", "norm", {{Mul, "gamma"}}, true}, count);
    if (ada) {
      // Broadcast 1+scale once per channel at the SR boundary.
      execute(block, {"mod", "out", {{Mul, "gain"}}}, count);
      execute(block, {"shifted", "mod", {{Add, "shift"}}, true}, count);
    }
  };
  auto residual = [&](string block) {
    execute(block, {"gated", "proj", {{Mul, "gate"}}}, features);
    execute(block, {"add", "gated", {{Add, "residual"}}, true}, features);
  };
  norm("RMS-Attn", hidden, features, true);
  norm("QK-Norm", dim, qk, false);
  execute("RoPE", {"prod", "QK", {{Mul, "trig"}}}, 2 * rotary);
  execute("RoPE", {"rot", "cosProd", {{Add, "sinProd"}}, true}, rotary);
  const auto scale = scalar(Mul, 1.f / std::sqrt(float(dim)));
  const unsigned parts = partitions(tokens), chunk = tokens / parts;
  execute("Softmax", {"partMax", "scores", {scale, maximum}}, scores, chunk);
  execute("Softmax", {"max", "partMax", {maximum}}, scores / chunk, parts);
  execute("Softmax", {"exp", "scores", {scale, {Sub, "max"}, {Exp}}}, scores);
  execute("Softmax", {"partSum", "exp", {sum}}, scores, chunk);
  execute("Softmax", {"inv", "partSum", {sum, {Inv}}}, scores / chunk, parts);
  execute("Softmax", {"prob", "exp", {{Mul, "inv"}}, true}, scores);
  residual("Residual-Attn");
  norm("RMS-FFN", hidden, features, true);
  const auto ffn = 1ULL * tokens * inner;
  if (newton) {
    // Keep the team's range-reduced algorithm as a separate experiment.
    for (const auto &w : workloads(inner, true))
      if (w.name == "SwiGLU-H3")
        for (const auto &p : w.paths)
          execute(w.name, p, ffn);
  } else {
    // H3 uses value * silu(gate). Keep the BF16 activation boundary, but
    // use the forwarded gate for the multiplication before that boundary.
    execute("SwiGLU-H3", {"s", "x", {{Neg}, {Exp}, scalar(Add, 1.f),
                                      {Inv}, {Mul, "x"}}}, ffn);
    execute("SwiGLU-H3", {"y", "s", {{Mul, "z"}}}, ffn);
  }
  residual("Residual-FFN");
}
} // namespace study
