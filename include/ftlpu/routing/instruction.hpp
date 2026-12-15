#pragma once
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/vxm/program.hpp"

#include "ftlpu/core/instruction_codec.hpp"
#include "ftlpu/icu/macro_task_binding.hpp"
#include "ftlpu/routing/expert_weight_descriptor.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ftlpu {

// Version 1 is a finite, single-context, area-oriented device implementation.
struct RoutingConfig {
  bool enabled{hw::config::kRoutingEnabled};
  static constexpr std::uint32_t isa_version = 11;
  static constexpr std::size_t max_experts = 1024, max_k = 16, max_tokens = 128;
  static constexpr std::size_t block_rows = 32, address_depth = 8;
  static constexpr std::size_t imem_depth = 256, iq_depth = 4,
                               descriptor_depth = 32;
  std::size_t control_latency{hw::config::kRoutingControlLatency};
  bool vxm_topk_enabled{true};
  void validate() const {
    if (!control_latency || control_latency > 1024)
      throw std::invalid_argument("routing control latency");
  }
};

enum class RoutingElement : std::uint32_t {
  F32 = 1,
  U32 = 2,
  F16 = 3,
  BF16 = 4
};
struct RoutingPlane {
  std::uint32_t hemisphere{}, slice{}, bank{}, base_row{};
  friend bool operator==(const RoutingPlane &, const RoutingPlane &) = default;
};
struct RoutingTensorView {
  RoutingElement element{RoutingElement::F32};
  std::uint32_t rows{}, columns{}, token_stride{1}, feature_stride{};
  std::array<RoutingPlane, 4> planes{};
  std::size_t bytes() const {
    return element == RoutingElement::F16 || element == RoutingElement::BF16
               ? 2
               : 4;
  }
  bool present() const { return rows != 0; }
  std::size_t row(std::size_t r, std::size_t c, std::size_t p) const {
    if (r >= rows || c >= columns || p >= bytes())
      throw std::out_of_range("routing tensor coordinate");
    return planes[p].base_row + std::uint64_t(r) * token_stride +
           std::uint64_t(c / hw::kPhysicalVectorBytes) * feature_stride;
  }
  void validate(std::size_t depth = hw::kSramDepthRows) const {
    if (!rows || !columns || !token_stride || !feature_stride ||
        static_cast<unsigned>(element) < 1 ||
        static_cast<unsigned>(element) > 4)
      throw std::invalid_argument("invalid routing byte-planar view");
    const auto blocks =
        (std::uint64_t(columns) - 1) / hw::kPhysicalVectorBytes + 1;
    const auto divisor = std::gcd(token_stride, feature_stride);
    if (feature_stride / divisor < rows && token_stride / divisor < blocks)
      throw std::invalid_argument("routing view aliases token/feature rows");
    const auto last_token = std::uint64_t(rows - 1) * token_stride;
    const auto last_feature = (blocks - 1) * feature_stride;
    if (last_token >= depth || last_feature >= depth)
      throw std::out_of_range("routing view strides exceed SRAM");
    for (std::size_t p = 0; p < bytes(); ++p) {
      const auto &q = planes[p];
      if (q.hemisphere >= hw::kHemispheres || q.slice >= hw::kMemSliceColumns ||
          q.bank >= hw::kMemBanksPerSlice ||
          std::uint64_t(q.base_row) + last_token + last_feature >= depth)
        throw std::out_of_range("routing view exceeds physical SRAM");
      for (std::size_t j = 0; j < p; ++j)
        if (q.hemisphere == planes[j].hemisphere &&
            q.slice == planes[j].slice && q.bank == planes[j].bank)
          throw std::invalid_argument(
              "routing byte planes require distinct banks");
    }
  }
  friend bool operator==(const RoutingTensorView &,
                         const RoutingTensorView &) = default;
};
struct RouteSelectDescriptor {
  std::uint32_t context_id{1}, tokens{}, experts{}, k{};
  RoutingTensorView choice_scores{}, raw_scores{}, eligibility{},
      selected_ids{}, selected_scores{};
};
struct RouteVxmSelectSchedule {
  static constexpr std::size_t chains = 8, bytes_per_score = 4;
  static constexpr std::size_t streams = chains * bytes_per_score;
  static constexpr std::size_t workspace_blocks(std::size_t experts) {
    return (experts + hw::kPhysicalVectorBytes - 1) /
           hw::kPhysicalVectorBytes * hw::kTileRows;
  }
  // Byte p of chain j is read on stream 4*j+p. Each plane stores one
  // row per (token batch, expert block), with token in the physical lane.
  std::array<RoutingPlane, streams> score_planes{};
  std::uint32_t first_bundle_cycle{}, bundle_interval{1};
  std::uint32_t eligibility_offset{}, raw_offset{};
};
struct RoutePlanDescriptor {
  std::uint32_t context_id{1};
  // Absent means selected raw scores are already the final routing weights.
  RoutingTensorView weights{};
  // For softmax followed by selected-probability renormalization, the
  // compiler can select on logits and normalize only the selected logits.
  bool softmax_selected{};
  // An always-active expert is appended after the routed experts. Its gate
  // logit occupies column E of this FP32 view.
  RoutingTensorView shared_gate_logits{};
  bool extended() const { return softmax_selected || shared_gate_logits.present(); }
};
struct RouteAddressDescriptor {
  std::uint32_t context_id{1}, active_index{}, row_offset{}, max_rows{32};
  RoutingTensorView source{}, destination{};
};
struct RouteBlockInfo {
  std::uint32_t context_id{}, expert_id{}, expert_token_count{}, row_offset{},
      valid_rows{};
  bool more{};
  friend bool operator==(const RouteBlockInfo &,
                         const RouteBlockInfo &) = default;
};
struct RouteTaskDispatchDescriptor {
  std::uint32_t context_id{1}, address_template_descriptor_id{}, block_rows{32};
};
struct ExpertTaskIdentity {
  std::uint64_t generation{}, plan_epoch{}, task_id{};
  friend bool operator==(const ExpertTaskIdentity &,
                         const ExpertTaskIdentity &) = default;
};
struct ExpertTaskContext {
  ExpertTaskIdentity identity{};
  std::uint32_t route_context_id{}, active_index{}, expert_id{},
      expert_token_count{};
  std::uint32_t row_offset{}, valid_rows{}, assignment_base{};
  bool more{};
  std::uint32_t assignment_weight_bits{};
  friend bool operator==(const ExpertTaskContext &,
                         const ExpertTaskContext &) = default;
};
struct ExpertTemplateQueue {
  std::uint32_t kind{}, index{};
  std::vector<MacroTaskBinding> bindings;
  std::uint32_t weight_base{};
};
struct ExpertMacroTemplateDescriptor {
  RoutingTensorView output;
  std::uint32_t workspace_base{}, scale_bf16{0x3f80};
  std::vector<ExpertTemplateQueue> queues;
  std::uint32_t vxm_output_east_mask{};
  std::uint32_t gate_hit_cycle_advance{};
  std::vector<MxmProgram> mxm_programs;
  std::optional<VxmProgram> vxm_program;
};
struct RouteCombineDescriptor {
  std::uint32_t context_id{1};
  RoutingTensorView source, destination;
};
inline void validate_route_combine(const RouteCombineDescriptor &d,
                                  std::size_t depth = hw::kSramDepthRows) {
  d.source.validate(depth); d.destination.validate(depth);
  if (!d.context_id || (d.source.element != RoutingElement::BF16 && d.source.element != RoutingElement::F16)
      || d.source.element != d.destination.element
      || d.source.columns != d.destination.columns || d.source.columns % hw::kPhysicalVectorBytes)
    throw std::invalid_argument("combine requires matching whole-vector FP16/BF16 views");
  for (std::size_t a=0;a<2;++a) for (std::size_t b=0;b<2;++b) {
    const auto x=d.source.planes[a], y=d.destination.planes[b];
    if (x.hemisphere==y.hemisphere && x.slice==y.slice && x.bank==y.bank)
      throw std::invalid_argument("combine source and destination must use distinct banks");
  }
}
inline void
validate_expert_macro_template(const ExpertMacroTemplateDescriptor &t,
                               std::size_t depth = hw::kSramDepthRows) {
  if (t.vxm_output_east_mask & ~0xffu)
    throw std::invalid_argument("invalid expert output mux mask");
  if (t.gate_hit_cycle_advance)
    throw std::invalid_argument("legacy expert launch advance retired; schedule native MXM streams explicitly");
  if (t.mxm_programs.size() > hw::kMxmCount)
    throw std::invalid_argument("expert native MXM capacity");
  for (std::size_t i = 0; i < t.mxm_programs.size(); ++i) {
    validate_mxm_program(t.mxm_programs[i]);
    for (std::size_t j = 0; j < i; ++j)
      if (t.mxm_programs[i].unit == t.mxm_programs[j].unit)
        throw std::invalid_argument("duplicate expert native MXM unit");
  }
  if (t.vxm_program) validate_vxm_program(*t.vxm_program,32);
  t.output.validate(depth);
  if (t.output.columns % hw::kPhysicalVectorBytes || t.queues.empty() ||
      t.queues.size() > 64)
    throw std::invalid_argument("expert macro template capacity/layout");
  for (std::size_t i = 0; i < t.queues.size(); ++i) {
    const auto &q = t.queues[i];
    const auto capacity =
        q.kind == 0
            ? hw::kHemispheres * hw::kMemSliceColumns * hw::kMemBanksPerSlice
        : q.kind <= 3 ? hw::kMxmCount
        : q.kind == 4 ? hw::kVxmColumnsPerDirection
                      : hw::kHemispheres;
    if (q.kind == 4) throw std::invalid_argument("legacy expert VXM queues retired; use vxm_program");
    if (q.kind >= 1 && q.kind <= 3)
      throw std::invalid_argument("legacy expert MXM queues retired; use mxm_programs");
    if (q.kind > 6 || q.index >= capacity)
      throw std::invalid_argument("expert macro queue identity");
    validate_macro_task_bindings(q.bindings);
    for (const auto &b : q.bindings)
      if (b.parameter == MacroTaskParameter::GateLoadCount)
        throw std::invalid_argument("legacy four-beat Gate load binding retired; schedule native matrix loads explicitly");
    for (const auto &b : q.bindings)
      if ((q.kind == 4) !=
              (b.target == MacroBindingTarget::NativeRepeatCount) ||
          (q.kind > 4 && !q.bindings.empty()))
        throw std::invalid_argument("expert macro binding queue type");
    for (std::size_t j = 0; j < i; ++j)
      if (t.queues[j].kind == q.kind && t.queues[j].index == q.index)
        throw std::invalid_argument("duplicate expert macro queue");
  }
}
enum class RoutingOpcode : std::uint32_t {
  Select = 1,
  Plan = 2,
  Address = 3,
  Dispatch = 4,
  WeightTable = 5, // configuration record only; not an executable opcode
  ExpertTemplate = 6,
  Combine = 7,
  SelectVxm = 8,
  ImportTopK = 9
};
inline constexpr bool is_routing_select(RoutingOpcode opcode) {
  return opcode == RoutingOpcode::Select || opcode == RoutingOpcode::SelectVxm ||
         opcode == RoutingOpcode::ImportTopK;
}

inline constexpr const char *routing_opcode_name(RoutingOpcode opcode) {
  switch (opcode) {
  case RoutingOpcode::Select:
    return "ROUTE_SELECT";
  case RoutingOpcode::SelectVxm:
    return "ROUTE_SELECT_VXM";
  case RoutingOpcode::ImportTopK:
    return "ROUTE_IMPORT_TOPK";
  case RoutingOpcode::Plan:
    return "ROUTE_PLAN";
  case RoutingOpcode::Address:
    return "ROUTE_ADDR";
  case RoutingOpcode::Dispatch:
    return "ROUTE_DISPATCH";
  case RoutingOpcode::WeightTable:
    return "WEIGHT_TABLE";
  case RoutingOpcode::ExpertTemplate:
    return "EXPERT_TEMPLATE";
  case RoutingOpcode::Combine:
    return "ROUTE_COMBINE";
  }
  return "INVALID";
}
struct RoutingDescriptor {
  RoutingOpcode opcode{RoutingOpcode::Select};
  RouteSelectDescriptor select{};
  RouteVxmSelectSchedule vxm_select{};
  // Import reads selected_ids/selected_scores as rank-major [K,T].
  std::uint32_t import_after_cycle{};
  RoutePlanDescriptor plan{};
  RouteAddressDescriptor address{};
  RouteTaskDispatchDescriptor dispatch{};
  ExpertWeightTableDescriptor weight_table{};
  ExpertMacroTemplateDescriptor expert_template{};
  RouteCombineDescriptor combine{};
};
struct RoutingInstruction {
  RoutingOpcode opcode{RoutingOpcode::Select};
  std::uint32_t descriptor{}, completion{};
};
struct VxmSelectionWord {
  std::uint64_t generation{};
  std::uint32_t context{}, completion{};
  std::size_t index{};
  std::uint32_t value{};
};

inline void
validate_routing_descriptor_references(const std::vector<RoutingDescriptor> &ds,
                                       std::uint32_t capability) {
  if (capability > RoutingConfig::isa_version || (!capability && !ds.empty()))
    throw std::invalid_argument("unsupported routing capability");
  const auto has_shared = [&](std::uint32_t context) {
    return std::ranges::any_of(ds, [&](const auto &d) {
      return d.opcode == RoutingOpcode::Plan && d.plan.context_id == context &&
             d.plan.shared_gate_logits.present();
    });
  };
  bool table_seen = false, template_seen = false;
  for (const auto &d : ds) {
    if (d.opcode == RoutingOpcode::SelectVxm && capability < 6)
      throw std::invalid_argument("VXM SELECT requires Routing v6");
    if (d.opcode == RoutingOpcode::ImportTopK && capability < 7)
      throw std::invalid_argument("TOPK import requires Routing v7");
    if (d.opcode == RoutingOpcode::Plan && d.plan.extended() && capability < 8)
      throw std::invalid_argument("route weight transform requires Routing v8");
    if (d.opcode == RoutingOpcode::Combine) {
      if (capability < 5) throw std::invalid_argument("combine requires Routing v5");
      validate_route_combine(d.combine);
      bool template_match=false, select_match=false;
      for (const auto &x:ds) {
        if (x.opcode==RoutingOpcode::ExpertTemplate && x.expert_template.output==d.combine.source) template_match=true;
        if (is_routing_select(x.opcode) && x.select.context_id==d.combine.context_id) {
          if (d.combine.source.rows != std::uint64_t(x.select.tokens) * (x.select.k + has_shared(x.select.context_id)) || d.combine.destination.rows!=x.select.tokens)
            throw std::invalid_argument("combine shape must match current routing plan");
          select_match=true;
        }
      }
      if(!template_match || !select_match) throw std::invalid_argument("combine requires matching expert output and SELECT");
    }
    if (d.opcode == RoutingOpcode::ExpertTemplate) {
      if (capability < 4 || template_seen)
        throw std::invalid_argument(
            "expert template requires Routing v4; only one template supported");
      template_seen = true;
      if (d.expert_template.vxm_program && capability < 11)
        throw std::invalid_argument("native VXM expert template requires ISA 11");
      if (!d.expert_template.mxm_programs.empty() && capability < 10)
        throw std::invalid_argument("native MXM expert programs require Routing v10");
      if (d.expert_template.vxm_output_east_mask && capability < 8)
        throw std::invalid_argument("expert output mux requires Routing v8");
      if (d.expert_template.gate_hit_cycle_advance && capability < 9)
        throw std::invalid_argument("expert launch advance requires Routing v9");
      validate_expert_macro_template(d.expert_template);
    }
    if (d.opcode == RoutingOpcode::WeightTable) {
      if (capability < 3 || table_seen)
        throw std::invalid_argument(
            "weight table requires Routing v3; only one table supported");
      table_seen = true;
      validate_expert_weight_table(d.weight_table);
    }
    if (d.opcode != RoutingOpcode::Dispatch)
      continue;
    if (capability < 2 ||
        d.dispatch.address_template_descriptor_id >= ds.size())
      throw std::invalid_argument(
          "dispatch requires Routing v2 and valid template");
    const auto &a = ds[d.dispatch.address_template_descriptor_id];
    if (a.opcode != RoutingOpcode::Address ||
        a.address.context_id != d.dispatch.context_id ||
        !d.dispatch.block_rows || d.dispatch.block_rows > a.address.max_rows)
      throw std::invalid_argument("invalid dispatch address template");
  }
  if (table_seen) {
    const ExpertWeightTableDescriptor *table = nullptr;
    for (const auto &d : ds)
      if (d.opcode == RoutingOpcode::WeightTable)
        table = &d.weight_table;
    for (const auto &d : ds)
      if (d.opcode == RoutingOpcode::Dispatch) {
        const auto &a = ds[d.dispatch.address_template_descriptor_id].address;
        for (const auto &s : ds)
          if (is_routing_select(s.opcode) &&
              s.select.context_id == d.dispatch.context_id &&
              s.select.experts + has_shared(s.select.context_id) != table->experts)
            throw std::invalid_argument("weight table expert count mismatch");
        for (std::size_t i = 0; i < table->segments; ++i) {
          const auto s = expert_weight_segment(*table, i);
          for (const auto *v : {&a.source, &a.destination})
            for (std::size_t p = 0; p < v->bytes(); ++p) {
              const auto plane = v->planes[p];
              if (s.hemisphere == plane.hemisphere && s.slice == plane.slice &&
                  s.bank == plane.bank)
                throw std::invalid_argument("weight banks must be distinct "
                                            "from activation/input banks");
            }
        }
      }
  }
  if (template_seen) {
    const ExpertMacroTemplateDescriptor *t = nullptr;
    const ExpertWeightTableDescriptor *w = nullptr;
    bool dispatch = false;
    for (const auto &d : ds) {
      if (d.opcode == RoutingOpcode::ExpertTemplate)
        t = &d.expert_template;
      if (d.opcode == RoutingOpcode::WeightTable)
        w = &d.weight_table;
      if (d.opcode == RoutingOpcode::Dispatch)
        dispatch = true;
    }
    if (!dispatch)
      throw std::invalid_argument("expert template requires DISPATCH");
    if (t->scale_bf16 > 65535)
      throw std::invalid_argument("expert scale field exceeds BF16");
    for (const auto &d : ds)
      if (d.opcode == RoutingOpcode::Dispatch) {
        const auto &a = ds[d.dispatch.address_template_descriptor_id].address;
        for (const auto &select : ds)
          if (is_routing_select(select.opcode) &&
              select.select.context_id == d.dispatch.context_id &&
              std::uint64_t(select.select.tokens) * select.select.k >
                  t->output.rows)
            throw std::invalid_argument(
                "expert output cannot hold assignment rows");
        for (std::size_t op = 0; op < t->output.bytes(); ++op) {
          const auto out = t->output.planes[op];
          for (const auto *v : {&a.source, &a.destination})
            for (std::size_t ip = 0; ip < v->bytes(); ++ip) {
              const auto in = v->planes[ip];
              if (out.hemisphere == in.hemisphere && out.slice == in.slice &&
                  out.bank == in.bank)
                throw std::invalid_argument(
                    "expert output bank aliases activation/input");
            }
          if (w)
            for (std::size_t i = 0; i < w->segments; ++i) {
              const auto seg = expert_weight_segment(*w, i);
              if (out.hemisphere == seg.hemisphere && out.slice == seg.slice &&
                  out.bank == seg.bank)
                throw std::invalid_argument(
                    "expert output aliases resident weight bank");
            }
        }
      }
    if (w) {
      const auto count = w->words[1], first = w->words[0];
      for (std::size_t e = 0; e < w->experts; ++e) {
        if (w->words[2 * e + 1] != count)
          throw std::invalid_argument(
              "expert template requires a fixed weight layout");
        for (std::size_t i = 0; i < count; ++i) {
          const auto a = expert_weight_segment(*w, first + i),
                     b = expert_weight_segment(*w, w->words[2 * e] + i);
          if (a.hemisphere != b.hemisphere || a.slice != b.slice ||
              a.bank != b.bank || a.base_row != b.base_row ||
              a.vector_count != b.vector_count)
            throw std::invalid_argument(
                "expert template weight queue/layout changes across experts");
        }
      }
      for (const auto &q : t->queues)
        for (const auto &binding : q.bindings)
          if (binding.parameter == MacroTaskParameter::WeightBase) {
            if (q.kind != 0)
              throw std::invalid_argument(
                  "weight base binding requires MEM queue");
            const auto local =
                q.index % (hw::kMemSliceColumns * hw::kMemBanksPerSlice);
            const auto h = q.index /
                           (hw::kMemSliceColumns * hw::kMemBanksPerSlice),
                       slice = local / hw::kMemBanksPerSlice,
                       bank = local % hw::kMemBanksPerSlice;
            unsigned matches = 0;
            for (std::size_t i = 0; i < count; ++i) {
              const auto a = expert_weight_segment(*w, first + i);
              if (a.hemisphere == h && a.slice == slice && a.bank == bank &&
                  a.base_row == q.weight_base)
                ++matches;
            }
            if (matches != 1)
              throw std::invalid_argument(
                  "ambiguous/mismatching template weight base");
          }
    }
  }
}
struct RoutingWord {
  std::array<std::uint32_t, 3> lanes{};
  friend bool operator==(const RoutingWord &, const RoutingWord &) = default;
};
inline RoutingWord encode_routing_instruction(RoutingInstruction i) {
  if (static_cast<unsigned>(i.opcode) < 1 ||
      (static_cast<unsigned>(i.opcode) > 4 && i.opcode != RoutingOpcode::Combine &&
       i.opcode != RoutingOpcode::SelectVxm && i.opcode != RoutingOpcode::ImportTopK) ||
      i.descriptor >= RoutingConfig::descriptor_depth || !i.completion ||
      i.completion >= 0x80000000u)
    throw std::invalid_argument("invalid routing instruction");
  return {{{static_cast<std::uint32_t>(i.opcode) << 2, i.descriptor,
            i.completion}}};
}
inline RoutingInstruction decode_routing_instruction(RoutingWord w) {
  RoutingInstruction i{static_cast<RoutingOpcode>(w.lanes[0] >> 2), w.lanes[1],
                       w.lanes[2]};
  if (encode_routing_instruction(i) != w)
    throw std::invalid_argument("invalid routing reserved bits");
  return i;
}

// Explicit little-endian u32 records; never serialize C++ object padding.
inline void routing_pack_view(std::vector<std::uint32_t> &w,
                              const RoutingTensorView &v) {
  w.insert(w.end(), {static_cast<std::uint32_t>(v.element), v.rows, v.columns,
                     v.token_stride, v.feature_stride});
  for (auto p : v.planes)
    w.insert(w.end(), {p.hemisphere, p.slice, p.bank, p.base_row});
}
inline std::vector<std::uint32_t>
encode_routing_descriptors(const std::vector<RoutingDescriptor> &ds) {
  if (ds.size() > RoutingConfig::descriptor_depth)
    throw std::invalid_argument("routing descriptor capacity");
  const bool native_vxm = std::ranges::any_of(ds, [](const auto &d) { return d.opcode==RoutingOpcode::ExpertTemplate && d.expert_template.vxm_program.has_value(); });
  const bool packed_mxm = std::ranges::any_of(ds, [](const auto &d) {
    return d.opcode == RoutingOpcode::ExpertTemplate && !d.expert_template.mxm_programs.empty();
  });
  const bool native_mxm = packed_mxm || native_vxm;
  const bool retimed = native_mxm || std::ranges::any_of(ds, [](const auto &d) {
    return d.opcode == RoutingOpcode::ExpertTemplate &&
           d.expert_template.gate_hit_cycle_advance;
  });
  const bool extended = retimed || std::ranges::any_of(ds, [](const auto &d) {
    return (d.opcode == RoutingOpcode::Plan && d.plan.extended()) ||
           (d.opcode == RoutingOpcode::ExpertTemplate &&
            d.expert_template.vxm_output_east_mask);
  });
  std::vector<std::uint32_t> w{packed_mxm ? 0x36554352u : native_vxm ? 0x35554352u : native_mxm ? 0x34554352u : retimed ? 0x33554352u : extended ? 0x32554352u : 0x31554352u,
                               static_cast<std::uint32_t>(ds.size())};
  for (const auto &d : ds) {
    w.push_back(static_cast<std::uint32_t>(d.opcode));
    switch (d.opcode) {
    case RoutingOpcode::Select:
    case RoutingOpcode::SelectVxm:
    case RoutingOpcode::ImportTopK:
      w.insert(w.end(), {d.select.context_id, d.select.tokens, d.select.experts,
                         d.select.k});
      for (const auto *v : {&d.select.choice_scores, &d.select.raw_scores,
                            &d.select.eligibility, &d.select.selected_ids,
                            &d.select.selected_scores})
        routing_pack_view(w, *v);
      if (d.opcode == RoutingOpcode::SelectVxm) {
        const auto& schedule = d.vxm_select;
        w.insert(w.end(), {schedule.first_bundle_cycle, schedule.bundle_interval,
                           schedule.eligibility_offset, schedule.raw_offset});
        for (const auto& p : schedule.score_planes)
          w.insert(w.end(), {p.hemisphere, p.slice, p.bank, p.base_row});
      }
      if (d.opcode == RoutingOpcode::ImportTopK) w.push_back(d.import_after_cycle);
      break;
    case RoutingOpcode::Plan:
      w.push_back(d.plan.context_id);
      routing_pack_view(w, d.plan.weights);
      if (extended) {
        w.push_back(d.plan.softmax_selected ? 1 : 0);
        routing_pack_view(w, d.plan.shared_gate_logits);
      }
      break;
    case RoutingOpcode::Address:
      w.insert(w.end(), {d.address.context_id, d.address.active_index,
                         d.address.row_offset, d.address.max_rows});
      routing_pack_view(w, d.address.source);
      routing_pack_view(w, d.address.destination);
      break;
    case RoutingOpcode::Dispatch:
      w.insert(w.end(), {d.dispatch.context_id,
                         d.dispatch.address_template_descriptor_id,
                         d.dispatch.block_rows});
      break;
    case RoutingOpcode::Combine:
      w.push_back(d.combine.context_id); routing_pack_view(w,d.combine.source); routing_pack_view(w,d.combine.destination);
      break;
    case RoutingOpcode::WeightTable:
      w.insert(w.end(),
               {d.weight_table.workset_id, d.weight_table.experts,
                d.weight_table.segments,
                static_cast<std::uint32_t>(d.weight_table.words.size())});
      w.insert(w.end(), d.weight_table.words.begin(),
               d.weight_table.words.end());
      break;
    case RoutingOpcode::ExpertTemplate: {
      const auto &t = d.expert_template;
      routing_pack_view(w, t.output);
      if (extended) w.push_back(t.vxm_output_east_mask);
      if (retimed) w.push_back(t.gate_hit_cycle_advance);
      w.insert(w.end(), {t.workspace_base, t.scale_bf16,
                         static_cast<std::uint32_t>(t.queues.size())});
      for (const auto &q : t.queues) {
        w.insert(w.end(), {q.kind, q.index, q.weight_base,
                           static_cast<std::uint32_t>(q.bindings.size())});
        for (const auto &b : q.bindings)
          w.insert(w.end(), {b.record, static_cast<std::uint32_t>(b.target),
                             static_cast<std::uint32_t>(b.parameter),
                             b.multiplier, static_cast<std::uint32_t>(b.addend),
                             b.relative ? 1u : 0u});
      }
      if (native_mxm) {
        w.push_back(static_cast<std::uint32_t>(t.mxm_programs.size()));
        for (const auto &p : t.mxm_programs) {
          const auto words=encode_mxm_program_image({p,1,false});
          w.push_back(static_cast<std::uint32_t>(words.size()));
          w.insert(w.end(),words.begin(),words.end());
        }
      }
      if (native_vxm || packed_mxm) {
        const auto words=t.vxm_program ? encode_vxm_program_image(*t.vxm_program) : std::vector<std::uint32_t>{};
        w.push_back(std::uint32_t(words.size()));w.insert(w.end(),words.begin(),words.end());
      }
      break;
    }
    default:
      throw std::invalid_argument("routing descriptor opcode");
    }
  }
  if (w.size() > ExpertWeightTableDescriptor::max_words)
    throw std::invalid_argument("routing descriptor word capacity");
  return w;
}
inline std::vector<RoutingDescriptor>
decode_routing_descriptors(const std::vector<std::uint32_t> &w) {
  std::size_t at = 0;
  const auto get = [&]() {
    if (at == w.size())
      throw std::invalid_argument("truncated routing descriptors");
    return w[at++];
  };
  const auto magic = get();
  const bool packed_mxm = magic == 0x36554352u;
  const bool native_vxm = packed_mxm || magic == 0x35554352u;
  const bool native_mxm = native_vxm || magic == 0x34554352u;
  const bool retimed = native_mxm || magic == 0x33554352u;
  const bool extended = retimed || magic == 0x32554352u;
  if (magic != 0x31554352u && !extended)
    throw std::invalid_argument("routing descriptor magic");
  auto n = get();
  if (n > RoutingConfig::descriptor_depth)
    throw std::invalid_argument("routing descriptor capacity");
  const auto view = [&]() {
    RoutingTensorView v;
    v.element = static_cast<RoutingElement>(get());
    v.rows = get();
    v.columns = get();
    v.token_stride = get();
    v.feature_stride = get();
    for (auto &p : v.planes) {
      p.hemisphere = get();
      p.slice = get();
      p.bank = get();
      p.base_row = get();
    }
    return v;
  };
  std::vector<RoutingDescriptor> ds;
  for (std::size_t j = 0; j < n; ++j) {
    RoutingDescriptor d;
    d.opcode = static_cast<RoutingOpcode>(get());
    switch (d.opcode) {
    case RoutingOpcode::Select:
    case RoutingOpcode::SelectVxm:
    case RoutingOpcode::ImportTopK:
      d.select.context_id = get();
      d.select.tokens = get();
      d.select.experts = get();
      d.select.k = get();
      d.select.choice_scores = view();
      d.select.raw_scores = view();
      d.select.eligibility = view();
      d.select.selected_ids = view();
      d.select.selected_scores = view();
      if (d.opcode == RoutingOpcode::SelectVxm) {
        auto& schedule = d.vxm_select;
        schedule.first_bundle_cycle = get();
        schedule.bundle_interval = get();
        schedule.eligibility_offset = get();
        schedule.raw_offset = get();
        for (auto& p : schedule.score_planes)
          p = {get(), get(), get(), get()};
      }
      if (d.opcode == RoutingOpcode::ImportTopK) d.import_after_cycle = get();
      break;
    case RoutingOpcode::Plan:
      d.plan.context_id = get();
      d.plan.weights = view();
      if (extended) {
        const auto mode = get();
        if (mode > 1)
          throw std::invalid_argument("invalid route weight transform");
        d.plan.softmax_selected = mode != 0;
        d.plan.shared_gate_logits = view();
      }
      break;
    case RoutingOpcode::Address:
      d.address.context_id = get();
      d.address.active_index = get();
      d.address.row_offset = get();
      d.address.max_rows = get();
      d.address.source = view();
      d.address.destination = view();
      break;
    case RoutingOpcode::Dispatch:
      d.dispatch.context_id = get();
      d.dispatch.address_template_descriptor_id = get();
      d.dispatch.block_rows = get();
      break;
    case RoutingOpcode::Combine:
      d.combine.context_id=get(); d.combine.source=view(); d.combine.destination=view();
      break;
    case RoutingOpcode::WeightTable: {
      auto &t = d.weight_table;
      t.workset_id = get();
      t.experts = get();
      t.segments = get();
      const auto size = get();
      if (size > ExpertWeightTableDescriptor::max_words)
        throw std::invalid_argument("weight table word capacity");
      for (std::uint32_t i = 0; i < size; ++i)
        t.words.push_back(get());
      break;
    }
    case RoutingOpcode::ExpertTemplate: {
      auto &t = d.expert_template;
      t.output = view();
      if (extended) t.vxm_output_east_mask = get();
      if (retimed) t.gate_hit_cycle_advance = get();
      t.workspace_base = get();
      t.scale_bf16 = get();
      const auto n = get();
      if (n > 64)
        throw std::invalid_argument("expert template queue capacity");
      for (std::uint32_t i = 0; i < n; ++i) {
        ExpertTemplateQueue q;
        q.kind = get();
        q.index = get();
        q.weight_base = get();
        const auto m = get();
        if (m > 32)
          throw std::invalid_argument("expert binding capacity");
        for (std::uint32_t j = 0; j < m; ++j) {
          MacroTaskBinding b;
          b.record = get();
          b.target = static_cast<MacroBindingTarget>(get());
          b.parameter = static_cast<MacroTaskParameter>(get());
          b.multiplier = get();
          b.addend = static_cast<std::int32_t>(get());
          const auto relative = get();
          if (relative > 1)
            throw std::invalid_argument("binding relative flag");
          b.relative = relative != 0;
          q.bindings.push_back(b);
        }
        t.queues.push_back(std::move(q));
      }
      if (native_mxm) {
        const auto count = get();
        if (count > hw::kMxmCount) throw std::invalid_argument("native MXM program count");
        for (std::uint32_t i = 0; i < count; ++i) {
          if (packed_mxm) {
            const auto length=get();
            if (length>12+5*4096 || length>w.size()-at)
              throw std::invalid_argument("invalid expert MXM macro image size");
            std::vector<std::uint32_t> words(w.begin()+at,w.begin()+at+length);
            at+=length;
            auto image=decode_mxm_program_image(words);
            if(image.rows!=1 || image.weight_buffer) throw std::invalid_argument("expert MXM must bind at task launch");
            t.mxm_programs.push_back(std::move(image.program));
            continue;
          }
          // Older routing containers describe the same logical runs.
          MxmProgram p;
          p.unit = get(); p.result_stream = get(); p.weight_q_stream = get();
          for (auto &s : p.parameter_streams) s = get();
          const auto runs = get();
          if (runs > 4096) throw std::invalid_argument("native MXM run capacity");
          for (std::uint32_t j = 0; j < runs; ++j) {
            MxmCommandRun r;
            r.stream = static_cast<MxmStream>(get()); r.start = get();
            r.count = get(); r.interval = get(); r.word = get();
            r.address_step = static_cast<std::int32_t>(get());
            const auto flags = get();
            if (flags > 3) throw std::invalid_argument("native MXM run flags");
            r.per_token = flags & 1; r.task_weight_buffer = flags & 2;
            p.runs.push_back(r);
          }
          validate_mxm_program(p); t.mxm_programs.push_back(std::move(p));
        }
      }
      if (native_vxm) {
        const auto n=get();
        if(n>3+25*4096)throw std::invalid_argument("native VXM descriptor capacity");
        if(n) {
          std::vector<std::uint32_t> words;for(unsigned j=0;j<n;++j)words.push_back(get());
          auto [program,rows]=decode_vxm_program_image(words);
          if(rows!=1)throw std::invalid_argument("expert VXM template requires task-bound rows");
          t.vxm_program=std::move(program);
        }
      }
      break;
    }
    default:
      throw std::invalid_argument("routing descriptor opcode");
    }
    ds.push_back(d);
  }
  if (at != w.size())
    throw std::invalid_argument("trailing routing descriptors");
  return ds;
}
} // namespace ftlpu
