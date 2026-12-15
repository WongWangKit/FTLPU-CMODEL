#pragma once
#include "ftlpu/mem/bank_column.hpp"
#include "ftlpu/sr/activation_quantizer.hpp"
#include "ftlpu/core/hemisphere.hpp"
#include "ftlpu/mxm/native_core.hpp"
#include "ftlpu/vxm/resident_controller.hpp"
#include "ftlpu/icu/port_command_run.hpp"
#include "ftlpu/vxm/native_tile.hpp"
namespace ftlpu::rtl {
// Public entry point for current replacement-block simulation. Coordinates
// and raw ports match the new RTL; this collection does not invent a missing
// whole-chip SRAM/SXM routing network or a new ICU binary format.
class Model {
public:
  explicit Model(Config config = {}, std::size_t memory_columns = 1,
                 std::size_t mxm_units = 1)
      : config_(config) {
    config_.validate();
    if (!memory_columns || !mxm_units)
      throw std::invalid_argument("unit count");
    for (std::size_t i = 0; i < memory_columns; ++i)
      memory_.emplace_back(config_);
    for (std::size_t i = 0; i < mxm_units; ++i)
      mxm_.emplace_back(config_);
    tiles_.resize(config_.rows);
    for (std::size_t h = 0; h < hw::kHemispheres; ++h) {
      quantizers_.emplace_back(config_.rows);
      quant_queues_.emplace_back(config_.queue_depth);
      quant_scale_queues_.emplace_back(config_.queue_depth);
    }
  }
  MemBankColumn &mem(std::size_t column = 0) { return memory_.at(column); }
  MxmCore &mxm(std::size_t unit = 0) { return mxm_.at(unit); }
  VxmTile &vxm(std::size_t superlane = 0) { return tiles_.at(superlane); }
  QuantIssueQueue &quantize_iq(Hemisphere side) {
    return quant_queues_.at(hemisphere_index(side));
  }
  QuantScaleIssueQueue &quant_scale_iq(Hemisphere side) {
    return quant_scale_queues_.at(hemisphere_index(side));
  }
  // Evaluate once per open fabric cycle, at the SR column adjacent to VXM.
  void tick_quantizer(Hemisphere side, StreamRegisterFabric &fabric,
                      std::size_t boundary_column, bool issue_enabled = true) {
    auto &unit = quantizers_.at(hemisphere_index(side));
    unit.tick(fabric, boundary_column, quantize_iq(side).issue(issue_enabled),
              quant_scale_iq(side).issue(issue_enabled));
  }
  const Config &config() const { return config_; }
  void reset() {
    for (auto &q : quant_queues_) q.reset();
    for (auto &q : quant_scale_queues_) q.reset();
    for (auto &q : quantizers_) q.reset();
    for (auto &m : memory_)
      m.reset();
    for (auto &m : mxm_)
      m.reset();
    for (auto &v : tiles_)
      v.reset();
  }

private:
  Config config_;
  std::vector<ActivationQuantizer> quantizers_;
  std::vector<QuantIssueQueue> quant_queues_;
  std::vector<QuantScaleIssueQueue> quant_scale_queues_;
  std::vector<MemBankColumn> memory_;
  std::vector<MxmCore> mxm_;
  std::vector<VxmTile> tiles_;
};
} // namespace ftlpu::rtl
