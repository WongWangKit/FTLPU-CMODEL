#pragma once
#include "ftlpu/kernels/native.hpp"
#include "smollm2_layer_phases.hpp"
#include <fstream>
namespace ftlpu::test::smollm2_norm_residual {
inline void write_phase_trace(const std::filesystem::path &path,
                              std::size_t cycles, const std::string &phase) {
  if (path.empty())
    return;
  std::ofstream out(path);
  if (!out)
    throw std::runtime_error("cannot write phase trace");
  out << "start,end,resource,detail\n0," << cycles << ",native," << phase
      << '\n';
}
inline smollm2_layer::PhaseResult
run_rmsnorm(TspSliceSystem &system, const std::vector<float> &input,
            const std::filesystem::path &trace, const std::string &phase) {
  if (input.empty() || input.size() % smollm2_layer::kHidden)
    throw std::invalid_argument("RMSNorm shape");
  kernels::Native engine(system);
  const auto begin = engine.cycles();
  std::vector<float> gamma(smollm2_layer::kHidden, 1.f);
  auto output =
      engine.rmsnorm(input, input.size() / gamma.size(), gamma.size(), gamma);
  auto cycles = engine.cycles() - begin;
  write_phase_trace(trace, cycles, phase);
  return {std::move(output), {}, {}, cycles};
}
inline smollm2_layer::PhaseResult
run_residual(TspSliceSystem &system, const std::vector<float> &lhs,
             const std::vector<float> &rhs, const std::filesystem::path &trace,
             const std::string &phase) {
  kernels::Native engine(system);
  const auto begin = engine.cycles();
  auto output = engine.residual(lhs, rhs);
  auto cycles = engine.cycles() - begin;
  write_phase_trace(trace, cycles, phase);
  return {std::move(output), {}, {}, cycles};
}
} // namespace ftlpu::test::smollm2_norm_residual
