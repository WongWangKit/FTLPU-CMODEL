#pragma once
#include "ftlpu/vxm/default_lut.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"
#include <cmath>
#include <memory>
#include <span>

namespace ftlpu::kernels {
// Host scheduling interface. Host code packs/unpacks tensor layouts; all
// arithmetic below executes through MEM/SR and the native MXM/VXM datapaths.
// Physical time is monotonic across operations. Scratch is bounded to one
// native matrix tile or a batch of vector commands, not a full model tensor.
class Native {
public:
  static constexpr unsigned width = hw::kPhysicalVectorBytes;
  using Vector = std::array<float, width>;
  struct Frame {
    VxmCommand command;
    Vector lhs{}, rhs{};
  };
  explicit Native(TspSliceSystem &system) : system_(system) {
    require_idle();
    initialize_native_vxm_lut_defaults(system_);
  }
  // Keep DDR, loader, DMA and compute on the same physical clock.
  explicit Native(C2cDmaSystem &system) : Native(system.chip()) {
    transport_ = &system;
  }
  std::uint64_t cycles() const { return system_.cycle(); }
  static std::uint32_t bits(float x) { return std::bit_cast<std::uint32_t>(x); }
  static float bf16(float x) {
    return std::bit_cast<float>(rtl::vxmath::widen(
        rtl::vxmath::narrow(bits(x), rtl::Format::Bf16), rtl::Format::Bf16));
  }
  static VxmCommand chain(unsigned length = 2) {
    VxmCommand c;
    auto &g = c.resident.config.global;
    if (length != 2 && length != 4 && length != 8)
      throw std::invalid_argument("native chain length");
    g.chain = length == 2 ? 0 : length == 4 ? 1 : 2;
    g.compute = g.lhs = g.rhs = rtl::Format::Fp32;
    g.lhs_bits = g.rhs_bits = 1;
    for (unsigned q = 0; q < length; ++q)
      c.resident.config.active[q] = true;
    c.resident.config.words[0] = 1u << 5;
    c.immediate[0] = 0;
    return c;
  }
  std::vector<Vector> execute(std::span<const Frame> frames) {
    // Validate the complete submission before changing queues or scratch SRAM.
    for (const auto &frame : frames) {
      const auto &c = frame.command;
      validate_vxm_command(c);
      const auto &g = c.resident.config.global;
      const unsigned length = 2u << g.chain;
      if (c.resident.count != 1 || g.compute != rtl::Format::Fp32 ||
          g.lhs != rtl::Format::Fp32 || g.rhs != rtl::Format::Fp32)
        throw std::invalid_argument(
            "native frames require single FP32 commands");
      for (unsigned q = 0; q < 8; ++q)
        if (c.resident.config.active[q] != (q < length))
          throw std::invalid_argument(
              "native frames require one mirrored chain starting at C0");
      const auto head =
          rtl::VxmLocal::decode(0, g.chain, c.resident.config.words[0]);
      if (head.lhs != rtl::OperandSource::Stream ||
          (head.rhs != rtl::OperandSource::Stream &&
           head.rhs != rtl::OperandSource::Immediate))
        throw std::invalid_argument("native frame input sources");
    }
    std::vector<Vector> results(frames.size());
    const unsigned capacity = std::min<unsigned>(
        256, system_.hardware_configuration().sram_depth_rows / 2);
    if (!capacity)
      throw std::invalid_argument("native frames need at least two SRAM rows");
    for (std::size_t base = 0; base < frames.size(); base += capacity) {
      const auto count = std::min<std::size_t>(capacity, frames.size() - base);
      prepare();
      auto &icu = system_.icu();
      auto &mem = system_.mem_array(Hemisphere::East);
      VxmProgram program;
      std::array<unsigned, 12> cursor{};
      constexpr unsigned slot = 96, arrival = 20;
      for (unsigned n = 0; n < count; ++n) {
        const auto &f = frames[base + n];
        validate_vxm_command(f.command);
        if (f.command.resident.count != 1)
          throw std::invalid_argument("frame repeat must be explicit");
        program.runs.push_back({n * slot, f.command, false});
        const auto d =
            rtl::VxmLocal::decode(0, f.command.resident.config.global.chain,
                                  f.command.resident.config.words[0]);
        for (unsigned slice = 0; slice < 8; ++slice) {
          const bool rhs = slice % 4 >= 2, mirror = slice >= 4;
          if ((rhs ? d.rhs : d.lhs) != rtl::OperandSource::Stream)
            continue;
          const unsigned stream =
              (mirror ? 16 : 0) + (rhs ? 2 : 0) + (slice % 2);
          for (unsigned beat = 0; beat < 2; ++beat)
            for (unsigned sl = 0; sl < hw::kTileRows; ++sl)
              for (unsigned l = 0; l < hw::kLanesPerTile; ++l)
                mem.set_sram_lane_byte(
                    slice, sl, 2 * n + beat, l,
                    bits((rhs ? f.rhs : f.lhs)[sl * hw::kLanesPerTile + l]) >>
                        (16 * beat + 8 * (slice % 2)));
          const unsigned distance =
              mem.ports().output_column(slice, StreamDirection::West) -
              system_.stream_layout().vxm_input.column;
          const unsigned at =
              n * slot + arrival + unsigned(mirror) - distance - 1;
          mem_at(slice, at, MemInstruction::Read(2 * n, StreamId::West(stream)),
                 cursor[slice]);
          mem_at(slice, at + 1,
                 MemInstruction::Read(2 * n + 1, StreamId::West(stream)),
                 cursor[slice]);
        }
        const auto phase = f.command.phase.value_or(
            rtl::VxmTile::Phase{true, true, f.command.resident.accumulate,
                                f.command.resident.output});
        if (!phase.last || !phase.output)
          continue;
        const unsigned length = 2u << f.command.resident.config.global.chain;
        // One registered transfer per chain stage plus the SR output edge.
        unsigned latency = length + 1;
        for (unsigned q = 0; q < length; ++q) {
          const auto op =
              rtl::VxmLocal::decode(q, f.command.resident.config.global.chain,
                                    f.command.resident.config.words[q])
                  .operation;
          latency += rtl::vxm_operation_cycles(op);
        }
        const unsigned output = length - 2;
        for (unsigned b = 0; b < 2; ++b) {
          const unsigned slice = 8 + b;
          const unsigned distance =
              mem.ports().input_column(slice, StreamDirection::East) -
              system_.stream_layout().vxm_output.column;
          const unsigned at = n * slot + arrival + latency + distance + 1;
          mem_at(slice, at,
                 MemInstruction::Write(2 * n, StreamId::East(output + b)),
                 cursor[slice]);
          mem_at(slice, at + 1,
                 MemInstruction::Write(2 * n + 1, StreamId::East(output + b)),
                 cursor[slice]);
        }
      }
      icu.install_vxm_program(std::move(program));
      icu.launch_vxm_program();
      drain(count * slot + 100);
      for (unsigned n = 0; n < count; ++n)
        for (unsigned sl = 0; sl < hw::kTileRows; ++sl)
          for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
            const auto &c = frames[base + n].command;
            if (c.phase ? (!c.phase->last || !c.phase->output)
                        : !c.resident.output)
              continue;
            std::uint32_t value = 0;
            for (unsigned beat = 0; beat < 2; ++beat)
              for (unsigned b = 0; b < 2; ++b)
                value |= std::uint32_t(
                             mem.sram_lane_byte(8 + b, sl, 2 * n + beat, l))
                         << (16 * beat + 8 * b);
            results[base + n][sl * hw::kLanesPerTile + l] = std::bit_cast<float>(value);
          }
    }
    return results;
  }
  // [rows, k] BF16 activations x [k, columns] signed INT8 weights; a BF16
  // scale is applied by the native dequantizer. Partial sums stay in MXM SRAM.
  std::vector<float> projection(std::span<const float> x, unsigned rows,
                                unsigned k, std::span<const std::int8_t> w,
                                unsigned columns, float scale = 1.f) {
    return project(x, rows, k, w, columns, scale, {});
  }

  // Bank 0, East. One entry per (output block, input block), in that order.
  // Q8 rows run in reverse output order, BF16 scales have one lane per K.
  struct ResidentTile {
    unsigned slice, row, scale_row;
  };
  std::vector<float> projection_resident(std::span<const float> x, unsigned rows,
      unsigned k, unsigned columns, std::span<const ResidentTile> tiles) {
    if (tiles.empty() || k % width || columns % width ||
        tiles.size() != std::size_t(k / width) * (columns / width))
      throw std::invalid_argument("resident projection tile layout");
    const auto depth = system_.hardware_configuration().sram_depth_rows;
    for (auto tile : tiles)
      if (tile.slice < 6 || tile.slice == 9 || tile.slice == 10 ||
          tile.slice >= hw::kMemSliceColumns || tile.row >= depth ||
          depth - tile.row < width || tile.scale_row >= depth)
        throw std::invalid_argument("resident tile outside weight SRAM");
    return project(x, rows, k, {}, columns, 1.f, tiles);
  }

private:
  std::vector<float> project(std::span<const float> x, unsigned rows,
      unsigned k, std::span<const std::int8_t> w, unsigned columns,
      float scale, std::span<const ResidentTile> tiles) {
    if (!rows || !k || !columns || x.size() != std::size_t(rows) * k ||
        (tiles.empty() && w.size() != std::size_t(k) * columns))
      throw std::invalid_argument("projection shape");
    if (system_.hardware_configuration().sram_depth_rows < 200 + width)
      throw std::invalid_argument(
          "native projection scratch exceeds SRAM capacity");
    std::vector<float> y(std::size_t(rows) * columns);
    constexpr unsigned parameter = 32, load = 36, compute = load + width + 16,
                       result = compute + mxm_first_result_offset;
    constexpr unsigned distance =
        hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
    for (unsigned m = 0; m < rows; m += width)
      for (unsigned n = 0; n < columns; n += width) {
        const unsigned batch = std::min(width, rows - m);
        for (unsigned kb = 0; kb < k; kb += width) {
          prepare();
          auto &mem = system_.mem_array(Hemisphere::East);
          auto &icu = system_.icu();
          const bool last = kb + width >= k;
          const auto sb = rtl::vxmath::narrow(bits(scale), rtl::Format::Bf16);
          for (unsigned sl = 0; sl < hw::kTileRows; ++sl)
            for (unsigned l = 0; l < hw::kLanesPerTile; ++l) {
              const unsigned row = sl * hw::kLanesPerTile + l;
              if (tiles.empty()) {
                mem.set_sram_lane_byte(9, sl, 0, l, sb);
                mem.set_sram_lane_byte(10, sl, 0, l, sb >> 8);
                for (unsigned j = 0; j < width; ++j) {
                  const unsigned col = n + width - 1 - j;
                  mem.set_sram_lane_byte(
                      8, sl, j, l,
                      kb + row < k && col < columns
                          ? std::uint8_t(w[(kb + row) * columns + col])
                          : 0);
                }
              }
              for (unsigned t = 0; t < batch; ++t) {
                const auto a = rtl::vxmath::narrow(
                    bits(kb + row < k ? x[(m + t) * k + kb + row] : 0.f),
                    rtl::Format::Bf16);
                mem.set_sram_lane_byte(0, sl, 100 + t, l, a);
                mem.set_sram_lane_byte(1, sl, 100 + t, l, a >> 8);
              }
            }
          auto read = [&](unsigned slice, unsigned row, unsigned stream,
                          unsigned at, unsigned count) {
            const auto q =
                InstructionControlUnit::mem_queue(Hemisphere::East, slice, 0);
            const auto first=at-distance-1+slice/hw::kMemSlicesPerGroup;
            icu.enqueue_mem_macro(q,{first,count,1,1,1,1,0,IcuInductionTarget::MemAddress},
                MemInstruction::Read(row,StreamId::East(stream)).with_delay3());
          };
          MxmProgram p;
          const auto tile = tiles.empty() ? ResidentTile{8, 0, 0}
              : tiles[(n / width) * (k / width) + kb / width];
          read(9, tile.scale_row, p.parameter_streams[0], parameter + 1, 1);
          read(10, tile.scale_row, p.parameter_streams[1], parameter + 1, 1);
          read(tile.slice, tile.row, p.weight_q_stream, load + 1, width);
          read(0, 100, 8, compute + 1, batch);
          read(1, 100, 9, compute + 1, batch);
          auto op = kb == 0 ? (last ? rtl::BackendOperation::DirectOut
                                    : rtl::BackendOperation::Store)
                    : last  ? rtl::BackendOperation::AccOut
                            : rtl::BackendOperation::AccStore;
          p.runs = {
              {MxmStream::Parameter, parameter, 1, 1,
               rtl::ParamLoadInstruction{}.encode()},
              {MxmStream::Load, load, 1, 1, rtl::LoadInstruction{}.encode()},
              {MxmStream::Dequant, load, width, 1,
               rtl::DequantInstruction{}.encode()},
              {MxmStream::Compute, compute, batch, 1,
               rtl::ComputeInstruction{8, false}.encode()},
              {MxmStream::Backend, compute + mxm_backend_offset, batch, 1,
               rtl::BackendInstruction{op, 0, false}.encode({}), 1}};
          if (last)
            for (unsigned b = 0; b < 4; ++b) {
              const unsigned slice = 2 + b;
              const auto q =
                  InstructionControlUnit::mem_queue(Hemisphere::East, slice, 0);
              const auto first=result+distance+1-slice/hw::kMemSlicesPerGroup;
              icu.enqueue_mem_macro(q,{first,batch,1,1,1,1,0,IcuInductionTarget::MemAddress},
                  MemInstruction::Write(200,StreamId::West(16+b)));
            }
          icu.prime_raw_macro_frontends();
          icu.install_mxm_program(p);
          icu.launch_mxm_program(0);
          drain(result + batch + 2 * distance + 50);
          if (last)
            for (unsigned t = 0; t < batch; ++t)
              for (unsigned col = 0; col < width && n + col < columns; ++col) {
                std::uint32_t value = 0;
                for (unsigned b = 0; b < 4; ++b)
                  value |= std::uint32_t(mem.sram_lane_byte(2 + b, col / hw::kLanesPerTile,
                                                            200 + t, col % hw::kLanesPerTile))
                           << (8 * b);
                y[(m + t) * columns + n + col] = std::bit_cast<float>(value);
              }
        }
      }
    return y;
  }

public:
  std::vector<float> ffn(std::span<const float> x, unsigned rows,
                         unsigned hidden, unsigned intermediate,
                         std::span<const std::int8_t> gate,
                         std::span<const std::int8_t> up,
                         std::span<const std::int8_t> down,
                         float scale = 0.03125f) {
    const auto g = projection(x, rows, hidden, gate, intermediate, scale);
    const auto u = projection(x, rows, hidden, up, intermediate, scale);
    const auto activation = swiglu(g, u);
    return projection(activation, rows, intermediate, down, hidden, scale);
  }
  // Quantized KV interface: keys are [head_dim, sequence], values are
  // [sequence, head_dim]. Quantization scales belong to the compiled program.
  std::vector<float>
  attention(std::span<const float> query, unsigned rows, unsigned head_dim,
            std::span<const std::int8_t> keys, unsigned sequence,
            std::span<const std::int8_t> values,
            std::span<const unsigned> valid = {}, float kv_scale = 0.125f) {
    const auto scores =
        projection(query, rows, head_dim, keys, sequence, kv_scale);
    const auto probabilities = softmax(scores, rows, sequence, valid,
                                       1.f / std::sqrt(float(head_dim)));
    return projection(probabilities, rows, sequence, values, head_dim,
                      kv_scale);
  }
  std::vector<float> swiglu(std::span<const float> gate,
                            std::span<const float> up) {
    if (gate.size() != up.size())
      throw std::invalid_argument("SwiGLU shape");
    std::vector<Frame> frames;
    for (std::size_t i = 0; i < gate.size(); i += width) {
      Frame f;
      f.command = chain(8);
      f.command.resident.config.words = {4, 6, 65, 6, 3, 11, 0, 0};
      f.command.immediate[2] = bits(1.f);
      for (unsigned l = 0; l < width && i + l < gate.size(); ++l) {
        f.lhs[l] = gate[i + l];
        f.rhs[l] = up[i + l];
      }
      frames.push_back(f);
    }
    const auto out = execute(frames);
    std::vector<float> result(gate.size());
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = out[i / width][i % width];
    return result;
  }
  std::vector<float> residual(std::span<const float> a,
                              std::span<const float> b) {
    if (a.size() != b.size())
      throw std::invalid_argument("residual shape");
    std::vector<Frame> frames;
    for (std::size_t i = 0; i < a.size(); i += width) {
      Frame f;
      f.command = chain();
      f.command.resident.config.words[0] = 1;
      for (unsigned l = 0; l < width && i + l < a.size(); ++l) {
        f.lhs[l] = a[i + l];
        f.rhs[l] = b[i + l];
      }
      frames.push_back(f);
    }
    const auto out = execute(frames);
    std::vector<float> result(a.size());
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = out[i / width][i % width];
    return result;
  }
  std::vector<float> rmsnorm(std::span<const float> x, unsigned rows,
                             unsigned columns, std::span<const float> gamma,
                             float epsilon = 1.e-5f) {
    if (!rows || !columns || x.size() != std::size_t(rows) * columns ||
        gamma.size() != columns || !(epsilon > 0))
      throw std::invalid_argument("RMSNorm shape/epsilon");
    std::vector<float> y(x.size());
    for (unsigned batch = 0; batch < rows; batch += width) {
      std::vector<Frame> frames(columns);
      for (unsigned c = 0; c < columns; ++c) {
        auto &f = frames[c];
        f.command = chain();
        f.command.resident.config.words[0] = 3;
        f.command.resident.config.words[1] = 25;
        f.command.phase =
            rtl::VxmTile::Phase{c == 0, c + 1 == columns, true, true};
        for (unsigned l = 0; l < width && batch + l < rows; ++l)
          f.lhs[l] = f.rhs[l] = x[(batch + l) * columns + c];
      }
      const auto sum = execute(frames).back();
      Frame inverse;
      inverse.command = chain(4);
      inverse.command.resident.config.words = {35, 17, 0, 7, 0, 0, 0, 0};
      inverse.command.immediate[0] = bits(1.f / columns);
      inverse.command.immediate[1] = bits(epsilon);
      inverse.lhs = sum;
      const auto inv = execute(std::span<const Frame>(&inverse, 1))[0];
      for (unsigned c = 0; c < columns; ++c) {
        auto &f = frames[c];
        f.command = chain();
        f.command.resident.config.words[0] = 3;
        f.command.resident.config.words[1] = 19;
        f.command.immediate[1] = bits(gamma[c]);
        f.rhs = inv;
      }
      const auto output = execute(frames);
      for (unsigned c = 0; c < columns; ++c)
        for (unsigned l = 0; l < width && batch + l < rows; ++l)
          y[(batch + l) * columns + c] = output[c][l];
    }
    return y;
  }
  std::vector<float> softmax(std::span<const float> x, unsigned rows,
                             unsigned columns,
                             std::span<const unsigned> valid = {},
                             float scale = 1.f) {
    if (!rows || !columns || x.size() != std::size_t(rows) * columns ||
        (!valid.empty() && valid.size() != rows) || !(scale > 0))
      throw std::invalid_argument("softmax shape/scale");
    for (auto n : valid)
      if (!n || n > columns)
        throw std::invalid_argument("softmax mask");
    std::vector<float> y(x.size());
    for (unsigned batch = 0; batch < rows; batch += width) {
      std::vector<Frame> frames(columns);
      for (unsigned c = 0; c < columns; ++c) {
        auto &f = frames[c];
        f.command = chain();
        f.command.resident.config.words[0] = 35;
        f.command.immediate[0] = bits(scale);
        f.command.resident.config.words[1] = 29;
        f.command.phase =
            rtl::VxmTile::Phase{c == 0, c + 1 == columns, true, true};
        for (unsigned l = 0; l < width; ++l)
          f.lhs[l] = batch + l < rows && (valid.empty() || c < valid[batch + l])
                         ? x[(batch + l) * columns + c]
                         : -INFINITY;
        // Padded rows must have one finite score to avoid -inf - -inf.
        for (unsigned l = 0; l < width; ++l)
          if (batch + l >= rows)
            f.lhs[l] = 0;
      }
      const auto maximum = execute(frames).back();
      for (auto &f : frames) {
        f.rhs = maximum;
        f.command = chain(8);
        f.command.resident.config.words = {0, 19, 34, 0, 0, 6, 0, 0};
        f.command.immediate[1] = bits(scale);
      }
      const auto exponent = execute(frames);
      for (unsigned c = 0; c < columns; ++c) {
        auto &f = frames[c];
        f.command = chain();
        f.command.resident.config.words[1] = 25;
        f.command.phase =
            rtl::VxmTile::Phase{c == 0, c + 1 == columns, true, true};
        f.lhs = exponent[c];
      }
      Frame inverse;
      inverse.command = chain(4);
      inverse.command.resident.config.words[3] = 6;
      inverse.lhs = execute(frames).back();
      const auto inv = execute(std::span<const Frame>(&inverse, 1))[0];
      for (unsigned c = 0; c < columns; ++c) {
        auto &f = frames[c];
        f.command = chain();
        f.command.resident.config.words[0] = 3;
        f.lhs = exponent[c];
        f.rhs = inv;
      }
      const auto output = execute(frames);
      for (unsigned c = 0; c < columns; ++c)
        for (unsigned l = 0; l < width && batch + l < rows; ++l)
          y[(batch + l) * columns + c] = output[c][l];
    }
    return y;
  }

private:
  void require_idle() const {
    if (!system_.can_load_program())
      throw std::logic_error("native kernel requires an idle program boundary");
  }
  void prepare() {
    require_idle();
    auto &icu = system_.icu();
    icu.reset_compute_program();
    icu.set_program_loading(false);
    icu.set_program_issue_enabled(true);
  }
  void drain(unsigned limit) {
    for (unsigned t = 0; t < limit; ++t) {
      if (transport_) transport_->tick();
      else system_.tick({});
      if (system_.icu().program_queues_done() &&
          system_.common_barrier_resources_drained())
        return;
    }
    throw std::logic_error("native kernel did not drain");
  }
  void mem_at(unsigned slice, unsigned at, MemInstruction ins,
              unsigned &cursor) {
    if (at < cursor)
      throw std::logic_error("native MEM schedule overlap");
    const auto q =
        InstructionControlUnit::mem_queue(Hemisphere::East, slice, 0);
    system_.icu().enqueue_mem_nop(q, at - cursor);
    system_.icu().enqueue_mem(q, ins);
    cursor = at + 1;
  }
  TspSliceSystem &system_;
  C2cDmaSystem *transport_{};
};
} // namespace ftlpu::kernels
