#pragma once
#include "ftlpu/system/icu.hpp"


namespace ftlpu::kernels {
// A block is 32 output columns x 32 input lanes. Each weight page is
// already skewed by 2*tile rows. Do NOT also enable MEM delay3.
struct StreamedFfn {
  using Queues = std::array<std::vector<MemMacro>, InstructionControlUnit::kMemQueuesPerHemisphere * 2>;
  Queues queues;
  MxmProgram mxm;
  VxmProgram vxm;
  static constexpr unsigned width = hw::kPhysicalVectorBytes;
  static constexpr unsigned skew = rtl::Config::compute_hop - 1;
  static constexpr unsigned pitch = width + skew * (hw::kTileRows - 1);
  static constexpr unsigned distance = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
  static constexpr unsigned page[] = {0, 6, 11, 12};
  static std::size_t queue(Hemisphere side, unsigned bank) {
    return InstructionControlUnit::mem_queue(side, bank / 2, bank % 2);
  }
  static unsigned group(unsigned bank) {
    return bank / (2 * hw::kMemSlicesPerGroup);
  }
  void emit(Hemisphere side, unsigned bank, MemInstruction op, unsigned at,
            unsigned count, unsigned ii, int stride, unsigned repeat = 1,
            unsigned period = 1, int advance = 0) {
    queues.at(queue(side,bank)).push_back({
        {at, count, ii, stride, repeat, period, advance,
         IcuInductionTarget::MemAddress}, op});
  }

  auto image(std::size_t q) const {
    return encode_mem_macro_image(queues.at(q), MemMacroEncoding::AffineRun);
  }

  // Two 576->32 projections sharing the activation page, or a single
  // 1536->32 projection with strided row replay. Issue independently to
  // the five MXM queues, with the next weight resident during Compute.
  static StreamedFfn projection(bool down) {
    if (width != 32 || hw::kTileRows != 4 || hw::kMemBanksPerSlice != 2)
      throw std::invalid_argument("streamed FFN requires LPU32");
    StreamedFfn s;
    const auto side = Hemisphere::East;
    constexpr unsigned param = 96, load = 128, compute = 192;
    const unsigned blocks = down ? 48 : 36, per_page = blocks / 4;
    const unsigned reduction = down ? blocks : blocks / 2;
    const unsigned period = down ? 256 : 64, ii = down ? 8 : 1;
    auto read = [](unsigned sr) {return MemInstruction::Read(4,StreamId::East(sr));};
    for (unsigned j=0;j<4;++j) {
      auto bank = page[j];
      s.emit(side,bank,read(s.mxm.weight_q_stream),load-distance+group(bank)+j*per_page*period,
             pitch,1,1,per_page,period,pitch);
    }
    // The parameter consumer advances three clocks per tile. Repeat a
    // scale row across the skew window, one row per block.
    for (unsigned b=1;b<=3;++b)
      s.emit(side,b,read(s.mxm.parameter_streams[b-1]),param-distance,
             8,1,0,blocks,period,1);
    for (unsigned b=4;b<=5;++b) {
      if (down) {
        for (unsigned i=0;i<blocks;++i)
          s.emit(side,b,MemInstruction::Read(4+i*width,StreamId::East(b)),
                 compute-distance+i*period,hw::kTileRows,skew,0,width,ii,1);
      } else {
        for (unsigned i=0;i<blocks;i+=reduction)
          s.emit(side,b,read(b),compute-distance+i*period,pitch,1,1,reduction,period,pitch);
      }
    }
    s.mxm.result_stream = StreamId::West(0).packed();
    for (unsigned b=7;b<=10;++b)
      s.emit(side,b,MemInstruction::Write(4,StreamId::West(b-7)),
             compute+mxm_first_result_offset+distance+1-group(b)+(reduction-1)*period,
             width,ii,1,blocks/reduction,reduction*period,width);
    for (unsigned i=0;i<blocks;++i) {
      const unsigned t=i*period, buffer=i%2;
      const auto op=i%reduction==0 ? rtl::BackendOperation::Store :
          i%reduction==reduction-1 ? rtl::BackendOperation::AccOut : rtl::BackendOperation::AccStore;
      auto& r=s.mxm.runs;
      r.push_back({MxmStream::Parameter,t+param,1,1,buffer});
      r.push_back({MxmStream::Load,t+load,1,1,buffer<<1});
      r.push_back({MxmStream::Dequant,t+load,width,1,buffer});
      r.push_back({MxmStream::Compute,t+compute,width,ii,8u|buffer});
      r.push_back({MxmStream::Backend,t+compute+mxm_backend_offset,width,ii,
                   rtl::BackendInstruction{op,0,false}.encode({}),1});
    }
    return s;
  }

  static void bind_swiglu(VxmSlice& vxm) {
    vxm.configure_registered_output(true);
    for (auto b : {3, 7})
      vxm.configure_output_block_destination(b, Hemisphere::West);
  }

  // Two mirrored 8-stage chains. One resident command, two disjoint
  // stream groups, low and high result halves on adjacent clocks.
  static StreamedFfn swiglu() {
    if (width != 32 || hw::kTileRows != 4 || hw::kMemBanksPerSlice != 2)
      throw std::invalid_argument("streamed FFN requires LPU32");
    StreamedFfn s;
    VxmCommand c;
    auto& r=c.resident;
    auto& g=r.config.global;
    g.chain=2;g.compute=rtl::Format::Fp32;g.lhs=g.rhs=rtl::Format::Bf16;
    r.config.active.fill(true);
    r.config.words={4,6,65,6,3,11,0,0};
    c.immediate[2]=0x3f800000;
    r.output_each=true;
    constexpr unsigned count=768, interval=48;
    r.count=count;r.interval=interval;
    // Earliest resident issue is 19 cycles before the first stream arrives.
    // The RTL queues repeat the instruction; the resident repeats its tokens.
    s.vxm.runs.push_back({84,c,false});
    // RTL bank launch 100 -> SRAM sampling 101 -> tile acceptance 103.
    // Program writes on the first (low) of two registered FP32 beats.
    for(unsigned b=0;b<8;++b)
      s.emit(Hemisphere::East,b,MemInstruction::Read(4,StreamId::West(b<4?b:b+12)),
             101+8*(b/4),count,interval,1);
    for(unsigned b=0;b<4;++b)
      s.emit(Hemisphere::West,b,MemInstruction::Write(4,StreamId::East(6+8*(b/2)+b%2)),
             136+8*(b/2),2,1,1,count,interval,2);
    return s;
  }
};
} // namespace ftlpu::kernels
