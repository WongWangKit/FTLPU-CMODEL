#include "ftlpu/system/tsp_slice_system.hpp"
#include <algorithm>
#include <iostream>
#include <memory>
#include <bit>
using namespace ftlpu;
void check(bool ok, const char *s) { if (!ok) throw std::runtime_error(s); }
template<class F> void rejects(F fn, const char *message) {
  try { fn(); } catch (const std::logic_error &) { return; }
  throw std::runtime_error(message);
}
constexpr unsigned S = hw::kTileRows, K = hw::kLanesPerTile, N = S*K;
constexpr unsigned distance = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
constexpr unsigned parameter = 32, load = 36, compute = load+N+16;
constexpr unsigned result = compute + 4*S+13;
std::uint16_t value(unsigned token, unsigned sl, unsigned lane) {
  return std::bit_cast<std::uint32_t>(float(1+token*3+sl*K+lane)) >> 16;
}
MxmProgram identity_program() {
  MxmProgram p;
  p.result_stream = StreamId::West(16).packed();
  p.runs = {
    {MxmStream::Parameter, parameter, 1, 1, rtl::ParamLoadInstruction{}.encode()},
    {MxmStream::Load, load, 1, 1, rtl::LoadInstruction{}.encode(), 0, false, true},
    {MxmStream::Dequant, load, N, 1, rtl::DequantInstruction{}.encode()},
    {MxmStream::Compute, compute, 1, 1, rtl::ComputeInstruction{8,false}.encode(), 0, true, true},
    {MxmStream::Backend, compute+4*S+7, 1, 1,
      rtl::BackendInstruction{rtl::BackendOperation::DirectOut,0,true}.encode({}), 0, true}
  };
  return p;
}
void test_outer_runs() {
  MxmProgram p;
  const auto acc = rtl::BackendInstruction{rtl::BackendOperation::AccStore,9,false}.encode({});
  p.runs = {
    {MxmStream::Load,1,1,1,0,0,false,true,3,8,0,true},
    {MxmStream::Compute,2,1,2,16,0,true,true,3,8,0,true},
    {MxmStream::Backend,2,3,2,acc,1,false,false,3,8,-3}
  };
  auto wire = encode_mxm_program_image({p,3,true});
  const auto image = decode_mxm_program_image(wire);
  check(encode_mxm_program_image(image)==wire, "outer image roundtrip");
  check(wire.at(12)==0x80000011u && wire.at(14)==0x80000003u && wire.at(15)==8 &&
        wire.back()==0xfffffffdu, "outer wire fields");
  MxmProgramQueue queue;
  queue.install(image.program,image.rows,image.weight_buffer);
  queue.launch();
  for (unsigned t=0;t<=22;++t) {
    auto in=queue.tick();
    const auto col=t%8, row=t/8;
    const bool issuing=col==1 || col==3 || col==5;
    check(bool(in.load_enqueue)==(col==0) && bool(in.compute_enqueue)==issuing &&
          bool(in.backend_enqueue)==issuing,"outer cadence");
    if (in.load_enqueue) check(in.load_enqueue->weight_buffer==(row%2==0),"outer Load bank");
    if (issuing) {
      check(in.compute_enqueue->weight_buffer==(row%2==0) &&
            in.compute_enqueue->activation_stream==8,"outer Compute bank");
      check(in.backend_enqueue->address==9-3*row+col/2,"outer acc induction");
    }
    check(in.load_launch==(col==1) && in.compute_launch==(col==2 || col==4 || col==6) &&
          in.backend_launch==in.compute_launch,"outer launch phase");
  }
  check(queue.done() && queue.decoded_macros()==3,"outer descriptor decoded more than once");
  auto bad = wire;
  bad.pop_back();
  rejects([&]{decode_mxm_program_image(bad);},"truncated outer step");
  bad=wire; bad[14]=1;
  rejects([&]{decode_mxm_program_image(bad);},"empty extension");
  auto invalid = [&](auto change) {
    auto q=p;
    change(q.runs);
    rejects([&]{encode_mxm_program_image({q,3,true});},"invalid outer program");
  };
  invalid([](auto& r){r[0].outer_count=0;});
  invalid([](auto& r){r[1].outer_interval=4;});
  invalid([](auto& r){r[2].outer_buffer_toggle=true;});
  invalid([](auto& r){r[0].outer_address_step=1;});
  invalid([](auto& r){r[2].outer_address_step=-5;}); // first and last valid, third tile starts at -1
  invalid([](auto& r){r[1].outer_count=400000;});
  invalid([](auto& r){r[2].outer_interval=UINT32_MAX;});
  invalid([](auto& r){r.push_back({MxmStream::Load,5,1,1,0});});
}
void matrix(unsigned tokens, bool buffer, bool activation_delay3=true, bool direct=false) {
  auto sys = std::make_unique<TspSliceSystem>();
  auto &icu = sys->icu();
  auto &mem = sys->mem_array(Hemisphere::East);
  for (unsigned sl=0;sl<S;++sl) for (unsigned lane=0;lane<K;++lane) {
    if (!direct) {
      mem.set_sram_lane_byte(9,sl,0,lane,0x80);
      mem.set_sram_lane_byte(10,sl,0,lane,0x3f);
    }
    for (unsigned j=0;j<N;++j) {
      const bool one = j == N-1-(sl*K+lane);
      mem.set_sram_lane_byte(8,sl,j,lane,one ? (direct ? 0x80 : 1) : 0);
      if (direct) mem.set_sram_lane_byte(9,sl,j,lane,one ? 0x3f : 0);
    }
    for (unsigned t=0;t<tokens;++t) for (unsigned b=0;b<2;++b)
      // Nonunit row stride exercises separate token addresses.
      mem.set_sram_lane_byte(b,sl,100+3*t,lane,value(t,sl,lane)>>(8*b));
  }
  const auto read = [&](unsigned slice, unsigned row, unsigned stream, unsigned arrival,
                        unsigned count, int step) {
    const auto q = InstructionControlUnit::mem_queue(Hemisphere::East,slice,0);
    const auto at=arrival-distance-1+slice/hw::kMemSlicesPerGroup;
    auto op=MemInstruction::Read(row,StreamId::East(stream)).with_delay3(slice>1 || activation_delay3);
    icu.enqueue_mem_macro(q,{at,count,1,step,1,1,0,IcuInductionTarget::MemAddress},op);
  };
  auto p=identity_program();
  if (direct) {
    read(8,0,rtl::Config::raw_weight_lo,load+1,N,1);
    read(9,0,rtl::Config::raw_weight_hi,load+1,N,1);
  } else {
    read(9,0,p.parameter_streams[0],parameter+1,1,0);
    read(10,0,p.parameter_streams[1],parameter+1,1,0);
    read(8,0,p.weight_q_stream,load+1,N,1);
  }
  read(0,100,8,compute+1,tokens,3); read(1,100,9,compute+1,tokens,3);
  for (unsigned b=0;b<2;++b) {
    const auto q=InstructionControlUnit::mem_queue(Hemisphere::East,2+b,0);
    icu.enqueue_mem_nop(q,result+distance+1);
    icu.enqueue_mem(q,MemInstruction::Write(200,StreamId::West(16+b)));
    if (tokens>1) icu.enqueue_mem_repeat(q,tokens-1,1,1);
  }
  if (direct) {
    std::erase_if(p.runs, [](const auto &r){return r.stream==MxmStream::Parameter;});
    for (auto &r : p.runs) if (r.stream==MxmStream::Dequant)
      r.word=rtl::DequantInstruction{rtl::WeightFormat::Bf16Direct,false}.encode();
  }
  icu.install_mxm_program(p,tokens,buffer); icu.launch_mxm_program(0);
  icu.prime_raw_macro_frontends();
  unsigned outputs=0;
  for (unsigned t=0;t<result+tokens+2*distance+3*S+10;++t) {
    sys->tick({});
    const auto &o=sys->mxm_unit(0).core().output();
    for (unsigned sl=0;sl<S;++sl) {
      const bool expected=t>=result+sl && t<result+sl+tokens;
      check(bool(o.result[sl].values)==expected,"native result cycle");
      if (expected) {
        ++outputs;
        for (unsigned lane=0;lane<K;++lane)
          check(o.result[sl].values->at(lane)==value(t-result-sl,sl,lane),"native identity numeric result");
      }
    }
  }
  check(outputs==S*tokens && sys->mxm_unit(0).idle(),"native result/drain count");
  for (unsigned t=0;t<tokens;++t) for (unsigned sl=0;sl<S;++sl)
    for (unsigned lane=0;lane<K;++lane) for (unsigned b=0;b<2;++b)
      check(mem.sram_lane_byte(2+b,sl,200+t,lane)==std::uint8_t(value(t,sl,lane)>>(8*b)),"result SRAM bytes");
}
// One extended MEM descriptor in the existing packed Macro ABI. The native
// word carries delay3; count/base are patched by the real task frontend.
std::vector<IcuRawImemWord96> mem_macro(MemInstruction ins, unsigned start,
                                      unsigned count, unsigned stride) {
  std::vector<IcuRawImemWord96> words(1);
  words[0].lanes[0]=0x17;
  std::size_t bit=96;
  auto put=[&](std::uint64_t v,unsigned n) {
    for (unsigned i=0;i<n;++i,++bit) {
      if (words.size()<=bit/96) words.emplace_back();
      if ((v>>i)&1) words[bit/96].lanes[(bit%96)/32]|=1u<<(bit%32);
    }
  };
  put(0,3); put(start,32); put(ins.address,std::bit_width(hw::kSramDepthRows-1));
  put(0,1); put(1,1); put(isa::encode_mem_instruction(ins),32);
  put(count,32); put(1,32); put(stride,32); put(1,32); put(1,32); put(0,32); put(1,2);
  return words;
}
void expert_tasks() {
  SystemHardwareConfiguration hardware;
  hardware.routing.enabled=true;
  auto sys=std::make_unique<TspSliceSystem>(hardware);
  auto &icu=sys->icu(); auto &mem=sys->mem_array(Hemisphere::East);
  ExpertMacroTemplateDescriptor t;
  t.output={RoutingElement::BF16,64,N,1,64,{{{0,2,0,200},{0,3,0,200}}}};
  t.mxm_programs.push_back(identity_program());
  VxmCommand reduction;
  reduction.resident.config.active[0]=reduction.resident.config.active[1]=true;
  reduction.resident.config.words[0]=(1u<<3)|(1u<<5);
  reduction.resident.config.words[1]=1u|(3u<<3);
  reduction.immediate[0]=0x3c00;
  reduction.resident.accumulate=true;reduction.resident.interval=16;
  t.vxm_program=VxmProgram{{{compute+100,reduction,true}}};

  RouteAddressDescriptor address;
  address.destination={RoutingElement::BF16,32,N,3,96,{{{0,0,0,100},{0,1,0,100}}}};
  address.source=address.destination;
  auto add=[&](unsigned slice,MemInstruction ins,unsigned start,unsigned count,unsigned stride,
               bool dynamic,bool output) {
    auto qid=InstructionControlUnit::mem_queue(Hemisphere::East,slice,0);
    auto &q=icu.mem_iq(qid);
    q.load_raw_macro(IcuMacroQueueKind::Mem,mem_macro(ins,start,count,stride));
    q.reserve_task_queue(output);
    ExpertTemplateQueue qdesc{0,static_cast<std::uint32_t>(qid)};
    if (dynamic) {
      qdesc.bindings.push_back({0,MacroBindingTarget::InnerCount,MacroTaskParameter::Rows});
      qdesc.bindings.push_back({0,MacroBindingTarget::Operand,
        output ? MacroTaskParameter::OutputBase : MacroTaskParameter::InputBase});
    }
    t.queues.push_back(qdesc);
  };
  for (unsigned b=0;b<2;++b) {
    add(9+b,MemInstruction::Read(0,StreamId::East(t.mxm_programs.front().parameter_streams[b])).with_delay3(),
        parameter-distance+(9+b)/hw::kMemSlicesPerGroup,1,0,false,false);
    add(b,MemInstruction::Read(100,StreamId::East(8+b)).with_delay3(),
        compute-distance,32,3,true,false);
    add(2+b,MemInstruction::Write(200,StreamId::West(16+b)),
        result+distance+1,32,1,true,true);
  }
  add(8,MemInstruction::Read(0,StreamId::East(t.mxm_programs.front().weight_q_stream)).with_delay3(),
      load-distance+8/hw::kMemSlicesPerGroup,N,1,false,false);
  RoutingDescriptor d; d.opcode=RoutingOpcode::ExpertTemplate; d.expert_template=t;
  RoutingDescriptor source, dispatch;
  source.opcode = RoutingOpcode::Address;
  source.address = address;
  dispatch.opcode = RoutingOpcode::Dispatch;
  dispatch.dispatch.context_id = address.context_id;
  dispatch.dispatch.address_template_descriptor_id = 1;
  dispatch.dispatch.block_rows = address.max_rows;
  const auto check_template = [&](const RoutingDescriptor &candidate) {
    validate_routing_descriptor_references({candidate, source, dispatch}, RoutingConfig::isa_version);
  };
  check_template(d);
  // An expert can reserve fixed T/P streams alongside its MEM and resident programs.
  for (const auto kind : {IcuMacroQueueKind::SxmTranspose, IcuMacroQueueKind::SxmPermute}) {
    auto candidate = d;
    auto &q = candidate.expert_template.queues.emplace_back();
    q.kind = static_cast<unsigned>(kind);
    const auto validate = [&] { check_template(candidate); };
    validate();
    const auto copy = decode_routing_descriptors(encode_routing_descriptors({candidate, source, dispatch}));
    check(copy.at(0).expert_template.queues.back().kind == q.kind, "expert SXM queue roundtrip");
    q.index = hw::kHemispheres;
    rejects(validate, "invalid SXM hemisphere accepted");
    q.index = 0;
    q.weight_base = 4;
    rejects(validate, "SXM weight address accepted");
    q.weight_base = 0;
    q.bindings.push_back({0, MacroBindingTarget::InnerCount, MacroTaskParameter::Rows});
    rejects(validate, "SXM task binding accepted");
  }
  for (const auto kind : {IcuMacroQueueKind::Vxm, IcuMacroQueueKind::Mxm, IcuMacroQueueKind::C2cRx}) {
    auto invalid = d;
    invalid.expert_template.queues.push_back({static_cast<unsigned>(kind), 0});
    rejects([&] { check_template(invalid); },
            "non-MEM/SXM program accepted in expert queue list");
  }
  const auto packed=encode_routing_descriptors({d});
  check(packed[0]==0x36554352u,"native MXM/VXM expert descriptor version");
  for (auto version : {0x34554352u, 0x35554352u}) {
    auto invalid=packed;
    invalid[0]=version;
    rejects([&]{decode_routing_descriptors(invalid);},"MXM payload accepted without RCU6 header");
  }
  auto decoded=decode_routing_descriptors(packed);
  t=decoded[0].expert_template;
  check(t.mxm_programs.size()==1 && t.mxm_programs[0].runs[3].per_token,"native expert descriptor roundtrip");
  sys->expert_macros().configure(t,address,nullptr);
  unsigned assignment=0,task_id=1;
  for (const unsigned tokens : {1u,3u,32u}) {
    for (unsigned sl=0;sl<S;++sl) for (unsigned lane=0;lane<K;++lane) {
      mem.set_sram_lane_byte(9,sl,0,lane,0x80); mem.set_sram_lane_byte(10,sl,0,lane,0x3f);
      for (unsigned j=0;j<N;++j) mem.set_sram_lane_byte(8,sl,j,lane,j==N-1-(sl*K+lane));
      for (unsigned r=0;r<tokens;++r) for (unsigned b=0;b<2;++b)
        mem.set_sram_lane_byte(b,sl,100+3*r,lane,value(r+task_id,sl,lane)>>(8*b));
    }
    ExpertTaskContext task;
    task.identity={1,1,task_id}; task.expert_id=task_id%2;
    task.valid_rows=tokens; task.expert_token_count=tokens; task.assignment_base=assignment;
    check(sys->expert_macros().accept_task(task),"expert task accepted");
    sys->expert_macros().input_ready(task);
    bool done=false; unsigned vxm_outputs=0;
    for (unsigned cycle=0;cycle<2000 && !done;++cycle) {
      sys->tick({});
      for(unsigned sl=0;sl<S;++sl)for(const auto &o:sys->vxm_unit().outputs_at(sl)) {
        ++vxm_outputs;
        for(unsigned lane=0;lane<K;++lane)check((unsigned(o.byte_values[lane][0])|(unsigned(o.byte_values[lane][1])<<8))==rtl::fp::fp16(std::bit_cast<std::uint32_t>(float(tokens))),"task-bound native VXM reduction");
      }
      if (auto completed=sys->expert_macros().poll_done()) {
        check(*completed==task.identity,"expert completion identity"); done=true;
      }
    }
    check(done,"expert task timeout");
    check(vxm_outputs==2*S && sys->vxm_unit().idle(),"expert completed before VXM retired");
    for (unsigned r=0;r<tokens;++r) for (unsigned sl=0;sl<S;++sl)
      for (unsigned lane=0;lane<K;++lane) for (unsigned b=0;b<2;++b)
        check(mem.sram_lane_byte(2+b,sl,200+assignment+r,lane)==
          std::uint8_t(value(r+task_id,sl,lane)>>(8*b)),"expert output binding/numeric result");
    check(sys->expert_macros().trace().back().output_segments==tokens*2*S,"expert commit count");
    assignment+=tokens; ++task_id;
  }
}
void progression_checks() {
  // Compare the fast rejection guard against explicit edge enumeration,
  // including reversed order, unequal intervals and per-token expansion.
  MxmProgram p;
  p.runs.resize(2);
  for (unsigned a=1; a<12; ++a)
    for (unsigned b=1; b<12; ++b)
      for (unsigned offset=0; offset<30; ++offset) {
        for (unsigned reverse=0; reverse<2; ++reverse) {
          p.runs[reverse] = {MxmStream::Compute, 7, 4, a, 0, 0, true};
          p.runs[1-reverse] = {MxmStream::Compute, offset+1, 5, b, 0};
          bool conflict = false;
          for (unsigned i=0; i<8; ++i)
            for (unsigned j=0; j<5; ++j)
              conflict |= (7+i*a == offset+1+j*b);
          bool rejected = false;
          try { validate_mxm_program(p,2); }
          catch (const std::invalid_argument&) { rejected = true; }
          check(rejected == conflict, "wrong overlapping macro decision");
        }
      }
  p.runs[0] = {MxmStream::Compute, UINT32_MAX-1, 2, 1, 0};
  p.runs[1] = {MxmStream::Compute, UINT32_MAX, 1, UINT32_MAX, 0};
  rejects([&]{validate_mxm_program(p);},"UINT32_MAX issue overlap was accepted");
  p.runs[1].start = 1;
  validate_mxm_program(p);
}

int main() try {
  progression_checks();
  auto system = std::make_unique<TspSliceSystem>();
  for (unsigned t = 0; t < 4; ++t) system->tick({});
  check(system->mxm_unit(0).idle(), "empty native MXM drains");
  auto rebind=identity_program();
  auto &mxm=system->mxm_unit(0);
  mxm.core().accumulator(0).initialize(0,std::vector<std::uint32_t>(K,0x3f800000));
  rebind.weight_q_stream=6; rebind.parameter_streams={7,8,9,10,11};
  mxm.configure(rebind);
  check(mxm.core().accumulator(0).memory(0)[0]==0x3f800000,"SR rebinding erased accumulator SRAM");
  system.reset();
  matrix(1,false); matrix(3,true); matrix(32,false);
  matrix(1,false,true,true); matrix(3,true,true,true); matrix(32,false,true,true);
  rejects([]{matrix(1,false,false);},"one-hop activation was accepted by native MXM");
  expert_tasks();
  test_outer_runs();
  auto p=identity_program();
  auto explicit_zero = p;
  explicit_zero.runs.front().word = rtl::ParamLoadInstruction{
      rtl::WeightScaleMode::Bf16, rtl::WeightZeroMode::Int8, false}.encode();
  if (hw::config::kMxmZeroPointEnable)
    validate_mxm_program(explicit_zero);
  else
    rejects([&]{validate_mxm_program(explicit_zero);}, "explicit zero allowed on disabled target");
  auto wire=encode_mxm_program_image({p,3,true});
  auto parsed=decode_mxm_program_image(wire);
  check(parsed.program.weight_q_stream==p.weight_q_stream &&
        parsed.program.parameter_streams==p.parameter_streams, "weight ingress binding roundtrip");
  check(parsed.rows==3 && parsed.weight_buffer && parsed.program.runs.size()==5,"native image roundtrip");
  check(wire[0]==0x32584d4e && wire.size()<12+7*p.runs.size(),"packed MXM macro size/version");
  auto oldWire=wire;
  oldWire.front()=0x31584d4e;
  rejects([&]{decode_mxm_program_image(oldWire);},"retired flat MXM image accepted");
  MxmProgram interleaved;
  interleaved.runs={
    {MxmStream::Backend,2,3,2,rtl::BackendInstruction{rtl::BackendOperation::Store,8,false}.encode({}),-2},
    {MxmStream::Backend,3,2,2,rtl::BackendInstruction{rtl::BackendOperation::Store,7,false}.encode({}),-2}
  };
  MxmProgramQueue queue;
  queue.install(interleaved);queue.launch();
  for(unsigned tick=0;tick<=6;++tick) {
    const auto in=queue.tick();
    check(bool(in.backend_enqueue)==(tick>=1 && tick<=5),"macro native enqueue edge");
    if(in.backend_enqueue) check(in.backend_enqueue->address==9-tick,"independent macro address induction");
    check(in.backend_launch==(tick>=2),"macro native launch edge");
  }
  check(queue.done() && queue.decoded_macros()==2,"each interleaved macro must retire after one decode");
  wire.pop_back(); rejects([&]{decode_mxm_program_image(wire);},"truncated image accepted");
  p.runs.push_back(p.runs.front());
  rejects([&]{validate_mxm_program(p);},"overlapping queue launch accepted");
  std::cout << "native MEM-MXM-MEM: 1/3/32 tokens, both buffers, timing and numerics passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "native MXM system test: " << e.what() << '\n'; return 1;
}
