#include "ftlpu/system/tsp_slice_system.hpp"

#include <iostream>
#include <stdexcept>

using namespace ftlpu;
namespace {
constexpr auto K = hw::kLanesPerTile;
constexpr auto S = hw::kTileRows;
constexpr auto distance_to_mem = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
constexpr auto beats = S * K;
constexpr std::size_t source_row = 0, scratch_row = beats + S, result_row = 2*(beats+S);
static_assert(result_row + beats <= hw::kSramDepthRows);

void check(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

std::uint16_t value(std::size_t row, std::size_t sl, std::size_t lane)
{
    return static_cast<std::uint16_t>(0x3400u + (row*S + sl)*K + lane);
}

// Real MEM program. The two bytes occupy different slices in MEM group zero.
// SR names are local fabric directions and work on either hemisphere.
void program_identity_mxm(TspSliceSystem& system, std::size_t compute)
{
    auto& icu = system.icu();
    constexpr unsigned parameter=28, load=32;
    for (std::size_t sl=0;sl<S;++sl) for (std::size_t lane=0;lane<K;++lane) {
        system.initialize_mem_sram_lane_byte(Hemisphere::East,9,sl,0,lane,0x80);
        system.initialize_mem_sram_lane_byte(Hemisphere::East,10,sl,0,lane,0x3f);
        for (std::size_t j=0;j<beats;++j)
            system.initialize_mem_sram_lane_byte(Hemisphere::East,8,sl,j,lane,j==beats-1-(sl*K+lane));
    }
    MxmProgram p;
    for (unsigned slice=8;slice<=10;++slice) {
        auto q=InstructionControlUnit::mem_queue(Hemisphere::East,slice,0);
        icu.enqueue_mem_nop(q,(slice==8?load:parameter)-distance_to_mem+slice/hw::kMemSlicesPerGroup);
        const auto stream = slice==8 ? p.weight_q_stream : p.parameter_streams[slice-9];
        icu.enqueue_mem(q,MemInstruction::Read(0,StreamId::East(stream)).with_delay3());
        if(slice==8) icu.enqueue_mem_repeat(q,beats-1,1,1);
    }
    p.result_stream=StreamId::West(16).packed();
    p.runs={
        {MxmStream::Parameter,parameter,1,1,rtl::ParamLoadInstruction{}.encode()},
        {MxmStream::Load,load,1,1,rtl::LoadInstruction{}.encode()},
        {MxmStream::Dequant,load,beats,1,rtl::DequantInstruction{}.encode()},
        {MxmStream::Compute,static_cast<unsigned>(compute),beats,1,rtl::ComputeInstruction{}.encode()},
        {MxmStream::Backend,static_cast<unsigned>(compute+4*S+7),beats,1,
            rtl::BackendInstruction{rtl::BackendOperation::DirectOut,0,true}.encode({})}
    };
    icu.install_mxm_program(p); icu.launch_mxm_program(0);
}

void run(Hemisphere side, bool from_mxm)
{
    auto system = std::make_unique<TspSliceSystem>();
    auto& icu = system->icu();
    constexpr std::size_t compute = 32+beats+16;
    const std::size_t read = from_mxm ? compute-distance_to_mem : 4;
    const auto transpose = from_mxm ? compute+4*S+14 : read+distance_to_mem;
    if (from_mxm) program_identity_mxm(*system,compute);
    const auto save = transpose+K+distance_to_mem;
    const auto load = save+beats+S+2;
    const auto rotate = load+distance_to_mem;
    const auto write = rotate+sxm_config::rotate_latency+distance_to_mem;
    const auto output_read = write+beats+S;
    for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t r = 0; r < beats; ++r)
            for (std::size_t sl = 0; sl < S; ++sl)
                for (std::size_t lane = 0; lane < K; ++lane)
                    system->initialize_mem_sram_lane_byte(side,p,sl,source_row+r,lane,
                        static_cast<std::uint8_t>(value(r,sl,lane) >> (8*p)));

        const auto src = InstructionControlUnit::mem_queue(side,p,0);
        const auto tmp = InstructionControlUnit::mem_queue(side,2+p,0);
        auto emit=[&](auto q, std::size_t at, std::size_t count, std::int64_t step,
                      std::size_t outer, std::int64_t stride, MemInstruction op) {
            icu.enqueue_mem_macro(q,{at,count,1,step,outer,count,stride,IcuInductionTarget::MemAddress},op);
        };
        emit(src,read,beats,1,1,0,MemInstruction::Read(source_row,StreamId::East((from_mxm ? 0 : 16)+p)).with_delay3(from_mxm));
        emit(src,write,K,S,S,1,MemInstruction::DiagonalWrite(result_row,StreamId::West(6+p)));
        emit(src,output_read,K,S,S,1,MemInstruction::Read(result_row,StreamId::East(24+p)));
        emit(tmp,save,K,S,S,1,MemInstruction::Write(scratch_row,StreamId::West(2+p)));
        for (std::size_t h=0; h<S; ++h)
            emit(tmp,load+h*K,K,S,1,0,MemInstruction::DiagonalRead(scratch_row+(S-h)%S,StreamId::East(20+p)));
    }
    icu.prime_raw_macro_frontends();
    const auto t = SxmInstruction::LocalTranspose({(from_mxm ? StreamId::West(16) : StreamId::East(16)).packed()}, {StreamId::West(2).packed()});
    icu.enqueue_sxm_transpose_nop(side,transpose);
    for (std::size_t block=0;block<S;++block) {
        if(block) icu.enqueue_sxm_transpose_nop(side,K-1);
        icu.enqueue_sxm_transpose(side,t);
    }
    icu.enqueue_sxm_permute_nop(side,rotate);
    for (std::size_t block=0;block<S;++block)
        for (std::size_t i=0;i<K;++i)
            icu.enqueue_sxm_permute(side,SxmInstruction::VectorRotate({StreamId::East(20).packed()},
                {StreamId::West(6).packed()},(S-block)%S));
    const auto out = system->sxm_unit(side).ports().output_column(StreamDirection::West);
    TspSliceSystem::LogSinks sinks{};
    sinks.capture_mem_trace = true;
    std::size_t read_segments = 0, written_segments = 0;
    const auto drain = hw::kHemispheres*system->stream_fabric(side).column_count()+2;
    for (std::size_t cycle=0; cycle<output_read+beats+S+drain; ++cycle) {
        system->tick(sinks);
        const auto& mem = system->mem_array(side);
        for (const auto& transfer : mem.executed_transfers()) {
            if (transfer.kind == MemArrayModel::MemTransfer::Kind::StoreStreamToSram
                && transfer.mem_slice < 2) {
                const auto first = write + transfer.tile;
                check(cycle >= first && cycle < first+beats,"diagonal write cycle");
                const auto beat = cycle-first;
                const auto source_sl = (transfer.tile+beat/K)%S;
                check(transfer.bank == 0 && transfer.address == result_row+(beat%K)*S+source_sl,
                    "wrong destination SL or diagonal write address");
                ++written_segments;
            }
            if (transfer.kind != MemArrayModel::MemTransfer::Kind::LoadSramToStream
                || (transfer.mem_slice != 2 && transfer.mem_slice != 3)) continue;
            const auto first = load + transfer.tile;
            check(cycle >= first && cycle < first + beats, "diagonal read sampling cycle");
            const auto beat = cycle-first;
            const auto row_group = scratch_row + (beat%K)*S;
            const auto phase = (S+transfer.tile-beat/K)%S;
            check(transfer.bank == 0 && transfer.address == row_group+phase,
                "diagonal SRAM row or bank");
            ++read_segments;
        }
        for (std::size_t sl=0; sl<S; ++sl) {
            const auto first=rotate+sxm_config::rotate_latency+sl;
            const bool active=cycle>=first && cycle<first+beats;
            for (std::size_t p=0; p<2; ++p)
                for (std::size_t lane=0; lane<K; ++lane) {
                    const auto cell=system->stream_fabric(side).cell(out,sl,lane,StreamId::West(6+p));
                    check(cell.valid==active,"unexpected vector Permute output cycle");
                    if (active) {
                        const auto i=cycle-first, src=(sl+i/K)%S;
                        const auto expected=value(sl*K+lane,src,i%K);
                        check(cell.data==static_cast<std::uint8_t>(expected>>(8*p)),
                            "wrong rotated segment or local transpose");
                    }
                    const auto column = mem.ports().output_column(p,StreamDirection::East);
                    const auto data = system->stream_fabric(side).cell(column,sl,lane,StreamId::East(24+p));
                    const auto first_row = output_read+sl;
                    const bool row_valid = cycle>=first_row && cycle<first_row+beats;
                    check(data.valid==row_valid,"dense transpose read cycle");
                    if (row_valid) {
                        // For output (r,c), the reference is exactly input (c,r).
                        const auto r = cycle-first_row;
                        const auto expected = value(sl*K+lane,r/K,r%K);
                        check(data.data==static_cast<std::uint8_t>(expected>>(8*p)),
                            "dense matrix transpose mismatch");
                    }
                }
        }
    }

    check(read_segments == 2*beats*S && written_segments == 2*beats*S,"missing diagonal transfer");
    for (std::size_t i=0; i<beats; ++i)
        for (std::size_t sl=0; sl<S; ++sl)
            for (std::size_t lane=0; lane<K; ++lane)
                for (std::size_t p=0; p<2; ++p) {
                    const auto mid=value(i/K*K+lane,sl,i%K);
                    const auto src=(sl+i/K)%S;
                    const auto expected=value(sl*K+lane,src,i%K);
                    const auto local_row=(i%K)*S+i/K;
                    check(system->read_mem_sram_lane_byte(side,2+p,sl,scratch_row+local_row,lane)
                        ==static_cast<std::uint8_t>(mid>>(8*p)), "intermediate SRAM value");
                    check(system->read_mem_sram_lane_byte(side,p,sl,result_row+(i%K)*S+src,lane)
                        ==static_cast<std::uint8_t>(expected>>(8*p)), "destination SRAM value");
                }
    check(icu.program_queues_done() && system->program_resources_drained(),"system failed to drain");
}

// A FIFO target transfers the same matrix in one T instruction. No MEM
// scratch area, diagonal commands or P instructions are scheduled here.
void run_fifo(Hemisphere side, bool from_mxm)
{
    auto system = std::make_unique<TspSliceSystem>();
    auto& icu = system->icu();
    constexpr std::size_t compute = 32+beats+16;
    const auto read = from_mxm ? compute-distance_to_mem : 4;
    const auto issue = from_mxm ? compute+4*S+14 : read+distance_to_mem;
    const auto first = issue + beats + ((S & (S-1)) != 0);
    const auto write = first + distance_to_mem;
    if (from_mxm) program_identity_mxm(*system,compute);
    for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t row = 0; row < beats; ++row)
            for (std::size_t sl = 0; sl < S; ++sl)
                for (std::size_t lane = 0; lane < K; ++lane)
                    system->initialize_mem_sram_lane_byte(side,p,sl,source_row+row,lane,
                        static_cast<std::uint8_t>(value(row,sl,lane) >> (8*p)));
        const auto q = InstructionControlUnit::mem_queue(side,p,0);
        icu.enqueue_mem_macro(q,{read,beats,1,1,1,beats,0,IcuInductionTarget::MemAddress},
            MemInstruction::Read(source_row,StreamId::East((from_mxm ? 0 : 16)+p)).with_delay3(from_mxm));
        icu.enqueue_mem_macro(q,{write,beats,1,1,1,beats,0,IcuInductionTarget::MemAddress},
            MemInstruction::Write(result_row,StreamId::West(2+p)));
    }
    icu.prime_raw_macro_frontends();
    icu.enqueue_sxm_transpose_nop(side,issue);
    icu.enqueue_sxm_transpose(side,SxmInstruction::FifoTranspose(
        {(from_mxm ? StreamId::West(16) : StreamId::East(16)).packed()}, {StreamId::West(2).packed()}));
    const auto out = system->sxm_unit(side).ports().output_column(StreamDirection::West);
    const auto drain = hw::kHemispheres*system->stream_fabric(side).column_count()+2;
    for (std::size_t cycle = 0; cycle < write+beats+S+drain; ++cycle) {
        system->tick(TspSliceSystem::LogSinks{});
        for (std::size_t sl = 0; sl < S; ++sl)
            for (std::size_t lane = 0; lane < K; ++lane)
                for (std::size_t p = 0; p < 2; ++p) {
                    const auto cell = system->stream_fabric(side).cell(out,sl,lane,StreamId::West(2+p));
                    check(cell.valid == (cycle >= first+sl && cycle < first+sl+beats), "FIFO SR timing");
                    if (cell.valid) {
                        const auto row = cycle-first-sl;
                        check(cell.data == static_cast<std::uint8_t>(value(sl*K+lane,row/K,row%K) >> (8*p)),
                            "FIFO SR transpose");
                    }
                }
    }
    for (std::size_t row = 0; row < beats; ++row)
        for (std::size_t sl = 0; sl < S; ++sl)
            for (std::size_t lane = 0; lane < K; ++lane)
                for (std::size_t p = 0; p < 2; ++p)
                    check(system->read_mem_sram_lane_byte(side,p,sl,result_row+row,lane)
                        == static_cast<std::uint8_t>(value(sl*K+lane,row/K,row%K) >> (8*p)), "FIFO MEM result");
    check(icu.program_queues_done() && system->program_resources_drained(), "FIFO system failed to drain");
}

void check_packets()
{
    const auto store = MemInstruction::DiagonalWrite(result_row+S-1,StreamId::West(6));
    const auto decoded = isa::decode_mem_instruction(isa::encode_mem_instruction(store));
    check(decoded.opcode==store.opcode && decoded.address==store.address && decoded.stream==store.stream,
        "native diagonal write");
    const auto read = MemInstruction::DiagonalRead(scratch_row+S-1,StreamId::West(3));
    const auto native = isa::decode_mem_instruction(isa::encode_mem_instruction(read));
    check(native.opcode == read.opcode && native.address == read.address
        && native.stream == read.stream,"native diagonal read");
    for (auto planes : {1u, 2u}) {
        const auto op = SxmInstruction::VectorRotate({0},{4},S-1,planes);
        const auto raw = isa::decode_sxm_instruction(isa::encode_sxm_instruction(op));
        check(raw.opcode==op.opcode && raw.shift_distance==S-1 && raw.src_streams==op.src_streams,"raw rotate");
        auto packet=isa::encode_sxm_packet(op);
        check(packet.size()==1 && isa::decode_sxm_packet(packet).shift_distance==op.shift_distance,"native SXM rotation");
    }
}
} // namespace

int main()
try {
    check_packets();
    // This identity-MXM fixture uses the 4 x 8 MXM stream assignment.
    // Other geometries source the same BF16 vectors directly from MEM.
    run(Hemisphere::East,S == 4 && K == 8);
    run(Hemisphere::West,false);
    if constexpr (hw::config::kSxmUseFifo) {
        run_fifo(Hemisphere::East,S == 4 && K == 8);
        run_fifo(Hemisphere::West,false);
        std::cout << "FIFO transpose -> SRAM: byte values and cycles passed\n";
    }
    std::cout << "local transpose -> SRAM -> vector rotate: byte values, addresses and cycles passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
