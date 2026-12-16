#include "ftlpu/mem/mem_array.hpp"
#include "ftlpu/core/instruction_codec.hpp"
#include <iostream>
#include <memory>
#include <vector>
using namespace ftlpu;
static void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
struct Issued { std::size_t cycle; MemInstruction instruction; };
static void run(const std::vector<Issued>& schedule) {
    auto mem = std::make_unique<MemArrayModel>(MemStreamPortMap::BetweenBoundaries());
    StreamRegisterFabric fabric(hw::kMemBoundaryStreamRegisterColumns);
    const auto sr = StreamId::East(5);
    const auto col = mem->ports().output_column(0, sr.direction());
    for (std::size_t sl=0; sl<hw::kTileRows; ++sl)
        for (std::size_t row=0; row<32; ++row)
            for (std::size_t l=0; l<hw::kLanesPerTile; ++l)
                mem->set_sram_lane_byte(0,0,sl,row,l, std::uint8_t(row*3+l));
    const auto end=schedule.back().cycle+3*hw::kTileRows+3;
    for (std::size_t t=0;t<end;++t) {
        for (const auto& q:schedule) if(q.cycle==t) mem->enqueue_instruction(0,0,q.instruction);
        fabric.begin_cycle();mem->evaluate(fabric);fabric.commit_cycle();
        for (std::size_t sl=0;sl<hw::kTileRows;++sl) {
            const MemInstruction* expected=nullptr;
            for (const auto& q:schedule)
                if(t==q.cycle+(q.instruction.delay3?3:1)*sl) {
                    require(!expected,"test schedule collision");expected=&q.instruction;
                }
            const auto data=fabric.cell(col,sl,0,sr);
            require(data.valid==bool(expected),"MEM instruction arrival/valid mismatch");
            if(expected) {
                auto row=expected->address;
                if(is_diagonal_mem_access(expected->opcode))
                    row=row/hw::kTileRows*hw::kTileRows+(row%hw::kTileRows+sl)%hw::kTileRows;
                for(std::size_t l=0;l<hw::kLanesPerTile;++l)
                    require(fabric.cell(col,sl,l,sr).data==std::uint8_t(row*3+l),"MEM delay3 payload/address mismatch");
            }
        }
        bool pending=false;
        for(const auto& q:schedule)
            if(q.cycle<=t && t<q.cycle+(q.instruction.delay3?3:1)*(hw::kTileRows-1))pending=true;
        require(mem->idle()==!pending,"MEM drain omitted a relay slot");
        require(mem->compute_idle()==!pending,"MEM compute drain omitted a relay slot");
        require(mem->routing_bank_idle(0,0)==!pending,"routing bank became available before relay drain");
    }
}
int main() { try {
    auto read=MemInstruction::Read(4,StreamId::East(5));
    auto long_read=read.with_delay3();
    for(auto instruction : {long_read, MemInstruction::WriteTap(6,StreamId::West(3)).with_delay3(),
         MemInstruction::DiagonalRead(6,StreamId::East(5)).with_delay3(),
         MemInstruction::DiagonalWrite(6,StreamId::East(5)).with_delay3(),
         MemInstruction::Gather(StreamId::East(5),StreamId::East(0)).with_delay3()}) {
        auto bits=isa::encode_mem_instruction(instruction);
        require((bits&(1ULL<<30))!=0,"missing delay3 encoding");
        auto decoded=isa::decode_mem_instruction(bits);
        require(decoded.delay3 && decoded.opcode==instruction.opcode && decoded.stream==instruction.stream,
                "delay3 codec round trip");
    }
    run({{0,long_read},{1,long_read},{2,long_read},{5,long_read}});
    run({{0,read},{1,long_read}});
    run({{0,long_read},{1+2*(hw::kTileRows-1),read}});
    run({{0,MemInstruction::DiagonalRead(6,StreamId::East(5)).with_delay3()}, {2,long_read}});
    auto mem=std::make_unique<MemArrayModel>(MemStreamPortMap::BetweenBoundaries());
    StreamRegisterFabric f(hw::kMemBoundaryStreamRegisterColumns);
    mem->enqueue_instruction(0,0,long_read); f.begin_cycle();mem->evaluate(f);f.commit_cycle();
    mem->reset_execution_state();require(mem->idle(),"reset retained relays");
    for(std::size_t t=0;t<3*hw::kTileRows;++t) {f.begin_cycle();mem->evaluate(f);f.commit_cycle();require(mem->executed_instructions().empty(),"reset leaked an instruction");}
    bool rejected=false;
    try {run({{0,long_read},{1,read}});}catch(const StaticScheduleError&){rejected=true;}
    require(rejected,"unsafe mode switch was accepted");
    std::cout<<"MEM delay3 timing, codec, drain and reset passed\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;} }
