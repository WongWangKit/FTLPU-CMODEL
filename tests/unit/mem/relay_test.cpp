#include "ftlpu/mem/mem_array.hpp"
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace ftlpu;
using Slot = MemArrayModel::InstructionSlot;
struct Stage { Slot execute, d1, d2; };

// Independent one-register-at-a-time model. Test phase changes with two
// channels: one leaves long mode while its neighbour is still in flight.
void check(std::size_t tiles)
{
    std::mt19937 rng(698 + tiles);
    MemArrayModel::Bank bank(tiles, 256, 2);
    unsigned rejected = 0;
    for (unsigned trial=0; trial<400; ++trial) {
        bank.reset_execution_state();
        std::vector<Stage> stages(tiles*2);
        const unsigned change = 4*tiles + trial%9;
        for (unsigned edge=0; edge<change+6*tiles; ++edge) {
            for (unsigned ch=0; ch<2; ++ch) {
                if (edge>change+2*tiles || rng()%5==0) continue;
                const bool slow = edge<change ? trial%5!=0 : rng()%2;
                auto op = MemInstruction::Read(rng()%256, ch).with_delay3(slow);
                op.transport_generation = trial+1;
                op.routing_transfer = edge+1;
                auto& head = stages[ch*tiles].execute;
                if (head || !bank.issue(ch,op) || bank.issue(ch,op))
                    throw std::logic_error("invalid MEM admission");
                head = op;
            }
            bool live = false;
            for (std::size_t i=0; i<stages.size(); ++i) {
                const auto& reg = stages[i];
                live |= bool(reg.execute || reg.d1 || reg.d2);
                auto& x = bank.instruction(i/tiles, i%tiles);
                if (bool(x) != bool(reg.execute) ||
                    (x && (reg.execute->address != x->address || reg.execute->delay3 != x->delay3 ||
                           reg.execute->stream != x->stream || x->transport_generation != trial+1 ||
                           reg.execute->routing_transfer != x->routing_transfer)))
                    throw std::logic_error("MEM relay diverged");
            }
            if (bank.busy() != live || bank.busy([](auto&){ return true; }) != live)
                throw std::logic_error("MEM idle mismatch");
            std::size_t cursor = 0, callbacks = 0;
            const auto next = [&] {
                while (cursor < stages.size() && !stages[cursor].execute) ++cursor;
            };
            next();
            bank.execute(
                [&](std::size_t tile, const MemInstruction& op) {
                    if (cursor == stages.size() || cursor % tiles != tile ||
                        cursor / tiles != op.stream ||
                        op.routing_transfer != stages[cursor].execute->routing_transfer)
                        throw std::logic_error("MEM callback order");
                    ++cursor;
                    ++callbacks;
                    next();
                },
                [&](auto, const auto&, const auto&) { --callbacks; },
                [](auto, const auto&, auto) { throw std::logic_error("unissued write"); });
            if (cursor != stages.size() || callbacks) throw std::logic_error("MEM missing read");
            bool conflict = false;
            for (unsigned ch=0; ch<2; ++ch) {
                const auto base = ch*tiles;
                for (std::size_t t=tiles-1; t; --t) {
                    auto& stage = stages[base+t];
                    auto input = stages[base+t-1].execute;
                    if (input && !input->delay3 && (stage.d1 || stage.d2)) conflict = true;
                    stage = Stage{input && !input->delay3 ? input : stage.d2,
                                  input && input->delay3 ? input : Slot{}, stage.d1};
                }
                stages[base].execute.reset();
            }
            try {
                bank.advance();
            } catch (const StaticScheduleError&) {
                if (!conflict) throw;
                ++rejected;
                break;
            }
            if (conflict) throw std::logic_error("missed unsafe MEM short transition");
        }
    }
    if (tiles>1 && !rejected) throw std::logic_error("negative case not reached");
}
void page_boundaries()
{
    for (std::size_t tiles : {1, 3, 20, 63, 64}) {
        Sram mem(tiles, 720);
        const auto width = Sram::kBytesPerTileSegment;
        StreamPayloadTileSegment zero{};
        for (std::size_t i = 0; i < tiles * 720; ++i) {
            const auto tile = i % tiles, row = i / tiles;
            auto values = zero;
            if (mem.read_segment(tile, row) != zero)
                throw std::logic_error("unallocated SRAM content");
            if (i % 3 == 0) mem.write_segment(tile, row, zero);
            for (std::size_t lane = 0; lane < width; ++lane)
                values[lane] = std::uint8_t(i * 13 + lane);
            if (i % 2) mem.write_segment(tile, row, values);
            else for (std::size_t lane = 0; lane < width; ++lane)
                mem.set_byte(row, tile * width + lane, values[lane]);
        }
        for (std::size_t i = 0; i < tiles * 720; ++i) {
            const auto tile = i % tiles, row = i / tiles;
            auto values = mem.read_segment(tile, row);
            for (std::size_t lane = 0; lane < width; ++lane) {
                if (values[lane] != std::uint8_t(i * 13 + lane) ||
                    values[lane] != mem.byte(row, tile * width + lane))
                    throw std::logic_error("SRAM segment crossed row/page");
            }
        }
        mem.set_active_rows(719);
        bool bad_row = false, bad_tile = false;
        try { mem.write_segment(0, 719, zero); }
        catch (const std::out_of_range&) { bad_row = true; }
        try { mem.read_segment(tiles, 0); }
        catch (const std::out_of_range&) { bad_tile = true; }
        if (!bad_row || !bad_tile) throw std::logic_error("SRAM range check");
        mem.clear();
        if (mem.read_segment(tiles - 1, 718) != zero) throw std::logic_error("SRAM clear");
    }
}

void queues()
{
    auto mem = std::make_unique<MemArrayModel>();
    StreamRegisterFabric fabric(hw::kMemBoundaryStreamRegisterColumns);
    const auto edge = [&] {
        fabric.begin_cycle();
        mem->evaluate(fabric);
        fabric.commit_cycle();
    };

    constexpr std::size_t s = hw::kMemSliceColumns - 1, b = hw::kMemBanksPerSlice - 1;
    constexpr std::size_t count = 540, depth = 87;
    auto submit = [&](std::size_t i) {
        mem->enqueue_instruction(s,b,MemInstruction::Read(i % 32,StreamId::East(0)));
        mem->enqueue_instruction(0,0,MemInstruction::Read((i+9) % 32,StreamId::West(1)));
    };
    for (std::size_t i=0; i<depth; ++i) submit(i);
    std::size_t n = 0;
    for (std::size_t t=0; t<count+hw::kTileRows; ++t) {
        if (t+depth<count) submit(t+depth);
        edge();
        bool last = false;
        for (auto& x : mem->executed_transfers()) {
            if (last && x.mem_slice==0) throw std::logic_error("MEM queue reordering");
            last = x.mem_slice==s;
            if (x.mem_slice!=(last?s:0) || x.bank!=(last?b:0) || t<x.tile ||
                t-x.tile>=count || x.address!=(t-x.tile+(last?0:9))%32)
                throw std::logic_error("live MEM channel lost FIFO order");
            ++n;
        }
    }
    if (n!=2*count*hw::kTileRows || !mem->idle()) throw std::logic_error("MEM drain");
    if (!mem->acquire_routing_bank(s,b,12)) throw std::logic_error("cannot acquire idle MEM bank");
    auto gather = MemInstruction::Gather(2,3);
    gather.routing_owner = 12;
    mem->enqueue_instruction(s,b,gather);
    for (int i=0; i<11; ++i) {
        edge();
        if (mem->idle() || !mem->executed_transfers().empty())
            throw std::logic_error("Gather did not wait for address");
    }
    if (!mem->push_gather_address(s,b,7,12,88)) throw std::logic_error("Gather address");
    for (std::size_t i=0; i<hw::kTileRows; ++i) {
        edge();
        const auto& tr=mem->executed_transfers();
        if (tr.size()!=1 || tr[0].tile!=i || tr[0].address!=7 || tr[0].vector_tag!=88)
            throw std::logic_error("Gather did not wake");
    }
    mem->release_routing_bank(s,b,12);
    submit(7);
    edge();
    submit(8);
    mem->reset_execution_state();
    edge();
    if (!mem->idle() || !mem->executed_transfers().empty())
        throw std::logic_error("stale MEM state after reset");
}
}
int main()
{
    page_boundaries();
    queues();
    for (const auto tiles : {1,2,4,7,20,63,64}) check(tiles);
    try {
        MemArrayModel::Bank invalid(65, 256, 2);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::logic_error("accepted unsupported SRAM geometry");
}
