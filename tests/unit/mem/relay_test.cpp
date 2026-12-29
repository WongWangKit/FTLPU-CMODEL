#include "ftlpu/mem/mem_array.hpp"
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
}
int main()
{
    for (const auto tiles : {1,2,4,7,20,64}) check(tiles);
}
