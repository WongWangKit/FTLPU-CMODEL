#include "ftlpu/cmodel.hpp"
#include "ftlpu/icu/port_command_run.hpp"
#include <iostream>

int main() {
  using namespace ftlpu::rtl;
  using ftlpu::MemInstruction;
  ftlpu::CModel model(Config::profile(32));
  // A macro emits four primitive MEM words. COUNT is outside the 32-bit ISA.
  Macro<MemInstruction> store{0, 4, 1, MemInstruction::Write(0, 7).with_delay3(), 1};
  Macro<MemInstruction> read{16, 4, 1, MemInstruction::Read(0, 3).with_delay3(), 1};
  unsigned results = 0;
  for (unsigned cycle = 0; cycle < 40; ++cycle) {
    std::optional<std::uint32_t> word;
    if (auto i = store.at(cycle))
      word = ftlpu::isa::encode_mem_instruction(*i, model.config().mem_depth);
    if (auto i = read.at(cycle))
      word = ftlpu::isa::encode_mem_instruction(*i, model.config().mem_depth);
    std::vector<MemPort::Stream> streams(4);
    for (unsigned row = 0; row < 4; ++row)
      streams[row] = {true, (std::uint64_t(row) << 32) | cycle};
    const auto o = model.mem().tick(word, streams);
    for (unsigned row = 0; row < 4; ++row) {
      if (o.fault[row])
        return 1;
      if (o.read[row].valid) {
        ++results;
        std::cout << "E" << cycle << " SL" << row
                  << " stream=" << unsigned(o.read[row].stream)
                  << " data=" << o.read[row].data << '\n';
      }
    }
  }
  return results == 16 ? 0 : 1;
}
