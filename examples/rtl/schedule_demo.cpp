#include "ftlpu/cmodel.hpp"
#include "ftlpu/icu/port_command_run.hpp"
#include <iostream>

#include <type_traits>

template<typename Word = ftlpu::rtl::MemPort::Word>
Word example_data(std::uint64_t bits) {
  if constexpr (std::is_integral_v<Word>) return bits;
  else {
    Word bytes{};
    for (std::size_t i=0; i<8 && i<bytes.size(); ++i)
      bytes[i] = std::uint8_t(bits >> (8*i));
    return bytes;
  }
}

template<typename Word>
void print_data(const Word& value) {
  if constexpr (std::is_integral_v<Word>) std::cout << value;
  else for (auto byte : value) std::cout << ' ' << unsigned(byte);
}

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
      streams[row] = {true, example_data((std::uint64_t(row) << 32) | cycle)};
    const auto o = model.mem().tick(word, streams);
    for (unsigned row = 0; row < 4; ++row) {
      if (o.fault[row])
        return 1;
      if (o.read[row].valid) {
        ++results;
        std::cout << "E" << cycle << " SL" << row
                  << " stream=" << unsigned(o.read[row].stream)
                  << " data=";
        print_data(o.read[row].data);
        std::cout << '\n';
      }
    }
  }
  return results == 16 ? 0 : 1;
}
