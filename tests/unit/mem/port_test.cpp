#include "ftlpu/cmodel.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace ftlpu;

void check(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

// Keep the legacy scalar patterns and make the upper eight lanes distinct
// on wide profiles, so truncation and half-word replication are observable.
template<class Word = rtl::MemPort::Word>
Word pattern(std::uint64_t low)
{
    if constexpr (std::is_integral_v<Word>) {
        return low;
    } else {
        Word bytes{};
        for (std::size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = i < 8 ? std::uint8_t(low >> (8 * i)) : std::uint8_t(low + i);
        return bytes;
    }
}

template<class Word>
bool same_bytes(const Word& pins, const StreamPayloadTileSegment& bytes)
{
    if constexpr (std::is_integral_v<Word>) {
        for (std::size_t l = 0; l < bytes.size(); ++l)
            if (std::uint8_t(pins >> (8 * l)) != bytes[l]) return false;
        return true;
    } else {
        return pins == bytes;
    }
}

void check_port(unsigned width)
{
    auto cfg = rtl::Config::profile(width);
    cfg.mem_depth = 64;
    CModel model(cfg, 2);
    auto& port = model.mem(0);
    const auto n = cfg.rows;
    const auto start = 2 * n - 1;
    const auto encode = [&](MemInstruction i) {
        return std::uint32_t(isa::encode_mem_instruction(i, cfg.mem_depth));
    };
    const auto data = [](std::size_t t) { return pattern(0xfedcba9876543200ULL | t); };
    const auto row = [=](std::size_t t) { return n + (n - 1 + t) % n; };
    const auto stream = StreamId::West(7);
    const auto write = encode(MemInstruction::DiagonalWrite(start, stream).with_delay3());
    const auto read = encode(MemInstruction::DiagonalRead(start, stream));
    std::vector<rtl::MemPort::Stream> input(n);
    for (std::size_t t = 0; t < n; ++t) input[t] = {true, data(t)};
    for (std::size_t c = 0; c < 3 * n; ++c) {
        const auto out = port.tick(c ? std::nullopt : std::optional(write), input);
        check(out.busy == (c <= 3 * (n - 1)), "incorrect relay busy");
        for (std::size_t t = 0; t < n; ++t) {
            check(out.consume[t] == (c == 3 * t) && !out.fault[t], "diagonal write timing");
            if (c == 3 * t) check(port.memory(t, row(t)) == data(t), "wrong diagonal row");
        }
    }
    model.reset();
    for (std::size_t c = 0; c < n; ++c) {
        const auto out = port.tick(c ? std::nullopt : std::optional(read));
        const auto& value = out.read[c];
        check(value.valid && value.data == data(c) && value.west && value.stream == 7,
              "diagonal read data/stream");
        check(model.mem(1).memory(c, row(c)) == rtl::MemPort::Word{}, "bank alias");
    }

    const auto gather = encode(MemInstruction::Gather(stream, StreamId::East(0)));
    check(port.tick(gather).fault[0], "raw Gather needs a supplied address");
    for (unsigned i = 0; i < 8; ++i)
        check(port.push_gather_address(start, 50 + i), "address FIFO filled early");
    check(!port.push_gather_address(start), "address FIFO overflow");
    const auto result = port.tick(gather);
    check(result.read[0].valid && result.read[0].data == data(0) &&
          result.executed[0].instruction.routing_transfer == 50, "Gather address/tag");
    port.reset();
    check(!port.tick().busy && port.tick(gather).fault[0], "reset retained in-flight state");
    check(port.tick(2).fault[0] && port.tick(4).fault[0] && port.tick(7).fault[0],
          "unsupported opcode accepted");
    check(port.tick(64u << 15).fault[0], "address above active depth");
    check(port.tick(1u << 31).fault[0], "read preserve accepted");
    check(port.tick(encode(MemInstruction::Write(0, stream))).fault[0], "missing stream");
    port.reset();
    const auto tap = encode(MemInstruction::WriteTap(start, stream));
    check(!port.tick(tap).fault[0] && port.memory(0, start) == data(0), "empty tap");
    port.reset();
    input[0].data = pattern(123);
    check(!port.tick(tap, input).consume[0] && port.memory(0, start) == input[0].data, "tap consumption");
}

// Compare the public pins with execution on a fabric-attached bank.
void compare_fabric()
{
    auto array = std::make_unique<MemArrayModel>();
    StreamRegisterFabric fabric(hw::kMemBoundaryStreamRegisterColumns);
    CModel model;
    auto& port = model.mem();
    const auto id = StreamId::East(3);
    for (std::size_t t = 0; t < hw::kTileRows; ++t) {
        for (std::size_t row = 0; row < hw::kTileRows; ++row) {
            const auto value = std::uint8_t(8 * t + row + 1);
            port.initialize(t, row, pattern(value));
            array->set_sram_lane_byte(0, 0, t, row, 0, value);
            for (std::size_t l = 8; l < hw::kLanesPerTile; ++l)
                array->set_sram_lane_byte(0, 0, t, row, l, std::uint8_t(value + l));
        }
    }
    for (std::size_t c = 0; c < 3 * hw::kTileRows + 4; ++c) {
        std::optional<std::uint32_t> raw;
        if (c < 3) {
            const auto op = MemInstruction::DiagonalRead(c % hw::kTileRows, id).with_delay3();
            array->enqueue_instruction(0, 0, op);
            raw = isa::encode_mem_instruction(op);
        }
        const auto pins = port.tick(raw);
        fabric.begin_cycle();
        array->evaluate(fabric);
        std::size_t reads = 0;
        for (const auto& x : array->executed_transfers()) {
            check(pins.read[x.tile].valid && same_bytes(pins.read[x.tile].data, x.bytes) &&
                  pins.executed[x.tile].instruction.address == x.address,
                  "port and array disagree");
            ++reads;
        }
        for (const auto& r : pins.read) if (r.valid) --reads;
        check(reads == 0, "unexpected port read");
        fabric.commit_cycle();
    }
    check(array->idle() && !port.tick().busy, "pipeline did not drain");
}
} // namespace

int main() try {
    for (unsigned width : {16, 32, 64}) check_port(width);
    compare_fabric();
    std::cout << "MEM port and array checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
