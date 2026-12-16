#include "ftlpu/sxm/native_packet.hpp"
#include "ftlpu/mem/mem_array.hpp"
#include "ftlpu/sxm/slice.hpp"

#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}
}

int main() try
{
    using namespace ftlpu;
    const auto ports = MemStreamPortMap::BetweenBoundaries();
    for (std::size_t slice = 0; slice < hw::kMemSliceColumns; ++slice) {
        const auto group = slice / hw::kMemSlicesPerGroup;
        require(ports.input_column(slice, StreamDirection::East) == group,
            "MEM grouping changed with physical tile count");
        require(ports.output_column(slice, StreamDirection::West) == group,
            "reverse MEM grouping changed with physical tile count");
    }
    // The highest legal distance must survive both the short P packet and the
    // registered exchange, with the same one-cycle SL skew on different targets.
    const auto rotate = SxmInstruction::VectorRotate({0}, {1}, hw::kTileRows-1, 1);
    const auto shortPacket=isa::encode_sxm_packet(rotate);
    const auto single=isa::decode_sxm_packet(shortPacket);
    require(shortPacket.size()==1 && single.shift_distance==rotate.shift_distance,"native rotate");
    SxmSlice sxm(SxmStreamPortMap::SameDirection(0,1));
    StreamRegisterFabric fabric(2);
    auto inject = [&](std::size_t sl) {
        StreamTileSegment segment{};
        for (std::size_t lane=0; lane<hw::kLanesPerTile; ++lane)
            segment[lane] = StreamCell::Valid(static_cast<std::uint8_t>(lane+sl),lane==0,sl+41);
        fabric.stage_segment(0, sl, StreamId::East(0), segment);
    };
    fabric.begin_cycle(); inject(0); fabric.commit_cycle();
    sxm.issue(single);
    constexpr auto drain = sxm_config::rotate_latency + hw::kTileRows;
    for (std::size_t t=0; t<drain; ++t) {
        require(!sxm.idle(),"rotation declared idle before final SL output");
        fabric.begin_cycle(); sxm.evaluate(fabric);
        if (t+1<hw::kTileRows) inject(t+1);
        fabric.commit_cycle();
        for (std::size_t sl=0; sl<hw::kTileRows; ++sl) {
            const auto src=(sl+1)%hw::kTileRows;
            for (std::size_t lane=0; lane<hw::kLanesPerTile; ++lane) {
                const auto cell=fabric.cell(1,sl,lane,StreamId::East(1));
                require(cell.valid==(t==sxm_config::rotate_latency+sl),"rotation SL phase");
                if (cell.valid) require(cell.data==lane+src && cell.last==(lane==0)
                    && cell.vector_tag==41+src,"rotation data or sideband");
            }
        }
    }
    require(sxm.idle(),"rotate did not drain");
    sxm.issue(single);
    fabric.begin_cycle(); inject(0); fabric.commit_cycle();
    for (std::size_t t=0; t<hw::kTileRows; ++t) {
        fabric.begin_cycle(); sxm.evaluate(fabric);
        if (t+1<hw::kTileRows) inject(t+1);
        fabric.commit_cycle();
    }
    require(!sxm.idle(),"rotation missing from first mux register");
    sxm.reset();
    require(sxm.idle(),"reset retained a live rotate");
    for (std::size_t t=0; t<drain; ++t) {
        fabric.begin_cycle(); sxm.evaluate(fabric); fabric.commit_cycle();
        for (std::size_t sl=0; sl<hw::kTileRows; ++sl)
            require(!fabric.cell(1,sl,0,StreamId::East(1)).valid,"stale mux output after reset");
    }
    auto reject_packet = [](const auto& packet) {
        try { (void)isa::decode_sxm_packet(packet); }
        catch (const std::logic_error&) { return; }
        throw std::runtime_error("unsupported SXM packet accepted");
    };
    for (auto header : {8u, 12u, 16u}) {
        auto packet = shortPacket;
        packet.front().lanes[0] = header;
        reject_packet(packet);
    }
    auto packet = shortPacket;
    packet.clear();
    reject_packet(packet);
    packet = shortPacket;
    packet.push_back({});
    reject_packet(packet);
    packet = shortPacket;
    packet.front().lanes[2] = 1;
    reject_packet(packet);
    packet = shortPacket;
    packet.front().lanes[1] |= 1u << isa::kSxmStreamOperandBits;
    reject_packet(packet);
    const auto transpose = SxmInstruction::LocalTranspose({16}, {32});
    const auto native = isa::encode_sxm_packet(transpose);
    const auto decoded = isa::decode_sxm_packet(native);
    require(native.size() == 1 && native.front().lanes[0] == 0 && shortPacket.front().lanes[0] == 4
        && decoded.opcode == transpose.opcode && decoded.src_streams == transpose.src_streams
        && decoded.dst_streams == transpose.dst_streams, "native SXM stream encoding changed");
    if constexpr (hw::kPhysicalVectorBytes == 64) {
        require(hw::kMemSliceColumns == 52 && hw::kMemSlicesPerGroup == 4
            && hw::kMemGroups == 13 && hw::kSystemStreamRegisterColumns == 16,
            "8-tile target changed the MEM/SR topology");
    }
    std::cout << "geometry_encoding_test passed: tiles=" << hw::kTileRows
        << " mem_group=" << hw::kMemSlicesPerGroup << " lanes=" << hw::kPhysicalVectorBytes
        << " sxm_words=" << native.size() << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
