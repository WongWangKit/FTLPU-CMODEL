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
ftlpu::SxmInstruction::StreamList streams(std::size_t base)
{
    ftlpu::SxmInstruction::StreamList result;
    for (std::size_t i = 0; i < 2 * ftlpu::hw::kLanesPerTile; ++i)
        result.push_back({base + i});
    return result;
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
    for (std::size_t t=0; t<2*hw::kTileRows; ++t) {
        fabric.begin_cycle(); sxm.evaluate(fabric);
        if (t+1<hw::kTileRows) inject(t+1);
        fabric.commit_cycle();
        for (std::size_t sl=0; sl<hw::kTileRows; ++sl) {
            const auto src=(sl+1)%hw::kTileRows;
            for (std::size_t lane=0; lane<hw::kLanesPerTile; ++lane) {
                const auto cell=fabric.cell(1,sl,lane,StreamId::East(1));
                require(cell.valid==(t==hw::kTileRows+sl),"rotation SL phase");
                if (cell.valid) require(cell.data==lane+src && cell.last==(lane==0)
                    && cell.vector_tag==41+src,"rotation data or sideband");
            }
        }
    }
    require(sxm.idle(),"rotate did not drain");
    sxm.issue(single);
    sxm.reset();
    require(sxm.idle(),"reset retained a live rotate");
    SxmInstruction::PermuteMap map{};
    SxmSlice::StreamVector<int> input{};
    for (std::size_t i = 0; i < map.size(); ++i) {
        map[i] = map.size() - 1 - i;
        input[i / hw::kLanesPerTile][i % hw::kLanesPerTile] = static_cast<int>(i);
    }
    auto instruction = SxmInstruction::Permute(streams(0), streams(16), map);
    instruction.output_tile = hw::kTileRows - 1;
    auto packet=isa::encode_sxm_packet(instruction);
    auto decoded=isa::decode_sxm_packet(packet);
    require(decoded.permute_map==map && decoded.output_tile==instruction.output_tile,"native map/tile");
    const auto permuted = SxmSlice::permute(input, decoded.permute_map);
    for (std::size_t i = 0; i < map.size(); ++i)
        require(permuted[i / hw::kLanesPerTile][i % hw::kLanesPerTile]
                    == static_cast<int>(map[i]), "SXM physical permutation mismatch");
    instruction.output_tile = SxmInstruction::kAllOutputTiles;
    decoded=isa::decode_sxm_packet(isa::encode_sxm_packet(instruction));
    require(decoded.output_tile==instruction.output_tile,"native all-tiles selector");
    const auto raw = isa::decode_sxm_instruction(isa::encode_sxm_instruction(instruction));
    require(raw.permute_map == map && raw.output_tile == instruction.output_tile,
        "legacy SXM codec lost widened permutation or sentinel");
    packet.pop_back();
    bool rejected=false;
    try { (void)isa::decode_sxm_packet(packet); } catch (const std::invalid_argument&) {rejected=true;}
    require(rejected,"truncated native SXM packet accepted");
    if constexpr (hw::kPhysicalVectorBytes == 32) {
        require(isa::EncodedSxmInstruction{}.words.size() == 13
            && isa::SxmEncodingLayout::kOutputRowOffset == 276
            && isa::SxmEncodingLayout::kOutputTileOffset == 280
            && isa::SxmEncodingLayout::kStrideOffset == 283,
            "32-lane SXM encoding compatibility changed");
    }
    if constexpr (hw::kPhysicalVectorBytes == 64) {
        require(hw::kMemSliceColumns == 52 && hw::kMemSlicesPerGroup == 4
            && hw::kMemGroups == 13 && hw::kSystemStreamRegisterColumns == 16,
            "8-tile target changed the MEM/SR topology");
    }
    std::cout << "geometry_encoding_test passed: tiles=" << hw::kTileRows
        << " mem_group=" << hw::kMemSlicesPerGroup << " lanes=" << map.size()
        << " sxm_words=" << isa::sxm_full_words << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
