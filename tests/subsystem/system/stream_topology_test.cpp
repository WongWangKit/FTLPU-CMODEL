#include "ftlpu/core/hardware_config.hpp"
#include "ftlpu/system/stream_topology.hpp"
#include "ftlpu/system/stream_topology_builder.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"

#include <cassert>
#include <stdexcept>

int main()
{
    const auto& descriptor = ftlpu::hw::config::kStreamTopology;
    assert(descriptor.routes[0].flow == ftlpu::target::StreamFlow::Forward);
    assert(descriptor.routes[1].flow == ftlpu::target::StreamFlow::Reverse);
    assert(descriptor.sxm.forward_input.flow
        == ftlpu::target::StreamFlow::Forward);
    assert(descriptor.sxm.reverse_input.flow
        == ftlpu::target::StreamFlow::Reverse);
    assert(descriptor.system_transfers[0].source.flow
        == ftlpu::target::StreamFlow::Reverse);
    assert(descriptor.system_transfers[0].destination.flow
        == ftlpu::target::StreamFlow::Forward);

    constexpr auto boundary = ftlpu::hw::kMemGroups;
    const auto target = ftlpu::make_configured_stream_layout();
    assert(target.fabric_names.size() == 2);
    assert(target.fabric_names[0] == "east");
    assert(target.fabric_names[1] == "west");
    assert(target.topology.column_count() == boundary + 3);
    assert(target.topology.routes().size() == 2 * (boundary + 2));
    assert(target.topology.column_name(0) == "mem.b0");
    assert(target.topology.column_name(boundary + 2) == "sxm_mxm");

    assert(target.mem_ports.input_column(
        0, ftlpu::StreamDirection::East) == 0);
    assert(target.mem_ports.output_column(
        ftlpu::hw::kMemSliceColumns - 1, ftlpu::StreamDirection::East) == boundary);
    assert(target.sxm_ports.input_column(
        ftlpu::StreamDirection::East) == boundary+1);
    assert(target.sxm_ports.output_column(
        ftlpu::StreamDirection::West) == boundary+1);
    assert(target.mxm_weight_input.column == boundary+2);
    assert(target.mxm_activation_input.column == boundary+2);
    assert(target.mxm_result_output.direction
        == ftlpu::StreamDirection::West);
    assert(target.vxm_input.column == 0);
    assert(target.vxm_output.direction == ftlpu::StreamDirection::East);
    assert(target.c2c_ports.tx_input.column == boundary);
    assert(target.c2c_ports.tx_input.direction
        == ftlpu::StreamDirection::East);
    assert(target.c2c_ports.rx_output.column == boundary);
    assert(target.c2c_ports.rx_output.direction
        == ftlpu::StreamDirection::West);

    assert(target.system_transfers.size() == 2);
    assert(target.system_transfers[0].source_fabric == 0);
    assert(target.system_transfers[0].destination_fabric == 1);
    assert(target.system_transfers[0].source.direction
        == ftlpu::StreamDirection::West);
    assert(target.system_transfers[0].destination.direction
        == ftlpu::StreamDirection::East);

    // TspSliceSystem must stage the generated route selection, rather than
    // silently falling back to the old implicit linear fabric.
    ftlpu::TspSliceSystem system;
    const auto system_stream = ftlpu::StreamId::East(7);
    system.stream_fabric(ftlpu::Hemisphere::East).initialize_cell(
        0, 0, 0, system_stream, ftlpu::StreamCell::Valid(61));
    system.stream_route_selection(ftlpu::Hemisphere::East).disable(
        "main.forward.0");
    system.tick({});
    assert(!system.stream_fabric(ftlpu::Hemisphere::East)
                .cell(1, 0, 0, system_stream).valid);

    system.reset_execution_state();
    system.stream_route_selection(ftlpu::Hemisphere::East).enable(
        "main.forward.0");
    system.stream_fabric(ftlpu::Hemisphere::East).initialize_cell(
        0, 0, 0, system_stream, ftlpu::StreamCell::Valid(62));
    system.tick({});
    const auto& forwarded = system.stream_fabric(ftlpu::Hemisphere::East)
                                .cell(1, 0, 0, system_stream);
    assert(forwarded.valid);
    assert(forwarded.data == 62);

    // A retained reference may mutate or replace the selection between
    // edges. No controller reset or topology reconstruction is required.
    auto& selected = system.stream_route_selection(ftlpu::Hemisphere::East);
    auto normal = selected;
    auto disabled = normal;
    disabled.disable("main.forward.0");
    for (unsigned i = 0; i < 17; ++i) {
        if (i % 4 == 0) selected = disabled;
        if (i % 4 == 1) selected = normal;
        if (i % 4 == 2) selected.disable("main.forward.0");
        if (i % 4 == 3) selected.enable("main.forward.0");
        auto& f = system.stream_fabric(ftlpu::Hemisphere::East);
        f.initialize_cell(0, 0, 0, system_stream, ftlpu::StreamCell::Valid(i + 80));
        system.tick({});
        const auto cell = f.cell(1, 0, 0, system_stream);
        if (cell.valid != bool(i % 2) || (cell.valid && cell.data != i + 80))
            throw std::logic_error("stale selection after switch edit");
    }

    ftlpu::StreamTopology topology;
    const auto tx_out = topology.add_column("tx.out");
    const auto dst_out = topology.add_column("dst.out");
    const auto acc_in = topology.add_column("acc.in");

    topology.bind_slice({
        "DST",
        {tx_out, dst_out},
        {},
    });

    topology.add_route({
        "normal.tx_to_dst",
        tx_out,
        dst_out,
        ftlpu::StreamDirection::East,
        ftlpu::StreamTopology::RouteKind::Normal,
        true,
        false,
    });
    topology.add_route({
        "bypass.tx_to_acc",
        tx_out,
        acc_in,
        ftlpu::StreamDirection::East,
        ftlpu::StreamTopology::RouteKind::Bypass,
        false,
        false,
    });

    ftlpu::StreamRegisterFabric fabric(topology.column_count());
    const auto stream = ftlpu::StreamId::East(3);
    fabric.initialize_cell(
        tx_out,
        0,
        0,
        stream,
        ftlpu::StreamCell::Valid(42));

    auto routes = topology.default_route_selection();
    fabric.begin_cycle();
    topology.stage_active_routes(fabric, routes);
    fabric.commit_cycle();
    assert(fabric.cell(dst_out, 0, 0, stream).valid);
    assert(fabric.cell(dst_out, 0, 0, stream).data == 42);
    assert(!fabric.cell(acc_in, 0, 0, stream).valid);

    fabric.reset();
    fabric.initialize_cell(
        tx_out,
        0,
        0,
        stream,
        ftlpu::StreamCell::Valid(99));
    routes.disable("normal.tx_to_dst");
    routes.enable("bypass.tx_to_acc");
    fabric.begin_cycle();
    topology.stage_active_routes(fabric, routes);
    fabric.commit_cycle();
    assert(!fabric.cell(dst_out, 0, 0, stream).valid);
    assert(fabric.cell(acc_in, 0, 0, stream).data == 99);

    // Enabling normal and bypass together is illegal unless the topology
    // explicitly declares multicast.
    fabric.reset();
    routes.enable("normal.tx_to_dst");
    bool rejected = false;
    try {
        fabric.begin_cycle();
        topology.stage_active_routes(fabric, routes);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    assert(rejected);

    return 0;
}
