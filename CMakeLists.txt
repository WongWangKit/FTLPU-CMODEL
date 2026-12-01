cmake_minimum_required(VERSION 3.20)

project(FTLPU_CMODEL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(FTLPU_HARDWARE_CONFIG
    "${CMAKE_CURRENT_SOURCE_DIR}/config/ftlpu-lpu32-mixed.json"
    CACHE FILEPATH
    "Shared FTLPU hardware target JSON used by the CModel and software")
set(FTLPU_GENERATED_INCLUDE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
include(cmake/FTLPUHardwareConfig.cmake)
ftlpu_generate_hardware_config(
    "${FTLPU_HARDWARE_CONFIG}"
    "${FTLPU_GENERATED_INCLUDE_DIR}/ftlpu/core/hardware_config.hpp")

add_library(ftlpu_cmodel STATIC
    src/mem/sram.cpp
    src/mxm/accumulator.cpp
    src/system/stream_topology_builder.cpp
)
target_include_directories(ftlpu_cmodel PUBLIC
    "${FTLPU_GENERATED_INCLUDE_DIR}"
    include)

enable_testing()

add_executable(axi_dma_test tests/unit/c2c/axi_dma_test.cpp)
add_executable(instruction_dma_shared_test tests/unit/icu/instruction_dma_shared_test.cpp)
target_link_libraries(instruction_dma_shared_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.icu.instruction_dma_shared COMMAND instruction_dma_shared_test)
target_include_directories(axi_dma_test PRIVATE include)
add_test(NAME unit.c2c.axi_dma COMMAND axi_dma_test)

function(ftlpu_add_test target source test_name)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE ftlpu_cmodel)
    # VXM/SXM and MEM timing tests use assert for cycle and numeric checks.
    # Keep those checks active in the normal Release regression build too.
    if(target MATCHES "^(vxm_|sxm_|icu_sxm_|mem_|vector_roundtrip)")
        if(MSVC)
            target_compile_options(${target} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${target} PRIVATE -UNDEBUG)
        endif()
    endif()
    target_include_directories(
        ${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/support)
    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${target}>)
    set_tests_properties(${test_name} PROPERTIES LABELS "${ARGN}")
endfunction()

function(ftlpu_add_demo target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE ftlpu_cmodel)
endfunction()

# Unit tests: one class or functional block, without a whole-chip route.
ftlpu_add_test(program_segment_loader_test tests/subsystem/system/program_segment_loader_test.cpp
    subsystem.program.segment_loader subsystem system program)
ftlpu_add_test(hardware_profile_test tests/integration/hardware_profile_test.cpp
    integration.hardware_profile integration core fast)
ftlpu_add_test(instruction_codec_test tests/unit/core/instruction_codec_test.cpp
    unit.core.instruction_codec unit core fast)
# Header-only MEM port/SXM codec coverage also builds when another FU's ISA
# explicitly rejects the experimental target geometry.
add_executable(geometry_encoding_test tests/unit/core/geometry_encoding_test.cpp)
target_include_directories(geometry_encoding_test PRIVATE
    "${FTLPU_GENERATED_INCLUDE_DIR}" include)
add_test(NAME unit.core.geometry_encoding COMMAND $<TARGET_FILE:geometry_encoding_test>)
set_tests_properties(unit.core.geometry_encoding PROPERTIES LABELS "unit;core;sxm;fast")
ftlpu_add_test(bf16_test tests/unit/core/bf16_test.cpp
    unit.core.bf16 unit core fast)
ftlpu_add_test(wide_transport_codec_test tests/unit/core/wide_transport_codec_test.cpp
    unit.core.wide_transport_codec unit core mxm c2c fast)
ftlpu_add_test(timing_test tests/unit/core/timing_test.cpp
    unit.core.timing unit core timing fast)

ftlpu_add_test(stream_fabric_test tests/unit/stream/stream_fabric_test.cpp
    unit.stream.fabric unit stream fast)
ftlpu_add_test(stream_port_test tests/unit/stream/stream_port_test.cpp
    unit.stream.port unit stream fast)
ftlpu_add_test(stream_fabric_clock_test
    tests/unit/stream/stream_fabric_clock_test.cpp
    unit.stream.clocked_fabric unit stream timing fast)

ftlpu_add_test(mem_slice_test tests/unit/mem/slice_test.cpp
    unit.mem.slice unit mem fast)
ftlpu_add_test(mem_array_separated_test tests/unit/mem/mem_array_test.cpp
    unit.mem.array unit mem fast)
ftlpu_add_test(mem_replay_copy_test tests/unit/mem/replay_copy_test.cpp
    unit.mem.replay_copy unit mem fast)
ftlpu_add_test(mem_sync_read_test tests/unit/mem/mem_sync_read_test.cpp
    unit.mem.sync_read unit mem fast)
ftlpu_add_test(mem_array_r1_test tests/unit/mem/mem_array_test.cpp
    unit.mem.array_r1 unit mem fast)
target_compile_definitions(mem_array_r1_test PRIVATE FTLPU_TEST_MEM_R1=1)
ftlpu_add_test(mem_read_mode_test tests/unit/mem/mem_read_mode_test.cpp
    unit.mem.read_mode unit mem fast)
ftlpu_add_test(mem_clocked_test tests/unit/mem/mem_clocked_test.cpp
    unit.mem.clocked unit mem timing fast)
ftlpu_add_test(vector_roundtrip_test tests/unit/mem/vector_roundtrip_test.cpp
    unit.mem.vector_roundtrip unit mem fast)

ftlpu_add_test(mxm_supercell_test tests/unit/mxm/supercell_test.cpp
    unit.mxm.supercell unit mxm fast)
ftlpu_add_test(mxm_array_test tests/unit/mxm/array_test.cpp
    unit.mxm.array unit mxm fast)
ftlpu_add_test(mxm_control_slice_test tests/unit/mxm/control_slice_test.cpp
    unit.mxm.control_slice unit mxm fast)
ftlpu_add_test(mxm_accumulator_test tests/unit/mxm/accumulator_test.cpp
    unit.mxm.accumulator unit mxm fast)
ftlpu_add_test(mxm_clocked_test tests/unit/mxm/mxm_clocked_test.cpp
    unit.mxm.clocked unit mxm timing fast)
ftlpu_add_test(mxm_weight_dequantizer_test tests/unit/mxm/weight_dequantizer_test.cpp
    unit.mxm.weight_dequantizer unit mxm fast)

ftlpu_add_test(vxm_alu_test tests/unit/vxm/alu_test.cpp
    unit.vxm.alu unit vxm fast)
ftlpu_add_test(vxm_lane_test tests/unit/vxm/lane_test.cpp
    unit.vxm.lane unit vxm fast)
ftlpu_add_test(vxm_superlane_test tests/unit/vxm/superlane_test.cpp
    unit.vxm.superlane unit vxm fast)
ftlpu_add_test(vxm_slice_test tests/unit/vxm/slice_test.cpp
    unit.vxm.slice unit vxm fast)
ftlpu_add_test(vxm_clocked_test tests/unit/vxm/vxm_clocked_test.cpp
    unit.vxm.clocked unit vxm timing fast)
ftlpu_add_test(vxm_fp16_16alu_test tests/unit/vxm/fp16_16alu_test.cpp
    unit.vxm.fp16_16alu unit vxm fast)
ftlpu_add_test(vxm_input_buffer_test tests/unit/vxm/input_buffer_test.cpp
    unit.vxm.input_buffer unit vxm fast)
ftlpu_add_test(vxm_operator_throughput_test tests/unit/vxm/operator_throughput_test.cpp
    unit.vxm.operator_throughput unit vxm fast)
ftlpu_add_test(vxm_special_alu_test tests/unit/vxm/special_alu_test.cpp
    unit.vxm.special_alu unit vxm fast)
ftlpu_add_test(vxm_static_quantizer_test tests/unit/vxm/static_quantizer_test.cpp
    unit.vxm.static_quantizer unit vxm fast)

ftlpu_add_test(vxm_log_test tests/unit/vxm/log_test.cpp
    unit.vxm.log unit vxm fast)

ftlpu_add_test(sxm_test tests/unit/sxm/slice_test.cpp
    unit.sxm.slice unit sxm fast)
ftlpu_add_test(sxm_wide_transpose_test tests/unit/sxm/wide_transpose_test.cpp
    unit.sxm.wide_transpose unit sxm fast)
ftlpu_add_test(sxm_attention_transpose_test tests/unit/sxm/attention_transpose_test.cpp
    unit.sxm.attention_transpose unit sxm fast)
ftlpu_add_test(sxm_local_blocks_timing_test tests/unit/sxm/local_blocks_timing_test.cpp
    unit.sxm.local_blocks_timing unit sxm fast)
ftlpu_add_test(sxm_clocked_test tests/unit/sxm/sxm_clocked_test.cpp
    unit.sxm.clocked unit sxm fast)
ftlpu_add_test(icu_barrier_test tests/unit/icu/barrier_test.cpp
    unit.icu.barrier unit icu fast)
ftlpu_add_test(icu_common_barrier_test tests/unit/icu/common_barrier_test.cpp
    unit.icu.common_barrier unit icu fast)
ftlpu_add_test(icu_queue_control_test tests/unit/icu/queue_control_test.cpp
    unit.icu.queue_control unit icu fast)
ftlpu_add_test(icu_macro_schedule_test tests/unit/icu/macro_schedule_test.cpp
    unit.icu.macro_schedule unit icu fast)
ftlpu_add_test(icu_raw_macro_decoder_test tests/unit/icu/raw_macro_decoder_test.cpp
    unit.icu.raw_macro_decoder unit icu fast)
ftlpu_add_test(icu_vxm_sequential_instruction_test
    tests/unit/icu/vxm_sequential_instruction_test.cpp
    unit.icu.vxm_sequential unit icu fast)
ftlpu_add_test(icu_c2c_packet_codec_test
    tests/unit/icu/c2c_packet_codec_test.cpp
    unit.icu.c2c_packet_codec unit icu c2c fast)
ftlpu_add_test(icu_clocked_test tests/unit/icu/icu_clocked_test.cpp
    unit.icu.clocked unit icu timing fast)
ftlpu_add_test(icu_rtl_fifo_test tests/unit/icu/rtl_fifo_test.cpp
    unit.icu.rtl_fifo unit icu timing fast)
ftlpu_add_test(instruction_fetch_dma_test
    tests/unit/icu/instruction_fetch_dma_test.cpp
    unit.icu.instruction_fetch_dma unit icu dma timing fast)
ftlpu_add_demo(icu_rtl_fifo_golden_trace
    tests/unit/icu/rtl_fifo_golden_trace.cpp)
ftlpu_add_demo(instruction_dma_golden_trace
    tests/unit/icu/instruction_dma_golden_trace.cpp)

# Subsystem tests: multiple hardware blocks connected by physical SR routes.
ftlpu_add_test(c2c_test tests/subsystem/c2c/dual_chip_test.cpp
    subsystem.c2c.dual_chip subsystem c2c fast)
ftlpu_add_test(product_transport_wave_test tests/subsystem/c2c/product_transport_wave_test.cpp
    subsystem.c2c.product_transport_wave subsystem c2c timing)
ftlpu_add_test(c2c_clocked_test tests/subsystem/c2c/c2c_clocked_test.cpp
    subsystem.c2c.clocked subsystem c2c timing fast)
ftlpu_add_test(c2c_dma_ddr4_test tests/subsystem/c2c/dma_ddr4_test.cpp
    subsystem.c2c.dma_ddr4 subsystem c2c dma ddr4 fast)
ftlpu_add_test(c2c_dma_clocked_test
    tests/subsystem/c2c/c2c_dma_clocked_test.cpp
    subsystem.c2c.dma_clocked subsystem c2c dma ddr4 timing fast)
ftlpu_add_test(dma_system_isolation_test tests/subsystem/c2c/dma_system_isolation_test.cpp
    subsystem.c2c.system_isolation subsystem c2c dma ddr4 fast)
ftlpu_add_test(stream_topology_test tests/subsystem/system/stream_topology_test.cpp
    subsystem.topology.stream subsystem topology fast)
ftlpu_add_test(full_chip_topology_test tests/subsystem/system/full_chip_topology_test.cpp
    subsystem.topology.full_chip subsystem topology fast)
ftlpu_add_test(passive_vxm_bridge_test tests/subsystem/system/passive_vxm_bridge_test.cpp
    subsystem.topology.passive_vxm_bridge subsystem topology vxm fast)
ftlpu_add_test(distributed16_passive_copy_test
    tests/subsystem/system/distributed16_passive_copy_test.cpp
    subsystem.topology.distributed16_passive_copy subsystem topology vxm fast)
ftlpu_add_test(vxm_repeated_distributed_input_test
    tests/subsystem/system/vxm_repeated_distributed_input_test.cpp
    subsystem.topology.vxm_repeated_distributed_input subsystem topology vxm fast)
ftlpu_add_test(hardware_configuration_test tests/subsystem/system/hardware_configuration_test.cpp
    subsystem.hardware.configuration subsystem hardware fast)
ftlpu_add_test(tsp_timing_integration_test
    tests/subsystem/system/tsp_timing_integration_test.cpp
    subsystem.system.timing subsystem system timing fast)
ftlpu_add_test(program_loader_test tests/subsystem/system/program_loader_test.cpp
    subsystem.program.loader subsystem program dma fast)
ftlpu_add_test(mem_program_endpoint_test tests/subsystem/system/mem_program_endpoint_test.cpp
    subsystem.program.mem_endpoint subsystem program dma fast)
ftlpu_add_test(program_loader_relay_mapping_test
    tests/subsystem/system/program_loader_relay_mapping_test.cpp
    subsystem.program.relay_mapping subsystem program dma fast)
add_test(NAME subsystem.program.configuration COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/subsystem/system/program_load_configuration_test.cmake")
add_test(NAME subsystem.icu.configuration COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/subsystem/system/icu_configuration_test.cmake")

ftlpu_add_test(mxm_bf16_test tests/subsystem/mxm/bf16_test.cpp
    subsystem.mxm.bf16 subsystem mxm fast)
ftlpu_add_test(mxm_decode_streamed_weight_test
    tests/subsystem/mxm/decode_streamed_weight_test.cpp
    subsystem.mxm.decode_streamed_weight subsystem mxm fast)
ftlpu_add_test(sxm_mem_transpose_test tests/subsystem/sxm/mem_transpose_test.cpp
    subsystem.sxm.mem_transpose subsystem sxm fast)
add_test(NAME subsystem.sxm.mem_transpose_smoke COMMAND sxm_mem_transpose_test 2)
set_tests_properties(subsystem.sxm.mem_transpose_smoke PROPERTIES LABELS "subsystem;sxm;fast")

# Kernel tests: one neural-network operator or fused operator pipeline.
ftlpu_add_test(w8a16_projection_test tests/kernel/w8a16_projection_test.cpp
    kernel.projection.w8a16 kernel projection slow serial)
ftlpu_add_test(prefill_weight_streams_test tests/kernel/prefill_weight_streams_test.cpp
    kernel.projection.prefill_weight_streams kernel projection fast)
ftlpu_add_test(w8a16_swiglu_test tests/kernel/w8a16_swiglu_test.cpp
    kernel.swiglu.w8a16 kernel swiglu slow serial)
ftlpu_add_test(rmsnorm_test tests/kernel/rmsnorm_test.cpp
    kernel.rmsnorm kernel rmsnorm fast)

# Model tests: model-shaped phases and complete layer schedules.
ftlpu_add_test(smollm2_attention_test
    tests/model/smollm2/prefill_attention_test.cpp
    model.smollm2.prefill_attention model smollm2 slow serial)
ftlpu_add_test(decoder_layer_decode_test
    tests/model/decoder/decode_layer_test.cpp
    model.decoder.decode_layer model decoder slow serial)
ftlpu_add_test(smollm2_decode_ffn_test
    tests/model/smollm2/decode_ffn_test.cpp
    model.smollm2.decode_ffn model smollm2 slow serial)
ftlpu_add_test(smollm2_decode_attention_test
    tests/model/smollm2/decode_attention_test.cpp
    model.smollm2.decode_attention model smollm2 slow serial)

# CPU- and memory-heavy schedules run one at a time.
set_tests_properties(
    kernel.projection.w8a16
    kernel.swiglu.w8a16
    model.smollm2.prefill_attention
    model.decoder.decode_layer
    model.smollm2.decode_ffn
    model.smollm2.decode_attention
    PROPERTIES RUN_SERIAL TRUE
)

ftlpu_add_demo(mxm_control_trace_demo examples/mxm/control_trace_demo.cpp)
ftlpu_add_demo(sxm_chain_demo examples/sxm/chain_demo.cpp)
ftlpu_add_demo(stream_topology_api_demo examples/system/stream_topology_api_demo.cpp)

ftlpu_add_test(vxm_fp32_input_test tests/unit/vxm/fp32_input_test.cpp vxm_fp32_input)

# Opt-in SXM typed matrix reference. Avoid linking unrelated MXM/System ISA
# objects so the bounded T=2/4/8 MEM/SXM reference can be tested independently.
foreach(pair IN ITEMS "sxm_matrix_test|tests/unit/sxm/matrix_test.cpp|unit.sxm.matrix"
                      "sxm_matrix_mem_vxm_test|tests/subsystem/sxm/matrix_mem_vxm_test.cpp|subsystem.sxm.matrix_mem_vxm")
    string(REPLACE "|" ";" fields "${pair}")
    list(GET fields 0 target)
    list(GET fields 1 source)
    list(GET fields 2 test_name)
    add_executable(${target} ${source} src/mem/sram.cpp)
    target_include_directories(${target} PRIVATE "${FTLPU_GENERATED_INCLUDE_DIR}" include tests/support)
    if(MSVC)
        target_compile_options(${target} PRIVATE /UNDEBUG)
    else()
        target_compile_options(${target} PRIVATE -UNDEBUG)
    endif()
    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${target}>)
    set_tests_properties(${test_name} PROPERTIES LABELS "sxm;matrix;fast")
endforeach()
