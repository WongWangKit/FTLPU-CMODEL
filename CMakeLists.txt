cmake_minimum_required(VERSION 3.20)

project(FTLPU_CMODEL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(FTLPU_HARDWARE_CONFIG
    "${CMAKE_CURRENT_SOURCE_DIR}/config/ftlpu-rtl-lpu32.json"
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
    src/system/stream_topology_builder.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(ftlpu_cmodel PUBLIC Threads::Threads)
target_include_directories(ftlpu_cmodel PUBLIC
    "${FTLPU_GENERATED_INCLUDE_DIR}"
    include)

option(FTLPU_EXPERIMENTAL_VXM_COLUMNS "Enable experimental NVX2 column programs" OFF)
option(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL "NVX2 independent EXP/RCP/RSQRT/LOG on all 16 columns" OFF)
if(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
    if(NOT FTLPU_EXPERIMENTAL_VXM_COLUMNS)
        message(FATAL_ERROR "All-column special functions require NVX2")
    endif()
    target_compile_definitions(ftlpu_cmodel PUBLIC FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=1)
endif()
option(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT "Separate NVX2 EXP and reciprocal banks for columns 8-15" OFF)
if(FTLPU_EXPERIMENTAL_VXM_DUAL_LUT)
    if(NOT FTLPU_EXPERIMENTAL_VXM_COLUMNS)
        message(FATAL_ERROR "Dual LUT requires the NVX2 column extension")
    endif()
    target_compile_definitions(ftlpu_cmodel PUBLIC FTLPU_EXPERIMENTAL_VXM_DUAL_LUT=1)
endif()
if(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
    # VxmCommand and VxmSlice change layout. Consumers need the same ABI.
    target_compile_definitions(ftlpu_cmodel PUBLIC FTLPU_EXPERIMENTAL_VXM_COLUMNS=1)
endif()

enable_testing()
# Whole-chip fixtures are large values; Windows linkers otherwise reserve only
# 1 MiB of stack (Unix toolchains normally provide substantially more).
if(WIN32)
    if(MSVC)
        add_link_options(/STACK:16777216)
    else()
        add_link_options(-Wl,--stack,16777216)
    endif()
endif()


add_executable(native_kernel_test tests/kernel/native_test.cpp)
target_link_libraries(native_kernel_test PRIVATE ftlpu_cmodel)
target_include_directories(native_kernel_test PRIVATE tests/support)
foreach(kernel IN ITEMS projection swiglu rmsnorm softmax ffn attention decode_attention layer guards boundary)
    add_test(NAME kernel.native.${kernel} COMMAND native_kernel_test ${kernel})
    set_tests_properties(kernel.native.${kernel} PROPERTIES LABELS "kernel;native;fast")
endforeach()

option(FTLPU_BUILD_FULL_SHAPE_TESTS "Run native 576/1536 decode FFN validation" OFF)
if(FTLPU_BUILD_FULL_SHAPE_TESTS)
    add_test(NAME model.native.ffn_full COMMAND native_kernel_test ffn_full)
    set_tests_properties(model.native.ffn_full PROPERTIES LABELS "model;native;slow" TIMEOUT 600)
endif()

add_executable(mem_relay_test tests/unit/mem/relay_test.cpp)
target_link_libraries(mem_relay_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.mem.relay COMMAND mem_relay_test)
set_tests_properties(unit.mem.relay PROPERTIES LABELS "unit;mem;fast")

add_executable(mem_port_test tests/unit/mem/port_test.cpp)
target_link_libraries(mem_port_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.mem.port COMMAND mem_port_test)
set_tests_properties(unit.mem.port PROPERTIES LABELS "unit;mem;fast")

add_executable(mem_delay3_test tests/unit/mem/delay3_test.cpp)
target_link_libraries(mem_delay3_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.mem.delay3 COMMAND mem_delay3_test)
set_tests_properties(unit.mem.delay3 PROPERTIES LABELS "unit;mem;fast")

add_executable(native_mxm_system_test tests/subsystem/system/native_mxm_test.cpp)
target_link_libraries(native_mxm_system_test PRIVATE ftlpu_cmodel)
add_test(NAME subsystem.mxm.native COMMAND native_mxm_system_test)
set_tests_properties(subsystem.mxm.native PROPERTIES LABELS "subsystem;mxm;moe;mem;fast")

add_executable(side_dispatch_test tests/subsystem/system/side_dispatch_test.cpp)
target_link_libraries(side_dispatch_test PRIVATE ftlpu_cmodel)
add_test(NAME subsystem.system.side_dispatch COMMAND side_dispatch_test)
set_tests_properties(subsystem.system.side_dispatch PROPERTIES
    ENVIRONMENT "FTLPU_SIM_MXM_THREADS=2" TIMEOUT 30 LABELS "subsystem;mxm;mem;fast")


add_executable(native_vxm_system_test tests/subsystem/system/native_vxm_test.cpp)
target_link_libraries(native_vxm_system_test PRIVATE ftlpu_cmodel)
add_test(NAME subsystem.vxm.native COMMAND native_vxm_system_test)
set_tests_properties(subsystem.vxm.native PROPERTIES LABELS "subsystem;vxm;moe;fast")

# The codec test also checks legacy encoding and the NVX2 rejection path when off.
add_executable(vxm_column_program_test tests/unit/vxm/column_program_test.cpp)
target_link_libraries(vxm_column_program_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.vxm.column_program COMMAND vxm_column_program_test)
set_tests_properties(unit.vxm.column_program PROPERTIES LABELS "unit;vxm;fast")

if(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
    add_executable(vxm_column_datapath_test tests/subsystem/system/vxm_column_datapath_test.cpp)
    target_link_libraries(vxm_column_datapath_test PRIVATE ftlpu_cmodel)
    add_test(NAME subsystem.vxm.column_datapath COMMAND vxm_column_datapath_test)
    set_tests_properties(subsystem.vxm.column_datapath PROPERTIES LABELS "subsystem;vxm;mem;fast")
endif()

add_executable(vxm_native_datapath_test tests/unit/vxm/native_datapath_test.cpp)
target_link_libraries(vxm_native_datapath_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.vxm.native_datapath COMMAND vxm_native_datapath_test)
set_tests_properties(unit.vxm.native_datapath PROPERTIES LABELS "unit;vxm;fast")

add_executable(vxm_input_buffer_test tests/unit/vxm/input_buffer_test.cpp)
target_link_libraries(vxm_input_buffer_test PRIVATE ftlpu_cmodel)
if(MSVC)
    target_compile_options(vxm_input_buffer_test PRIVATE /UNDEBUG)
else()
    target_compile_options(vxm_input_buffer_test PRIVATE -UNDEBUG)
endif()
add_test(NAME unit.vxm.input_buffer COMMAND vxm_input_buffer_test)
set_tests_properties(unit.vxm.input_buffer PROPERTIES LABELS "unit;vxm;fast")

# Both SXM configurations share the same instruction and datapath tests.
add_executable(sxm_single_array_test tests/unit/sxm/single_array_test.cpp)
target_link_libraries(sxm_single_array_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.sxm.single_array COMMAND sxm_single_array_test)
set_tests_properties(unit.sxm.single_array PROPERTIES LABELS "unit;sxm;fast")

add_executable(sxm_fifo_transpose_test tests/unit/sxm/fifo_transpose_test.cpp)
target_link_libraries(sxm_fifo_transpose_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.sxm.fifo_transpose COMMAND sxm_fifo_transpose_test)
set_tests_properties(unit.sxm.fifo_transpose PROPERTIES LABELS "unit;sxm;icu;fast")

# Native replacement-block models use the same public boundary as current RTL.
# TspSliceSystem uses this same native MXM core and five instruction streams.
add_executable(rtl_native_test tests/unit/rtl/native_test.cpp)
target_link_libraries(rtl_native_test PRIVATE ftlpu_cmodel)
if(MSVC)
    target_compile_options(rtl_native_test PRIVATE /UNDEBUG)
else()
    target_compile_options(rtl_native_test PRIVATE -UNDEBUG -ffp-contract=off)
endif()
add_test(NAME unit.rtl.native COMMAND rtl_native_test)
set_tests_properties(unit.rtl.native PROPERTIES LABELS "unit;rtl;mem;mxm;vxm;fast")
add_executable(activation_quantizer_test tests/unit/rtl/activation_quantizer_test.cpp)
target_link_libraries(activation_quantizer_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.rtl.activation_quantizer COMMAND activation_quantizer_test)
add_executable(mxm_bf16_direct_test tests/unit/rtl/bf16_direct_test.cpp)
target_link_libraries(mxm_bf16_direct_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.mxm.bf16_direct COMMAND mxm_bf16_direct_test)
set_tests_properties(unit.mxm.bf16_direct PROPERTIES LABELS "unit;mxm;fast")

add_executable(mxm_native_datapath_test tests/unit/mxm/native_datapath_test.cpp)
target_link_libraries(mxm_native_datapath_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.mxm.native_datapath COMMAND mxm_native_datapath_test)
add_executable(mxm_batch_dot_test tests/unit/mxm/batch_dot_test.cpp)
target_link_libraries(mxm_batch_dot_test PRIVATE ftlpu_cmodel)
add_test(NAME unit.mxm.batch_dot COMMAND mxm_batch_dot_test)
set_tests_properties(unit.mxm.native_datapath PROPERTIES LABELS "unit;mxm;fast")

add_executable(rtl_probe tests/unit/rtl/probe.cpp)
target_link_libraries(rtl_probe PRIVATE ftlpu_cmodel)
add_executable(rtl_schedule_demo examples/rtl/schedule_demo.cpp)
target_link_libraries(rtl_schedule_demo PRIVATE ftlpu_cmodel)
add_test(NAME example.rtl.schedule COMMAND rtl_schedule_demo)
set_tests_properties(example.rtl.schedule PROPERTIES LABELS "rtl;example;fast")


# Whole-chip paths supported with the native MXM.
add_executable(sxm_mem_vector_rotate_test tests/subsystem/sxm/mem_vector_rotate_test.cpp)
target_link_libraries(sxm_mem_vector_rotate_test PRIVATE ftlpu_cmodel)
target_include_directories(sxm_mem_vector_rotate_test PRIVATE tests/support)
add_test(NAME subsystem.sxm.mem_vector_rotate COMMAND sxm_mem_vector_rotate_test)
set_tests_properties(subsystem.sxm.mem_vector_rotate PROPERTIES LABELS "subsystem;sxm;mem;fast")
add_executable(routing_control_unit_test tests/subsystem/routing/control_unit_test.cpp)
target_link_libraries(routing_control_unit_test PRIVATE ftlpu_cmodel)
target_include_directories(routing_control_unit_test PRIVATE tests/support)
add_test(NAME subsystem.routing.control COMMAND routing_control_unit_test)
add_executable(quantizer_boundary_test tests/subsystem/system/quantizer_boundary_test.cpp)
target_link_libraries(quantizer_boundary_test PRIVATE ftlpu_cmodel)
target_include_directories(quantizer_boundary_test PRIVATE tests/support)
add_test(NAME subsystem.quantizer.boundary COMMAND quantizer_boundary_test)
add_executable(program_loader_test tests/subsystem/system/program_loader_test.cpp)
target_link_libraries(program_loader_test PRIVATE ftlpu_cmodel)
target_include_directories(program_loader_test PRIVATE tests/support)
add_test(NAME subsystem.program.loader COMMAND program_loader_test)

option(FTLPU_BUILD_EXTENDED_TESTS "Build MEM/SXM/DMA/ICU integration and codec tests" ON)
if(FTLPU_BUILD_EXTENDED_TESTS)

function(ftlpu_add_test target source test_name)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE ftlpu_cmodel)
    # VXM/SXM and MEM timing tests use assert for cycle and numeric checks.
    # Keep those checks active in the normal Release regression build too.
    if(MSVC)
        target_compile_options(${target} PRIVATE /UNDEBUG)
    else()
        target_compile_options(${target} PRIVATE -UNDEBUG)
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
    unit.core.wide_transport_codec unit core c2c fast)

ftlpu_add_test(stream_fabric_test tests/unit/stream/stream_fabric_test.cpp
    unit.stream.fabric unit stream fast)
ftlpu_add_test(stream_port_test tests/unit/stream/stream_port_test.cpp
    unit.stream.port unit stream fast)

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
ftlpu_add_test(vector_roundtrip_test tests/unit/mem/vector_roundtrip_test.cpp
    unit.mem.vector_roundtrip unit mem fast)


ftlpu_add_test(icu_barrier_test tests/unit/icu/barrier_test.cpp
    unit.icu.barrier unit icu fast)
ftlpu_add_test(icu_common_barrier_test tests/unit/icu/common_barrier_test.cpp
    unit.icu.common_barrier unit icu fast)
ftlpu_add_test(icu_queue_control_test tests/unit/icu/queue_control_test.cpp
    unit.icu.queue_control unit icu fast)
ftlpu_add_test(icu_repeat_2d_test tests/unit/icu/repeat_2d_test.cpp
    unit.icu.repeat_2d unit icu fast)
ftlpu_add_test(icu_macro_schedule_test tests/unit/icu/macro_schedule_test.cpp
    unit.icu.macro_schedule unit icu fast)
ftlpu_add_test(icu_raw_macro_decoder_test tests/unit/icu/raw_macro_decoder_test.cpp
    unit.icu.raw_macro_decoder unit icu fast)
ftlpu_add_test(icu_mem_stream_nd_test tests/unit/icu/mem_stream_nd_test.cpp
    unit.icu.mem_stream_nd unit icu fast)
ftlpu_add_test(icu_mem_slice_program_test tests/unit/icu/mem_slice_program_test.cpp
    unit.icu.mem_slice_program unit icu fast)
ftlpu_add_test(icu_mem_write_read_2d_test
    tests/unit/icu/mem_write_read_2d_test.cpp
    unit.icu.mem_write_read_2d unit icu mem fast)
ftlpu_add_test(icu_sxm_tile_program_test tests/unit/icu/sxm_tile_program_test.cpp
    unit.icu.sxm_tile_program unit icu sxm fast)
ftlpu_add_test(icu_c2c_packet_codec_test
    tests/unit/icu/c2c_packet_codec_test.cpp
    unit.icu.c2c_packet_codec unit icu c2c fast)

ftlpu_add_test(rmsnorm_test tests/kernel/rmsnorm_test.cpp kernel.rmsnorm kernel native fast)
ftlpu_add_test(w8a16_projection_test tests/kernel/w8a16_projection_test.cpp kernel.w8a16_projection kernel native fast)
ftlpu_add_test(w8a16_swiglu_test tests/kernel/w8a16_swiglu_test.cpp kernel.w8a16_swiglu kernel native fast)
ftlpu_add_test(prefill_weight_streams_test tests/kernel/prefill_weight_streams_test.cpp kernel.prefill_weight_streams kernel native fast)
ftlpu_add_test(smollm2_decode_ffn_test tests/model/smollm2/decode_ffn_test.cpp model.native.ffn model native fast)
ftlpu_add_test(smollm2_prefill_attention_test tests/model/smollm2/prefill_attention_test.cpp model.native.attention model native fast)
ftlpu_add_test(decoder_decode_layer_test tests/model/decoder/decode_layer_test.cpp model.native.decoder_layer model native slow)

# Subsystem tests: multiple hardware blocks connected by physical SR routes.
if(FTLPU_DISTRIBUTED_AXI)
    ftlpu_add_test(axi_burst_test tests/subsystem/c2c/axi_burst_test.cpp
        subsystem.axi.burst subsystem dma c2c ddr4 fast)
    ftlpu_add_test(distributed_axi_test tests/subsystem/c2c/distributed_axi_test.cpp
        subsystem.axi.distributed subsystem dma c2c icu)
    ftlpu_add_test(native_window_test tests/subsystem/c2c/native_window_test.cpp
        subsystem.axi.native_window subsystem dma c2c fast)
endif()
ftlpu_add_test(dma_timing_test tests/subsystem/c2c/dma_timing_test.cpp
    subsystem.c2c.dma_timing subsystem c2c dma ddr4 fast)
ftlpu_add_test(c2c_test tests/subsystem/c2c/dual_chip_test.cpp
    subsystem.c2c.dual_chip subsystem c2c fast)
# Legacy controls assume one address per vector and allow narrow beats.
# The distributed endpoint is validated by the burst and window suites.
if(NOT FTLPU_DISTRIBUTED_AXI)
    ftlpu_add_test(c2c_dma_ddr4_test tests/subsystem/c2c/dma_ddr4_test.cpp
        subsystem.c2c.dma_ddr4 subsystem c2c dma ddr4 fast)
    ftlpu_add_test(ddr_bank_timing_test tests/subsystem/c2c/ddr_bank_timing_test.cpp
        subsystem.c2c.ddr_bank_timing subsystem c2c dma ddr4 fast)
endif()
ftlpu_add_test(stream_topology_test tests/subsystem/system/stream_topology_test.cpp
    subsystem.topology.stream subsystem topology fast)
ftlpu_add_test(passive_vxm_bridge_test tests/subsystem/system/passive_vxm_bridge_test.cpp
    subsystem.topology.passive_vxm_bridge subsystem topology vxm fast)
ftlpu_add_test(distributed16_passive_copy_test
    tests/subsystem/system/distributed16_passive_copy_test.cpp
    subsystem.topology.distributed16_passive_copy subsystem topology vxm fast)
ftlpu_add_test(hardware_configuration_test tests/subsystem/system/hardware_configuration_test.cpp
    subsystem.hardware.configuration subsystem hardware fast)
add_test(NAME subsystem.program.configuration COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/subsystem/system/program_load_configuration_test.cmake")
add_test(NAME subsystem.icu.configuration COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/subsystem/system/icu_configuration_test.cmake")

# Kernel tests: one neural-network operator or fused operator pipeline.

# Model tests: model-shaped phases and complete layer schedules.
ftlpu_add_test(smollm2_decode_attention_test
    tests/model/smollm2/decode_attention_test.cpp
    model.smollm2.decode_attention model smollm2 slow serial)

ftlpu_add_demo(stream_topology_api_demo examples/system/stream_topology_api_demo.cpp)
endif()
