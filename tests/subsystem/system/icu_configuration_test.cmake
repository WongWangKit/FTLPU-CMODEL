cmake_minimum_required(VERSION 3.20)
include("${SOURCE_DIR}/cmake/FTLPUHardwareConfig.cmake")
if(DEFINED INPUT_JSON)
    ftlpu_generate_hardware_config("${INPUT_JSON}" "${OUTPUT_HEADER}")
    return()
endif()

set(test_dir "${BINARY_DIR}/icu-config-test")
file(MAKE_DIRECTORY "${test_dir}")
file(READ "${SOURCE_DIR}/config/ftlpu-lpu32.json" original)
ftlpu_generate_hardware_config("${SOURCE_DIR}/config/ftlpu-lpu32.json" "${test_dir}/default.hpp")
file(READ "${test_dir}/default.hpp" expected)

# ICU storage/frontend defaults remain independent of the module definitions.
set(omitted "${original}")
string(JSON count LENGTH "${original}" icu)
math(EXPR last "${count} - 1")
foreach(index RANGE 0 ${last})
    string(JSON key MEMBER "${original}" icu ${index})
    if(NOT key MATCHES "^(common_|queue_control_)")
        string(JSON omitted REMOVE "${omitted}" icu ${key})
    endif()
endforeach()
file(WRITE "${test_dir}/omitted.json" "${omitted}")
ftlpu_generate_hardware_config("${test_dir}/omitted.json" "${test_dir}/omitted.hpp")
file(READ "${test_dir}/omitted.hpp" actual)
# The source ID identifies the input file for SOFTWARE. Verify it independently
# before comparing all resolved hardware fields, including the transport ABI.
function(check_source_id header json)
    file(SHA256 "${json}" id)
    set(decl "inline constexpr std::string_view kConfigurationFingerprint = \"${id}\";")
    string(FIND "${${header}}" "${decl}" pos)
    if(pos LESS 0)
        message(FATAL_ERROR "incorrect input file fingerprint for ${json}")
    endif()
    string(REPLACE "${decl}" "" normalized "${${header}}")
    set(${header} "${normalized}" PARENT_SCOPE)
endfunction()
check_source_id(expected "${SOURCE_DIR}/config/ftlpu-lpu32.json")
check_source_id(actual "${test_dir}/omitted.json")
if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "omitted ICU fields and explicit defaults generated different profiles")
endif()

string(JSON changed SET "${original}" sxm rotate_mux_levels_per_cycle 2)
string(JSON changed SET "${changed}" sxm transpose_architecture "\"fifo\"")
foreach(pair IN ITEMS "mem_imem_depth|512" "mxm_imem_depth|256"
    "c2c_imem_depth|256" "mem_iq_depth|8" "mxm_iq_depth|8"
    "mem_macro_contexts|16" "mxm_macro_contexts|24" "fetch_latency_cycles|2"
    "macro_imem_request_ii_cycles|2" "macro_reservoir_words|4"
    "macro_decode_window_bits|32" "macro_ddb_depth|4"
    "macro_admission_lookahead|6" "macro_ddb_run_capacity|4")
    string(REPLACE "|" ";" parts "${pair}")
    list(GET parts 0 key)
    list(GET parts 1 value)
    string(JSON changed SET "${changed}" icu ${key} ${value})
endforeach()
set(ingress mxm weight_ingress)
string(JSON changed SET "${changed}" ${ingress} quantized_weight_stream 12)
string(JSON changed SET "${changed}" ${ingress} parameter_streams "[13,14,15,16,17]")
string(JSON changed SET "${changed}" ${ingress} bf16_direct_streams "[18,19]")
string(JSON changed SET "${changed}" ${ingress} zero_point_enable false)
file(WRITE "${test_dir}/changed.json" "${changed}")
ftlpu_generate_hardware_config("${test_dir}/changed.json" "${test_dir}/include/ftlpu/core/hardware_config.hpp")
file(READ "${test_dir}/include/ftlpu/core/hardware_config.hpp" actual)
foreach(expected IN ITEMS "kMxmDequantStages = 5;" "kMxmBf16DirectStages = 3;"
    "kSxmImplementation = \"ftlpu::SxmSlice\";"
    "kSxmTransposeArchitecture = \"fifo\";" "kSxmFifoStep = 7;"
    "kMemImplementation = \"ftlpu::MemArrayModel::Bank\";"
    "kMxmImplementation = \"ftlpu::rtl::MxmCore\";"
    "kVxmImplementation = \"ftlpu::rtl::VxmTile\";"
    "kSxmBytePlanes = 2;" "kMemGatherAddressDepth = 8;"
    "kMxmDotStages = 9;" "kMxmPartialAddStages = 3;"
    "kMxmInstructionHop = 3;" "kMxmResultHop = 1;"
    "kVxmBasicCycles = 1;" "kVxmMultiplyCycles = 2;" "kVxmSpecialCycles = 8;"
    "kVxmLutFunctions = 4;" "kVxmLutEntries = 64;"
    "kSxmTransposeStorage = \"shift_register\";" "kSxmTransposeArraysPerSuperlane = 1;"
    "kSxmRotateMuxInputs = 2;"
    "kSxmRotateMuxLevelsPerCycle = 2;"
    "kMxmWeightStreamCount = 32;" "kMxmWeightBuffers = 2;" "kMxmParameterBuffers = 2;"
    "kMxmQuantizedWeightStream = 12;" "kMxmParameterStreams{13, 14, 15, 16, 17};"
    "kMxmBf16DirectStreams{18, 19};" "kMxmZeroPointEnable = false;"
    "kMxmBanksPerResultGroup = 2;" "kMxmAccumulatorReadToWriteCycles = 5;"
    "kIcuMxmInstructionBits = 32;" "kIcuMemImemDepth = 512;" "kIcuMxmImemDepth = 256;"
    "kIcuC2cImemDepth = 256;" "kIcuMemIqDepth = 8;" "kIcuMxmIqDepth = 8;"
    "kIcuMemMacroContextDepth = 16;" "kIcuMxmMacroContextDepth = 24;"
    "kIcuFetchLatencyCycles = 2;" "kIcuMacroImemRequestInitiationIntervalCycles = 2;"
    "kIcuMacroReservoirWords = 4;" "kIcuMacroDecodeWindowBits = 32;"
    "kIcuMacroDdbDepth = 4;" "kIcuMacroAdmissionLookahead = 6;" "kIcuMacroDdbRunCapacity = 4;")
    string(FIND "${actual}" "${expected}" position)
    if(position LESS 0)
        message(FATAL_ERROR "Hardware override did not reach generated header: ${expected}")
    endif()
endforeach()

# Invalid types, representability, capacities and ISA layouts must fail during
# configuration instead of quietly falling back or building a different model.
function(expect_config_rejection invalid field)
    file(WRITE "${test_dir}/invalid.json" "${invalid}")
    execute_process(COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${SOURCE_DIR}"
        "-DINPUT_JSON=${test_dir}/invalid.json" "-DOUTPUT_HEADER=${test_dir}/invalid.hpp"
        -P "${CMAKE_CURRENT_LIST_FILE}" RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE error)
    if(result EQUAL 0 OR NOT error MATCHES "${field}")
        message(FATAL_ERROR "Expected rejection of ${field}, got: ${error}")
    endif()
endfunction()

foreach(fu IN ITEMS sxm mem mxm vxm)
    string(JSON invalid SET "${original}" ${fu} implementation "\"other\"")
    expect_config_rejection("${invalid}" "${fu}.implementation")
    string(JSON invalid REMOVE "${original}" ${fu} implementation)
    expect_config_rejection("${invalid}" "${fu}.implementation")
endforeach()
foreach(field IN ITEMS mxm_local_dequant_enabled mxm_weight_activation_overlap_enabled vxm_fma_enabled)
    string(JSON flag GET "${original}" throughput ${field})
    math(EXPR flipped "1-${flag}")
    string(JSON invalid SET "${original}" throughput ${field} ${flipped})
    expect_config_rejection("${invalid}" "throughput.${field}")
endforeach()
file(READ "${SOURCE_DIR}/config/ftlpu-rtl-lpu32.json" native)
foreach(pair IN ITEMS "sxm|byte_planes|1" "mem|hops|[1,2]" "mem|gather_address_depth|0"
    "mxm|dot_stages|8" "vxm|special_cycles|7" "vxm|lut_entries|\"64\""
    "vxm|lut_private_per_lane|false")
    string(REPLACE "|" ";" parts "${pair}")
    list(GET parts 0 fu)
    list(GET parts 1 field)
    list(GET parts 2 value)
    string(JSON invalid SET "${native}" ${fu} ${field} "${value}")
    expect_config_rejection("${invalid}" "${fu}.${field}")
endforeach()

foreach(pair IN ITEMS "mem_iq_depth|0" "mem_imem_depth|-1"
    "mxm_imem_depth|2147483648" "fetch_latency_cycles|1.5"
    "macro_ddb_depth|true" "macro_ddb_depth|\"8\"" "mem_macro_contexts|null"
    "macro_reservoir_words|1" "macro_decode_window_bits|65"
    "mxm_instruction_bits|128" "mem_instruction_bits|128" "mem_macro_context_bits|128" "mem_iq_depth|131073")
    string(REPLACE "|" ";" parts "${pair}")
    list(GET parts 0 key)
    list(GET parts 1 value)
    string(JSON invalid SET "${original}" icu ${key} ${value})
    expect_config_rejection("${invalid}" "${key}")
endforeach()
string(JSON invalid SET "${original}" sxm transpose fifo delay_step_cycles 8)
expect_config_rejection("${invalid}" "sxm.transpose.fifo.delay_step_cycles")
string(JSON invalid SET "${original}" vxm subnormals fp32 "\"flush_to_zero\"")
expect_config_rejection("${invalid}" "vxm.subnormals.fp32")
foreach(pair IN ITEMS "transpose_architecture|\"wide\"" "rotate_mux_inputs|4" "transpose_arrays_per_superlane|2" "transpose_storage|\"indexed\""
    "rotate_mux_levels_per_cycle|0" "rotate_mux_levels_per_cycle|1.5" "rotate_mux_levels_per_cycle|true")
    string(REPLACE "|" ";" parts "${pair}")
    list(GET parts 0 key)
    list(GET parts 1 value)
    string(JSON invalid SET "${original}" sxm ${key} ${value})
    expect_config_rejection("${invalid}" "${key}")
endforeach()
foreach(field IN ITEMS dequant_stages bf16_direct_stages banks_per_result_group accumulator_read_to_write_cycles)
    string(JSON invalid SET "${original}" mxm ${field} 4)
    expect_config_rejection("${invalid}" "${field}")
endforeach()
string(JSON invalid SET "${original}" mxm supported_modes 1 "\"is-vector\"")
expect_config_rejection("${invalid}" "supported_modes")

foreach(pair IN ITEMS "stream_count|64" "parameter_buffers|1" "zero_point_enable|1"
    "quantized_weight_stream|32" "quantized_weight_stream|-1" "quantized_weight_stream|\"0\""
    "parameter_streams|[1,2,3,4]" "parameter_streams|[0,1,2,3,4]" "parameter_streams|[1,2,3,3,5]"
    "bf16_direct_streams|[5,6]" "bf16_direct_streams|[6,6]" "bf16_direct_streams|[6,32]"
    "weight_formats|[\"int8\",\"fp4_e2m1\",\"bf16\",\"fp8_e4m3fn\"]"
    "scale_formats|[\"bf16\",\"fp32\",\"ue8m0\"]")
    string(REPLACE "|" ";" parts "${pair}")
    list(GET parts 0 key)
    list(GET parts 1 value)
    string(JSON invalid SET "${original}" ${ingress} ${key} "${value}")
    expect_config_rejection("${invalid}" "${key}")
endforeach()
string(JSON invalid SET "${original}" throughput mxm_weight_buffers 1)
expect_config_rejection("${invalid}" "mxm_weight_buffers")

message(STATUS "ICU configuration passed: omitted fields, custom profile and invalid geometry")
