option(FTLPU_DETAILED_DMA "Use the distributed AXI timing model on a 32-byte LPU32 target" OFF)

function(ftlpu_generate_hardware_config input_json output_header)
    if(NOT EXISTS "${input_json}")
        message(FATAL_ERROR
            "FTLPU hardware configuration does not exist: ${input_json}")
    endif()

    get_filename_component(input_json "${input_json}" ABSOLUTE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input_json}")
    file(READ "${input_json}" FTLPU_HW_JSON)

    macro(ftlpu_json_get output)
        string(JSON ${output} ERROR_VARIABLE FTLPU_JSON_ERROR
            GET "${FTLPU_HW_JSON}" ${ARGN})
        if(FTLPU_JSON_ERROR)
            string(JOIN "." FTLPU_JSON_FIELD ${ARGN})
            message(FATAL_ERROR
                "Invalid FTLPU hardware configuration field '${FTLPU_JSON_FIELD}': "
                "${FTLPU_JSON_ERROR}")
        endif()
    endmacro()

    set(FTLPU_HW_ROUTING_ENABLED 0)
    set(FTLPU_HW_ROUTING_CONTROL_LATENCY 1)
    string(JSON ROUTING_ENABLED ERROR_VARIABLE ROUTING_ERROR GET "${FTLPU_HW_JSON}" routing enabled)
    if(NOT ROUTING_ERROR AND ROUTING_ENABLED)
        set(FTLPU_HW_ROUTING_ENABLED 1)
    endif()
    string(JSON ROUTING_LATENCY ERROR_VARIABLE ROUTING_ERROR GET "${FTLPU_HW_JSON}" routing control_latency_cycles)
    if(NOT ROUTING_ERROR)
        if(NOT ROUTING_LATENCY MATCHES "^[1-9][0-9]*$" OR ROUTING_LATENCY GREATER 1024)
            message(FATAL_ERROR "invalid routing.control_latency_cycles")
        endif()
        set(FTLPU_HW_ROUTING_CONTROL_LATENCY ${ROUTING_LATENCY})
    endif()

    ftlpu_json_get(FTLPU_HW_SCHEMA_VERSION schema_version)
    if(NOT FTLPU_HW_SCHEMA_VERSION EQUAL 2)
        message(FATAL_ERROR
            "Unsupported FTLPU hardware schema_version: ${FTLPU_HW_SCHEMA_VERSION}")
    endif()

    ftlpu_json_get(FTLPU_HW_TARGET_NAME target name)
    if(NOT FTLPU_HW_TARGET_NAME MATCHES "^[A-Za-z0-9_.-]+$")
        message(FATAL_ERROR
            "target.name must contain only letters, digits, '.', '_' or '-'")
    endif()

    ftlpu_json_get(FTLPU_HW_HEMISPHERES topology hemispheres)
    ftlpu_json_get(FTLPU_HW_TILES_PER_SLICE topology tiles_per_slice)
    ftlpu_json_get(FTLPU_HW_LANES_PER_TILE topology lanes_per_tile)
    ftlpu_json_get(FTLPU_HW_MEM_SLICES mem slices_per_hemisphere)
    ftlpu_json_get(FTLPU_HW_MEM_BANKS mem banks_per_slice)
    ftlpu_json_get(FTLPU_HW_MEM_ROWS_PER_BANK mem rows_per_bank)
    ftlpu_json_get(FTLPU_HW_MEM_BYTES_PER_LANE mem bytes_per_lane)
    ftlpu_json_get(FTLPU_HW_SR_REGISTERS sr registers_per_lane)
    ftlpu_json_get(FTLPU_HW_SR_BYTES_PER_STREAM sr bytes_per_stream_per_lane)
    ftlpu_json_get(FTLPU_HW_MXM_ACCUM_CONTEXTS mxm accum_contexts)
    # Old targets instantiate two MXMs per hemisphere, independently of the
    # compiler's enabled count in throughput.mxms_per_hemisphere.
    string(JSON FTLPU_HW_PHYSICAL_MXMS ERROR_VARIABLE FTLPU_PHYSICAL_MXM_ERROR
        GET "${FTLPU_HW_JSON}" mxm instances_per_hemisphere)
    if(FTLPU_PHYSICAL_MXM_ERROR)
        set(FTLPU_HW_PHYSICAL_MXMS 2)
    endif()
    if(NOT FTLPU_HW_PHYSICAL_MXMS MATCHES "^[12]$")
        message(FATAL_ERROR "mxm.instances_per_hemisphere must be 1 or 2")
    endif()
    string(JSON FTLPU_HW_ACTIVE_MXMS ERROR_VARIABLE FTLPU_ACTIVE_MXM_ERROR
        GET "${FTLPU_HW_JSON}" throughput mxms_per_hemisphere)
    if(NOT FTLPU_ACTIVE_MXM_ERROR AND
       (FTLPU_HW_ACTIVE_MXMS LESS 1 OR
        FTLPU_HW_ACTIVE_MXMS GREATER FTLPU_HW_PHYSICAL_MXMS))
        message(FATAL_ERROR "enabled MXM count exceeds physical instances")
    endif()
    # An older target without this object explicitly lacks the protocol.
    set(FTLPU_HW_COMMON_BARRIER_ENCODING_VERSION 0)
    set(FTLPU_HW_COMMON_BARRIER_CAPACITY 0)
    set(FTLPU_HW_COMMON_TRANSPORT_OVERLAP_VERSION 0)
    string(JSON FTLPU_HW_ICU_OBJECT ERROR_VARIABLE FTLPU_ICU_ERROR GET "${FTLPU_HW_JSON}" icu)
    if(NOT FTLPU_ICU_ERROR)
        ftlpu_json_get(FTLPU_HW_COMMON_BARRIER_ENCODING_VERSION icu common_barrier_encoding_version)
        ftlpu_json_get(FTLPU_HW_COMMON_BARRIER_CAPACITY icu common_barrier_capacity)
        string(JSON FTLPU_HW_OVERLAP_VALUE ERROR_VARIABLE FTLPU_HW_OVERLAP_ERROR
            GET "${FTLPU_HW_JSON}" icu common_transport_overlap_version)
        if(NOT FTLPU_HW_OVERLAP_ERROR)
            if(NOT FTLPU_HW_OVERLAP_VALUE MATCHES "^[01]$")
                message(FATAL_ERROR "unsupported ICU transport overlap capability")
            endif()
            set(FTLPU_HW_COMMON_TRANSPORT_OVERLAP_VERSION ${FTLPU_HW_OVERLAP_VALUE})
        endif()
        if(NOT FTLPU_HW_COMMON_BARRIER_ENCODING_VERSION EQUAL 1 OR
           NOT FTLPU_HW_COMMON_BARRIER_CAPACITY MATCHES "^[1-9][0-9]*$" OR
           FTLPU_HW_COMMON_BARRIER_CAPACITY GREATER 1024)
            message(FATAL_ERROR "unsupported ICU common barrier capability")
        endif()
    endif()

    # Queue-local caches use either private RAM or one shared finite RAM pool.
    foreach(field VERSION CAPACITY CACHE_DEPTH READ_LATENCY READ_PORTS STORAGE_VERSION POOL_CAPACITY POOL_READ_II)
        string(TOLOWER "${field}" key)
        string(JSON value ERROR_VARIABLE error GET "${FTLPU_HW_JSON}" icu "queue_control_${key}")
        if(error)
            set(value 0)
        endif()
        set(FTLPU_HW_QUEUE_CONTROL_${field} ${value})
    endforeach()
    if(FTLPU_HW_QUEUE_CONTROL_VERSION)
        if(NOT FTLPU_HW_QUEUE_CONTROL_VERSION EQUAL 1 OR
           NOT FTLPU_HW_QUEUE_CONTROL_READ_PORTS EQUAL 1 OR
           FTLPU_HW_QUEUE_CONTROL_CAPACITY LESS 1 OR FTLPU_HW_QUEUE_CONTROL_CAPACITY GREATER 256 OR
           FTLPU_HW_QUEUE_CONTROL_CACHE_DEPTH LESS 1 OR
           FTLPU_HW_QUEUE_CONTROL_CACHE_DEPTH GREATER FTLPU_HW_QUEUE_CONTROL_CAPACITY OR
           FTLPU_HW_QUEUE_CONTROL_READ_LATENCY LESS 1)
            message(FATAL_ERROR "unsupported ICU queue control geometry")
        endif()
    endif()

    if(FTLPU_HW_QUEUE_CONTROL_STORAGE_VERSION)
        if(NOT FTLPU_HW_QUEUE_CONTROL_STORAGE_VERSION EQUAL 1 OR
           NOT FTLPU_HW_QUEUE_CONTROL_VERSION EQUAL 1 OR
           NOT FTLPU_HW_QUEUE_CONTROL_POOL_CAPACITY MATCHES "^[1-9][0-9]*$" OR
           FTLPU_HW_QUEUE_CONTROL_POOL_CAPACITY GREATER 65535 OR
           NOT FTLPU_HW_QUEUE_CONTROL_POOL_READ_II MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "unsupported shared QCTL pool geometry")
        endif()
    elseif(FTLPU_HW_QUEUE_CONTROL_POOL_CAPACITY OR FTLPU_HW_QUEUE_CONTROL_POOL_READ_II)
        message(FATAL_ERROR "shared QCTL geometry requires storage version 1")
    endif()

    # A transport beat is independent of the on-chip vector/row width.
    # The C2C link transfers 32 bytes per beat when c2c is omitted.
    math(EXPR FTLPU_HW_VECTOR_BYTES
        "${FTLPU_HW_TILES_PER_SLICE} * ${FTLPU_HW_LANES_PER_TILE} * ${FTLPU_HW_MEM_BYTES_PER_LANE}")
    string(JSON FTLPU_HW_C2C_OBJECT ERROR_VARIABLE FTLPU_C2C_ERROR GET "${FTLPU_HW_JSON}" c2c)
    if(FTLPU_C2C_ERROR)
        set(FTLPU_HW_C2C_BEAT_BYTES 32)
        if(FTLPU_HW_VECTOR_BYTES LESS 32)
            set(FTLPU_HW_C2C_BEAT_BYTES ${FTLPU_HW_VECTOR_BYTES})
        endif()
    else()
        ftlpu_json_get(FTLPU_HW_C2C_BEAT_BYTES c2c beat_bytes)
    endif()
    if(NOT FTLPU_HW_C2C_BEAT_BYTES MATCHES "^[1-9][0-9]*$" OR
       FTLPU_HW_C2C_BEAT_BYTES GREATER FTLPU_HW_VECTOR_BYTES)
        message(FATAL_ERROR "c2c.beat_bytes must be positive and fit within one physical vector")
    endif()

    # Simulation timing knobs are optional for older target files. They are
    # independent of the executable ISA/ABI.
    macro(ftlpu_timing_parameter output default_value section field)
        string(JSON FTLPU_TIMING_TYPE ERROR_VARIABLE FTLPU_SECTION_ERROR
            TYPE "${FTLPU_HW_JSON}" ${section})
        if(FTLPU_SECTION_ERROR)
            set(${output} ${default_value})
        elseif(NOT FTLPU_TIMING_TYPE STREQUAL "OBJECT")
            message(FATAL_ERROR "${section} must be an object")
        else()
            string(JSON FTLPU_PARAMETER_TYPE ERROR_VARIABLE FTLPU_FIELD_ERROR
                TYPE "${FTLPU_HW_JSON}" ${section} ${field})
            if(FTLPU_FIELD_ERROR)
                set(${output} ${default_value})
            elseif(NOT FTLPU_PARAMETER_TYPE STREQUAL "NUMBER")
                message(FATAL_ERROR "${section}.${field} must be an integer")
            else()
                ftlpu_json_get(${output} ${section} ${field})
            endif()
        endif()
        if("${section}" STREQUAL "external_memory" AND "${field}" MATCHES "^ddr_(read|write)_latency_jitter_cycles$")
            if(NOT "${${output}}" MATCHES "^(0|[1-9][0-9]*)$" OR "${${output}}" GREATER 2147483647)
                message(FATAL_ERROR "${section}.${field} must be a non-negative integer <= 2147483647")
            endif()
        elseif(NOT "${${output}}" MATCHES "^[1-9][0-9]*$"
            OR "${${output}}" GREATER 2147483647)
            message(FATAL_ERROR "${section}.${field} must be a positive integer <= 2147483647")
        endif()
    endmacro()
    ftlpu_timing_parameter(FTLPU_DMA_FIFO_DEPTH 16 external_memory dma_fifo_depth_vectors)
    # Both standalone CModel and SOFTWARE include this generator. Timing is a
    # simulation choice, independent of executable ABI and C2C pin geometry.
    set(FTLPU_DDR_TIMING "FLAT" CACHE STRING "DDR timing: AUTO, BANKED or FLAT")
    set_property(CACHE FTLPU_DDR_TIMING PROPERTY STRINGS AUTO BANKED FLAT)
    if(NOT FTLPU_DDR_TIMING MATCHES "^(AUTO|BANKED|FLAT)$")
        message(FATAL_ERROR "FTLPU_DDR_TIMING must be AUTO, BANKED or FLAT")
    endif()
    set(FTLPU_DDR_BANKED false)
    if(FTLPU_DDR_TIMING STREQUAL "BANKED" OR
       (FTLPU_DDR_TIMING STREQUAL "AUTO" AND FTLPU_HW_TARGET_NAME STREQUAL "ftlpu-max"))
        set(FTLPU_DDR_BANKED true)
    endif()
    ftlpu_timing_parameter(DDR_CLOCK 500 external_memory lpu_clock_mhz)
    ftlpu_timing_parameter(DDR_RATE 51200 external_memory ddr_peak_bandwidth_mbytes_per_second)
    ftlpu_timing_parameter(DDR_READ 35 external_memory ddr_read_latency_cycles)
    ftlpu_timing_parameter(DDR_WRITE 25 external_memory ddr_write_latency_cycles)
    ftlpu_timing_parameter(DDR_READ_JITTER 15 external_memory ddr_read_latency_jitter_cycles)
    ftlpu_timing_parameter(DDR_WRITE_JITTER 10 external_memory ddr_write_latency_jitter_cycles)
    ftlpu_timing_parameter(DDR_DEPTH 256 external_memory ddr_request_queue_depth)
    ftlpu_timing_parameter(DDR_SEED 1179929680 external_memory ddr_latency_random_seed)
    ftlpu_timing_parameter(AXI_i_outstanding 8 distributed_axi i_outstanding)
    ftlpu_timing_parameter(AXI_i_rx_beats ${FTLPU_DMA_FIFO_DEPTH} distributed_axi i_rx_beats)
    ftlpu_timing_parameter(AXI_d_read_outstanding 24 distributed_axi d_read_outstanding)
    ftlpu_timing_parameter(AXI_d_write_outstanding 16 distributed_axi d_write_outstanding)
    ftlpu_timing_parameter(AXI_d_tx_beats ${FTLPU_DMA_FIFO_DEPTH} distributed_axi d_tx_beats)
    ftlpu_timing_parameter(AXI_d_waves 21 distributed_axi d_waves)
    ftlpu_timing_parameter(AXI_desc_fifo 8 distributed_axi desc_fifo)
    ftlpu_timing_parameter(AXI_desc_rate_num 1 distributed_axi desc_rate_num)
    ftlpu_timing_parameter(AXI_desc_rate_den 2 distributed_axi desc_rate_den)
    ftlpu_timing_parameter(AXI_ddr_banks 16 distributed_axi ddr_banks)
    ftlpu_timing_parameter(AXI_row_bytes 8192 distributed_axi row_bytes)
    ftlpu_timing_parameter(AXI_command_age_limit 64 distributed_axi command_age_limit)
    ftlpu_timing_parameter(AXI_refresh_interval 3900 distributed_axi refresh_interval)
    ftlpu_timing_parameter(AXI_refresh_cycles 175 distributed_axi refresh_cycles)
    ftlpu_timing_parameter(AXI_turn_cycles 2 distributed_axi turn_cycles)
    ftlpu_timing_parameter(AXI_closed_cycles 4 distributed_axi closed_cycles)
    ftlpu_timing_parameter(AXI_conflict_cycles 10 distributed_axi conflict_cycles)
    ftlpu_timing_parameter(AXI_far_cycles 1 distributed_axi far_cycles)
    ftlpu_timing_parameter(AXI_cross_cycles 3 distributed_axi cross_cycles)
    string(JSON AXI_SCHEMA ERROR_VARIABLE no_axi TYPE "${FTLPU_HW_JSON}" distributed_axi)
    set(AXI_VERSION 0)
    set(AXI_OLDEST_READY true)
    set(AXI_DATA_SR "24,25,26,27,28,29,18,19")
    set(AXI_PEER_SR "30,31")
    if(FTLPU_DETAILED_DMA)
        set(AXI_VERSION 1)
    endif()
    if(NOT no_axi)
        if(NOT FTLPU_DETAILED_DMA)
            message(FATAL_ERROR "distributed_axi requires FTLPU_DETAILED_DMA=ON")
        endif()
        ftlpu_json_get(AXI_VERSION distributed_axi version)
        string(JSON read_order ERROR_VARIABLE no_order GET "${FTLPU_HW_JSON}" distributed_axi read_order)
        if(NOT no_order)
            if(read_order STREQUAL "oldest-ready")
                set(AXI_OLDEST_READY true)
            elseif(read_order STREQUAL "id-rr")
                set(AXI_OLDEST_READY false)
            else()
                message(FATAL_ERROR "Invalid distributed AXI read order")
            endif()
        endif()
        ftlpu_json_get(beat distributed_axi beat_bytes)
        foreach(pair IN ITEMS data_sr peer_sr)
            ftlpu_json_get(pins distributed_axi ${pair})
            string(JSON pin_type TYPE "${FTLPU_HW_JSON}" distributed_axi ${pair})
            if(NOT pin_type STREQUAL "ARRAY" OR NOT pins MATCHES "^\\[[0-9, ]+\\]$")
                message(FATAL_ERROR "AXI pins must be an array of unsigned integers")
            endif()
            string(REGEX REPLACE "[^0-9,]" "" pins "${pins}")
            if((pair STREQUAL "data_sr" AND NOT pins STREQUAL AXI_DATA_SR)
               OR (pair STREQUAL "peer_sr" AND NOT pins STREQUAL AXI_PEER_SR))
                message(FATAL_ERROR "Invalid distributed AXI binding: ${pair}")
            endif()
        endforeach()
        if(NOT AXI_VERSION STREQUAL "1" OR NOT beat STREQUAL "32")
            message(FATAL_ERROR "Invalid distributed AXI v1 version or beat size")
        endif()
    endif()

    # The timing model consumes the actual profile. Do not resize SRAM,
    # change the bandwidth budget or assume the source branch's FIFO sizes.
    if(AXI_VERSION AND (NOT FTLPU_HW_C2C_BEAT_BYTES EQUAL 32 OR
       NOT FTLPU_HW_VECTOR_BYTES EQUAL 32 OR NOT FTLPU_HW_TILES_PER_SLICE EQUAL 4 OR
       NOT FTLPU_HW_LANES_PER_TILE EQUAL 8 OR NOT DDR_CLOCK EQUAL 500 OR
       NOT FTLPU_HW_HEMISPHERES EQUAL 2))
        message(FATAL_ERROR "Distributed AXI v1 requires 4x8 LPU32, c2c.beat_bytes=32 and 500 MHz")
    endif()
    ftlpu_timing_parameter(FTLPU_PROGRAM_BUS_BYTES 32 program_load bus_bytes_per_cycle)
    ftlpu_timing_parameter(FTLPU_PROGRAM_ROUTE_LATENCY 1 program_load route_latency_cycles)
    ftlpu_timing_parameter(FTLPU_PROGRAM_WRITE_II 1 program_load imem_write_ii_cycles)
    ftlpu_timing_parameter(FTLPU_PROGRAM_COMMIT_LATENCY 1 program_load imem_write_commit_latency_cycles)

    if(AXI_VERSION)
        if(NOT FTLPU_DDR_BANKED)
            message(FATAL_ERROR "Detailed DMA on ${FTLPU_HW_TARGET_NAME} requires FTLPU_DDR_TIMING=BANKED")
        endif()
        if(NOT AXI_ddr_banks EQUAL 16 OR NOT AXI_row_bytes EQUAL 8192 OR
           NOT FTLPU_HW_SR_REGISTERS EQUAL 64 OR
           NOT FTLPU_PROGRAM_BUS_BYTES EQUAL 32 OR
           AXI_i_rx_beats GREATER FTLPU_DMA_FIFO_DEPTH OR
           AXI_d_tx_beats GREATER FTLPU_DMA_FIFO_DEPTH)
            message(FATAL_ERROR "Distributed AXI incompatible with DDR geometry, SR, I bus or FIFO depth")
        endif()
        math(EXPR service_window "${AXI_refresh_interval} - ${AXI_refresh_cycles}")
        if(AXI_closed_cycles GREATER_EQUAL service_window OR
           AXI_conflict_cycles GREATER_EQUAL service_window)
            message(FATAL_ERROR "Invalid distributed DDR refresh timing")
        endif()
        if(AXI_desc_rate_den GREATER 65536)
            message(FATAL_ERROR "Invalid AXI descriptor denominator")
        endif()
        math(EXPR required "${AXI_desc_rate_num} * 2")
        if(AXI_i_outstanding GREATER 16 OR AXI_i_rx_beats GREATER 128 OR
           AXI_d_read_outstanding GREATER 48 OR AXI_d_write_outstanding GREATER 32 OR
           AXI_d_tx_beats GREATER 64 OR FTLPU_DMA_FIFO_DEPTH GREATER 128 OR
           AXI_d_waves GREATER 21 OR AXI_desc_rate_den LESS required OR
           NOT FTLPU_HW_MEM_SLICES EQUAL 52 OR
           NOT FTLPU_HW_MEM_BANKS EQUAL 2)
            message(FATAL_ERROR "Distributed AXI capacity or geometry exceeds supported limits")
        endif()
    endif()
    include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/FTLPUIcuGeometry.cmake")
    # Existing profiles have no additional distributed instruction store.
    # Bind to the *resolved* ICU capacities, including any profile overrides.
    foreach(family IN ITEMS mem mxm sxm vxm)
        set(depth "${FTLPU_ICU_${family}_imem_depth}")
        ftlpu_timing_parameter(AXI_${family}_records "${depth}" distributed_axi ${family}_records)
        if(NOT AXI_${family}_records EQUAL depth)
            message(FATAL_ERROR "distributed_axi.${family}_records must match physical ICU depth ${depth}")
        endif()
    endforeach()
    set(AXI_qctl_targets "${FTLPU_HW_QUEUE_CONTROL_CAPACITY}")
    if(NOT no_axi)
        string(JSON qctl ERROR_VARIABLE no_qctl GET "${FTLPU_HW_JSON}" distributed_axi qctl_targets)
        if(NOT no_qctl AND NOT qctl STREQUAL AXI_qctl_targets)
            message(FATAL_ERROR "distributed_axi.qctl_targets must match queue_control_capacity")
        endif()
    endif()

    set(FTLPU_POSITIVE_INTEGER_FIELDS
        FTLPU_HW_HEMISPHERES
        FTLPU_HW_TILES_PER_SLICE
        FTLPU_HW_LANES_PER_TILE
        FTLPU_HW_MEM_SLICES
        FTLPU_HW_MEM_BANKS
        FTLPU_HW_MEM_ROWS_PER_BANK
        FTLPU_HW_MEM_BYTES_PER_LANE
        FTLPU_HW_SR_REGISTERS
        FTLPU_HW_SR_BYTES_PER_STREAM
        FTLPU_HW_MXM_ACCUM_CONTEXTS)
    foreach(field IN LISTS FTLPU_POSITIVE_INTEGER_FIELDS)
        if(NOT "${${field}}" MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "${field} must be a positive integer")
        endif()
    endforeach()

    if(NOT FTLPU_HW_SR_REGISTERS EQUAL 64)
        message(FATAL_ERROR
            "sr.registers_per_lane must be 64 for the current 6-bit stream ISA")
    endif()
    math(EXPR FTLPU_HW_SR_REMAINDER "${FTLPU_HW_SR_REGISTERS} % 2")
    if(NOT FTLPU_HW_SR_REMAINDER EQUAL 0)
        message(FATAL_ERROR "sr.registers_per_lane must be even")
    endif()
    if(NOT FTLPU_HW_MEM_BYTES_PER_LANE EQUAL 1 OR
       NOT FTLPU_HW_SR_BYTES_PER_STREAM EQUAL 1)
        message(FATAL_ERROR
            "the current byte-stream datapath requires both byte-width fields to be 1")
    endif()
    if(FTLPU_HW_MXM_ACCUM_CONTEXTS GREATER 256)
        message(FATAL_ERROR
            "mxm.accum_contexts exceeds the supported 256 contexts")
    endif()
    # MEM addresses occupy a contiguous power-of-two field in the ISA.
    set(FTLPU_ROWS_POWER_OF_TWO 1)
    while(FTLPU_ROWS_POWER_OF_TWO LESS FTLPU_HW_MEM_ROWS_PER_BANK)
        math(EXPR FTLPU_ROWS_POWER_OF_TWO "${FTLPU_ROWS_POWER_OF_TWO} * 2")
    endwhile()
    if(FTLPU_HW_MEM_ROWS_PER_BANK LESS 64 OR
       NOT FTLPU_ROWS_POWER_OF_TWO EQUAL FTLPU_HW_MEM_ROWS_PER_BANK OR
       FTLPU_HW_MEM_ROWS_PER_BANK GREATER 32768)
        message(FATAL_ERROR
            "mem.rows_per_bank must be a power of two in [64, 32768]")
    endif()

    # Each target carries the implementation and timing of its compiled units.
    # Verify fixed ISA fields before exporting their values to the C++ model.
    function(ftlpu_fixed_field output type expected)
        ftlpu_json_get(value ${ARGN})
        string(JSON kind TYPE "${FTLPU_HW_JSON}" ${ARGN})
        string(JOIN "." path ${ARGN})
        if(NOT kind STREQUAL type)
            message(FATAL_ERROR "${path} must be a JSON ${type}")
        endif()
        if(type STREQUAL "ARRAY")
            string(JSON same EQUAL "${value}" "${expected}")
        else()
            string(COMPARE EQUAL "${value}" "${expected}" same)
        endif()
        if(NOT same)
            message(FATAL_ERROR "${path} must be ${expected} for the compiled implementation")
        endif()
        if(NOT output STREQUAL "_")
            set(${output} "${value}" PARENT_SCOPE)
        endif()
    endfunction()

    ftlpu_fixed_field(FTLPU_SXM_IMPLEMENTATION STRING "ftlpu::SxmSlice" sxm implementation)
    ftlpu_json_get(FTLPU_SXM_ARCHITECTURE sxm transpose_architecture)
    if(NOT FTLPU_SXM_ARCHITECTURE STREQUAL "mem-buffered" AND NOT FTLPU_SXM_ARCHITECTURE STREQUAL "fifo")
        message(FATAL_ERROR "sxm.transpose_architecture must be mem-buffered or fifo")
    endif()
    ftlpu_fixed_field(_ STRING "ftlpu::SxmMemBuffered" sxm transpose mem-buffered implementation)
    ftlpu_fixed_field(_ STRING "ftlpu::SxmFifoTranspose" sxm transpose fifo implementation)
    ftlpu_fixed_field(_ NUMBER 16 sxm transpose fifo element_bits)
    math(EXPR fifo_step "${FTLPU_HW_LANES_PER_TILE} - 1")
    ftlpu_fixed_field(FTLPU_SXM_FIFO_STEP NUMBER "${fifo_step}" sxm transpose fifo delay_step_cycles)
    ftlpu_fixed_field(FTLPU_SXM_TRANSPOSE_STORAGE STRING shift_register sxm transpose_storage)
    ftlpu_fixed_field(FTLPU_SXM_TRANSPOSE_ARRAYS NUMBER 1 sxm transpose_arrays_per_superlane)
    ftlpu_fixed_field(FTLPU_SXM_ROTATE_MUX_INPUTS NUMBER 2 sxm rotate_mux_inputs)
    ftlpu_fixed_field(FTLPU_SXM_BYTE_PLANES NUMBER 2 sxm byte_planes)
    ftlpu_fixed_field(_ NUMBER 96 sxm native_word_bits)
    ftlpu_fixed_field(_ NUMBER 1 sxm rotate_issue_interval)
    ftlpu_timing_parameter(FTLPU_SXM_ROTATE_MUX_LEVELS_PER_CYCLE 1 sxm rotate_mux_levels_per_cycle)

    ftlpu_fixed_field(FTLPU_MEM_IMPLEMENTATION STRING "ftlpu::MemArrayModel::Bank" mem implementation)
    ftlpu_fixed_field(FTLPU_MEM_GATHER_DEPTH NUMBER 8 mem gather_address_depth)
    ftlpu_fixed_field(_ NUMBER 32 mem command_bits)
    ftlpu_fixed_field(_ NUMBER 30 mem delay3_bit)
    ftlpu_fixed_field(_ NUMBER 31 mem write_tap_bit)
    ftlpu_fixed_field(_ ARRAY "[1,3]" mem hops)
    ftlpu_fixed_field(_ NUMBER 1 mem read_cycles)
    ftlpu_fixed_field(_ NUMBER 1 mem ports_per_bank)

    ftlpu_fixed_field(FTLPU_VXM_IMPLEMENTATION STRING "ftlpu::rtl::VxmTile" vxm implementation)
    ftlpu_fixed_field(_ STRING gradual_underflow vxm subnormals fp32)
    ftlpu_fixed_field(_ STRING flush_to_zero vxm subnormals fp16)
    ftlpu_fixed_field(_ STRING flush_to_zero vxm subnormals bf16)
    ftlpu_fixed_field(FTLPU_HW_VXM_COLUMNS NUMBER 16 vxm alus)
    ftlpu_fixed_field(_ STRING NVX3 vxm program)
    ftlpu_fixed_field(_ NUMBER 8 vxm groups)
    ftlpu_fixed_field(_ NUMBER 8 vxm sfus)
    ftlpu_fixed_field(_ NUMBER 64 vxm input_bytes_per_lane)
    ftlpu_fixed_field(_ NUMBER 32 vxm output_bytes_per_lane)
    ftlpu_fixed_field(_ NUMBER "${FTLPU_HW_LANES_PER_TILE}" vxm lanes)
    ftlpu_fixed_field(_ ARRAY "[6,5,7,6,7,5,7,6]" vxm local_instruction_bits)
    ftlpu_fixed_field(_ NUMBER 15 vxm global_config_bits)
    ftlpu_fixed_field(FTLPU_VXM_BASIC_CYCLES NUMBER 1 vxm basic_cycles)
    ftlpu_fixed_field(FTLPU_VXM_MULTIPLY_CYCLES NUMBER 2 vxm multiply_cycles)
    ftlpu_fixed_field(FTLPU_VXM_SPECIAL_CYCLES NUMBER 8 vxm special_cycles)
    ftlpu_fixed_field(FTLPU_VXM_LUT_ENTRIES NUMBER 64 vxm lut_entries)
    ftlpu_fixed_field(FTLPU_VXM_LUT_FUNCTIONS NUMBER 4 vxm lut_functions)
    ftlpu_fixed_field(_ BOOLEAN ON vxm lut_private_per_lane)
    ftlpu_fixed_field(_ NUMBER 2 vxm fp32_input_beats)
    ftlpu_fixed_field(_ NUMBER 0 throughput vxm_fma_enabled)

    # MXM ingress latencies include the sampling edge and first supercell write.
    ftlpu_fixed_field(FTLPU_MXM_IMPLEMENTATION STRING "ftlpu::rtl::MxmCore" mxm implementation)
    ftlpu_fixed_field(_ ARRAY [=[["ws-vector"]]=] mxm supported_modes)
    ftlpu_fixed_field(_ STRING bf16 mxm input)
    ftlpu_fixed_field(_ STRING fp32 mxm partial)
    ftlpu_fixed_field(_ NUMBER 64 mxm dot_bits)
    ftlpu_fixed_field(FTLPU_MXM_DOT_STAGES NUMBER 9 mxm dot_stages)
    ftlpu_fixed_field(FTLPU_MXM_PARTIAL_ADD_STAGES NUMBER 3 mxm partial_add_stages)
    ftlpu_fixed_field(FTLPU_MXM_INSTRUCTION_HOP NUMBER 3 mxm instruction_hop)
    ftlpu_fixed_field(FTLPU_MXM_RESULT_HOP NUMBER 1 mxm result_hop)
    ftlpu_fixed_field(FTLPU_HW_MXM_DEQUANT_STAGES NUMBER 5 mxm dequant_stages)
    ftlpu_fixed_field(FTLPU_HW_MXM_BF16_DIRECT_STAGES NUMBER 3 mxm bf16_direct_stages)
    ftlpu_fixed_field(FTLPU_HW_MXM_BANKS_PER_RESULT_GROUP NUMBER 2 mxm banks_per_result_group)
    ftlpu_fixed_field(FTLPU_HW_MXM_ACCUMULATOR_READ_TO_WRITE_CYCLES NUMBER 5 mxm accumulator_read_to_write_cycles)
    ftlpu_fixed_field(FTLPU_HW_MXM_WEIGHT_BUFFERS NUMBER 2 throughput mxm_weight_buffers)
    ftlpu_fixed_field(_ NUMBER 1 throughput mxm_local_dequant_enabled)
    ftlpu_fixed_field(_ NUMBER 1 throughput mxm_weight_activation_overlap_enabled)
    ftlpu_fixed_field(FTLPU_HW_MXM_PARAMETER_BUFFERS NUMBER 2 mxm weight_ingress parameter_buffers)
    ftlpu_fixed_field(FTLPU_HW_MXM_STREAM_COUNT NUMBER 32 mxm weight_ingress stream_count)
    ftlpu_fixed_field(_ ARRAY [=[["int8","fp4_e2m1","fp8_e4m3fn","bf16"]]=] mxm weight_ingress weight_formats)
    ftlpu_fixed_field(_ ARRAY [=[["bf16","fp32","ue8m0","nvfp4"]]=] mxm weight_ingress scale_formats)

    ftlpu_json_get(ingress mxm weight_ingress)
    string(JSON kind TYPE "${ingress}" zero_point_enable)
    if(NOT kind STREQUAL "BOOLEAN")
        message(FATAL_ERROR "weight_ingress.zero_point_enable must be a JSON boolean")
    endif()
    string(JSON zero_enabled GET "${ingress}" zero_point_enable)
    if(zero_enabled)
        set(FTLPU_HW_MXM_ZERO_POINT_ENABLE true)
    else()
        set(FTLPU_HW_MXM_ZERO_POINT_ENABLE false)
    endif()

    # IDs are per direction. The scale/zero layout reuses these five slots
    # according to scale_mode. The two direct bytes are ordered low, high.
    macro(ftlpu_mxm_stream_ids field count)
        if(${count} GREATER 1)
            string(JSON kind TYPE "${ingress}" ${field})
            if(NOT kind STREQUAL "ARRAY")
                message(FATAL_ERROR "weight_ingress.${field} must be an array")
            endif()
            string(JSON size LENGTH "${ingress}" ${field})
            if(NOT size EQUAL ${count})
                message(FATAL_ERROR "weight_ingress.${field} requires ${count} stream IDs")
            endif()
        endif()
        math(EXPR last "${count} - 1")
        set(ids "")
        foreach(index RANGE 0 ${last})
            set(path ${field})
            if(${count} GREATER 1)
                list(APPEND path ${index})
            endif()
            string(JSON kind TYPE "${ingress}" ${path})
            string(JSON id GET "${ingress}" ${path})
            if(NOT kind STREQUAL "NUMBER" OR NOT id MATCHES "^[0-9]+$"
               OR id GREATER_EQUAL FTLPU_HW_MXM_STREAM_COUNT OR id IN_LIST used_streams)
                message(FATAL_ERROR "weight_ingress.${field} requires distinct stream IDs in [0,31], got ${id}")
            endif()
            list(APPEND ids ${id})
            list(APPEND used_streams ${id})
        endforeach()
        string(TOUPPER "${field}" key)
        list(JOIN ids ", " FTLPU_HW_MXM_${key})
    endmacro()

    set(used_streams "")
    ftlpu_mxm_stream_ids(quantized_weight_stream 1)
    ftlpu_mxm_stream_ids(parameter_streams 5)
    ftlpu_mxm_stream_ids(bf16_direct_streams 2)

    # Schema v2 makes the physical stream network part of the shared target
    # description.  Paths are only JSON authoring sugar: generated C++ always
    # contains a flat, constexpr list of directed routes.
    macro(ftlpu_json_length output)
        string(JSON ${output} ERROR_VARIABLE FTLPU_JSON_ERROR
            LENGTH "${FTLPU_HW_JSON}" ${ARGN})
        if(FTLPU_JSON_ERROR)
            string(JOIN "." FTLPU_JSON_FIELD ${ARGN})
            message(FATAL_ERROR
                "Invalid FTLPU hardware configuration array '${FTLPU_JSON_FIELD}': "
                "${FTLPU_JSON_ERROR}")
        endif()
    endmacro()

    macro(ftlpu_stream_name_is_valid value context)
        if(NOT "${value}" MATCHES "^[A-Za-z0-9_.-]+$")
            message(FATAL_ERROR
                "${context} must contain only letters, digits, '.', '_' or '-'")
        endif()
    endmacro()

    macro(ftlpu_stream_column_id output column_name context)
        list(FIND FTLPU_STREAM_COLUMN_NAMES "${column_name}" ${output})
        if(${output} EQUAL -1)
            message(FATAL_ERROR
                "${context} references unknown stream column '${column_name}'")
        endif()
    endmacro()

    macro(ftlpu_stream_fabric_id output fabric_name context)
        list(FIND FTLPU_STREAM_FABRIC_NAMES "${fabric_name}" ${output})
        if(${output} EQUAL -1)
            message(FATAL_ERROR
                "${context} references unknown stream fabric '${fabric_name}'")
        endif()
    endmacro()

    macro(ftlpu_stream_flow output value context)
        if("${value}" STREQUAL "forward")
            set(${output} "::ftlpu::target::StreamFlow::Forward")
        elseif("${value}" STREQUAL "reverse")
            set(${output} "::ftlpu::target::StreamFlow::Reverse")
        else()
            message(FATAL_ERROR "${context} has invalid flow '${value}'")
        endif()
    endmacro()

    macro(ftlpu_stream_route_kind output value context)
        if("${value}" STREQUAL "normal")
            set(${output} "::ftlpu::target::StreamRouteKind::Normal")
        elseif("${value}" STREQUAL "bypass")
            set(${output} "::ftlpu::target::StreamRouteKind::Bypass")
        else()
            message(FATAL_ERROR "${context} has invalid route kind '${value}'")
        endif()
    endmacro()

    macro(ftlpu_stream_cpp_bool output value)
        if(${value})
            set(${output} true)
        else()
            set(${output} false)
        endif()
    endmacro()

    macro(ftlpu_stream_append_route name source destination flow kind enabled multicast latency context)
        ftlpu_stream_name_is_valid("${name}" "${context}.name")
        list(FIND FTLPU_STREAM_ROUTE_NAMES "${name}" FTLPU_STREAM_ROUTE_DUPLICATE)
        if(NOT FTLPU_STREAM_ROUTE_DUPLICATE EQUAL -1)
            message(FATAL_ERROR "duplicate stream route name '${name}'")
        endif()
        if(NOT "${latency}" MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "${context}.latency_cycles must be a positive integer")
        endif()
        list(APPEND FTLPU_STREAM_ROUTE_NAMES "${name}")
        string(APPEND FTLPU_STREAM_ROUTE_INITIALIZERS
            "    ::ftlpu::target::StreamRouteDescriptor{\"${name}\", ${source}, ${destination}, ${flow}, ${kind}, ${enabled}, ${multicast}, ${latency}},\n")
        math(EXPR FTLPU_STREAM_ROUTE_COUNT "${FTLPU_STREAM_ROUTE_COUNT} + 1")
    endmacro()

    macro(ftlpu_stream_read_port output)
        ftlpu_json_get(FTLPU_STREAM_PORT_COLUMN ${ARGN} column)
        ftlpu_json_get(FTLPU_STREAM_PORT_FLOW ${ARGN} flow)
        string(JOIN "." FTLPU_STREAM_PORT_CONTEXT ${ARGN})
        ftlpu_stream_column_id(FTLPU_STREAM_PORT_COLUMN_ID
            "${FTLPU_STREAM_PORT_COLUMN}" "${FTLPU_STREAM_PORT_CONTEXT}")
        ftlpu_stream_flow(FTLPU_STREAM_PORT_FLOW_ENUM
            "${FTLPU_STREAM_PORT_FLOW}" "${FTLPU_STREAM_PORT_CONTEXT}")
        set(${output}
            "::ftlpu::target::StreamPortDescriptor{${FTLPU_STREAM_PORT_COLUMN_ID}, ${FTLPU_STREAM_PORT_FLOW_ENUM}}")
    endmacro()

    ftlpu_json_length(FTLPU_STREAM_FABRIC_COUNT
        stream_topology fabric_template replicas)
    if(FTLPU_STREAM_FABRIC_COUNT EQUAL 0)
        message(FATAL_ERROR "stream_topology.fabric_template.replicas must not be empty")
    endif()
    if(NOT FTLPU_STREAM_FABRIC_COUNT EQUAL FTLPU_HW_HEMISPHERES)
        message(FATAL_ERROR
            "stream fabric replica count must equal topology.hemispheres")
    endif()
    set(FTLPU_STREAM_FABRIC_NAMES)
    set(FTLPU_STREAM_FABRIC_INITIALIZERS "")
    math(EXPR FTLPU_STREAM_FABRIC_LAST "${FTLPU_STREAM_FABRIC_COUNT} - 1")
    foreach(index RANGE 0 ${FTLPU_STREAM_FABRIC_LAST})
        ftlpu_json_get(FTLPU_STREAM_FABRIC_NAME
            stream_topology fabric_template replicas ${index})
        ftlpu_stream_name_is_valid("${FTLPU_STREAM_FABRIC_NAME}"
            "stream_topology.fabric_template.replicas[${index}]")
        list(FIND FTLPU_STREAM_FABRIC_NAMES "${FTLPU_STREAM_FABRIC_NAME}"
            FTLPU_STREAM_FABRIC_DUPLICATE)
        if(NOT FTLPU_STREAM_FABRIC_DUPLICATE EQUAL -1)
            message(FATAL_ERROR "duplicate stream fabric '${FTLPU_STREAM_FABRIC_NAME}'")
        endif()
        list(APPEND FTLPU_STREAM_FABRIC_NAMES "${FTLPU_STREAM_FABRIC_NAME}")
        string(APPEND FTLPU_STREAM_FABRIC_INITIALIZERS
            "    std::string_view{\"${FTLPU_STREAM_FABRIC_NAME}\"},\n")
    endforeach()

    ftlpu_json_length(FTLPU_STREAM_COLUMN_COUNT
        stream_topology fabric_template columns)
    if(FTLPU_STREAM_COLUMN_COUNT EQUAL 0)
        message(FATAL_ERROR "stream_topology.fabric_template.columns must not be empty")
    endif()
    set(FTLPU_STREAM_COLUMN_NAMES)
    set(FTLPU_STREAM_COLUMN_INITIALIZERS "")
    math(EXPR FTLPU_STREAM_COLUMN_LAST "${FTLPU_STREAM_COLUMN_COUNT} - 1")
    foreach(index RANGE 0 ${FTLPU_STREAM_COLUMN_LAST})
        ftlpu_json_get(FTLPU_STREAM_COLUMN_NAME
            stream_topology fabric_template columns ${index})
        ftlpu_stream_name_is_valid("${FTLPU_STREAM_COLUMN_NAME}"
            "stream_topology.fabric_template.columns[${index}]")
        list(FIND FTLPU_STREAM_COLUMN_NAMES "${FTLPU_STREAM_COLUMN_NAME}"
            FTLPU_STREAM_COLUMN_DUPLICATE)
        if(NOT FTLPU_STREAM_COLUMN_DUPLICATE EQUAL -1)
            message(FATAL_ERROR "duplicate stream column '${FTLPU_STREAM_COLUMN_NAME}'")
        endif()
        list(APPEND FTLPU_STREAM_COLUMN_NAMES "${FTLPU_STREAM_COLUMN_NAME}")
        string(APPEND FTLPU_STREAM_COLUMN_INITIALIZERS
            "    ::ftlpu::target::StreamColumnDescriptor{\"${FTLPU_STREAM_COLUMN_NAME}\"},\n")
    endforeach()

    set(FTLPU_STREAM_ROUTE_NAMES)
    set(FTLPU_STREAM_ROUTE_INITIALIZERS "")
    set(FTLPU_STREAM_ROUTE_COUNT 0)
    ftlpu_json_length(FTLPU_STREAM_PATH_COUNT
        stream_topology fabric_template paths)
    if(FTLPU_STREAM_PATH_COUNT GREATER 0)
        math(EXPR FTLPU_STREAM_PATH_LAST "${FTLPU_STREAM_PATH_COUNT} - 1")
        foreach(path_index RANGE 0 ${FTLPU_STREAM_PATH_LAST})
            set(FTLPU_STREAM_PATH_CONTEXT
                "stream_topology.fabric_template.paths[${path_index}]")
            ftlpu_json_get(FTLPU_STREAM_PATH_NAME
                stream_topology fabric_template paths ${path_index} name)
            ftlpu_stream_name_is_valid("${FTLPU_STREAM_PATH_NAME}"
                "${FTLPU_STREAM_PATH_CONTEXT}.name")
            ftlpu_json_get(FTLPU_STREAM_PATH_BIDIRECTIONAL
                stream_topology fabric_template paths ${path_index} bidirectional)
            ftlpu_json_get(FTLPU_STREAM_PATH_KIND
                stream_topology fabric_template paths ${path_index} kind)
            ftlpu_json_get(FTLPU_STREAM_PATH_ENABLED
                stream_topology fabric_template paths ${path_index} enabled_by_default)
            ftlpu_json_get(FTLPU_STREAM_PATH_MULTICAST
                stream_topology fabric_template paths ${path_index} multicast_allowed)
            ftlpu_json_get(FTLPU_STREAM_PATH_LATENCY
                stream_topology fabric_template paths ${path_index} hop_latency_cycles)
            ftlpu_stream_route_kind(FTLPU_STREAM_PATH_KIND_ENUM
                "${FTLPU_STREAM_PATH_KIND}" "${FTLPU_STREAM_PATH_CONTEXT}")
            ftlpu_stream_cpp_bool(FTLPU_STREAM_PATH_BIDIRECTIONAL_CPP
                "${FTLPU_STREAM_PATH_BIDIRECTIONAL}")
            ftlpu_stream_cpp_bool(FTLPU_STREAM_PATH_ENABLED_CPP
                "${FTLPU_STREAM_PATH_ENABLED}")
            ftlpu_stream_cpp_bool(FTLPU_STREAM_PATH_MULTICAST_CPP
                "${FTLPU_STREAM_PATH_MULTICAST}")
            ftlpu_json_length(FTLPU_STREAM_PATH_COLUMN_COUNT
                stream_topology fabric_template paths ${path_index} columns)
            if(FTLPU_STREAM_PATH_COLUMN_COUNT LESS 2)
                message(FATAL_ERROR "${FTLPU_STREAM_PATH_CONTEXT}.columns needs at least two columns")
            endif()
            math(EXPR FTLPU_STREAM_PATH_EDGE_LAST
                "${FTLPU_STREAM_PATH_COLUMN_COUNT} - 2")
            foreach(edge_index RANGE 0 ${FTLPU_STREAM_PATH_EDGE_LAST})
                math(EXPR next_index "${edge_index} + 1")
                ftlpu_json_get(FTLPU_STREAM_PATH_SOURCE_NAME
                    stream_topology fabric_template paths ${path_index} columns ${edge_index})
                ftlpu_json_get(FTLPU_STREAM_PATH_DESTINATION_NAME
                    stream_topology fabric_template paths ${path_index} columns ${next_index})
                ftlpu_stream_column_id(FTLPU_STREAM_PATH_SOURCE
                    "${FTLPU_STREAM_PATH_SOURCE_NAME}" "${FTLPU_STREAM_PATH_CONTEXT}")
                ftlpu_stream_column_id(FTLPU_STREAM_PATH_DESTINATION
                    "${FTLPU_STREAM_PATH_DESTINATION_NAME}" "${FTLPU_STREAM_PATH_CONTEXT}")
                if(NOT FTLPU_STREAM_PATH_SOURCE LESS FTLPU_STREAM_PATH_DESTINATION)
                    message(FATAL_ERROR
                        "${FTLPU_STREAM_PATH_CONTEXT}.columns must follow fabric_template.columns order")
                endif()
                set(FTLPU_STREAM_FORWARD_ROUTE_NAME
                    "${FTLPU_STREAM_PATH_NAME}.forward.${edge_index}")
                ftlpu_stream_append_route(
                    "${FTLPU_STREAM_FORWARD_ROUTE_NAME}"
                    "${FTLPU_STREAM_PATH_SOURCE}" "${FTLPU_STREAM_PATH_DESTINATION}"
                    "::ftlpu::target::StreamFlow::Forward" "${FTLPU_STREAM_PATH_KIND_ENUM}"
                    "${FTLPU_STREAM_PATH_ENABLED_CPP}" "${FTLPU_STREAM_PATH_MULTICAST_CPP}"
                    "${FTLPU_STREAM_PATH_LATENCY}" "${FTLPU_STREAM_PATH_CONTEXT}")
                if(FTLPU_STREAM_PATH_BIDIRECTIONAL_CPP)
                    set(FTLPU_STREAM_REVERSE_ROUTE_NAME
                        "${FTLPU_STREAM_PATH_NAME}.reverse.${edge_index}")
                    ftlpu_stream_append_route(
                        "${FTLPU_STREAM_REVERSE_ROUTE_NAME}"
                        "${FTLPU_STREAM_PATH_DESTINATION}" "${FTLPU_STREAM_PATH_SOURCE}"
                        "::ftlpu::target::StreamFlow::Reverse" "${FTLPU_STREAM_PATH_KIND_ENUM}"
                        "${FTLPU_STREAM_PATH_ENABLED_CPP}" "${FTLPU_STREAM_PATH_MULTICAST_CPP}"
                        "${FTLPU_STREAM_PATH_LATENCY}" "${FTLPU_STREAM_PATH_CONTEXT}")
                endif()
            endforeach()
        endforeach()
    endif()

    ftlpu_json_length(FTLPU_STREAM_EXPLICIT_ROUTE_COUNT
        stream_topology fabric_template routes)
    if(FTLPU_STREAM_EXPLICIT_ROUTE_COUNT GREATER 0)
        math(EXPR FTLPU_STREAM_EXPLICIT_ROUTE_LAST
            "${FTLPU_STREAM_EXPLICIT_ROUTE_COUNT} - 1")
        foreach(route_index RANGE 0 ${FTLPU_STREAM_EXPLICIT_ROUTE_LAST})
            set(FTLPU_STREAM_ROUTE_CONTEXT
                "stream_topology.fabric_template.routes[${route_index}]")
            ftlpu_json_get(FTLPU_STREAM_ROUTE_NAME
                stream_topology fabric_template routes ${route_index} name)
            ftlpu_json_get(FTLPU_STREAM_ROUTE_SOURCE_NAME
                stream_topology fabric_template routes ${route_index} source)
            ftlpu_json_get(FTLPU_STREAM_ROUTE_DESTINATION_NAME
                stream_topology fabric_template routes ${route_index} destination)
            ftlpu_json_get(FTLPU_STREAM_ROUTE_FLOW
                stream_topology fabric_template routes ${route_index} flow)
            ftlpu_json_get(FTLPU_STREAM_ROUTE_KIND
                stream_topology fabric_template routes ${route_index} kind)
            ftlpu_json_get(FTLPU_STREAM_ROUTE_ENABLED
                stream_topology fabric_template routes ${route_index} enabled_by_default)
            ftlpu_json_get(FTLPU_STREAM_ROUTE_MULTICAST
                stream_topology fabric_template routes ${route_index} multicast_allowed)
            ftlpu_json_get(FTLPU_STREAM_ROUTE_LATENCY
                stream_topology fabric_template routes ${route_index} latency_cycles)
            ftlpu_stream_column_id(FTLPU_STREAM_ROUTE_SOURCE
                "${FTLPU_STREAM_ROUTE_SOURCE_NAME}" "${FTLPU_STREAM_ROUTE_CONTEXT}")
            ftlpu_stream_column_id(FTLPU_STREAM_ROUTE_DESTINATION
                "${FTLPU_STREAM_ROUTE_DESTINATION_NAME}" "${FTLPU_STREAM_ROUTE_CONTEXT}")
            ftlpu_stream_flow(FTLPU_STREAM_ROUTE_FLOW_ENUM
                "${FTLPU_STREAM_ROUTE_FLOW}" "${FTLPU_STREAM_ROUTE_CONTEXT}")
            if(FTLPU_STREAM_ROUTE_FLOW STREQUAL "forward"
               AND NOT FTLPU_STREAM_ROUTE_SOURCE LESS FTLPU_STREAM_ROUTE_DESTINATION)
                message(FATAL_ERROR
                    "${FTLPU_STREAM_ROUTE_CONTEXT} forward flow must increase the column ID")
            elseif(FTLPU_STREAM_ROUTE_FLOW STREQUAL "reverse"
                   AND NOT FTLPU_STREAM_ROUTE_SOURCE GREATER FTLPU_STREAM_ROUTE_DESTINATION)
                message(FATAL_ERROR
                    "${FTLPU_STREAM_ROUTE_CONTEXT} reverse flow must decrease the column ID")
            endif()
            ftlpu_stream_route_kind(FTLPU_STREAM_ROUTE_KIND_ENUM
                "${FTLPU_STREAM_ROUTE_KIND}" "${FTLPU_STREAM_ROUTE_CONTEXT}")
            ftlpu_stream_cpp_bool(FTLPU_STREAM_ROUTE_ENABLED_CPP
                "${FTLPU_STREAM_ROUTE_ENABLED}")
            ftlpu_stream_cpp_bool(FTLPU_STREAM_ROUTE_MULTICAST_CPP
                "${FTLPU_STREAM_ROUTE_MULTICAST}")
            ftlpu_stream_append_route(
                "${FTLPU_STREAM_ROUTE_NAME}"
                "${FTLPU_STREAM_ROUTE_SOURCE}" "${FTLPU_STREAM_ROUTE_DESTINATION}"
                "${FTLPU_STREAM_ROUTE_FLOW_ENUM}" "${FTLPU_STREAM_ROUTE_KIND_ENUM}"
                "${FTLPU_STREAM_ROUTE_ENABLED_CPP}" "${FTLPU_STREAM_ROUTE_MULTICAST_CPP}"
                "${FTLPU_STREAM_ROUTE_LATENCY}" "${FTLPU_STREAM_ROUTE_CONTEXT}")
        endforeach()
    endif()

    ftlpu_json_get(FTLPU_STREAM_MEM_SLICES_PER_GROUP
        stream_topology bindings mem slices_per_group)
    if(NOT FTLPU_STREAM_MEM_SLICES_PER_GROUP MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "stream_topology.bindings.mem.slices_per_group must be positive")
    endif()
    math(EXPR FTLPU_STREAM_MEM_GROUP_REMAINDER
        "${FTLPU_HW_MEM_SLICES} % ${FTLPU_STREAM_MEM_SLICES_PER_GROUP}")
    if(NOT FTLPU_STREAM_MEM_GROUP_REMAINDER EQUAL 0)
        message(FATAL_ERROR "mem.slices_per_hemisphere must divide evenly into stream MEM groups")
    endif()
    math(EXPR FTLPU_STREAM_EXPECTED_MEM_BOUNDARIES
        "${FTLPU_HW_MEM_SLICES} / ${FTLPU_STREAM_MEM_SLICES_PER_GROUP} + 1")
    ftlpu_json_length(FTLPU_STREAM_MEM_BOUNDARY_COUNT
        stream_topology bindings mem boundary_columns)
    if(NOT FTLPU_STREAM_MEM_BOUNDARY_COUNT EQUAL FTLPU_STREAM_EXPECTED_MEM_BOUNDARIES)
        message(FATAL_ERROR
            "stream_topology.bindings.mem.boundary_columns has the wrong size")
    endif()
    set(FTLPU_STREAM_MEM_BOUNDARY_INITIALIZERS "")
    math(EXPR FTLPU_STREAM_MEM_BOUNDARY_LAST
        "${FTLPU_STREAM_MEM_BOUNDARY_COUNT} - 1")
    foreach(index RANGE 0 ${FTLPU_STREAM_MEM_BOUNDARY_LAST})
        ftlpu_json_get(FTLPU_STREAM_MEM_BOUNDARY_NAME
            stream_topology bindings mem boundary_columns ${index})
        ftlpu_stream_column_id(FTLPU_STREAM_MEM_BOUNDARY_ID
            "${FTLPU_STREAM_MEM_BOUNDARY_NAME}"
            "stream_topology.bindings.mem.boundary_columns[${index}]")
        string(APPEND FTLPU_STREAM_MEM_BOUNDARY_INITIALIZERS
            "    std::size_t{${FTLPU_STREAM_MEM_BOUNDARY_ID}},\n")
    endforeach()

    ftlpu_stream_read_port(FTLPU_STREAM_SXM_FORWARD_INPUT
        stream_topology bindings sxm forward_input)
    ftlpu_stream_read_port(FTLPU_STREAM_SXM_FORWARD_OUTPUT
        stream_topology bindings sxm forward_output)
    ftlpu_stream_read_port(FTLPU_STREAM_SXM_REVERSE_INPUT
        stream_topology bindings sxm reverse_input)
    ftlpu_stream_read_port(FTLPU_STREAM_SXM_REVERSE_OUTPUT
        stream_topology bindings sxm reverse_output)
    ftlpu_stream_read_port(FTLPU_STREAM_MXM_WEIGHT_INPUT
        stream_topology bindings mxm weight_input)
    ftlpu_stream_read_port(FTLPU_STREAM_MXM_ACTIVATION_INPUT
        stream_topology bindings mxm activation_input)
    ftlpu_stream_read_port(FTLPU_STREAM_MXM_RESULT_OUTPUT
        stream_topology bindings mxm result_output)
    ftlpu_stream_read_port(FTLPU_STREAM_VXM_INPUT
        stream_topology bindings vxm input)
    ftlpu_stream_read_port(FTLPU_STREAM_VXM_OUTPUT
        stream_topology bindings vxm output)
    ftlpu_stream_read_port(FTLPU_STREAM_C2C_TX_INPUT
        stream_topology bindings c2c tx_input)
    ftlpu_stream_read_port(FTLPU_STREAM_C2C_RX_OUTPUT
        stream_topology bindings c2c rx_output)

    set(FTLPU_STREAM_TRANSFER_INITIALIZERS "")
    set(FTLPU_STREAM_TRANSFER_NAMES)
    ftlpu_json_length(FTLPU_STREAM_TRANSFER_COUNT
        stream_topology system_transfers)
    if(FTLPU_STREAM_TRANSFER_COUNT GREATER 0)
        math(EXPR FTLPU_STREAM_TRANSFER_LAST "${FTLPU_STREAM_TRANSFER_COUNT} - 1")
        foreach(index RANGE 0 ${FTLPU_STREAM_TRANSFER_LAST})
            set(FTLPU_STREAM_TRANSFER_CONTEXT "stream_topology.system_transfers[${index}]")
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_NAME
                stream_topology system_transfers ${index} name)
            ftlpu_stream_name_is_valid("${FTLPU_STREAM_TRANSFER_NAME}"
                "${FTLPU_STREAM_TRANSFER_CONTEXT}.name")
            list(FIND FTLPU_STREAM_TRANSFER_NAMES "${FTLPU_STREAM_TRANSFER_NAME}"
                FTLPU_STREAM_TRANSFER_DUPLICATE)
            if(NOT FTLPU_STREAM_TRANSFER_DUPLICATE EQUAL -1)
                message(FATAL_ERROR "duplicate stream system transfer '${FTLPU_STREAM_TRANSFER_NAME}'")
            endif()
            list(APPEND FTLPU_STREAM_TRANSFER_NAMES "${FTLPU_STREAM_TRANSFER_NAME}")
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_KIND
                stream_topology system_transfers ${index} kind)
            if(NOT FTLPU_STREAM_TRANSFER_KIND STREQUAL "passive_bridge")
                message(FATAL_ERROR
                    "${FTLPU_STREAM_TRANSFER_CONTEXT} has unsupported kind '${FTLPU_STREAM_TRANSFER_KIND}'")
            endif()
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_SOURCE_FABRIC_NAME
                stream_topology system_transfers ${index} source fabric)
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_SOURCE_COLUMN_NAME
                stream_topology system_transfers ${index} source column)
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_SOURCE_FLOW
                stream_topology system_transfers ${index} source flow)
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_DESTINATION_FABRIC_NAME
                stream_topology system_transfers ${index} destination fabric)
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_DESTINATION_COLUMN_NAME
                stream_topology system_transfers ${index} destination column)
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_DESTINATION_FLOW
                stream_topology system_transfers ${index} destination flow)
            ftlpu_json_get(FTLPU_STREAM_TRANSFER_LATENCY
                stream_topology system_transfers ${index} latency_cycles)
            if(NOT FTLPU_STREAM_TRANSFER_LATENCY MATCHES "^[1-9][0-9]*$")
                message(FATAL_ERROR
                    "${FTLPU_STREAM_TRANSFER_CONTEXT}.latency_cycles must be positive")
            endif()
            ftlpu_stream_fabric_id(FTLPU_STREAM_TRANSFER_SOURCE_FABRIC
                "${FTLPU_STREAM_TRANSFER_SOURCE_FABRIC_NAME}" "${FTLPU_STREAM_TRANSFER_CONTEXT}")
            ftlpu_stream_fabric_id(FTLPU_STREAM_TRANSFER_DESTINATION_FABRIC
                "${FTLPU_STREAM_TRANSFER_DESTINATION_FABRIC_NAME}" "${FTLPU_STREAM_TRANSFER_CONTEXT}")
            ftlpu_stream_column_id(FTLPU_STREAM_TRANSFER_SOURCE_COLUMN
                "${FTLPU_STREAM_TRANSFER_SOURCE_COLUMN_NAME}" "${FTLPU_STREAM_TRANSFER_CONTEXT}")
            ftlpu_stream_column_id(FTLPU_STREAM_TRANSFER_DESTINATION_COLUMN
                "${FTLPU_STREAM_TRANSFER_DESTINATION_COLUMN_NAME}" "${FTLPU_STREAM_TRANSFER_CONTEXT}")
            ftlpu_stream_flow(FTLPU_STREAM_TRANSFER_SOURCE_FLOW_ENUM
                "${FTLPU_STREAM_TRANSFER_SOURCE_FLOW}" "${FTLPU_STREAM_TRANSFER_CONTEXT}")
            ftlpu_stream_flow(FTLPU_STREAM_TRANSFER_DESTINATION_FLOW_ENUM
                "${FTLPU_STREAM_TRANSFER_DESTINATION_FLOW}" "${FTLPU_STREAM_TRANSFER_CONTEXT}")
            string(APPEND FTLPU_STREAM_TRANSFER_INITIALIZERS
                "    ::ftlpu::target::StreamSystemTransferDescriptor{\"${FTLPU_STREAM_TRANSFER_NAME}\", ::ftlpu::target::StreamSystemTransferKind::PassiveBridge, ${FTLPU_STREAM_TRANSFER_SOURCE_FABRIC}, {${FTLPU_STREAM_TRANSFER_SOURCE_COLUMN}, ${FTLPU_STREAM_TRANSFER_SOURCE_FLOW_ENUM}}, ${FTLPU_STREAM_TRANSFER_DESTINATION_FABRIC}, {${FTLPU_STREAM_TRANSFER_DESTINATION_COLUMN}, ${FTLPU_STREAM_TRANSFER_DESTINATION_FLOW_ENUM}}, ${FTLPU_STREAM_TRANSFER_LATENCY}},\n")
        endforeach()
    endif()

    get_filename_component(output_directory "${output_header}" DIRECTORY)
    file(MAKE_DIRECTORY "${output_directory}")
    # Hash resolved fields, not JSON formatting or omitted defaults.
    set(FTLPU_DISTRIBUTED_AXI "${AXI_VERSION}" PARENT_SCOPE)
    set(AXI_PROFILE_HASH "")
    # SOFTWARE identifies the input file by its byte hash. Keep that separate
    # from the resolved profile identity (including its existing hash values).
    set(FTLPU_SOURCE_ID_DECL "")
    file(READ "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/hardware_config.hpp.in" profile_template)
    string(CONFIGURE "${profile_template}" profile_normalized @ONLY)
    string(SHA256 AXI_PROFILE_HASH "${profile_normalized}")
    file(SHA256 "${input_json}" source_id)
    set(FTLPU_SOURCE_ID_DECL
        "inline constexpr std::string_view kConfigurationFingerprint = \"${source_id}\";\n")
    configure_file(
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/hardware_config.hpp.in"
        "${output_header}"
        @ONLY)

    message(STATUS
        "FTLPU hardware target '${FTLPU_HW_TARGET_NAME}' from ${input_json}")
endfunction()
