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
    ftlpu_json_get(FTLPU_HW_VXM_COLUMNS vxm alus)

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
    # Legacy targets omit c2c and retain the original 32-byte link beat.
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

    # Older targets coupled transport channel count to tile width.
    string(JSON FTLPU_C2C_CHANNELS ERROR_VARIABLE channel_error GET "${FTLPU_HW_JSON}" c2c streams_per_direction)
    if(channel_error)
        set(FTLPU_C2C_CHANNELS ${FTLPU_HW_LANES_PER_TILE})
    endif()
    math(EXPR stream_limit "${FTLPU_HW_SR_REGISTERS} / 2")
    if(NOT FTLPU_C2C_CHANNELS MATCHES "^[1-9][0-9]*$" OR FTLPU_C2C_CHANNELS GREATER stream_limit)
        message(FATAL_ERROR "c2c.streams_per_direction exceeds the physical stream range")
    endif()
    # Simulation timing knobs are optional and independent of the ISA/ABI.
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
        if(NOT "${${output}}" MATCHES "^[1-9][0-9]*$"
            OR "${${output}}" GREATER 2147483647)
            message(FATAL_ERROR "${section}.${field} must be a positive integer <= 2147483647")
        endif()
    endmacro()
    ftlpu_timing_parameter(FTLPU_DMA_FIFO_DEPTH 16 external_memory dma_fifo_depth_vectors)
    ftlpu_timing_parameter(FTLPU_PROGRAM_BUS_BYTES 32 program_load bus_bytes_per_cycle)
    ftlpu_timing_parameter(FTLPU_PROGRAM_ROUTE_LATENCY 1 program_load route_latency_cycles)
    ftlpu_timing_parameter(FTLPU_PROGRAM_WRITE_II 1 program_load imem_write_ii_cycles)
    ftlpu_timing_parameter(FTLPU_PROGRAM_COMMIT_LATENCY 1 program_load imem_write_commit_latency_cycles)

    # External-memory timing belongs to the target, not to the model: the DDR
    # budget, latency and outstanding-request depth come from the same workbook
    # that fixes the MEM geometry. Targets that omit the object keep the legacy
    # 500 MHz dual-channel DDR4-3200 platform.
    macro(ftlpu_external_memory_value output default_value allow_zero field)
        string(JSON FTLPU_EXTERNAL_TYPE ERROR_VARIABLE FTLPU_EXTERNAL_SECTION_ERROR
            TYPE "${FTLPU_HW_JSON}" external_memory)
        if(FTLPU_EXTERNAL_SECTION_ERROR)
            set(${output} ${default_value})
        elseif(NOT FTLPU_EXTERNAL_TYPE STREQUAL "OBJECT")
            message(FATAL_ERROR "external_memory must be an object")
        else()
            string(JSON FTLPU_EXTERNAL_VALUE ERROR_VARIABLE FTLPU_EXTERNAL_FIELD_ERROR
                GET "${FTLPU_HW_JSON}" external_memory ${field})
            if(FTLPU_EXTERNAL_FIELD_ERROR)
                set(${output} ${default_value})
            else()
                set(${output} ${FTLPU_EXTERNAL_VALUE})
            endif()
        endif()
        if(${allow_zero})
            set(FTLPU_EXTERNAL_PATTERN "^[0-9]+$")
            set(FTLPU_EXTERNAL_RULE "a non-negative integer")
        else()
            set(FTLPU_EXTERNAL_PATTERN "^[1-9][0-9]*$")
            set(FTLPU_EXTERNAL_RULE "a positive integer")
        endif()
        if(NOT "${${output}}" MATCHES "${FTLPU_EXTERNAL_PATTERN}"
           OR "${${output}}" GREATER 9223372036854775807)
            message(FATAL_ERROR
                "external_memory.${field} must be ${FTLPU_EXTERNAL_RULE} <= 2^63-1")
        endif()
    endmacro()

    # Prefer the explicit effective peak. Older profiles only stored the
    # already-reduced figure under a name that read like a device peak.
    string(JSON FTLPU_DDR_EFFECTIVE_PEAK ERROR_VARIABLE FTLPU_DDR_EFFECTIVE_ERROR
        GET "${FTLPU_HW_JSON}" external_memory ddr_effective_peak_bytes_per_second)
    if(FTLPU_DDR_EFFECTIVE_ERROR)
        string(JSON FTLPU_DDR_LEGACY_PEAK ERROR_VARIABLE FTLPU_DDR_LEGACY_ERROR
            GET "${FTLPU_HW_JSON}" external_memory ddr_peak_bandwidth_mbytes_per_second)
        if(FTLPU_DDR_LEGACY_ERROR)
            set(FTLPU_DDR_PEAK_BYTES_PER_SECOND 51200000000)
        else()
            math(EXPR FTLPU_DDR_PEAK_BYTES_PER_SECOND
                "${FTLPU_DDR_LEGACY_PEAK} * 1000000")
        endif()
    else()
        set(FTLPU_DDR_PEAK_BYTES_PER_SECOND ${FTLPU_DDR_EFFECTIVE_PEAK})
    endif()
    if(NOT FTLPU_DDR_PEAK_BYTES_PER_SECOND MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR
            "external memory peak bandwidth must be a positive integer")
    endif()

    ftlpu_external_memory_value(FTLPU_DDR_CLOCK_MHZ 500 OFF lpu_clock_mhz)
    math(EXPR FTLPU_DDR_CLOCK_HZ "${FTLPU_DDR_CLOCK_MHZ} * 1000000")
    ftlpu_external_memory_value(FTLPU_DDR_READ_LATENCY 35 OFF ddr_read_latency_cycles)
    ftlpu_external_memory_value(FTLPU_DDR_WRITE_LATENCY 25 OFF ddr_write_latency_cycles)
    ftlpu_external_memory_value(FTLPU_DDR_QUEUE_DEPTH 256 OFF ddr_request_queue_depth)
    ftlpu_external_memory_value(FTLPU_DDR_READ_JITTER 15 ON ddr_read_latency_jitter_cycles)
    ftlpu_external_memory_value(FTLPU_DDR_WRITE_JITTER 10 ON ddr_write_latency_jitter_cycles)

    include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/FTLPUIcuGeometry.cmake")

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
        FTLPU_HW_MXM_ACCUM_CONTEXTS
        FTLPU_HW_VXM_COLUMNS)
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
    if(NOT FTLPU_HW_VXM_COLUMNS EQUAL 16)
        message(FATAL_ERROR
            "The develop VXM requires vxm.alus = 16 (two mirrored eight-stage chains)")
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

    string(JSON FTLPU_HW_MXM_MODE_COUNT ERROR_VARIABLE FTLPU_JSON_ERROR
        LENGTH "${FTLPU_HW_JSON}" mxm supported_modes)
    if(FTLPU_JSON_ERROR OR FTLPU_HW_MXM_MODE_COUNT EQUAL 0)
        message(FATAL_ERROR "mxm.supported_modes must be a non-empty array")
    endif()
    foreach(mode WS_VECTOR WS_BLOCK IS_VECTOR IS_BLOCK)
        set(FTLPU_HW_MXM_SUPPORTS_${mode} false)
    endforeach()
    math(EXPR FTLPU_HW_MXM_MODE_LAST "${FTLPU_HW_MXM_MODE_COUNT} - 1")
    foreach(index RANGE 0 ${FTLPU_HW_MXM_MODE_LAST})
        ftlpu_json_get(FTLPU_HW_MXM_MODE mxm supported_modes ${index})
        if(NOT FTLPU_HW_MXM_MODE MATCHES "^(ws|is)-(vector|block)$")
            message(FATAL_ERROR "Unsupported MXM mode '${FTLPU_HW_MXM_MODE}'; rebuild using WS/IS modes")
        endif()
        string(TOUPPER "${FTLPU_HW_MXM_MODE}" mode)
        string(REPLACE "-" "_" mode "${mode}")
        if(FTLPU_HW_MXM_SUPPORTS_${mode})
            message(FATAL_ERROR "Duplicate MXM mode '${FTLPU_HW_MXM_MODE}'")
        endif()
        set(FTLPU_HW_MXM_SUPPORTS_${mode} true)
    endforeach()
    ftlpu_json_get(FTLPU_HW_MXM_IS_COLUMNS mxm is_columns)
    if(FTLPU_HW_MXM_IS_COLUMNS LESS 1 OR FTLPU_HW_MXM_IS_COLUMNS GREATER FTLPU_HW_TILES_PER_SLICE)
        message(FATAL_ERROR "mxm.is_columns must be within the physical supercell column count")
    endif()
    math(EXPR FTLPU_HW_MXM_IS_COLUMN_REMAINDER "${FTLPU_HW_TILES_PER_SLICE} % ${FTLPU_HW_MXM_IS_COLUMNS}")
    if(NOT FTLPU_HW_MXM_IS_COLUMN_REMAINDER EQUAL 0)
        message(FATAL_ERROR "mxm.is_columns must divide the supercell row count (topology.tiles_per_slice)")
    endif()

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

    # Expose validated geometry to CMake targets with fixed workload shapes.
    foreach(dimension HEMISPHERES TILES_PER_SLICE LANES_PER_TILE)
        set(FTLPU_HW_${dimension} "${FTLPU_HW_${dimension}}" PARENT_SCOPE)
    endforeach()

    get_filename_component(output_directory "${output_header}" DIRECTORY)
    file(MAKE_DIRECTORY "${output_directory}")
    configure_file(
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/hardware_config.hpp.in"
        "${output_header}"
        @ONLY)

    message(STATUS
        "FTLPU hardware target '${FTLPU_HW_TARGET_NAME}' from ${input_json}")
endfunction()
