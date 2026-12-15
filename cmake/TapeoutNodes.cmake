function(tapeout_dump_program name)
    add_executable(${name})
    target_link_libraries(${name} PRIVATE tapeout_dump_registry_main)
    if(ARGC GREATER 1)
        target_link_libraries(${name} PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${ARGV1}>")
    endif()
endfunction()

function(tapeout_add_node_library)
    cmake_parse_arguments(PARSE_ARGV 0 node "" "TARGET;REGISTRY;PYTHON_MODULE" "SOURCES")
    if(NOT DEFINED node_TARGET OR NOT DEFINED node_SOURCES OR NOT DEFINED node_REGISTRY
       OR DEFINED node_UNPARSED_ARGUMENTS OR DEFINED node_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "Expected tapeout_add_node_library(TARGET name SOURCES files... REGISTRY file [PYTHON_MODULE file])")
    endif()

    add_library(${node_TARGET} STATIC ${node_SOURCES})
    set_target_properties(${node_TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(${node_TARGET} PUBLIC tapeout_registry)

    set(dump ${node_TARGET}_dump_registry)
    tapeout_dump_program(${dump} ${node_TARGET})
    set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/DumpRegistry.cmake")
    cmake_path(ABSOLUTE_PATH node_REGISTRY BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
    add_custom_command(OUTPUT "${node_REGISTRY}"
        COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=$<TARGET_FILE:${dump}>" "-DOUTPUT=${node_REGISTRY}" -P "${script}"
        DEPENDS ${dump} "${script}"
        VERBATIM)

    if(DEFINED node_PYTHON_MODULE)
        find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
        set(src "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src")
        file(GLOB generator_sources CONFIGURE_DEPENDS
            "${src}/tapeout/codegen/*.py" "${src}/tapeout/registry/*.py")
        cmake_path(ABSOLUTE_PATH node_PYTHON_MODULE BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
        add_custom_command(OUTPUT "${node_PYTHON_MODULE}"
            COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${src}"
                "${Python3_EXECUTABLE}" -P -m tapeout.codegen "${node_REGISTRY}" -o "${node_PYTHON_MODULE}.tmp"
            COMMAND "${CMAKE_COMMAND}" -E rename "${node_PYTHON_MODULE}.tmp" "${node_PYTHON_MODULE}"
            DEPENDS "${node_REGISTRY}" ${generator_sources}
            VERBATIM)
    endif()

    add_custom_target(${node_TARGET}_generate ALL DEPENDS "${node_REGISTRY}" ${node_PYTHON_MODULE})
endfunction()
