function(tapeout_dump_program name)
    add_executable(${name})
    target_link_libraries(${name} PRIVATE tapeout_dump_registry_main)
    foreach(library IN LISTS ARGN)
        target_link_libraries(${name} PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${library}>")
    endforeach()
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
    set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/Generate.cmake")
    cmake_path(ABSOLUTE_PATH node_REGISTRY BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
    add_custom_command(OUTPUT "${node_REGISTRY}"
        COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=$<TARGET_FILE:${dump}>" "-DOUTPUT=${node_REGISTRY}" -P "${script}"
        DEPENDS ${dump} "${script}"
        VERBATIM)

    if(DEFINED node_PYTHON_MODULE)
        find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
        file(GLOB_RECURSE generator_sources CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/tapeout/*.py")
        cmake_path(ABSOLUTE_PATH node_PYTHON_MODULE BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
        add_custom_command(OUTPUT "${node_PYTHON_MODULE}"
            COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=${Python3_EXECUTABLE}" "-DREGISTRY=${node_REGISTRY}"
                "-DOUTPUT=${node_PYTHON_MODULE}" -P "${script}"
            DEPENDS "${node_REGISTRY}" "${script}" ${generator_sources}
            VERBATIM)
    endif()

    add_custom_target(${node_TARGET}_generate ALL DEPENDS "${node_REGISTRY}" ${node_PYTHON_MODULE})
endfunction()
