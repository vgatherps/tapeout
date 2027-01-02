function(tapeout_dump_program name)
    add_executable(${name})
    target_link_libraries(${name} PRIVATE tapeout_dump_registry_main)
    foreach(library IN LISTS ARGN)
        target_link_libraries(${name} PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${library}>")
    endforeach()
endfunction()

function(tapeout_add_node_library)
    cmake_parse_arguments(PARSE_ARGV 0 node "" "TARGET;REGISTRY;PYTHON_MODULE;INTERPRETER" "SOURCES;MAGIC")
    if(NOT DEFINED node_TARGET OR NOT DEFINED node_SOURCES OR NOT DEFINED node_REGISTRY
       OR DEFINED node_UNPARSED_ARGUMENTS OR DEFINED node_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "Expected tapeout_add_node_library(TARGET name SOURCES files... REGISTRY file [PYTHON_MODULE file [MAGIC specs...]] [INTERPRETER name])")
    endif()
    if(DEFINED node_MAGIC AND NOT DEFINED node_PYTHON_MODULE)
        message(FATAL_ERROR "MAGIC requires PYTHON_MODULE in tapeout_add_node_library")
    endif()

    add_library(${node_TARGET} STATIC ${node_SOURCES})
    set_target_properties(${node_TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(${node_TARGET} PUBLIC tapeout_registry)
    _tapeout_algebraic_options(${node_TARGET})

    if(DEFINED node_INTERPRETER)
        set(runtime "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cpp/src")
        add_library(${node_INTERPRETER} SHARED ${node_SOURCES}
            "${runtime}/registry.cpp" "${runtime}/interpreter.cpp")
        target_compile_definitions(${node_INTERPRETER} PRIVATE TAPEOUT_INTERPRETER
            "$<TARGET_PROPERTY:${node_TARGET},COMPILE_DEFINITIONS>")
        set(standard "$<TARGET_PROPERTY:${node_TARGET},CXX_STANDARD>")
        target_compile_features(${node_INTERPRETER} PRIVATE
            "$<TARGET_PROPERTY:${node_TARGET},COMPILE_FEATURES>"
            "$<$<BOOL:${standard}>:cxx_std_${standard}>")
        # The original target already diagnoses the node sources. Its warning
        # policy need not apply to the loader or to private third-party headers.
        target_compile_options(${node_INTERPRETER} PRIVATE
            "$<TARGET_PROPERTY:${node_TARGET},COMPILE_OPTIONS>" -w -fno-lto -O2)
        target_link_options(${node_INTERPRETER} PRIVATE "$<TARGET_PROPERTY:${node_TARGET},LINK_OPTIONS>")
        target_include_directories(${node_INTERPRETER} PRIVATE
            "$<TARGET_PROPERTY:${node_TARGET},INCLUDE_DIRECTORIES>")
        target_include_directories(${node_INTERPRETER} SYSTEM PRIVATE
            "$<TARGET_PROPERTY:${node_TARGET},INTERFACE_SYSTEM_INCLUDE_DIRECTORIES>")
        # The interpreter compiles its own registry.cpp with TAPEOUT_INTERPRETER.
        target_link_libraries(${node_INTERPRETER} PRIVATE tapeout_headers nlohmann_json::nlohmann_json
            "$<FILTER:$<TARGET_PROPERTY:${node_TARGET},LINK_LIBRARIES>,EXCLUDE,^tapeout_registry$>")
        set_target_properties(${node_INTERPRETER} PROPERTIES
            CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
            INTERPROCEDURAL_OPTIMIZATION OFF)
        set(exports "${CMAKE_CURRENT_BINARY_DIR}/${node_INTERPRETER}_exports")
        file(GENERATE OUTPUT "${exports}/exports.list" CONTENT "_tapeout_interpreter_v4\n")
        file(GENERATE OUTPUT "${exports}/exports.map" CONTENT "{ global: tapeout_interpreter_v4; local: *; };\n")
        _tapeout_shared_options(${node_INTERPRETER} "${exports}")
    endif()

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
        set(magic_specs)
        set(magic_depends)
        foreach(spec IN LISTS node_MAGIC)
            string(REGEX REPLACE ":[^:]*$" "" magic_source "${spec}")
            string(REGEX MATCH ":[^:]*$" magic_suffix "${spec}")
            if(magic_source MATCHES "\\.py$")
                cmake_path(ABSOLUTE_PATH magic_source BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
                list(APPEND magic_depends "${magic_source}")
                list(APPEND magic_specs "${magic_source}${magic_suffix}")
            else()
                list(APPEND magic_specs "${spec}")
            endif()
        endforeach()
        cmake_path(ABSOLUTE_PATH node_PYTHON_MODULE BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
        add_custom_command(OUTPUT "${node_PYTHON_MODULE}"
            COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=${Python3_EXECUTABLE}" "-DREGISTRY=${node_REGISTRY}"
                "-DMAGIC=${magic_specs}" "-DOUTPUT=${node_PYTHON_MODULE}" -P "${script}"
            DEPENDS "${node_REGISTRY}" "${script}" ${generator_sources} ${magic_depends}
            VERBATIM)
    endif()

    add_custom_target(${node_TARGET}_generate ALL DEPENDS "${node_REGISTRY}" ${node_PYTHON_MODULE})
endfunction()
