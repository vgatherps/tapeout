# Let tapeout/algebraic.hpp reorder the arithmetic it covers. See that header for details.
function(_tapeout_algebraic_options target)
    target_compile_options(${target} PRIVATE
        $<$<CXX_COMPILER_ID:Clang,AppleClang>:-fno-signed-zeros>
        $<$<CXX_COMPILER_ID:GNU>:-fopenmp-simd>)
    target_compile_definitions(${target} PRIVATE $<$<CXX_COMPILER_ID:GNU>:TAPEOUT_OPENMP_SIMD>)
endfunction()

function(tapeout_add_board target)
    cmake_parse_arguments(PARSE_ARGV 1 board "" "DIRECTORY" "NODES")
    if(NOT DEFINED board_DIRECTORY OR board_UNPARSED_ARGUMENTS OR board_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "Usage: tapeout_add_board(target DIRECTORY <dir> [NODES libraries...])")
    endif()

    get_filename_component(directory "${board_DIRECTORY}" ABSOLUTE)
    set(_tapeout_board_type "")
    set(_tapeout_board_sources "")
    include("${directory}/board.cmake")
    if(NOT _tapeout_board_type MATCHES "^(SHARED|STATIC)$" OR NOT _tapeout_board_sources)
        message(FATAL_ERROR "Invalid board manifest: ${directory}/board.cmake. Expected SHARED or STATIC and a nonempty source list.")
    endif()
    list(TRANSFORM _tapeout_board_sources PREPEND "${directory}/")
    add_library(${target} ${_tapeout_board_type} ${_tapeout_board_sources})
    target_link_libraries(${target} PRIVATE tapeout_headers nlohmann_json::nlohmann_json ${board_NODES})
    set_target_properties(${target} PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INTERPROCEDURAL_OPTIMIZATION OFF)
    target_compile_options(${target} PRIVATE -fno-lto -O2)
    _tapeout_algebraic_options(${target})
    set_property(SOURCE "${directory}/create.cpp" TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_OPTIONS -O0)

    if(_tapeout_board_type STREQUAL "SHARED")
        _tapeout_shared_options(${target} "${directory}")
    endif()
endfunction()

function(_tapeout_shared_options target directory)
    target_link_options(${target} PRIVATE -fno-lto)
    if(APPLE)
        set(exports "${directory}/exports.list")
        target_link_options(${target} PRIVATE "SHELL:-Xlinker -exported_symbols_list -Xlinker \"${exports}\"")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
           CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15 AND
           CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
            target_link_options(${target} PRIVATE -nodefaultexport)
        elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
            # The driver warns on the ASan option in non-sanitized configurations.
            target_compile_options(${target} PRIVATE "SHELL:-Xclang -fsanitize-address-use-odr-indicator")
        endif()
    else()
        set(exports "${directory}/exports.map")
        target_link_options(${target} PRIVATE -Xlinker "--version-script=${exports}")
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag(-fno-gnu-unique TAPEOUT_HAS_NO_GNU_UNIQUE)
        if(TAPEOUT_HAS_NO_GNU_UNIQUE)
            target_compile_options(${target} PRIVATE -fno-gnu-unique)
        endif()
    endif()
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${exports}")
endfunction()
