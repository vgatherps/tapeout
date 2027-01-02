find_package(doctest REQUIRED)

function(tapeout_test_target target)
    target_compile_options(${target} PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})
    target_link_options(${target} PRIVATE ${TAPEOUT_SANITIZE_LINK})
endfunction()

function(tapeout_doctest name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE tapeout_headers doctest::doctest)
    tapeout_test_target(${name})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

set(TAPEOUT_CF_COMMAND ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only ${TAPEOUT_WARNINGS}
    -I${PROJECT_SOURCE_DIR}/cpp/include -I${CMAKE_CURRENT_SOURCE_DIR} -isystem ${reflectcpp_SOURCE_DIR}/include)
if(CMAKE_OSX_SYSROOT)
    list(APPEND TAPEOUT_CF_COMMAND -isysroot ${CMAKE_OSX_SYSROOT})
endif()

# Compiles compile_fail/<name>.cpp twice: with -DTAPEOUT_CF_CONTROL it must compile; without it, plus any extra
# arguments, it must fail with a diagnostic matching <expected>.
function(tapeout_compile_fail name expected)
    set(source ${CMAKE_CURRENT_SOURCE_DIR}/compile_fail/${name}.cpp)
    add_test(NAME compile_fail_${name}_control COMMAND ${TAPEOUT_CF_COMMAND} -DTAPEOUT_CF_CONTROL ${source})
    set(command ${TAPEOUT_CF_COMMAND} ${ARGN} ${source})
    string(REPLACE ";" "$<SEMICOLON>" command "${command}")
    add_test(NAME compile_fail_${name}
        COMMAND ${CMAKE_COMMAND} "-DCOMMAND=${command}" "-DEXPECTED=${expected}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_compile_error.cmake)
endfunction()

tapeout_doctest(value_test)
tapeout_compile_fail(finite_math "tapeout: NaN is the invalid value of double and float" -ffast-math)

tapeout_doctest(name_test)

# Optimize, or the compiler never tries to remove the NaN checks.
tapeout_doctest(algebraic_test)
target_compile_options(algebraic_test PRIVATE -O2)
_tapeout_algebraic_options(algebraic_test)

tapeout_doctest(tensor_test)
tapeout_compile_fail(tensor_zero_length "tapeout: a vector length must be positive")
tapeout_compile_fail(tensor_zero_rows "tapeout: matrix dimensions must be positive")
tapeout_compile_fail(tensor_large_vector "tapeout: fixed vector is too large to address")
tapeout_compile_fail(tensor_too_large "tapeout: fixed matrix is too large to address")

tapeout_doctest(tensor_port_test)
tapeout_compile_fail(tensor_ephemeral_out "tapeout: EphemeralOut tensor elements require trivial default construction")
tapeout_compile_fail(tensor_const_out "tapeout: ConstOut does not support tensors")
tapeout_compile_fail(tensor_param "tapeout: Param does not support tensors")
tapeout_compile_fail(tensor_const_element_in "tapeout: declare tensor ports without const on the element type")
tapeout_compile_fail(tensor_empty_element_in "tapeout: a tensor port cannot have an empty element type")
tapeout_compile_fail(tensor_missing_value_spec "tapeout: a tensor element type needs a ValueSpec specialization")

add_executable(chunk_abi chunk_abi.cpp)
target_link_libraries(chunk_abi PRIVATE tapeout_headers)
tapeout_test_target(chunk_abi)
target_compile_options(chunk_abi PRIVATE -O2)
add_test(NAME chunk_abi COMMAND chunk_abi)

tapeout_doctest(port_test)
add_test(NAME ephemeral_abi
    COMMAND ${CMAKE_COMMAND} "-DCOMMAND=${TAPEOUT_CF_COMMAND}" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/ephemeral_probe.cpp"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/ephemeral_probe.cmake)

tapeout_compile_fail(empty_port_name "tapeout: every port name is an ASCII identifier")
tapeout_compile_fail(unterminated_port_name "tapeout: a port name must end in a null character")
tapeout_compile_fail(not_a_value_type "tapeout: a port value type needs a ValueSpec specialization")
tapeout_compile_fail(unit_in "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(unit_out "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(ephemeral_empty "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(ephemeral_nontrivial "tapeout: EphemeralOut requires trivial default construction")

tapeout_doctest(node_rules_test)
add_test(NAME compile_fail_node_rules
    COMMAND ${TAPEOUT_CF_COMMAND} -ferror-limit=0 -Xclang -verify -Xclang -verify-ignore-unexpected=note
        ${CMAKE_CURRENT_SOURCE_DIR}/compile_fail/node_rules.cpp)

tapeout_compile_fail(const_out_non_constexpr "non-constexpr function")
tapeout_compile_fail(nttp_type_mismatch "tapeout: TAPEOUT_TEMPLATE parameter types must match the template's NTTP parameter list")
tapeout_compile_fail(nttp_duplicate_name "tapeout: NTTP parameter names must be unique within a template")
tapeout_compile_fail(nttp_probe_count "tapeout: supply either no reflection probes or two distinct examples")
tapeout_compile_fail(describe_template_requires_family "tapeout: use tapeout::describe_family")
tapeout_compile_fail(family_probe_alias_base "tapeout: family reflection probe resolves to a concrete TAPEOUT_TYPE alias")
tapeout_compile_fail(family_probe_alias_alt "tapeout: family reflection probe resolves to a concrete TAPEOUT_TYPE alias")
tapeout_compile_fail(malformed_cpp_name "tapeout: use a public C.. type name or alias")
tapeout_compile_fail(param_matrix_int "tapeout: ParamMatrix holds double or float")
tapeout_compile_fail(missing_node_trait "tapeout: declare the public spelling and header with TAPEOUT_TYPE")
tapeout_compile_fail(foreign_field "tapeout: every field belongs to its aggregate")
tapeout_compile_fail(duplicate_field "tapeout: each field is declared once")
tapeout_compile_fail(unsafe_header "tapeout: cpp_header must be relative to an include root")

tapeout_doctest(node_behavior_test)

tapeout_doctest(describe_test)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(TAPEOUT_GOLDEN_REGISTRY ${CMAKE_CURRENT_SOURCE_DIR}/golden/basic_registry.json)

tapeout_doctest(registry_test)
target_sources(registry_test PRIVATE nodes/basic.cpp nodes/structs.cpp)
target_link_libraries(registry_test PRIVATE tapeout_registry nlohmann_json::nlohmann_json)
target_compile_definitions(registry_test PRIVATE TAPEOUT_GOLDEN_REGISTRY="${TAPEOUT_GOLDEN_REGISTRY}")

function(tapeout_test_node_library target)
    add_library(${target} STATIC ${ARGN})
    target_link_libraries(${target} PUBLIC tapeout_registry)
    tapeout_test_target(${target})
endfunction()

tapeout_test_node_library(tapeout_test_nodes nodes/basic.cpp nodes/structs.cpp)
tapeout_test_node_library(tapeout_test_dup_nodes nodes/duplicate.cpp)

function(tapeout_expect_output name)
    add_test(NAME ${name}
        COMMAND ${CMAKE_COMMAND} "-DPROGRAM=$<TARGET_FILE:${name}>" ${ARGN}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_program_output.cmake)
endfunction()

add_executable(tensor_bounds tensor_bounds.cpp)
target_link_libraries(tensor_bounds PRIVATE tapeout_headers)
target_compile_options(tensor_bounds PRIVATE -UNDEBUG)
tapeout_test_target(tensor_bounds)
function(tapeout_tensor_bounds case assertion)
    set(header tensor.hpp)
    if(case MATCHES "^list_")
        set(header port.hpp)
    endif()
    add_test(NAME tensor_bounds_${case}
        COMMAND ${CMAKE_COMMAND} "-DPROGRAM=$<TARGET_FILE:tensor_bounds>$<SEMICOLON>${case}" -DEXIT=23
            "-DSTDERR_CONTAINS=${header}$<SEMICOLON>${assertion}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_program_output.cmake)
endfunction()

tapeout_tensor_bounds(null_vector "data != nullptr")
tapeout_tensor_bounds(large_matrix "tensor_size_fits")
tapeout_tensor_bounds(vector "i < size()")
tapeout_tensor_bounds(matrix_row "r < rows() && c < cols()")
tapeout_tensor_bounds(row "r < rows()")
tapeout_tensor_bounds(col "c < cols()")
tapeout_tensor_bounds(row_element "i < size()")
tapeout_tensor_bounds(list_scalar "i < size()")

tapeout_dump_program(dump_test_registry tapeout_test_nodes)
tapeout_expect_output(dump_test_registry -DEXIT=0 "-DSTDOUT_FILE=${TAPEOUT_GOLDEN_REGISTRY}" -DSTDERR_EMPTY=ON)

tapeout_dump_program(dump_dup_registry tapeout_test_dup_nodes)
tapeout_expect_output(dump_dup_registry -DEXIT=1 -DSTDOUT_EMPTY=ON
    "-DSTDERR_CONTAINS=dup_first::Pass$<SEMICOLON>dup_second::Pass")

tapeout_dump_program(dump_empty_registry)
tapeout_expect_output(dump_empty_registry -DEXIT=1 -DSTDOUT_EMPTY=ON
    "-DSTDERR_CONTAINS=No nodes are registered. A static node library must be linked whole")

add_test(NAME golden_registry_json
    COMMAND ${Python3_EXECUTABLE} -c
        "import json, sys; r = json.load(open(sys.argv[1])); assert len(r['nodes']) == 10"
        ${TAPEOUT_GOLDEN_REGISTRY})

FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
    SOURCE_SUBDIR Eigen)
FetchContent_MakeAvailable(eigen)

get_property(core_targets DIRECTORY "${PROJECT_SOURCE_DIR}" PROPERTY BUILDSYSTEM_TARGETS)
get_property(test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(target IN LISTS core_targets test_targets)
    list(APPEND core_includes
        "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>"
        "$<TARGET_PROPERTY:${target},INTERFACE_INCLUDE_DIRECTORIES>")
endforeach()
add_test(NAME core_without_eigen
    COMMAND ${Python3_EXECUTABLE} -c "import sys; assert sys.argv[1] not in sys.argv[2].split(';'), sys.argv[1]"
        "${eigen_SOURCE_DIR}" "${core_includes}")

tapeout_doctest(eigen_test)
target_compile_options(eigen_test PRIVATE -Wsign-conversion)
target_include_directories(eigen_test SYSTEM PRIVATE "${eigen_SOURCE_DIR}")
