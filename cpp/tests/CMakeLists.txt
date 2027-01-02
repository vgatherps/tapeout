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
tapeout_compile_fail(tensor_zero_cols "tapeout: matrix dimensions must be positive")
tapeout_compile_fail(tensor_large_vector "tapeout: fixed vector is too large to address")
tapeout_compile_fail(tensor_large_rows "tapeout: fixed matrix is too large to address")
tapeout_compile_fail(tensor_large_cols "tapeout: fixed matrix is too large to address")
tapeout_compile_fail(tensor_too_large "tapeout: fixed matrix is too large to address")
tapeout_compile_fail(tensor_size_overflow "tapeout: fixed matrix is too large to address")
tapeout_compile_fail(tensor_drop_const "no viable conversion from .*Vector<const double.* to .*Vector<double")

tapeout_doctest(tensor_port_test)
tapeout_compile_fail(tensor_ephemeral_out "tapeout: EphemeralOut tensor elements require trivial default construction")
tapeout_compile_fail(tensor_ephemeral_two_writers "tapeout: an EphemeralOut port has one writer")
tapeout_compile_fail(tensor_const_out "tapeout: ConstOut does not support tensors")
tapeout_compile_fail(tensor_param "tapeout: Param does not support tensors")
foreach(port IN ITEMS in list_in event_in out ephemeral_out event_out)
    tapeout_compile_fail(tensor_const_element_${port} "tapeout: declare tensor ports without const on the element type")
    tapeout_compile_fail(tensor_empty_element_${port} "tapeout: a tensor port cannot have an empty element type")
endforeach()
tapeout_compile_fail(tensor_stepped_row "tapeout: a port value type needs a ValueSpec specialization")
tapeout_compile_fail(tensor_missing_value_spec "tapeout: a tensor element type needs a ValueSpec specialization")
tapeout_compile_fail(tensor_missing_value_trait "tapeout: declare the public spelling and header with TAPEOUT_TYPE")
tapeout_compile_fail(shape_not_output "tapeout: Shape must name a tensor output of the node.*samples")
tapeout_compile_fail(shape_duplicate "tapeout: each tensor output has at most one Shape")
tapeout_compile_fail(shape_path "tapeout: Shape requires a dotted Python function path")
tapeout_compile_fail(shape_debug_path "tapeout: Shape requires a dotted Python function path")
tapeout_compile_fail(shape_missing_list "tapeout: declare tapeout_shapes as tapeout::shapes")
tapeout_compile_fail(shape_invalid_entry "tapeout: each entry in tapeout_shapes must be a tapeout::Shape")
tapeout_compile_fail(tensor_value_name_conflict "tapeout: two distinct C\\+\\+ value types in one node have the same value name")

add_executable(chunk_abi chunk_abi.cpp)
target_link_libraries(chunk_abi PRIVATE tapeout_headers)
tapeout_test_target(chunk_abi)
target_compile_options(chunk_abi PRIVATE -O2)
add_test(NAME chunk_abi COMMAND chunk_abi)

tapeout_doctest(port_test)
add_test(NAME ephemeral_abi
    COMMAND ${CMAKE_COMMAND} "-DCOMMAND=${TAPEOUT_CF_COMMAND}" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/ephemeral_probe.cpp"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/ephemeral_probe.cmake)

tapeout_compile_fail(wrong_storage_type "call to deleted constructor of 'tapeout::In<double, [^']+>'")
tapeout_compile_fail(temporary_storage "call to deleted constructor of 'tapeout::In<double, [^']+>'")
tapeout_compile_fail(volatile_storage "no matching constructor for initialization of 'tapeout::In<double, [^']+>'")
tapeout_compile_fail(const_rvalue_storage "call to deleted constructor of 'tapeout::In<double, [^']+>'")
tapeout_compile_fail(wrong_param_type "no matching constructor for initialization of 'const tapeout::Param<double, [^']+>'")
tapeout_compile_fail(implicit_port_conversion "no matching function for call to 'step'")
tapeout_compile_fail(empty_port_name "tapeout: every port name is an ASCII identifier")
tapeout_compile_fail(proxy_event_out "no matching constructor for initialization of 'tapeout::EventOut<double, [^']+>'")
tapeout_compile_fail(braced_trigger_event_out "no matching constructor for initialization of 'tapeout::EventOut<double, [^']+>'")
tapeout_compile_fail(not_a_value_type "tapeout: a port value type needs a ValueSpec specialization")
tapeout_compile_fail(unit_in "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(list_unit "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(list_const_element "tapeout: a port value type needs a ValueSpec specialization")
tapeout_compile_fail(list_wrong_length "no matching function for call to 'compute'")
tapeout_compile_fail(list_short_table "no matching constructor for initialization of 'tapeout::ListIn<double,")
tapeout_compile_fail(unit_out "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(ephemeral_empty "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(ephemeral_nontrivial "tapeout: EphemeralOut requires trivial default construction")
tapeout_compile_fail(ephemeral_unassignable "tapeout: EphemeralOut requires trivial default construction")
tapeout_compile_fail(ephemeral_two_writers "tapeout: an EphemeralOut port has one writer")

tapeout_doctest(node_rules_test)

tapeout_compile_fail(cleanup_throws "tapeout: cleanup is noexcept")
tapeout_compile_fail(cleanup_with_port "tapeout: cleanup is a void member function without ports")

tapeout_compile_fail(foreign_method "tapeout: every method in tapeout_methods is a member function of the node")
tapeout_compile_fail(free_function_init "no member named 'make'|make.*is not a member of")
tapeout_compile_fail(not_value_initializable "tapeout: a node without init is value-initializable with N.*2 errors generated")
tapeout_compile_fail(operator_method "tapeout: a method name is an ASCII identifier")
foreach(case IN ITEMS port_by_reference non_port_argument)
    tapeout_compile_fail(${case} "tapeout: every method argument must be an In, ListIn, Out, EphemeralOut, ConstOut, EventIn, EventOut or Param passed by value")
endforeach()
tapeout_compile_fail(duplicate_port_name "tapeout: port names are unique within a method")
tapeout_compile_fail(duplicate_input_name "tapeout: port names are unique within a method")
tapeout_compile_fail(invalid_port_name "tapeout: every port name is an ASCII identifier")
tapeout_compile_fail(unterminated_port_name "tapeout: a port name must end in a null character")
tapeout_compile_fail(rvalue_qualified_method "tapeout: a method cannot be &&-qualified or variadic")
tapeout_compile_fail(missing_methods_alias "tapeout: a node declares using tapeout_methods = tapeout::methods")
tapeout_compile_fail(param_outside_init "tapeout: Param appears only in init")
tapeout_compile_fail(const_out_in_compute "tapeout: ConstOut appears only in init")
tapeout_compile_fail(const_out_stateful "tapeout: ConstOut requires a stateless node")
tapeout_compile_fail(const_out_with_param "tapeout: init with ConstOut takes no read ports")
tapeout_compile_fail(const_out_with_list "tapeout: init with ConstOut takes no read ports")
tapeout_compile_fail(list_without_event_in "tapeout: an event method takes exactly one EventIn")
tapeout_compile_fail(const_out_with_compute "tapeout: a node with ConstOut lists only init in tapeout_methods")
tapeout_compile_fail(const_out_non_constexpr "non-constexpr function")
tapeout_compile_fail(nttp_type_mismatch "tapeout: TAPEOUT_TEMPLATE parameter types must match the template's NTTP parameter list")
tapeout_compile_fail(nttp_unsupported_field "tapeout: every field of an NTTP struct must be a supported NTTP scalar")
tapeout_compile_fail(nttp_port_collision "tapeout: NTTP parameter names must not collide with port names")
tapeout_compile_fail(nttp_duplicate_name "tapeout: NTTP parameter names must be unique within a template")
tapeout_compile_fail(nttp_probe_narrowing "cannot be narrowed")
tapeout_compile_fail(nttp_probe_count "tapeout: supply either no reflection probes or two distinct examples")
tapeout_compile_fail(nttp_probe_finite "tapeout: NTTP floating-point probes must be finite")
tapeout_compile_fail(describe_template_requires_family "tapeout: use tapeout::describe_family")
tapeout_compile_fail(family_probe_alias_base "tapeout: family reflection probe resolves to a concrete TAPEOUT_TYPE alias")
tapeout_compile_fail(family_probe_alias_alt "tapeout: family reflection probe resolves to a concrete TAPEOUT_TYPE alias")
tapeout_compile_fail(event_without_event_in "tapeout: an event method takes exactly one EventIn")
tapeout_compile_fail(compute_with_event_in "tapeout: init and compute take no EventIn.*2 errors? generated")
tapeout_compile_fail(init_with_event_in "tapeout: init and compute take no EventIn.*2 errors? generated")
tapeout_compile_fail(method_listed_twice "tapeout: a method is listed once in tapeout_methods")
tapeout_compile_fail(init_listed_twice "tapeout: a node has at most one init.*2 errors? generated")
tapeout_compile_fail(compute_listed_twice "tapeout: a node has at most one compute.*2 errors? generated")
tapeout_compile_fail(method_name_reused "tapeout: listed methods have distinct names")
tapeout_compile_fail(event_name_reused "tapeout: two event methods must have different EventIn names")
tapeout_compile_fail(tensor_event_name_reused "tapeout: two event methods must have different EventIn names")
foreach(conflict IN ITEMS port_value_type port_kind port_access port_ephemeral tensor_size tensor_rank
                          tensor_dynamic tensor_scalar tensor_ephemeral_event list_scalar list_length)
    tapeout_compile_fail(${conflict}_conflict "tapeout: a port name has one access, kind, value type, list length and ephemeral setting across the node's methods")
endforeach()
tapeout_compile_fail(param_name_reused "tapeout: the Param port's name is not used by a port of another method")
tapeout_compile_fail(no_methods "tapeout: a node lists at least one method in tapeout_methods")
tapeout_compile_fail(stateless_non_static "tapeout: a node without state .an empty struct. has only static methods")
tapeout_compile_fail(not_destructible "tapeout: a node type is destructible")
tapeout_compile_fail(throwing_destructor "tapeout: a node type is destructible without throwing")
tapeout_compile_fail(malformed_cpp_name "tapeout: use a public C.. type name or alias")
tapeout_compile_fail(mistyped_cpp_name "no member named 'Nodes'|no type named 'Nodes'")
tapeout_compile_fail(python_keyword_node "tapeout: node short names, port names and param field names are not Python keywords")
tapeout_compile_fail(python_keyword_port "tapeout: node short names, port names and param field names are not Python keywords")
tapeout_compile_fail(python_keyword_param_field "tapeout: node short names, port names and param field names are not Python keywords")
tapeout_compile_fail(python_keyword_param_struct "tapeout: a param struct's short name is not a Python keyword")
tapeout_compile_fail(param_struct_no_fields "tapeout: a param struct has at least one field")
tapeout_compile_fail(param_field_not_scalar "tapeout: every field of a parameter struct must be a parameter type")
tapeout_compile_fail(value_type_keyword_name "tapeout: a value type name is an ASCII identifier and not a Python keyword")
tapeout_compile_fail(value_type_non_identifier_name "tapeout: a value type name is an ASCII identifier and not a Python keyword")
tapeout_compile_fail(value_type_keyword_field "tapeout: field names of a struct value type are not Python keywords")
tapeout_compile_fail(value_type_empty_field "tapeout: an empty value type carries no data and is not a field of a struct value type")
tapeout_compile_fail(value_name_two_ports "tapeout: two distinct C\\+\\+ value types in one node have the same value name")
tapeout_compile_fail(value_name_two_ports_reversed "tapeout: two distinct C\\+\\+ value types in one node have the same value name")
tapeout_compile_fail(value_name_shared_with_field "tapeout: two distinct C\\+\\+ value types in one node have the same value name")
tapeout_compile_fail(unsupported_param "tapeout: unsupported runtime parameter type")
tapeout_compile_fail(has_fields_not_value_fields "tapeout: a structured value requires a class aggregate with at least one field, each of a value type")
tapeout_compile_fail(param_pair_alias "tapeout: unsupported runtime parameter type")
tapeout_compile_fail(param_reference "tapeout: unsupported runtime parameter type")
tapeout_compile_fail(param_base "tapeout: parameter structs cannot have bases")
tapeout_compile_fail(param_optional "tapeout: a Param cannot be std::optional; put the optional value in a struct field")
tapeout_compile_fail(param_matrix_int "tapeout: ParamMatrix holds double or float")
tapeout_compile_fail(value_field_not_ascii "tapeout: every field of a struct value type is named by an ASCII identifier")

tapeout_compile_fail(foreign_static "tapeout: every method in tapeout_methods is a member function of the node")
tapeout_compile_fail(inherited_receiver "tapeout: every method in tapeout_methods is a member function of the node")
tapeout_compile_fail(missing_node_trait "tapeout: declare the public spelling and header with TAPEOUT_TYPE")
tapeout_compile_fail(missing_param_trait "tapeout: declare the public spelling and header with TAPEOUT_TYPE")
tapeout_compile_fail(missing_value_trait "tapeout: declare the public spelling and header with TAPEOUT_TYPE")
tapeout_compile_fail(foreign_field "tapeout: every field belongs to its aggregate")
tapeout_compile_fail(function_field "no matching function for call to .*field")
tapeout_compile_fail(duplicate_field "tapeout: each field is declared once")
tapeout_compile_fail(unsafe_header "tapeout: cpp_header must be relative to an include root")
tapeout_compile_fail(wrong_overload "cannot be static_cast|address of overloaded function|invalid .*static_cast.*overloaded function")

tapeout_doctest(node_behavior_test)

tapeout_compile_fail(missing_port "too few arguments to function call, expected 3, have 2")
tapeout_compile_fail(renamed_port "no viable conversion from .*In<.*bb.* to .*In<.*b")
tapeout_compile_fail(swapped_ports "no viable conversion from .*In<.*value.* to .*In<.*threshold")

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

foreach(case IN ITEMS null_vector null_dynamic_vector null_matrix null_dynamic_matrix null_storage null_vector_storage)
    tapeout_tensor_bounds(${case} "data != nullptr")
endforeach()
foreach(case IN ITEMS large_vector large_matrix large_rows large_cols large_matrix_port)
    tapeout_tensor_bounds(${case} "tensor_size_fits")
endforeach()
tapeout_tensor_bounds(vector "i < size()")
tapeout_tensor_bounds(matrix_row "r < rows() && c < cols()")
tapeout_tensor_bounds(matrix_col "r < rows() && c < cols()")
tapeout_tensor_bounds(row "r < rows()")
tapeout_tensor_bounds(col "c < cols()")
tapeout_tensor_bounds(row_element "i < size()")
tapeout_tensor_bounds(list_scalar "i < size()")
tapeout_tensor_bounds(list_tensor "i < size()")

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
