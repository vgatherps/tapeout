find_package(doctest REQUIRED)

function(tapeout_test_target target)
    target_compile_options(${target} PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})
    target_link_options(${target} PRIVATE ${TAPEOUT_SANITIZE_LINK})
endfunction()

# tapeout_doctest(<name> <headers target>): tapeout_headers, or tapeout_reflect for tests that need Boost.PFR.
function(tapeout_doctest name headers)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE ${headers} doctest::doctest)
    tapeout_test_target(${name})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

set(TAPEOUT_CF_COMMAND ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only ${TAPEOUT_WARNINGS}
    -I${PROJECT_SOURCE_DIR}/cpp/include -I${CMAKE_CURRENT_SOURCE_DIR})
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

tapeout_doctest(value_test tapeout_headers)
tapeout_compile_fail(finite_math "tapeout: NaN is the invalid value of double and float" -ffast-math)

foreach(dir IN LISTS Boost_INCLUDE_DIRS)
    if(NOT dir IN_LIST CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
        list(APPEND TAPEOUT_CF_COMMAND -isystem ${dir})
    endif()
endforeach()

tapeout_doctest(reflect_test tapeout_reflect)
tapeout_doctest(name_test tapeout_headers)

tapeout_doctest(port_test tapeout_headers)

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
tapeout_compile_fail(unit_out "tapeout: an empty value type carries no data and can only be an event payload")

tapeout_doctest(node_rules_test tapeout_reflect)

tapeout_compile_fail(foreign_method "tapeout: every method in tapeout_methods is a member function of the node")
tapeout_compile_fail(free_function_init "tapeout: every method in tapeout_methods is a member function of the node")
tapeout_compile_fail(null_method "tapeout: every method in tapeout_methods is a member function of the node")
tapeout_compile_fail(not_value_initializable "tapeout: a node without init is value-initializable with N.*2 errors generated")
tapeout_compile_fail(operator_method "tapeout: a method name is an ASCII identifier")
tapeout_compile_fail(port_by_reference "tapeout: every method argument must be an In, Out, EventIn, EventOut or Param passed by value")
tapeout_compile_fail(non_port_argument "tapeout: every method argument must be an In, Out, EventIn, EventOut or Param passed by value")
tapeout_compile_fail(duplicate_port_name "tapeout: port names are unique within a method")
tapeout_compile_fail(duplicate_input_name "tapeout: port names are unique within a method")
tapeout_compile_fail(invalid_port_name "tapeout: every port name is an ASCII identifier")
tapeout_compile_fail(unterminated_port_name "tapeout: a port name must end in a null character")
tapeout_compile_fail(rvalue_qualified_method "tapeout: a method cannot be &&-qualified or variadic")
tapeout_compile_fail(missing_methods_alias "tapeout: a node declares using tapeout_methods = tapeout::methods")
tapeout_compile_fail(param_outside_init "tapeout: Param appears only in init")
tapeout_compile_fail(event_without_event_in "tapeout: an event method takes exactly one EventIn")
tapeout_compile_fail(compute_with_event_in "tapeout: init and compute take no EventIn.*2 errors? generated")
tapeout_compile_fail(init_with_event_in "tapeout: init and compute take no EventIn.*2 errors? generated")
tapeout_compile_fail(method_listed_twice "tapeout: a method is listed once in tapeout_methods")
tapeout_compile_fail(init_listed_twice "tapeout: a node has at most one init.*2 errors? generated")
tapeout_compile_fail(compute_listed_twice "tapeout: a node has at most one compute.*2 errors? generated")
tapeout_compile_fail(method_name_reused "tapeout: listed methods have distinct names")
tapeout_compile_fail(event_name_reused "tapeout: two event methods must have different EventIn names")
tapeout_compile_fail(port_value_type_conflict "tapeout: a port name has one access, kind and value type across the node's methods")
tapeout_compile_fail(port_kind_conflict "tapeout: a port name has one access, kind and value type across the node's methods")
tapeout_compile_fail(port_access_conflict "tapeout: a port name has one access, kind and value type across the node's methods")
tapeout_compile_fail(param_name_reused "tapeout: the Param port's name is not used by a port of another method")
tapeout_compile_fail(no_methods "tapeout: a node lists at least one method in tapeout_methods")
tapeout_compile_fail(stateless_non_static "tapeout: a node without state .an empty struct. has only static methods")
tapeout_compile_fail(not_destructible "tapeout: a node type is destructible")
tapeout_compile_fail(malformed_cpp_name "tapeout: cpp_name must consist of ASCII identifiers joined by ::")
tapeout_compile_fail(mistyped_cpp_name "tapeout: cpp_name must match the type's qualified C\\+\\+ name")
tapeout_compile_fail(anonymous_namespace_node "tapeout: cpp_name must consist of ASCII identifiers joined by ::")
tapeout_compile_fail(anonymous_namespace_param "tapeout: cpp_name must consist of ASCII identifiers joined by ::")
tapeout_compile_fail(python_keyword_node "tapeout: node short names, port names and param field names are not Python keywords")
tapeout_compile_fail(python_keyword_port "tapeout: node short names, port names and param field names are not Python keywords")
tapeout_compile_fail(python_keyword_param_field "tapeout: node short names, port names and param field names are not Python keywords")
tapeout_compile_fail(python_keyword_param_struct "tapeout: a param struct's short name is not a Python keyword")
tapeout_compile_fail(param_struct_no_fields "tapeout: a param struct has at least one field")
tapeout_compile_fail(param_field_not_scalar "tapeout: every field of a parameter struct must be a supported scalar")
tapeout_compile_fail(value_type_keyword_name "tapeout: a value type name is an ASCII identifier and not a Python keyword")
tapeout_compile_fail(value_type_non_identifier_name "tapeout: a value type name is an ASCII identifier and not a Python keyword")
tapeout_compile_fail(value_type_keyword_field "tapeout: field names of a struct value type are not Python keywords")
tapeout_compile_fail(value_type_empty_field "tapeout: an empty value type carries no data and is not a field of a struct value type")
tapeout_compile_fail(value_name_two_ports "tapeout: two distinct C\\+\\+ value types in one node have the same value name")
tapeout_compile_fail(value_name_two_ports_reversed "tapeout: two distinct C\\+\\+ value types in one node have the same value name")
tapeout_compile_fail(value_name_shared_with_field "tapeout: two distinct C\\+\\+ value types in one node have the same value name")
tapeout_compile_fail(unsupported_param "tapeout: a parameter must be a supported scalar or a struct of supported scalars")
tapeout_compile_fail(has_fields_not_value_fields "tapeout: Fields<T> requires a class aggregate with at least one field, each of a value type")
tapeout_compile_fail(union_cpp_name_typo "tapeout: cpp_name must match the type's qualified C\\+\\+ name")
tapeout_compile_fail(param_pair_alias "tapeout: every field of a param struct is named by an ASCII identifier")
tapeout_compile_fail(value_field_not_ascii "tapeout: every field of a struct value type is named by an ASCII identifier")

tapeout_doctest(node_behavior_test tapeout_headers)

tapeout_compile_fail(pfr_free "tapeout: nodes/basic.hpp pulls in Boost.PFR")

tapeout_compile_fail(missing_port "too few arguments to function call, expected 3, have 2")
tapeout_compile_fail(renamed_port "no viable conversion from .*In<.*bb.* to .*In<.*b")
tapeout_compile_fail(swapped_ports "no viable conversion from .*In<.*value.* to .*In<.*threshold")

tapeout_doctest(describe_test tapeout_reflect)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(TAPEOUT_GOLDEN_REGISTRY ${CMAKE_CURRENT_SOURCE_DIR}/golden/basic_registry.json)

tapeout_doctest(registry_test tapeout_reflect)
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

# tapeout_dump_program(<name> [node library]) builds a dump program; tapeout_expect_output(<name> <args>) runs it
# through expect_program_output.cmake.
function(tapeout_dump_program name)
    add_executable(${name})
    target_link_libraries(${name} PRIVATE tapeout_dump_registry_main)
    if(ARGN)
        target_link_libraries(${name} PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${ARGN}>")
    endif()
    tapeout_test_target(${name})
endfunction()

function(tapeout_expect_output name)
    add_test(NAME ${name}
        COMMAND ${CMAKE_COMMAND} "-DPROGRAM=$<TARGET_FILE:${name}>" ${ARGN}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_program_output.cmake)
endfunction()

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
        "import json, sys; r = json.load(open(sys.argv[1])); assert r['schema_version'] == 2; assert len(r['nodes']) == 10"
        ${TAPEOUT_GOLDEN_REGISTRY})
