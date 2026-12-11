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

tapeout_compile_fail(wrong_storage_type "conversion function from 'const float' to 'tapeout::In<double>' invokes a deleted function")
tapeout_compile_fail(temporary_storage "conversion function from 'double' to 'tapeout::In<double>' invokes a deleted function")
tapeout_compile_fail(volatile_storage "no viable conversion from 'volatile double' to 'tapeout::In<double>'")
tapeout_compile_fail(const_rvalue_storage "conversion function from .*const double.* to 'tapeout::In<double>' invokes a deleted function")
tapeout_compile_fail(wrong_param_type "no viable conversion from 'const float' to 'const tapeout::Param<double>'")
tapeout_compile_fail(proxy_event_out "no matching constructor for initialization of 'tapeout::EventOut<double>'")
tapeout_compile_fail(braced_trigger_event_out "no matching constructor for initialization of 'tapeout::EventOut<double>'")
tapeout_compile_fail(not_a_value_type "tapeout: a port value type needs a ValueSpec specialization")
tapeout_compile_fail(unit_in "tapeout: an empty value type carries no data and can only be an event payload")
tapeout_compile_fail(unit_out "tapeout: an empty value type carries no data and can only be an event payload")
