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
