cmake_minimum_required(VERSION 3.24)
project(tapeout LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(TAPEOUT_WARNINGS -Wall -Wextra -Wpedantic -Werror)

option(TAPEOUT_SANITIZE "Build tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(TAPEOUT_SANITIZE)
    set(TAPEOUT_SANITIZE_COMPILE -fsanitize=address,undefined -fno-omit-frame-pointer)
    set(TAPEOUT_SANITIZE_LINK -fsanitize=address,undefined)
endif()

add_library(tapeout_headers INTERFACE)
target_include_directories(tapeout_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(tapeout_headers INTERFACE cxx_std_20)

enable_testing()

find_package(Boost 1.84 CONFIG REQUIRED)
find_package(nlohmann_json 3.9 CONFIG REQUIRED)

add_library(tapeout_reflect INTERFACE)
target_link_libraries(tapeout_reflect INTERFACE tapeout_headers Boost::headers)

add_library(tapeout_registry STATIC cpp/src/registry.cpp)
target_link_libraries(tapeout_registry
    PUBLIC tapeout_reflect
    PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(tapeout_registry PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})

add_library(tapeout_dump_registry_main OBJECT cpp/src/dump_registry_main.cpp)
target_link_libraries(tapeout_dump_registry_main PUBLIC tapeout_registry)
target_compile_options(tapeout_dump_registry_main PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})

add_subdirectory(cpp/tests)
