cmake_minimum_required(VERSION 3.24)
project(tapeout LANGUAGES CXX)
include(cmake/TapeoutBoard.cmake)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(TAPEOUT_WARNINGS -Wall -Wextra -Wpedantic -Werror)

option(TAPEOUT_SANITIZE "Build tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(TAPEOUT_SANITIZE)
    set(TAPEOUT_SANITIZE_COMPILE -fsanitize=address,undefined -fno-omit-frame-pointer)
    set(TAPEOUT_SANITIZE_LINK -fsanitize=address,undefined)
endif()

# The registry and test server use reflect-cpp headers without building its serializers.
include(FetchContent)
FetchContent_Declare(reflectcpp
    URL https://codeload.github.com/munich-data-engineering/reflect-cpp/tar.gz/refs/tags/v0.27.1
    URL_HASH SHA256=c50b221080687b42f852b58e651441d8130107ece17312218e5d31ce081206ea
    SOURCE_SUBDIR include)
FetchContent_MakeAvailable(reflectcpp)

add_library(tapeout_headers INTERFACE)
target_include_directories(tapeout_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_include_directories(tapeout_headers SYSTEM INTERFACE ${reflectcpp_SOURCE_DIR}/include)
target_compile_features(tapeout_headers INTERFACE cxx_std_20)

option(TAPEOUT_BUILD_TESTS "Build Tapeout's C++ tests" ${PROJECT_IS_TOP_LEVEL})

find_package(nlohmann_json 3.9 CONFIG REQUIRED GLOBAL)

find_package(Boost 1.88 CONFIG REQUIRED)
add_library(tapeout_host STATIC cpp/src/board.cpp)
set_target_properties(tapeout_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(tapeout_host PUBLIC tapeout_headers PRIVATE Boost::headers ${CMAKE_DL_LIBS})
target_compile_options(tapeout_host PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})
target_link_options(tapeout_host INTERFACE ${TAPEOUT_SANITIZE_LINK})

add_library(tapeout_registry STATIC cpp/src/registry.cpp)
set_target_properties(tapeout_registry PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(tapeout_registry
    PUBLIC tapeout_headers
    PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(tapeout_registry PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})
target_link_options(tapeout_registry INTERFACE ${TAPEOUT_SANITIZE_LINK})

add_library(tapeout_dump_registry_main OBJECT cpp/src/dump_registry_main.cpp)
target_link_libraries(tapeout_dump_registry_main PUBLIC tapeout_registry)
target_compile_options(tapeout_dump_registry_main PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})

include(cmake/TapeoutNodes.cmake)

add_library(tapeout_testing STATIC EXCLUDE_FROM_ALL cpp/src/server.cpp)
target_link_libraries(tapeout_testing PUBLIC tapeout_host nlohmann_json::nlohmann_json)
target_compile_options(tapeout_testing PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})
target_link_options(tapeout_testing INTERFACE ${TAPEOUT_SANITIZE_LINK})

add_executable(tapeout_server EXCLUDE_FROM_ALL cpp/src/server_main.cpp)
target_link_libraries(tapeout_server PRIVATE tapeout_testing)
target_compile_options(tapeout_server PRIVATE ${TAPEOUT_WARNINGS} ${TAPEOUT_SANITIZE_COMPILE})

if(TAPEOUT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(cpp/tests)
endif()
