cmake_minimum_required(VERSION 3.24)
project(tapeout_bench LANGUAGES CXX)
add_subdirectory(.. tapeout)

tapeout_add_node_library(
    TARGET bench_nodes
    SOURCES register.cpp add.cpp
    REGISTRY nodes.json
    PYTHON_MODULE bench_nodes.py)
target_include_directories(bench_nodes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(time_board time_board.cpp)
target_link_libraries(time_board PRIVATE tapeout_host nlohmann_json::nlohmann_json)

# Ninja picks up the manifests after Python has built the graphs.
file(GLOB manifests CONFIGURE_DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/boards/*/board.cmake")
foreach(manifest IN LISTS manifests)
    get_filename_component(directory "${manifest}" DIRECTORY)
    get_filename_component(target "${directory}" NAME)
    tapeout_add_board(${target} DIRECTORY "${directory}" NODES bench_nodes)
    set_target_properties(${target} PROPERTIES EXCLUDE_FROM_ALL ON)
    file(GENERATE OUTPUT "${target}.path" CONTENT "$<TARGET_FILE:${target}>")
endforeach()
