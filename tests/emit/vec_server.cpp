#include <custom_structural.hpp>
#include <tapeout/testing/server.hpp>

int main(int argc, char** argv) {
    return tapeout::testing::server<struct_test::Vec<3>>(argc, argv);
}
