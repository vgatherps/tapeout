#include <nodes/structs.hpp>
#include <tapeout/testing/server.hpp>

int main(int argc, char** argv) {
    return tapeout::testing::server<tapeout_test::BBO>(argc, argv);
}
