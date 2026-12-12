#include <tapeout/registry.hpp>

#include <iostream>

int main() {
    return tapeout::dump_registry(std::cout, std::cerr);
}
