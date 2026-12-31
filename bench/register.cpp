#include "nodes.hpp"
#include <tapeout/registry.hpp>

static const tapeout::Register<bench::Add> add{};
static const tapeout::Register<bench::AddOutOfLine> add_out_of_line{};
