#include "nodes.hpp"
#include <tapeout/registry.hpp>

static const tapeout::Register<bench::Add> add{};
static const tapeout::Register<bench::AddOutOfLine> add_out_of_line{};
static const tapeout::Register<bench::Multiply> multiply{};
static const tapeout::Register<bench::ConstLeaf> const_leaf{};
static const tapeout::Register<bench::RunningSum> running_sum{};
static const tapeout::Register<bench::Emit> emit{};
static const tapeout::Register<bench::Listen> listen{};
static const tapeout::Register<bench::RootOne> root_one{};
static const tapeout::Register<bench::Reader> reader{};
static const tapeout::Register<bench::TickSum> tick_sum{};
static const tapeout::Register<bench::PulseEmitter> pulse_emitter{};
static const tapeout::Register<bench::PulseReader> pulse_reader{};
static const tapeout::Register<bench::RunCounter> run_counter{};
