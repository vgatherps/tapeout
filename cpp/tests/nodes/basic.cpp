#include "basic.hpp"

#include <tapeout/registry.hpp>

static const tapeout::Register<tapeout_test::Add> add{};
static const tapeout::Register<tapeout_test::Constant> constant{};
static const tapeout::Register<tapeout_test::Counter> counter{};
static const tapeout::Register<tapeout_test::ThresholdAlert> threshold_alert{};
static const tapeout::Register<tapeout_test::EventLogger> event_logger{};
static const tapeout::Register<tapeout_test::Interleaved> interleaved{};
static const tapeout::Register<tapeout_test::Pulse> pulse{};
