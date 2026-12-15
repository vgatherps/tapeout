#include "structs.hpp"

#include <tapeout/registry.hpp>

static const tapeout::Register<tapeout_test::PointProducer> point_producer{};
static const tapeout::Register<tapeout_test::MidPrice> mid_price{};
static const tapeout::Register<tapeout_test::LabelledReadingProducer> labelled_reading_producer{};
