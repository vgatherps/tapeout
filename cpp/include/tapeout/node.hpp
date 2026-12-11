#pragma once

#include <tapeout/name.hpp>
#include <tapeout/port.hpp>

namespace tapeout {

template <auto M>
struct init {};
template <auto M>
struct compute {};
template <auto M>
struct event {};

template <class... Ms>
struct methods {};

}  // namespace tapeout
