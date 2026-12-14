#pragma once

// Keep propagation cheap to compile without emitting unoptimized copies of node methods.
#if __has_cpp_attribute(clang::optnone)
#define TAPEOUT_INIT [[clang::optnone, gnu::noinline]]
#elif __has_cpp_attribute(gnu::optimize)
#define TAPEOUT_INIT [[gnu::optimize("O0"), gnu::noinline]]
#else
#define TAPEOUT_INIT [[gnu::noinline]]
#endif

#if __has_cpp_attribute(clang::musttail)
#define TAPEOUT_MUSTTAIL [[clang::musttail]]
#elif __has_cpp_attribute(gnu::musttail)
#define TAPEOUT_MUSTTAIL [[gnu::musttail]]
#else
#error "tapeout: continuation chunks require compiler support for musttail"
#endif

#if (defined(__x86_64__) || defined(__aarch64__)) && __has_cpp_attribute(clang::preserve_none)
#define TAPEOUT_CHUNK_CC [[clang::preserve_none]]
#elif (defined(__x86_64__) || defined(__aarch64__)) && __has_cpp_attribute(gnu::preserve_none)
#define TAPEOUT_CHUNK_CC [[gnu::preserve_none]]
#elif defined(__x86_64__) && __has_cpp_attribute(gnu::no_callee_saved_registers)
#define TAPEOUT_CHUNK_CC [[gnu::no_callee_saved_registers]]
#else
#define TAPEOUT_CHUNK_CC
#endif

#if __has_cpp_attribute(gnu::noipa)
#define TAPEOUT_CHUNK TAPEOUT_CHUNK_CC [[gnu::visibility("hidden"), gnu::noipa]]
#else
#define TAPEOUT_CHUNK TAPEOUT_CHUNK_CC [[gnu::visibility("hidden"), gnu::noinline]]
#endif
