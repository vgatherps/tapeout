#pragma once

// Keep propagation cheap to compile without emitting unoptimized copies of node methods.
#if __has_cpp_attribute(clang::optnone)
#define TAPEOUT_INIT [[clang::optnone, gnu::noinline]]
#elif __has_cpp_attribute(gnu::optimize)
#define TAPEOUT_INIT [[gnu::optimize("O0"), gnu::noinline]]
#else
#define TAPEOUT_INIT [[gnu::noinline]]
#endif

// Chunks must not return the board pointer. When LLVM infers `returned` on AArch64,
// it can omit register saves required across a preserve_none call.
#if (defined(__x86_64__) || defined(__aarch64__)) && __has_cpp_attribute(clang::preserve_none)
#define TAPEOUT_CHUNK_CC [[clang::preserve_none]]
#elif (defined(__x86_64__) || defined(__aarch64__)) && __has_cpp_attribute(gnu::preserve_none)
#define TAPEOUT_CHUNK_CC [[gnu::preserve_none]]
#else
#define TAPEOUT_CHUNK_CC
#endif

#define TAPEOUT_CHUNK [[gnu::visibility("hidden"), gnu::noinline]]
