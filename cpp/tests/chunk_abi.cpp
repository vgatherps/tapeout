#include <tapeout/detail/chunk.hpp>

// Force all 24 reads before any store so the chunks need callee-saved registers.
struct Board {
    volatile unsigned values[24];
};

static inline void reverse(Board* b, unsigned bias) {
    unsigned before[24];
    for (unsigned i = 0; i < 24; ++i) before[i] = b->values[i];
    for (unsigned i = 0; i < 24; ++i) b->values[i] = before[23 - i] + bias;
}

TAPEOUT_CHUNK_CC TAPEOUT_CHUNK void first(Board* b) { reverse(b, 1); }
TAPEOUT_CHUNK_CC TAPEOUT_CHUNK void second(Board* b) { reverse(b, 2); }

[[gnu::noinline]] void run(Board* b) {
    first(b);
    second(b);
}

int main() {
    Board b;
    unsigned before[24];
    for (unsigned i = 0; i < 24; ++i) b.values[i] = i;
    for (unsigned i = 0; i < 24; ++i) before[i] = b.values[i];
    run(&b);
    for (unsigned i = 0; i < 24; ++i) {
        if (b.values[i] != before[i] + 3) return 1;
    }
}
