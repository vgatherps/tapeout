#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Names are UTF-8 with a trailing NUL. size excludes the terminator. */
typedef struct tapeout_name {
    const char* data;
    size_t size;
} tapeout_name;

typedef struct tapeout_error {
    char message[512];
} tapeout_error;

/* count is zero for a scalar, otherwise the number of contiguous elements. */
typedef struct tapeout_port {
    tapeout_name name;
    tapeout_name type;
    size_t count;
} tapeout_port;

/* Handles borrow one board. Destroying the board invalidates all its handles. */
typedef struct tapeout_input {
    void* data;
    bool* flag;
    const int32_t* pending;
    void* board;
    void (*cleanup)(void*);
} tapeout_input;

static inline void tapeout_mark(tapeout_input input) {
    if (*input.pending >= 0) input.cleanup(input.board);
    *input.flag = true;
}

typedef struct tapeout_view {
    const void* data;
    const bool* fired; /* NULL for non-event outputs */
} tapeout_view;

typedef struct tapeout_group {
    tapeout_name name;
    /* Requires a live board. */
    bool (*run)(void* board, tapeout_error* error);
} tapeout_group;

typedef struct tapeout_descriptor {
    tapeout_name name;
    size_t board_bytes;
    size_t scratch_bytes;
    const tapeout_port* inputs;
    size_t input_count;
    const tapeout_port* outputs;
    size_t output_count;
    const tapeout_group* groups;
    size_t group_count;
    /* create returns NULL on failure. Errors are optional, caller-owned, NUL-terminated. */
    void* (*create)(const char* json, size_t length, tapeout_error* error);
    void (*destroy)(void* board);
    /* Both return an all-null handle for a NULL board or an out-of-range index. */
    tapeout_input (*input)(void* board, size_t index);
    tapeout_view (*output)(void* board, size_t index);
    /* Requires a live board. */
    void (*cleanup)(void* board);
} tapeout_descriptor;

/* A shared library exports this single descriptor. Ordinary links use the catalog. */
extern const tapeout_descriptor tapeout_board_v1;
extern const tapeout_descriptor* const tapeout_boards[];
extern const size_t tapeout_board_count;

#ifdef __cplusplus
}
#endif
