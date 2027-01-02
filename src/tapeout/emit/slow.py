"""Render the slow groups as shared C++ tables and bind them to each board."""

from tapeout.emit.program import CopyRun, Program
from tapeout.emit.render import Render


def _copy(render: Render, op: CopyRun) -> str:
    src, dst = op.source, op.target
    t = render.types[render.bound.type_of(src.ref)]
    source = render.offset(src.ref, src.slot)
    target = render.offset(dst.ref, dst.slot)
    steps = "0, 0"
    if op.count > 1 and (src.ref.fields or op.source_stride != 1 or op.target_stride != 1):
        steps = (f"{op.source_stride} * sizeof({render.cpp[src.ref.base]}), "
                 f"{op.target_stride} * sizeof({t})")
    return f"p::copy<{t}>, {source}, {target}, {op.count}, {steps}"


def _table(kind: str, rows: list[str]) -> list[str]:
    name = "copies" if kind == "Copy" else kind.lower() + "s"
    return [
        f"static constexpr std::array<p::{kind}, {len(rows)}> {name}{{{{",
        *(f"    {{{row}}}," for row in rows),
        "}};",
    ]


def slow_file(render: Render, namespace: str, program: Program) -> str:
    headers: set[str] = set()
    args: list[str] = []
    calls = []
    for call in program.calls:
        i = call.instance
        headers.add(render.node_headers[i])
        headers.update(render.nttp_headers[i])
        state = f"offsetof(Board, state{i})" if render.bound.nodes[i].has_state else "0"
        thunk = f"p::thunk<{render.node_cpp_type(i)}, {call.method}>()"
        calls.append(f"{thunk}, {state}, {len(args)}, {call.ran}")
        args.extend(f"{render.offset(a.ref, a.slot)}, {a.flag_or_count}" for a in call.args)
    flags = "b->flags" if render.flags else "nullptr"
    ran = "b->ran, b->ran_summary" if render.cleanup_words else "nullptr, nullptr"
    return "\n".join([
        '#include "board_layout.hpp"',
        "#include <tapeout/detail/board_error.hpp>",
        "#include <array>",
        *(f"#include <{h}>" for h in sorted(headers - render.headers)),
        f"namespace {namespace} {{",
        "namespace p = tapeout::detail::program;",
        'static_assert(sizeof(Board) <= UINT32_MAX, "boards with slow groups must fit in 4 GiB");',
        "#pragma GCC diagnostic push",
        '#pragma GCC diagnostic ignored "-Winvalid-offsetof"',
        *_table("Arg", args),
        *_table("Call", calls),
        *_table("Copy", [_copy(render, op) for op in program.copies]),
        "#pragma GCC diagnostic pop",
        *_table("Step", [f"p::Step::{s.kind}, {s.index}, {s.end}" for s in program.steps]),
        *_table("Clear", [f"{first}, {count}" for first, count in program.clears]),
        *_table("Group", [
            f"{i}, std::span(steps).subspan({first}, {n}), std::span(clears).subspan({offset}, {m})"
            for i, (first, n, offset, m) in program.groups.items()
        ]),
        "void init_slow(Board* b) noexcept {",
        "    for (const auto& group : groups) b->slow[group.index] = {b, group.index, &group};",
        "}",
        "char* run_entry(void* ptr) noexcept {",
        "    const auto& entry = *static_cast<Board::SlowEntry*>(ptr);",
        "    auto* b = entry.board;",
        "    if (b->pending >= 0) cleanup(b);",
        "    b->pending = entry.index;",
        "    try {",
        f"        p::run({{reinterpret_cast<std::byte*>(b), {flags}, {ran}}},",
        "               entry.group->steps, calls.data(), args.data(), copies.data());",
        "    } catch (...) { return tapeout::detail::board_error(); }",
        "    return nullptr;",
        "}",
        f"}}  // namespace {namespace}",
        "",
    ])
