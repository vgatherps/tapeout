"""Emit the C++20 descriptor for shared and ordinarily linked boards."""

import math
from collections.abc import Iterator, Sequence
from itertools import batched

from tapeout.emit.bindings import Ref, cleared_flags
from tapeout.emit.program import ranges
from tapeout.emit.render import Render
from tapeout.emit.storage import Chunk
from tapeout.ir.refs import ExternalRef
from tapeout.registry import format_abi_type


def _literal(text: str) -> str:
    # Fixed-width octal escapes can't swallow the next digit or terminate the literal.
    data = text.encode()
    body = "".join(chr(b) if 32 <= b < 127 and b not in (34, 92) else f"\\{b:03o}" for b in data)
    return f'{{"{body}", {len(data)}}}'


def _symbol(name: str) -> str:
    return f"tapeout_board_v4_{name.encode().hex()}"


def emit_catalog(names: Sequence[str]) -> str:
    """Link the given non-shared boards into one catalog, in caller order."""
    if not names or len(set(names)) != len(names):
        raise ValueError("a catalog needs distinct board names")
    lines = ["#include <tapeout/board_abi.hpp>", "#include <iterator>"]
    lines.extend(f'extern "C" const tapeout::abi::Descriptor {_symbol(name)};' for name in names)
    lines.append("static constexpr const tapeout::abi::Descriptor* catalog[] = {")
    lines.extend(f"    &{_symbol(name)}," for name in names)
    lines.extend(
        [
            "};",
            'extern "C" const tapeout::abi::Array<const tapeout::abi::Descriptor*> '
            "tapeout_boards_v4{catalog, std::size(catalog)};",
            "",
        ]
    )
    return "\n".join(lines)


def _collect_param_loaders(
    render: Render,
) -> tuple[set[str], list[int], list[str], list[list[str]]]:
    """Collect parameter headers, placement-new union members, and per-node JSON loaders."""
    # A node header can forward-declare the struct and supply its definition separately.
    headers = {s.cpp_header for s in render.param_structs.values() if s.cpp_header}
    keys: list[int] = []
    members: list[str] = []
    loaders: list[list[str]] = []
    for key, node in render.bound.nodes.items():
        if node.params is None:
            continue
        headers.add(render.node_headers[key])
        headers.update(render.nttp_headers[key])
        keys.append(key)
        members.append(f"    using P{key} = tapeout::detail::param_t<{render.node_cpp_type(key)}>;")
        shape = render.spec.instances[key].map_shape
        if shape is None:
            member = f"P{key}"
            load = f"input.take<Params::P{key}>({key}ULL)"
        else:
            headers.add("vector")
            member = f"std::vector<P{key}>"
            dims = ", ".join(map(str, shape))
            load = f"input.take_mapped<Params::P{key}>({key}ULL, {dims})"
        members.append(f"    union {{ {member} p{key}; }};")
        loaders.append([
            f"    ::new (std::addressof(config.p{key})) decltype(config.p{key})({load});",
            "    ++config.constructed;",
        ])
    return headers, keys, members, loaders


def _render_params_header(ns: str, headers: set[str], members: list[str]) -> str:
    """Render `params.hpp` with inactive union members for deferred placement-new."""
    lines = [
        "#pragma once",
        '#include "board_layout.hpp"',
        *(f"#include <{h}>" for h in sorted(headers)),
        f"namespace {ns} {{",
        "struct Params {",
        *(["    std::size_t constructed = 0;"] if members else []),
        *members,
        *(
            [
                "    Params();",
                "    ~Params();",
                "    Params(const Params&) = delete;",
                "    Params& operator=(const Params&) = delete;",
            ]
            if members
            else []
        ),
        "};",
        "void initialize(Board* b, const Params& params);",
        "}",
        "",
    ]
    return "\n".join(lines)


def _struct_readers(render: Render) -> list[str]:
    lines = []
    for t, struct in render.param_structs.items():
        names = ", ".join(f'"{f.name}"' for f in struct.fields)
        lines.extend([
            f"template <> struct tapeout::detail::ParamReader<{t}> {{",
            f"    static {t} read(const json_dom::Value& value, const std::string& path) {{",
            f"        ParamFields p(value, path, {{{names}}});",
            f"        return {t}{{",
            *(
                f'            .{f.name} = p.field<decltype({t}::{f.name})>("{f.name}"),'
                for f in struct.fields
            ),
            "        };",
            "    }",
            "};",
        ])
    return lines


def _render_create_cpp(render: Render, ns: str, keys: list[int], loaders: list[list[str]]) -> str:
    """Render `create.cpp` with cold batched JSON parameter deserialization and board setup."""
    spec = render.spec
    create = [
        '#include "params.hpp"',
        "#include <tapeout/detail/chunk.hpp>",
        "#include <tapeout/detail/params.hpp>",
        "#include <memory>",
        *(["#include <new>"] if keys else []),
        *_struct_readers(render),
        f"namespace {ns} {{",
    ]

    # 1. Emit cold Params ctor/dtor and 128-entry loader batches to avoid giant frames.
    batch_calls: list[str] = []
    if keys:
        create.extend([
            "TAPEOUT_INIT Params::Params() {}",
            "TAPEOUT_INIT Params::~Params() {",
            *(
                f"    if (constructed >= {n}) std::destroy_at(std::addressof(p{key}));"
                for n, key in zip(range(len(keys), 0, -1), reversed(keys), strict=True)
            ),
            "}",
        ])
        for i, batch in enumerate(batched(loaders, 128)):
            create.append(
                f"TAPEOUT_INIT static void load_params_{i}"
                "(Params& config, tapeout::detail::Parameters& input) {"
            )
            for block in batch:
                create.extend(block)
            create.append("}")
            batch_calls.append(f"    load_params_{i}(*config, input);")

    # 2. Emit create_board() entrypoint parsing JSON, initializing the Board, and returning it.
    create.append("TAPEOUT_INIT Board* create_board(const char* json, std::size_t size) {")
    if spec.unique_names:
        create.append("    static constexpr tapeout::detail::Parameters::Name names[] = {")
        for name, key in sorted(spec.unique_names.items()):
            create.append(f"        {{{_literal(name)}, {key}ULL}},")
        create.append("    };")
    names = "names" if spec.unique_names else "{}"
    create.append(f"    tapeout::detail::Parameters input(json, size, {names});")
    if keys:
        create.append("    auto config = std::make_unique<Params>();")
        create.extend(batch_calls)
    if spec.dead_params:
        ids = ", ".join(f"{key}ULL" for key in sorted(spec.dead_params))
        create.append(f"    static constexpr std::uint64_t dead[] = {{{ids}}};")
    create.extend(
        [
            f"    input.finish({'dead' if spec.dead_params else '{}'});",
            "    auto b = std::make_unique<Board>();",
            f"    initialize(b.get(), {'*config' if keys else '{}'});",
            "    return b.release();",
            "}",
            "}",
            "",
        ]
    )
    return "\n".join(create)


def _configuration(render: Render, ns: str) -> dict[str, str]:
    headers, keys, members, loaders = _collect_param_loaders(render)
    return {
        "params.hpp": _render_params_header(ns, headers, members),
        "create.cpp": _render_create_cpp(render, ns, keys, loaders),
    }


def _ports(render: Render, inputs: bool) -> list[str]:
    spec = render.spec
    noun, handle = ("input", "tapeout::abi::Input") if inputs else ("output", "tapeout::abi::View")
    ports = {key: Ref(ExternalRef(key)) for key in spec.externals} if inputs else spec.outputs
    table = []
    cases = []
    for i, (key, ref) in enumerate(ports.items()):
        resolved = render.bound.resolve(ref)
        shape = render.bound.shape_of(resolved)
        count = math.prod(shape) if shape is not None else 0
        vt = render.bound.type_of(ref)
        abi_type = format_abi_type(vt, render.types_by_name[vt.family])
        event = None if inputs else spec.output_events.get(key)
        is_event = "true" if event is not None else "false"
        element = render.types[vt]
        table.append(
            f"    {{{_literal(key)}, {_literal(abi_type)}, "
            f"tapeout::abi::String::from(typeid({element}).name()), "
            f"sizeof({element}), alignof({element}), {count}, {is_event}}},"
        )
        value = render.value(ref) + ("[0]" if count and resolved.index is None else "")
        if inputs:
            flag = render.flag(ExternalRef(key))
            extra = f"std::addressof({flag}), &b->pending, b, cleanup"
        else:
            extra = "nullptr" if event is None else f"std::addressof({render.flag(event)})"
        cases.append(f"    case {i}: return {{std::addressof({value}), {extra}}};")
    if not table:
        return [f"static {handle} {noun}(void*, std::size_t) noexcept {{ return {{}}; }}"]
    return [
        f"static const tapeout::abi::Port {noun}s[] = {{",
        *table,
        "};",
        f"static {handle} {noun}(void* ptr, std::size_t index) noexcept {{",
        "    if (!ptr) return {};",
        "    [[maybe_unused]] auto* b = static_cast<Board*>(ptr);",
        "    switch (index) {",
        *cases,
        "    default: return {};",
        "    }",
        "}",
    ]


def chunk_functions(render: Render, entry: int) -> Iterator[tuple[str, Chunk]]:
    blocks = render.layout.entries[entry].chunks
    # A single call cannot amortize saving the registers in the dispatcher.
    multiple = sum(isinstance(block, tuple) for block in blocks) > 1
    cc = "TAPEOUT_CHUNK_CC " if multiple else ""
    for index, block in enumerate(blocks):
        if isinstance(block, tuple):
            yield f"{cc}TAPEOUT_CHUNK void chunk_{entry}_{index}([[maybe_unused]] Board* b)", block


def _dispatch(render: Render, entry: int) -> list[str]:
    lines = []
    opened: list[int] = []
    for index, item in enumerate(render.layout.entries[entry].chunks):
        if isinstance(item, tuple):
            lines.append(f"        chunk_{entry}_{index}(b);")
        elif item is None:
            lines.append(f"    end_{opened.pop()}: ;")
        else:
            # A deep event chain must not exceed the compiler's brace nesting limit.
            flag = render.flag(render.spec.events[item])
            lines.append(f"        if (!{flag}) goto end_{index};")
            opened.append(index)
    return lines


def _groups(render: Render) -> list[str]:
    cleanup = [
        *(f"TAPEOUT_CHUNK void cleanup_{w}(Board*) noexcept;"
          for w in range(len(render.cleanup_words))),
        ("" if render.slow else "static ") + "void cleanup(void* ptr) noexcept {",
        "    auto* b = static_cast<Board*>(ptr);",
        "    switch (b->pending) {",
    ]
    groups = []
    funcs: list[str] = []
    for i, (name, entry) in enumerate(render.spec.entries.items()):
        groups.append(f"    {{{_literal(name)}}},")
        if entry.slow:
            continue
        cleanup.append(f"    case {i}:")
        flags = cleared_flags(render.spec, render.bound, render.flags, entry)
        for flag, count in ranges(flags):
            if count == 1:
                cleanup.append(f"        b->flags[{flag}] = false;")
            else:
                cleanup.append(f"        std::fill_n(b->flags + {flag}, {count}, false);")
        cleanup.append("        break;")
        funcs.extend(f"{signature};" for signature, _ in chunk_functions(render, i))
        funcs.extend(
            [
                f"static char* run_{i}(void* ptr) noexcept {{",
                "    auto* b = static_cast<Board*>(ptr);",
                "    if (b->pending >= 0) cleanup(b);",
                f"    b->pending = {i};",
                "    try {",
                *_dispatch(render, i),
                "    } catch (...) { return tapeout::detail::board_error(); }",
                "    return nullptr;",
                "}",
            ]
        )
    if render.slow:
        cleanup.extend(["    default:", "        if (b->pending < 0) return;"])
        if render.flags:
            cleanup.append("        b->slow[b->pending].group->clear(b->flags);")
    else:
        cleanup.append("    default: return;")
    cleanup.append("    }")
    if render.cleanup_words:
        cleanup.extend([
            "    static constexpr void (*words[])(Board*) noexcept = {",
            *(f"        cleanup_{w}," for w in range(len(render.cleanup_words))),
            "    };",
            "    for (std::size_t i = 0; i < std::size(b->ran_summary); ++i) {",
            "        auto bits = b->ran_summary[i];",
            "        if (!bits) continue;",
            "        b->ran_summary[i] = 0;",
            "        do {",
            "            words[64 * i + std::countr_zero(bits)](b);",
            "            bits &= bits - 1;",
            "        } while (bits);",
            "    }",
        ])
    cleanup.extend(["    b->pending = -1;", "}"])
    return [
        *cleanup,
        *funcs,
        "static constexpr tapeout::abi::Group groups[] = {",
        *groups,
        "};",
        "static tapeout::abi::GroupHandle group(void* ptr, std::size_t index) noexcept {",
        "    static constexpr char* (*runs[])(void*) noexcept = {",
        *("        nullptr," if i in render.slow else f"        run_{i},"
          for i in range(len(groups))),
        "    };",
        "    if (!ptr || index >= std::size(runs)) return {};",
        *([
            "    if (!runs[index]) return {&static_cast<Board*>(ptr)->slow[index], run_entry};",
        ] if render.slow else []),
        "    return {ptr, runs[index]};",
        "}",
    ]


def abi_files(render: Render, name: str, ns: str, shared: bool) -> dict[str, str]:
    spec = render.spec
    files = _configuration(render, ns)
    symbol = "tapeout_board_v4" if shared else _symbol(name)
    export = '[[gnu::visibility("default")]] ' if shared else ""
    lines = [
        '#include "board_layout.hpp"',
        "#include <tapeout/board_abi.hpp>",
        "#include <tapeout/detail/board_error.hpp>",
        "#include <tapeout/detail/chunk.hpp>",
        "#include <algorithm>",
        *(["#include <bit>"] if render.cleanup_words else []),
        "#include <iterator>",
        "#include <memory>",
        "#include <typeinfo>",
        f"namespace {ns} {{",
        "Board* create_board(const char*, std::size_t);",
        "static void* create(const char* params, std::size_t size, char** error) noexcept {",
        "    try { return create_board(params, size); }",
        "    catch (...) { if (error) *error = tapeout::detail::board_error(); return nullptr; }",
        "}",
        "static void destroy(void* ptr) noexcept { delete static_cast<Board*>(ptr); }",
        *_groups(render),
        *_ports(render, True),
        *_ports(render, False),
        f'extern "C" {export}const tapeout::abi::Descriptor {symbol} = {{',
        f"    {_literal(name)}, sizeof(Board), Board::scratch_bytes,",
        "    {inputs, std::size(inputs)}," if spec.externals else "    {},",
        "    {outputs, std::size(outputs)}," if spec.outputs else "    {},",
        "    {groups, std::size(groups)}, create, tapeout::detail::free_board_error,",
        "    destroy, input, output, group, cleanup",
        "};",
        "}",
        "",
    ]
    files["abi.cpp"] = "\n".join(lines)
    if shared:
        files["exports.list"] = f"_{symbol}\n"
        files["exports.map"] = f"{{ global: {symbol}; local: *; }};\n"
    return files
