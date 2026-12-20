"""Emit the shared C contract for both dynamically and ordinarily linked boards."""

from collections.abc import Sequence
from itertools import batched

from tapeout.emit._cpp import cpp_type, field_name, is_builtin_cpp_type, require_header
from tapeout.emit.bindings import Buffer, BufferRef, Ref
from tapeout.emit.render import Render
from tapeout.ir.refs import ExternalRef
from tapeout.registry import format_abi_type


def _literal(text: str) -> str:
    # Fixed-width octal escapes can't swallow the next digit or terminate the literal.
    data = text.encode()
    body = "".join(chr(b) if 32 <= b < 127 and b not in (34, 92) else f"\\{b:03o}" for b in data)
    return f'{{"{body}", {len(data)}}}'


def _symbol(name: str) -> str:
    return f"tapeout_board_{name.encode().hex()}"


def emit_catalog(names: Sequence[str]) -> str:
    """Link the given non-shared boards into one catalog, in caller order."""
    if not names or len(set(names)) != len(names):
        raise ValueError("a catalog needs distinct board names")
    lines = ["#include <tapeout/board.h>", 'extern "C" {']
    lines.extend(f"extern const tapeout_descriptor {_symbol(name)};" for name in names)
    lines.append("const tapeout_descriptor* const tapeout_boards[] = {")
    lines.extend(f"    &{_symbol(name)}," for name in names)
    lines.extend(["};", f"const size_t tapeout_board_count = {len(names)};", "}", ""])
    return "\n".join(lines)


def _collect_param_loaders(
    render: Render,
) -> tuple[set[str], list[int], list[str], list[list[str]]]:
    """Collect parameter headers, placement-new union members, and per-node JSON loaders."""
    headers: set[str] = set()
    keys: list[int] = []
    members: list[str] = []
    loaders: list[list[str]] = []
    for key, node in render.bound.nodes.items():
        schema = node.params
        if schema is None:
            continue
        t = cpp_type(schema.cpp_type)
        if schema.is_struct:
            headers.add(require_header(schema.cpp_header, f"param struct {schema.cpp_type!r}"))
        elif t == "::std::string":
            headers.add("string")
        elif t in ("::std::int64_t", "::std::uint64_t"):
            headers.add("cstdint")
        elif t == "::std::size_t":
            headers.add("cstddef")
        elif not is_builtin_cpp_type(t):
            headers.add(render.node_headers[key])
        keys.append(key)
        members.append(f"    union {{ {t} p{key}; }};")
        if not schema.is_struct:
            loaders.append([
                f"    ::new (std::addressof(config.p{key})) {t}("
                f'input.take({key}ULL).scalar<{t}, "{schema.type}">());',
                "    ++config.constructed;",
            ])
            continue
        block = [
            "    {",
            f"        auto p = input.take({key}ULL, {len(schema.fields)});",
            f"        ::new (std::addressof(config.p{key})) {t}{{",
        ]
        for field in schema.fields:
            name = field_name(field.name, f"param struct {schema.cpp_type!r}")
            block.append(
                f'            .{name} = p.field("{name}")'
                f'.scalar<decltype({t}::{name}), "{field.type}">(),'
            )
        block.extend(["        };", "        ++config.constructed;", "    }"])
        loaders.append(block)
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


def _render_create_cpp(render: Render, ns: str, keys: list[int], loaders: list[list[str]]) -> str:
    """Render `create.cpp` with cold batched JSON parameter deserialization and board setup."""
    spec = render.spec
    create = [
        '#include "params.hpp"',
        "#include <tapeout/detail/chunk.hpp>",
        "#include <tapeout/detail/params.hpp>",
        "#include <memory>",
        *(["#include <new>"] if keys else []),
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
    noun, handle = ("input", "tapeout_input") if inputs else ("output", "tapeout_view")
    ports = {key: Ref(ExternalRef(key)) for key in spec.externals} if inputs else spec.outputs
    table = []
    cases = []
    for i, (key, ref) in enumerate(ports.items()):
        resolved = render.bound.resolve(ref)
        root = resolved.base
        count = 0
        if resolved.index is None:
            if isinstance(root, BufferRef):
                count = spec.buffers[root].size
            elif isinstance(root, ExternalRef):
                ext = spec.externals[root.name]
                if isinstance(ext, Buffer):
                    count = ext.size
        vt = render.bound.type_of(ref)
        abi_type = format_abi_type(vt, render.types_by_name[vt.family])
        table.append(f"    {{{_literal(key)}, {_literal(abi_type)}, {count}}},")
        value = render.value(ref) + ("[0]" if count else "")
        if inputs:
            flag = render.flag(ExternalRef(key))
            extra = f"std::addressof({flag}), &b->pending, b, cleanup"
        else:
            event = spec.output_events.get(key)
            extra = "nullptr" if event is None else f"std::addressof({render.flag(event)})"
        cases.append(f"    case {i}: return {{std::addressof({value}), {extra}}};")
    if not table:
        return [f"static {handle} {noun}(void*, size_t) noexcept {{ return {{}}; }}"]
    return [
        f"static constexpr tapeout_port {noun}s[] = {{",
        *table,
        "};",
        f"static {handle} {noun}(void* ptr, size_t index) noexcept {{",
        "    if (!ptr) return {};",
        "    [[maybe_unused]] auto* b = static_cast<Board*>(ptr);",
        "    switch (index) {",
        *cases,
        "    default: return {};",
        "    }",
        "}",
    ]


def _groups(render: Render) -> list[str]:
    cleanup = [
        "static void cleanup(void* ptr) noexcept {",
        "    auto* b = static_cast<Board*>(ptr);",
        "    switch (b->pending) {",
    ]
    groups, funcs = [], []
    for i, (name, entry) in enumerate(render.spec.entries.items()):
        flags = render.clear_flags(entry)
        cleanup.append(f"    case {i}:")
        if flags and len(flags) == len(render.flags):
            cleanup.append(f"        std::fill_n(b->flags, {len(flags)}, false);")
        else:
            cleanup.extend(f"        {flag} = false;" for flag in flags)
        cleanup.append("        break;")
        funcs.extend(
            [
                f"TAPEOUT_CHUNK void chunk_{i}_0(Board*);",
                f"static bool run_{i}(void* ptr, tapeout_error* error) noexcept {{",
                "    auto* b = static_cast<Board*>(ptr);",
                "    if (b->pending >= 0) cleanup(b);",
                f"    b->pending = {i};",
                f"    try {{ chunk_{i}_0(b); return true; }}",
                "    catch (...) { report(error); return false; }",
                "}",
            ]
        )
        groups.append(f"    {{{_literal(name)}, run_{i}}},")
    cleanup.extend(["    default: return;", "    }", "    b->pending = -1;", "}"])
    return [*cleanup, *funcs, "static constexpr tapeout_group groups[] = {", *groups, "};"]


def abi_files(render: Render, name: str, ns: str, shared: bool) -> dict[str, str]:
    spec = render.spec
    files = _configuration(render, ns)
    symbol = "tapeout_board_v1" if shared else _symbol(name)
    export = '[[gnu::visibility("default")]] ' if shared else ""
    lines = [
        '#include "board_layout.hpp"',
        "#include <tapeout/board.h>",
        "#include <tapeout/detail/chunk.hpp>",
        "#include <algorithm>",
        "#include <cstdio>",
        "#include <exception>",
        "#include <memory>",
        f"namespace {ns} {{",
        "Board* create_board(const char*, size_t);",
        "static void report(tapeout_error* error) noexcept {",
        "    if (!error) return;",
        "    try { throw; }",
        "    catch (const std::exception& e) {",
        '        std::snprintf(error->message, sizeof(error->message), "%s", e.what());',
        "    } catch (...) {",
        '        std::snprintf(error->message, sizeof(error->message), "unknown C++ exception");',
        "    }",
        "}",
        "static void* create(const char* data, size_t size, tapeout_error* error) noexcept {",
        "    try { return create_board(data, size); }",
        "    catch (...) { report(error); return nullptr; }",
        "}",
        "static void destroy(void* ptr) noexcept { delete static_cast<Board*>(ptr); }",
        *_groups(render),
        *_ports(render, True),
        *_ports(render, False),
        f'extern "C" {export}const tapeout_descriptor {symbol} = {{',
        f"    {_literal(name)}, sizeof(Board), Board::scratch_bytes,",
        f"    {'inputs' if spec.externals else 'nullptr'}, {len(spec.externals)},",
        f"    {'outputs' if spec.outputs else 'nullptr'}, {len(spec.outputs)},",
        f"    groups, {len(spec.entries)}, create, destroy, input, output, cleanup",
        "};",
        "}",
        "",
    ]
    files["abi.cpp"] = "\n".join(lines)
    if shared:
        files["exports.list"] = f"_{symbol}\n"
        files["exports.map"] = f"{{ global: {symbol}; local: *; }};\n"
    return files
