"""Generate a C++20 source bundle from resolved bindings and sorted entry plans."""

from collections.abc import Iterator
from itertools import batched

from tapeout.emit.abi import abi_files, chunk_functions
from tapeout.emit.bindings import BoardSpec, Fused, Method
from tapeout.emit.render import Render
from tapeout.emit.slow import slow_file
from tapeout.emit.storage import Chunk
from tapeout.registry import RegistrySpec
from tapeout.sort.types import NodeItem


def _includes(headers: set[str]) -> list[str]:
    return [f"#include <{path}>" for path in sorted(headers)]


def _layout(render: Render, namespace: str) -> str:
    return "\n".join([
        "#pragma once",
        "#include <algorithm>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <type_traits>",
        "#include <utility>",
        "#include <tapeout/detail/storage.hpp>",
        *(["#include <tapeout/detail/program.hpp>"] if render.slow else []),
        *_includes(render.headers),
        "",
        f"namespace {namespace} {{",
        *render.packings,
        *render.constants,
        "struct Board {",
        *(f"    {member}" for member in render.members),
        *([
            "    struct SlowEntry {",
            "        Board* board;",
            "        int index;",
            "        const tapeout::detail::program::Group* group;",
            f"    }} slow[{len(render.spec.entries)}]{{}};",
        ] if render.slow else []),
        "",
        "    Board();",
        "    ~Board();",
        "    Board(const Board&) = delete;",
        "    Board& operator=(const Board&) = delete;",
        "};",
        *([
            "void init_slow(Board*) noexcept;",
            "void cleanup(void*) noexcept;",
            "char* run_entry(void*) noexcept;",
        ] if render.slow else []),
        *render.list_tables(),
        f"}}  // namespace {namespace}",
        "",
    ])


def _initializers(render: Render) -> Iterator[str]:
    spec = render.spec
    for call in spec.init_copies.get(0, ()):
        yield render.invoke(call, None)
    for boundary, i in enumerate(spec.instances, start=1):
        if not render.bound.nodes[i].has_immutable_outputs:
            yield render.initialize(i)
        for call in spec.init_copies.get(boundary, ()):
            yield render.invoke(call, None)
    for call in spec.propagation.all_nodes():
        if stmt := render.invoke(call, None):
            yield stmt
    for i in render.cleanups:
        if any(m.kind == "compute" for m in render.bound.nodes[i].methods):
            yield render.cleanup(i)


def _init(render: Render, namespace: str) -> str:
    destructors = []
    count = 0
    for i, node in render.bound.nodes.items():
        if not node.has_state:
            continue
        start = count
        count += render.bound.map_sizes.get(i, 1)
        if i in render.bound.map_sizes:
            destructors.append(
                f"    if (constructed > {start}) {{\n"
                f"        auto end = std::min<std::size_t>(constructed, {count}) - {start};\n"
                f"        while (end) std::destroy_at(state{i} + --end);\n"
                "    }"
            )
        else:
            destructors.append(
                f"    if (constructed >= {count}) std::destroy_at(std::addressof(state{i}));"
            )
    node_headers = set(render.node_headers.values())
    for hdrs in render.nttp_headers.values():
        node_headers.update(hdrs)
    lines = [
        '#include "params.hpp"',
        "#include <tapeout/detail/chunk.hpp>",
        "#include <tapeout/detail/verify_node.hpp>",
        "#include <memory>",
        "#include <new>",
        *_includes(node_headers - render.headers),
        "",
        f"namespace {namespace} {{",
        *render.verification_checks,
        "TAPEOUT_INIT Board::Board() {}",
        "TAPEOUT_INIT Board::~Board() {",
        *reversed(destructors),
        "}",
    ]
    if render.init_members:
        lines.extend([
            "struct Init {",
            *(f"    {m}" for m in render.init_members),
            "    TAPEOUT_INIT Init() {}",
            "};",
        ])
    args = "[[maybe_unused]] Board* b, [[maybe_unused]] const Params& params"
    extra = ", [[maybe_unused]] Init& init" if render.init_members else ""
    body = []
    if render.slow:
        body.append("    init_slow(b);")
    if render.init_members:
        body.append("    auto init = std::make_unique_for_overwrite<Init>();")
    for i, batch in enumerate(batched(_initializers(render), 128)):
        lines.extend([
            f"TAPEOUT_INIT static void init_{i}({args}{extra}) {{",
            *(f"    {stmt}" for stmt in batch),
            "}",
        ])
        body.append(f"    init_{i}(b, params{', *init' if render.init_members else ''});")
    if render.flags:
        body.append(f"    std::fill_n(b->flags, {len(render.flags)}, false);")
    return "\n".join([
        *lines,
        f"TAPEOUT_INIT void initialize({args}) {{",
        *body,
        "}",
        f"}}  // namespace {namespace}",
        "",
    ])


def _chunks(render: Render) -> Iterator[tuple[int, str, Chunk]]:
    for i in range(len(render.layout.entries)):
        if i in render.slow:
            continue
        for signature, chunk in chunk_functions(render, i):
            yield i, signature, chunk


def _chunk_file(
    render: Render, namespace: str, batch: tuple[tuple[int, str, Chunk], ...]
) -> str:
    headers: set[str] = set()
    lines = []
    for i, signature, chunk in batch:
        lines.append(f"{signature} {{")
        lines.extend(f"    {decl}" for decl in render.locals(chunk, i))
        indent = "    "
        for item in chunk:
            if isinstance(item, NodeItem):
                op = render.spec.calls[item.node_id]
                if isinstance(op, (Method, Fused)):
                    for m in op.methods if isinstance(op, Fused) else (op,):
                        headers.add(render.node_headers[m.instance])
                        headers.update(render.nttp_headers[m.instance])
                lines.append(indent + render.invoke(item.node_id, i))
            elif item is None:
                indent = indent[:-4]
                lines.append(indent + "}")
            else:
                flag = render.flag(render.spec.events[item])
                lines.append(f"{indent}if ({flag}) {{")
                indent += "    "
        lines.append("}")
    return "\n".join([
        '#include "board_layout.hpp"',
        "#include <new>",
        "#include <tapeout/detail/chunk.hpp>",
        *_includes(headers - render.headers),
        "",
        "#if defined(__GNUC__) && !defined(__clang__)",
        "// GCC cannot infer that a later event flag implies the flag guarding a local's write.",
        "#pragma GCC diagnostic push",
        '#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"',
        "#endif",
        f"namespace {namespace} {{",
        *lines,
        f"}}  // namespace {namespace}",
        "#if defined(__GNUC__) && !defined(__clang__)",
        "#pragma GCC diagnostic pop",
        "#endif",
        "",
    ])


def _cleanup_file(
    render: Render, namespace: str, batch: tuple[tuple[int, tuple[int, ...]], ...]
) -> str:
    lines = [
        '#include "board_layout.hpp"',
        "#include <utility>",
        "#include <tapeout/detail/chunk.hpp>",
        "",
        f"namespace {namespace} {{",
    ]
    for word, instances in batch:
        lines.extend([
            f"TAPEOUT_CHUNK void cleanup_{word}(Board* b) noexcept {{",
            f"    const auto ran = std::exchange(b->ran[{word}], 0);",
            *(f"    if (ran >> {bit} & 1) {render.cleanup(i)}"
              for bit, i in enumerate(instances)),
            "}",
        ])
    return "\n".join([*lines, f"}}  // namespace {namespace}", ""])


def emit_board(
    registry: RegistrySpec,
    spec: BoardSpec,
    *,
    name: str = "board",
    reuse: bool = True,
    chunks_per_tu: int = 16,
    shared: bool = True,
) -> dict[str, str]:
    """Return generated filenames and contents, for a shared library or ordinary link."""
    if type(chunks_per_tu) is not int or chunks_per_tu < 1:
        raise ValueError("chunks_per_tu must be a positive integer")
    render = Render(registry, spec, reuse)
    namespace = "to_" + name.encode().hex()
    files = {"board_layout.hpp": _layout(render, namespace), "init.cpp": _init(render, namespace)}
    for i, batch in enumerate(batched(_chunks(render), chunks_per_tu)):
        files[f"chunks_{i:02}.cpp"] = _chunk_file(render, namespace, batch)
    for i, words in enumerate(batched(enumerate(render.cleanup_words), chunks_per_tu)):
        files[f"cleanup_{i:02}.cpp"] = _cleanup_file(render, namespace, words)
    if render.program:
        files["slow.cpp"] = slow_file(render, namespace, render.program)
    files.update(abi_files(render, name, namespace, shared))
    mode = "SHARED" if shared else "STATIC"
    files["board.cmake"] = "\n".join([
        f"set(_tapeout_board_type {mode})",
        "set(_tapeout_board_sources",
        *(f"    {path}" for path in files if path.endswith(".cpp")),
        ")",
        "",
    ])
    return files
