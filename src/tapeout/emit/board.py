"""Generate a C++20 source bundle from resolved bindings and sorted entry plans."""

from collections.abc import Iterator
from itertools import batched

from tapeout.emit.abi import abi_files
from tapeout.emit.bindings import BoardSpec, Method
from tapeout.emit.render import Render
from tapeout.emit.storage import Chunk
from tapeout.registry import RegistrySpec
from tapeout.sort.types import NodeItem


def _includes(headers: set[str]) -> list[str]:
    return [f"#include <{path}>" for path in sorted(headers)]


def _layout(render: Render, namespace: str) -> str:
    states = []
    for i, node in render.bound.nodes.items():
        if node.has_state:
            t = render.node_cpp_type(i)
            size = render.bound.map_sizes.get(i)
            extent = f"[{size}]" if size else ""
            states.append(f"    union {{ {t} state{i}{extent}; }};")
    return "\n".join([
        "#pragma once",
        "#include <algorithm>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <type_traits>",
        "#include <utility>",
        "#include <tapeout/detail/storage.hpp>",
        *_includes(render.headers),
        "",
        f"namespace {namespace} {{",
        *render.packings,
        *render.constants,
        "struct Board {",
        *(f"    {member}" for member in render.members),
        *(["    std::size_t constructed = 0;"] if states else []),
        *states,
        "",
        "    Board();",
        "    ~Board();",
        "    Board(const Board&) = delete;",
        "    Board& operator=(const Board&) = delete;",
        "};",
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


def _chunks(render: Render) -> Iterator[tuple[int, int, Chunk | None]]:
    for i, route in enumerate(render.layout.entries):
        if not route.chunks:
            yield i, 0, None
        for j, chunk in enumerate(route.chunks):
            yield i, j, chunk


def _chunk_file(
    render: Render, namespace: str, batch: tuple[tuple[int, int, Chunk | None], ...]
) -> str:
    headers: set[str] = set()
    successors: set[str] = set()
    lines = []
    for i, j, chunk in batch:
        if chunk is None:
            lines.append(f"TAPEOUT_CHUNK void chunk_{i}_0(Board*) {{}}")
            continue
        lines.append(f"TAPEOUT_CHUNK void chunk_{i}_{j}([[maybe_unused]] Board* b) {{")
        if chunk.body:
            # No wrapper or escaped local remains alive at a mandatory tail transfer.
            lines.append("    {")
            lines.extend(f"        {decl}" for decl in render.locals(chunk, i))
            indent = "        "
            for item in chunk.body:
                if item is None:
                    indent = indent[:-4]
                    lines.append(indent + "}")
                    continue
                if not isinstance(item, NodeItem):
                    flag = render.flag(render.spec.events[item])
                    lines.append(f"{indent}if ({flag}) {{")
                    indent += "    "
                    continue
                op = render.spec.calls[item.node_id]
                if isinstance(op, Method):
                    headers.add(render.node_headers[op.instance])
                    headers.update(render.nttp_headers[op.instance])
                lines.append(indent + render.invoke(item.node_id, i))
            lines.append("    }")
        if chunk.event is not None:
            flag = render.flag(render.spec.events[chunk.event])
            lines.append(f"    if (!{flag}) {{")
            if chunk.skip is None:
                lines.append("        return;")
            else:
                successors.add(f"chunk_{i}_{chunk.skip}")
                lines.append(f"        TAPEOUT_MUSTTAIL return chunk_{i}_{chunk.skip}(b);")
            lines.append("    }")
        if chunk.next is not None:
            successors.add(f"chunk_{i}_{chunk.next}")
            lines.append(f"    TAPEOUT_MUSTTAIL return chunk_{i}_{chunk.next}(b);")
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
        *(f"TAPEOUT_CHUNK void {name}(Board*);" for name in sorted(successors)),
        *lines,
        f"}}  // namespace {namespace}",
        "#if defined(__GNUC__) && !defined(__clang__)",
        "#pragma GCC diagnostic pop",
        "#endif",
        "",
    ])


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
