"""Compile, check and time graph benchmarks."""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType

from bench import shapes
from tapeout.compile import compile_board, export_params
from tapeout.prep import index_registry
from tapeout.registry import load_registry_schema

DEFAULTS = {
    "tree": ("16", "64", "256", "1024"),
    "fanout": ("64", "256", "1024"),
    "streams": ("32x5",),
    "grid": ("16x12x8",),
    "hourglass": ("64", "256", "1024"),
    "handlers": ("",),
    "mapped": ("32", "256"),
    "signal": ("32", "256", "4096"),
    "fused": ("32", "256", "4096"),
    "events": ("256", "1024"),
    "pulse": ("256",),
    "cleanup": ("256", "4096"),
    "cleanupall": ("256", "4096"),
    "transpose": ("8", "16", "64"),
    "transposemap": ("8", "16", "64"),
    "rowbroadcast": ("16", "64"),
    "rowslice": ("4096",),
    "shortruns": ("4096",),
    "gather": ("1024",),
    "gatherrep": ("1024",),
}


@dataclass(frozen=True)
class Case:
    label: str
    make: Callable[[ModuleType], shapes.Shape]

    @property
    def target(self) -> str:
        return re.sub(r"\W", "_", self.label)


def _case(name: str, size: str, args: argparse.Namespace) -> Case:
    if name == "handlers" and not size:
        return Case(name, shapes.handlers)
    label = f"{name}:{size}"
    opaque = f"@{args.opaque:g}" if args.opaque else ""
    parts = size.split("x")
    if not all(s.isascii() and s.isdecimal() for s in parts):
        raise ValueError(f"invalid size: {label}")
    dims = tuple(map(int, parts))
    match name, dims:
        case ("tree" | "fanout" | "hourglass"), (n,) if n.bit_count() == 1 and n >= 2:
            if name != "hourglass" or n >= 8:
                make = {"tree": shapes.tree, "fanout": shapes.fanout, "hourglass": shapes.hourglass}
                return Case(label + opaque, partial(make[name], n=n, opaque=args.opaque))
        case "streams", (w, d) if w >= 2 and w.bit_count() == 1 and d >= 1:
            return Case(label + opaque, partial(
                shapes.streams, width=w, depth=d, opaque=args.opaque,
            ))
        case "grid", (b, s, d) if b >= 2 and s >= 1 and d >= 2:
            return Case(label + opaque, partial(
                shapes.grid, batches=b, streams=s, depth=d, opaque=args.opaque,
            ))
        case "events", (n,) if n >= 2 and n.bit_count() == 1:
            return Case(label, partial(shapes.events, n=n))
        case ("cleanup" | "cleanupall"), (n,) if n >= 2:
            return Case(label, partial(shapes.cleanup, n=n, all_active=name == "cleanupall"))
        case ("signal" | "fused"), (n,) if n >= 2:
            return Case(label, partial(shapes.signal, n=n, fuse=name == "fused"))
        case _, (n,) if n >= 2:
            simple = {
                "mapped": shapes.mapped, "pulse": shapes.pulse, "transpose": shapes.transpose,
                "transposemap": shapes.transposemap, "rowbroadcast": shapes.rowbroadcast,
                "rowslice": shapes.rowslice, "shortruns": shapes.shortruns,
                "gather": shapes.gather, "gatherrep": shapes.gatherrep,
            }
            if name in simple:
                return Case(label, partial(simple[name], n=n))
    raise ValueError(f"invalid size: {label}")


def _parse(argv: Sequence[str] | None) -> tuple[Path, list[Case]]:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("cases", nargs="*", metavar="case")
    parser.add_argument("--opaque", type=float, default=0.0)
    parser.add_argument("--build-dir", type=Path, default=Path("build/bench"))
    args = parser.parse_intermixed_args(argv)
    if not 0 <= args.opaque <= 1:
        parser.error("--opaque must be between 0 and 1")
    cases = []
    for raw in args.cases or [name for name in DEFAULTS if name != "gatherrep"]:
        name, colon, size = raw.partition(":")
        if name not in DEFAULTS:
            parser.error(f"unknown shape: {name}")
        if colon and not size:
            parser.error(f"missing size: {raw}")
        try:
            for dims in (size,) if colon else DEFAULTS[name]:
                cases.append(_case(name, dims, args))
        except ValueError as error:
            parser.error(str(error))
    return args.build_dir.resolve(), cases


def _cmake(*args: str | Path) -> None:
    result = subprocess.run(["cmake", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        sys.stderr.write(result.stdout.decode())
        result.check_returncode()


def load_nodes(build: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("bench_nodes", build / "bench_nodes.py")
    assert spec is not None and spec.loader is not None
    nodes = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = nodes
    try:
        spec.loader.exec_module(nodes)
    finally:
        del sys.modules[spec.name]
    return nodes


def main(argv: Sequence[str] | None = None, *, time_ms: int = 100) -> None:
    build, cases = _parse(argv)
    offline = os.getenv("FETCHCONTENT_SOURCE_DIR_REFLECTCPP")
    _cmake(
        "-S", Path(__file__).parent, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython3_EXECUTABLE={sys.executable}",
        *([f"-DFETCHCONTENT_SOURCE_DIR_REFLECTCPP={offline}"] if offline else []),
    )
    _cmake("--build", build, "--target", "time_board", "bench_nodes_generate")
    nodes = load_nodes(build)
    registry = index_registry(load_registry_schema(build / "nodes.json"))
    root = build / "boards"
    for case in cases:
        shape = case.make(nodes)
        directory = root / case.target
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in compile_board(shape.graph, registry, name=case.target).items():
            path = directory / name
            if not path.exists() or path.read_text() != text:
                path.write_text(text)
        script = {
            "params": export_params(shape.graph),
            "steps": [vars(step) for step in shape.steps],
            "mark": shape.mark,
            "every": shape.every,
            "time_ms": time_ms,
        }
        (directory / "steps.json").write_text(json.dumps(script, allow_nan=False))

    _cmake("--build", build, "--target", *(case.target for case in cases))
    width = max(len(case.label) for case in cases)
    print(f"{'shape':<{width}}  median ns/call         min         max", flush=True)
    for case in cases:
        library = (build / f"{case.target}.path").read_text()
        result = subprocess.check_output([
            build / "time_board", library, root / case.target / "steps.json",
        ])
        ns = json.loads(result)
        print(
            f"{case.label:<{width}} {ns['median']:15.1f} {ns['min']:11.1f} {ns['max']:11.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
