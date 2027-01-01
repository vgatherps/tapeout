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
}


@dataclass(frozen=True)
class Case:
    label: str
    make: Callable[[ModuleType], shapes.Shape]

    @property
    def target(self) -> str:
        return re.sub(r"\W", "_", self.label)


def _case(name: str, size: str, args: argparse.Namespace) -> Case:
    label = f"{name}:{size}"
    if size.isascii() and size.isdecimal():
        n = int(size)
        if name == "tree" and n >= 2 and n.bit_count() == 1:
            label += f"@{args.opaque:g}" if args.opaque else ""
            return Case(label, partial(shapes.tree, n=n, opaque=args.opaque))
    raise ValueError(f"invalid size for {name}: {size!r}")


def _parse(argv: Sequence[str] | None) -> tuple[Path, list[Case]]:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("cases", nargs="*", metavar="case")
    parser.add_argument("--opaque", type=float, default=0.0)
    parser.add_argument("--build-dir", type=Path, default=Path("build/bench"))
    args = parser.parse_intermixed_args(argv)
    if not 0 <= args.opaque <= 1:
        parser.error("--opaque must be between 0 and 1")
    cases = []
    for raw in args.cases or DEFAULTS:
        name, colon, size = raw.partition(":")
        if name not in DEFAULTS:
            parser.error(f"unknown shape: {name}")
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
