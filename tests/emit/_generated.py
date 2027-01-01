"""Load generated Python bindings for tests."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from tapeout.codegen import MagicSpec, generate_bundle
from tapeout.registry import RegistrySpec


def load_generated_module(path: Path, *, name: str | None = None) -> ModuleType:
    """Import a generated Python module from ``path``."""
    mod_name = name or path.stem
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def generate_and_load(
    directory: Path, registry: RegistrySpec | Path, *, name: str = "nodes",
    magic: MagicSpec | None = None,
) -> ModuleType:
    """Generate a Python bundle from ``registry`` into ``directory`` and import it."""
    path = directory / f"{name}.py"
    path.write_text(generate_bundle(registry, magic=magic), encoding="utf-8")
    return load_generated_module(path, name=name)
