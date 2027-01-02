"""Load generated Python bindings for tests."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tapeout.codegen import MagicSpec, generate_bundle
from tapeout.registry import RegistrySpec


def load_generated_module(path: Path, *, name: str | None = None) -> ModuleType:
    """Import a generated Python module from ``path``."""
    mod_name = name or path.stem
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, mod_name, mod)
        spec.loader.exec_module(mod)
    return mod


def generate_and_load(
    directory: Path, registry: RegistrySpec | dict[str, Any] | Path, *, name: str = "nodes",
    magic: MagicSpec | None = None,
) -> ModuleType:
    """Generate a Python bundle from ``registry`` into ``directory`` and import it."""
    path = directory / f"{name}.py"
    path.write_text(generate_bundle(registry, magic=magic), encoding="utf-8")
    return load_generated_module(path, name=name)
