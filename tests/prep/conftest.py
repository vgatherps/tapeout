"""Shared session-scoped fixtures for tapeout.prep test suites."""

from __future__ import annotations

from types import ModuleType

import pytest

from tapeout.prep import NodeRegistry, load_registry
from tests.prep.builders import (
    BASIC_REGISTRY_PATH,
    import_generated_basic_module,
)


@pytest.fixture(scope="session")
def basic_mod(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    """Generate and import basic_registry.json bindings once per test session."""
    return import_generated_basic_module(
        tmp_path_factory.mktemp("prep_basic"), "_tapeout_prep_basic_shared"
    )


@pytest.fixture(scope="session")
def basic_registry() -> NodeRegistry:
    """Load and index basic_registry.json once per test session."""
    return load_registry(BASIC_REGISTRY_PATH)
