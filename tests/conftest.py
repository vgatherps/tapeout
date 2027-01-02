"""Run the same board scenarios with compiled or table-driven groups."""

import os
from collections.abc import Iterator
from dataclasses import replace

import pytest

from tapeout.emit import BoardSpec, board
from tapeout.emit.render import Render
from tapeout.registry import RegistrySpec


@pytest.fixture(scope="session", autouse=True)
def board_backend() -> Iterator[None]:
    def slow(registry: RegistrySpec, spec: BoardSpec, reuse: bool) -> Render:
        if any(e.slow for e in spec.entries.values()):
            return Render(registry, spec, reuse)
        entries = {name: replace(e, slow=True) for name, e in spec.entries.items()}
        return Render(registry, replace(spec, entries=entries), reuse)

    with pytest.MonkeyPatch.context() as patch:
        if os.environ.get("TAPEOUT_TEST_BACKEND") == "slow":
            patch.setattr(board, "Render", slow)
            patch.setenv("CXXFLAGS", "-DTAPEOUT_TEST_SLOW", prepend=" ")
        yield


@pytest.fixture
def explicit_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the all-compiled reference board when comparing group modes."""
    monkeypatch.setattr(board, "Render", Render)
