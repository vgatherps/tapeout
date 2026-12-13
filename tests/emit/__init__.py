"""Test resolved execution plans against the registered example nodes."""

import os
from pathlib import Path

_CPP = Path(__file__).resolve().parents[2] / "cpp"
REGISTRY_PATH = Path(
    os.environ.get("TAPEOUT_TEST_REGISTRY", _CPP / "tests/golden/basic_registry.json")
)
