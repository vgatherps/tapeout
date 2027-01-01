import json
import subprocess
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest
from bench.run import load_nodes, main

from bench import shapes
from tapeout import NodeCall


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("bench")
    main(["tree:8", "--build-dir", str(directory)], time_ms=2)
    return directory


def test_run(build: Path) -> None:
    cases = ["tree:8"]
    output = StringIO()
    with redirect_stdout(output):
        main([*cases, "--build-dir", str(build)], time_ms=2)
    rows = [line.split() for line in output.getvalue().splitlines()[1:]]
    assert [row[0] for row in rows] == cases
    for row in rows:
        median, low, high = map(float, row[1:])
        assert 0 < low <= median <= high


def test_opaque_adds(build: Path) -> None:
    output = StringIO()
    with redirect_stdout(output):
        main(["tree:8", "--opaque", "0.5", "--build-dir", str(build)], time_ms=2)
    assert output.getvalue().splitlines()[1].startswith("tree:8@0.5 ")
    graph = shapes.tree(load_nodes(build), 8, 0.5).graph
    names = [n.definition for n in graph.nodes.values() if isinstance(n, NodeCall)]
    assert names.count("AddOutOfLine") == 3
    assert names.count("Add") == 4


def test_wrong_output(build: Path) -> None:
    script = build / "wrong.json"
    script.write_text(json.dumps({
        "params": [],
        "steps": [{"inputs": {f"input_{i}": 1 for i in range(8)}, "outputs": {"result": 7}}],
        "mark": [], "every": 1, "time_ms": 2,
    }))
    library = (build / "tree_8.path").read_text()
    result = subprocess.run([build / "time_board", library, script], capture_output=True, text=True)
    assert result.returncode != 0
    assert "step 1, output result, element 0: actual 8, expected 7" in result.stderr


@pytest.mark.parametrize("bad", [
    ["unknown"], ["tree:"], ["tree:1"], ["tree:3"], ["tree:2x2"], ["--bogus"],
    ["--opaque", "nan"], ["--opaque", "1.1"], ["--opa", "1"],
])
def test_reject_before_build(tmp_path: Path, bad: list[str]) -> None:
    build = tmp_path / "absent"
    with pytest.raises(SystemExit) as error:
        main(["tree:2", *bad, "--build-dir", str(build)])
    assert error.value.code == 2
    assert not build.exists()
