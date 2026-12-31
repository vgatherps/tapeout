import json
import subprocess
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest
from bench.run import main


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("bench")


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


def test_mixed_adds_and_wrong_output(build: Path) -> None:
    main(["tree:8", "tree:4", "--opaque", "0.5", "--build-dir", str(build)], time_ms=2)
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
