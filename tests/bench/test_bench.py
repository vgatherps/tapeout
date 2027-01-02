import json
import subprocess
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest

from bench import run, shapes
from tapeout import NodeCall, OutputRef
from tapeout.compile import lower_schedule
from tapeout.prep import index_registry, prepare_graph
from tapeout.registry import load_registry_schema
from tapeout.sort import NodeId


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("bench")
    run.main(["tree:8", "pulse:3", "--build-dir", str(directory)], time_ms=2)
    return directory


def test_run(build: Path) -> None:
    cases = [
        "tree:8", "fanout:4", "streams:4x3", "grid:2x3x2", "hourglass:8", "handlers", "mapped:4",
        "signal:4", "fused:4", "events:4", "pulse:3", "cleanup:3", "cleanupall:3",
        "transpose:3", "rowbroadcast:3", "rowslice:4", "shortruns:3", "gather:5", "gatherrep:4",
    ]
    output = StringIO()
    with redirect_stdout(output):
        run.main([*cases, "--build-dir", str(build)], time_ms=2)
    rows = [line.split() for line in output.getvalue().splitlines()[1:]]
    assert [row[0] for row in rows] == cases
    for row in rows:
        median, low, high = map(float, row[1:])
        assert 0 < low <= median <= high


def test_opaque_adds(build: Path) -> None:
    output = StringIO()
    with redirect_stdout(output):
        run.main([
            "tree:8", "grid:2x3x2", "handlers", "--opaque", "0.5", "--build-dir", str(build),
        ], time_ms=2)
    labels = [line.split()[0] for line in output.getvalue().splitlines()[1:]]
    assert labels == ["tree:8@0.5", "grid:2x3x2@0.5", "handlers"]
    graph = shapes.tree(run.load_nodes(build), 8, 0.5).graph
    names = [n.definition for n in graph.nodes.values() if isinstance(n, NodeCall)]
    assert names.count("AddOutOfLine") == 3
    assert names.count("Add") == 4


def test_every_other_timed_call_marks_the_inputs(build: Path) -> None:
    library = (build / "pulse_3.path").read_text()
    script = build / "boards/pulse_3/steps.json"
    result = json.loads(subprocess.check_output([build / "time_board", library, script]))
    # Each counter advances only on a call that marks its input.
    before = json.loads(script.read_text())["steps"][-1]["outputs"]
    assert result["outputs"] == {k: v + result["calls"] / 2 for k, v in before.items()}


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
    ["fanout:3"], ["hourglass:4"], ["handlers:2"], ["mapped:1"], ["streams:3x1"],
    ["streams:2x0"], ["grid:2x1"], ["grid:1x2x2"], ["grid:2x0x2"], ["grid:2x1x1"],
    ["events:3"], ["pulse:1"], ["cleanup:1"],
    ["transpose:1"], ["rowslice:2x2"],
])
def test_reject_before_build(tmp_path: Path, bad: list[str]) -> None:
    build = tmp_path / "absent"
    with pytest.raises(SystemExit) as error:
        run.main(["tree:2", *bad, "--build-dir", str(build)])
    assert error.value.code == 2
    assert not build.exists()


def test_nested_listener_is_last_dependency_of_root_reader(build: Path) -> None:
    graph = shapes.events(run.load_nodes(build), 4).graph
    registry = index_registry(load_registry_schema(build / "nodes.json"))
    schedule = lower_schedule(prepare_graph(graph, registry))
    plan = schedule.entries["all"].plan
    order = plan.all_nodes()
    nested = {n for f in plan.root_frames() for sub in f.subframes() for n in sub.nodes()}
    calls = {
        c.graph_node_id: NodeId(c.call_id) for c in schedule.prepared.access_table.runtime_calls()
    }
    readers = {k: n for k, n in graph.nodes.items()
               if isinstance(n, NodeCall) and n.definition == "Reader"}
    assert len(readers) == 4
    for nid, reader in readers.items():
        heard = dict(reader.inputs)["heard"]
        assert isinstance(heard, OutputRef)
        listener = calls[heard.node_id]
        assert listener in nested
        assert calls[nid] in plan.root_nodes()
        assert max(schedule.graph.nodes[calls[nid]], key=order.index) == listener
