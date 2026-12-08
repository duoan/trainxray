import glob
import json
import subprocess
import sys
from pathlib import Path

import pytest

from trainxray.cupti import capture


def test_graph_trace_rejects_node_level_features(tmp_path):
    with pytest.raises(ValueError, match="graph-trace"):
        capture(["true"], tmp_path / "x", graph_trace=True, launch_stacks=True)


@pytest.mark.slow
def test_gpu_graph_trace_collapses_graph_kernels(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "graphs"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--graph-trace",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(root / "examples" / "train_transformer.py"),
            "--steps",
            "30",
            "--log-every",
            "1000",
        ],
        cwd=root,
        check=True,
    )
    events = [
        json.loads(line)
        for path in glob.glob(str(output / "events-*.jsonl"))
        for line in open(path)
    ]
    kernels = [e for e in events if e["kind"] == "kernel"]
    graphs = [e for e in kernels if e.get("graph_trace")]
    assert len(graphs) >= 30  # at least one replay per step
    assert all(e["name"].startswith("cudaGraph#") for e in graphs)
    assert not [e for e in kernels if e.get("graph_id") and not e.get("graph_trace")]
    assert json.loads((output / "summary.json").read_text())["valid_complete"]
