"""Fast CPU smoke test for examples/train_transformer.py."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def test_example_transformer_cpu_smoke() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "train_transformer.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "cpu",
            "--no-compile",
            "--steps",
            "2",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--n-heads",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "16",
            "--vocab-size",
            "64",
            "--dtype",
            "float32",
            "--log-every",
            "1",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    losses = [
        float(match.group(1))
        for match in re.finditer(r"loss=([0-9]+(?:\.[0-9]+)?)", result.stdout)
    ]
    assert len(losses) == 2
    assert all(loss > 0.0 for loss in losses)
