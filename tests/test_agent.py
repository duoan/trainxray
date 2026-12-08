import json
import random
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from trainxray.agent import AgentState


def window(pid, index, name, p50, count=200, stream=7):
    return {
        "kind": "window",
        "pid": pid,
        "window": index,
        "device": 0,
        "stream": stream,
        "name": name,
        "count": count,
        "clusters": [[count, p50, p50 * 1.05]],
    }


def feed(state, pid, index, kernels):
    for name, p50 in kernels.items():
        state.handle(window(pid, index, name, p50))
    state.handle(
        {"kind": "window_close", "pid": pid, "window": index, "window_ns": 10**9}
    )


def test_temporal_slowdown_flagged_once_history_exists():
    state = AgentState()
    rng = random.Random(0)
    for index in range(12):
        slow = index == 9
        feed(
            state,
            1,
            index,
            {"gemm": 1e5 * (1.6 if slow else 1 + rng.uniform(-0.01, 0.01))},
        )
    flagged = [a for a in state.anomalies if a["type"] == "temporal"]
    assert [a["window"] for a in flagged] == [9]
    assert flagged[0]["excess_gpu_ns"] > 0


def test_speedup_is_not_flagged():
    state = AgentState()
    for index in range(12):
        feed(state, 1, index, {"gemm": 1e5 * (0.5 if index == 9 else 1.0)})
    assert not state.anomalies


def test_cross_process_straggler():
    state = AgentState()
    for index in range(5):
        for pid in (1, 2, 3, 4):
            feed(
                state, pid, index, {"gemm": 1e5 * (1.5 if pid == 3 else 1.0), "ln": 2e4}
            )
    assert state.cross_scores[3] > state.cross_scores[1]
    assert state.cross_flags[3] > 0 and not any(state.cross_flags[p] for p in (1, 2, 4))


def test_metrics_exposition_escapes_labels():
    state = AgentState()
    state.handle({"kind": "hello", "pid": 5, "host": 'h"x', "rank": "0"})
    feed(state, 5, 0, {'k"\\': 1e4})
    state.handle({"kind": "step", "pid": 5, "duration_ms": 12.5, "is_straggler": True})
    text = state.metrics()
    assert 'host="h\\"x"' in text
    assert (
        'trainxray_step_duration_seconds{pid="5",rank="0",host="h\\"x"} 0.0125' in text
    )
    assert "trainxray_straggler_steps_total" in text


def test_agent_socket_and_http(tmp_path):
    ready = tmp_path / "ready.json"
    address = f"@trainxray-test-{random.getrandbits(32)}"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "trainxray",
            "agent",
            "--socket",
            address,
            "--http",
            "127.0.0.1:0",
            "--dir",
            str(tmp_path),
            "--ready-file",
            str(ready),
        ]
    )
    try:
        deadline = time.monotonic() + 15
        while not ready.exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        port = json.loads(ready.read_text())["http_port"]
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect("\0" + address[1:])
            lines = [{"kind": "hello", "pid": 9, "rank": "3"}]
            for index in range(3):
                lines += [
                    window(9, index, "gemm", 1e5),
                    {"kind": "window_close", "pid": 9, "window": index},
                ]
            sock.sendall(
                ("".join(json.dumps(m) + "\n" for m in lines) + "not json\n").encode()
            )
        time.sleep(0.3)
        metrics = (
            urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5)
            .read()
            .decode()
        )
        assert 'trainxray_windows_closed_total{pid="9",rank="3",host=""} 3' in metrics
        status = json.loads(
            urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=5).read()
        )
        assert status["invalid_messages"] == 1 and status["kernel_groups"] == 1
    finally:
        process.terminate()
        process.wait(timeout=10)
    assert json.loads((tmp_path / "agent-summary.json").read_text())[
        "windows_closed"
    ] == {"9": 3}


@pytest.mark.slow
def test_gpu_collector_without_listening_agent_degrades(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "noagent"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--flight",
            "--window-ms",
            "200",
            "--agent",
            "@trainxray-nobody-listens",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(root / "examples" / "train_transformer.py"),
            "--no-compile",
            "--steps",
            "60",
            "--log-every",
            "1000",
        ],
        cwd=root,
        check=True,
    )
    meta = [
        json.loads(line)
        for line in next(output.glob("windows-*.jsonl")).read_text().splitlines()
    ][-1]
    assert meta["kind"] == "window_meta" and meta["windows"] > 0
    assert (
        meta["agent_connects"] == 0
        and meta["agent_sent"] == 0
        and meta["agent_dropped"] > 0
    )
    assert json.loads((output / "summary.json").read_text())["kernel_windows"][
        "present"
    ]


@pytest.mark.slow
def test_gpu_managed_agent_flags_contended_window_live(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "agent"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--flight",
            "--window-ms",
            "250",
            "--agent",
            "auto",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(root / "examples" / "train_transformer.py"),
            "--no-compile",
            "--steps",
            "220",
            "--log-every",
            "1000",
            "--gpu-contention-steps",
            "120:140",
        ],
        cwd=root,
        check=True,
    )
    summary = json.loads((output / "summary.json").read_text())
    agent = summary["agent"]
    assert agent["invalid_messages"] == 0 and agent["messages"]["bye"] == 1
    contended = {
        row["window"]
        for row in summary["kernel_windows"]["windows"]
        for group in row["groups"]
        if "sleep" in group["name"].lower() or "spin" in group["name"].lower()
    }
    temporal = [a for a in agent["recent_anomalies"] if a["type"] == "temporal"]
    assert temporal
    worst = Counter()
    for anomaly in temporal:
        worst[anomaly["window"]] += anomaly["excess_gpu_ns"]
    assert worst.most_common(1)[0][0] in contended
    # The anomaly made the agent ask the collector for a Perfetto window.
    assert any(t["reason"] == "anomaly" for t in agent["triggers_sent"])
    dumps = [
        json.loads(line)
        for path in output.glob("triggers-*.jsonl")
        for line in path.open()
    ]
    assert any(d["reason"] == "agent:anomaly" and d["events"] > 0 for d in dumps)


def test_auto_trigger_is_rate_limited(monkeypatch):
    from trainxray import agent as agent_module

    sent = []
    state = AgentState()
    state.send_trigger = lambda pid, reason: sent.append((pid, reason)) or True
    clock = [100.0]
    monkeypatch.setattr(agent_module.time, "monotonic", lambda: clock[0])
    assert state.maybe_trigger(1, "anomaly")
    assert not state.maybe_trigger(1, "anomaly")  # within the interval
    clock[0] += agent_module.TRIGGER_MIN_INTERVAL_S
    assert state.maybe_trigger(1, "anomaly") and state.maybe_trigger(2, "anomaly")
    for _ in range(5):
        clock[0] += agent_module.TRIGGER_MIN_INTERVAL_S
        state.maybe_trigger(1, "anomaly")
    assert sent.count((1, "anomaly")) == agent_module.TRIGGER_MAX_PER_PID
    state.send_trigger = lambda pid, reason: False  # collector gone
    clock[0] += agent_module.TRIGGER_MIN_INTERVAL_S
    assert not state.maybe_trigger(3, "anomaly") and state.auto_triggers[3] == 0


def test_temporal_anomaly_triggers_dump():
    state = AgentState()
    sent = []
    state.send_trigger = lambda pid, reason: sent.append((pid, reason)) or True
    rng = random.Random(0)
    for index in range(12):
        feed(
            state,
            1,
            index,
            {"gemm": 1e5 * (1.6 if index == 9 else 1 + rng.uniform(-0.01, 0.01))},
        )
    assert sent == [(1, "anomaly")]
    assert state.status()["triggers_sent"][0]["pid"] == 1


def test_trigger_request_forwarded_to_collector(tmp_path):
    ready = tmp_path / "ready.json"
    address = f"@trainxray-test-{random.getrandbits(32)}"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "trainxray",
            "agent",
            "--socket",
            address,
            "--ready-file",
            str(ready),
        ]
    )
    try:
        deadline = time.monotonic() + 15
        while not ready.exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        assert json.loads(ready.read_text())["socket"] == address
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as collector:
            collector.connect("\0" + address[1:])
            collector.sendall(
                (json.dumps({"kind": "hello", "pid": 77}) + "\n").encode()
            )
            time.sleep(0.3)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "trainxray",
                    "trigger",
                    "--socket",
                    address,
                    "--reason",
                    "probe",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout)["sent_to"] == [77]
            collector.settimeout(5)
            assert (
                collector.makefile("r").readline()
                == '{"kind":"trigger","reason":"probe"}\n'
            )
        missing = subprocess.run(
            [
                sys.executable,
                "-m",
                "trainxray",
                "trigger",
                "--socket",
                address,
                "--pid",
                "5",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert missing.returncode == 1  # no such collector
    finally:
        process.terminate()
        process.wait(timeout=10)
