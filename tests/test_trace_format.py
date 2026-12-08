"""Chrome source references preserve complete event metadata without repetition."""

import copy
import json

from trainxray.trace_format import (
    compact_operator_references,
    expand_operator_references,
)


def capture():
    op = {
        "pid": 42,
        "id": 7,
        "name": "aten::mm",
        "module_path": "model.proj",
        "module_type": "Linear",
        "execution": "eager",
        "phase": "forward",
        "stack": ["forward · model.py:42 " + "source " * 1000],
        "input_tensors": [{"shape": [8, 16], "dtype": "float16"}],
        "output_tensors": [{"shape": [8, 32], "dtype": "float16"}],
    }
    cpu = {
        "cat": "operator",
        "args": {**op, "clock_domain": "CUPTI", "clock_uncertainty_ns": 5},
    }
    kernel = {
        "cat": "kernel",
        "args": {
            "pid": 42,
            "correlation": 99,
            "operator": op,
            "stack": op["stack"],
            "input_tensors": op["input_tensors"],
            "output_tensors": op["output_tensors"],
            "native_field": {"unmodified": True},
        },
    }
    return [cpu, kernel]


def test_lossless_roundtrip_and_shared_expansion():
    events = capture()
    graph = copy.deepcopy(events[1])
    graph["cat"] = "runtime"
    graph["args"]["operator"]["captured_in_cuda_graph"] = True
    graph["args"]["captured_operator"] = graph["args"]["operator"]
    events.extend([graph, copy.deepcopy(events[1])])
    events[1]["args"]["stack"] = ["independent native stack"]
    events[3]["args"].pop("output_tensors")
    expected = copy.deepcopy(events)
    compact_operator_references(events)
    assert events[0] == expected[0]
    assert events[1]["args"]["operator_ref"] == "42:7"
    assert events[1]["args"]["stack"] == ["independent native stack"]
    assert "captured_operator" not in events[2]["args"]
    assert "stack" not in events[3]["args"]
    # The on-disk Chrome representation is sufficient to restore all information.
    events = json.loads(json.dumps(events))
    expand_operator_references(events)
    assert events == expected
    assert events[1]["args"]["operator"] is events[3]["args"]["operator"]
    assert events[2]["args"]["captured_operator"] is events[2]["args"]["operator"]


def test_unresolved_ambiguous_and_custom_sources_stay_literal():
    events = capture()
    events[1]["args"]["pid"] = 99
    expected = copy.deepcopy(events)
    compact_operator_references(events)
    assert events == expected  # An identical ID from another PID is not a source.
    events = capture()
    events.insert(0, copy.deepcopy(events[0]))
    expected = copy.deepcopy(events)
    compact_operator_references(events)
    assert events == expected
    events = capture()
    events[1]["args"]["operator"]["custom"] = "independent source field"
    expected = copy.deepcopy(events)
    compact_operator_references(events)
    assert events == expected
    unknown = [
        {
            "cat": "driver",
            "args": {
                "pid": 42,
                "operator": {"id": 99},
                "operator_ref": "42:99",
                "operator_ref_aliases": ["stack"],
            },
        }
    ]
    expected = copy.deepcopy(unknown)
    expand_operator_references(unknown)
    assert unknown == expected
    orphan = capture()[1:]
    expected = copy.deepcopy(orphan)
    compact_operator_references(orphan)
    assert orphan == expected


def test_repeated_sources_reduce_raw_trace_by_over_ninety_percent():
    events = capture()
    events.extend(copy.deepcopy(events[1]) for _ in range(999))
    original = json.dumps(events)
    compact_operator_references(events)
    assert len(json.dumps(events)) < len(original) * 0.1
    expand_operator_references(events)
    assert events == json.loads(original)
