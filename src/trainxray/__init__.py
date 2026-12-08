"""trainxray: Full-stack training X-ray for PyTorch & CUDA."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

ENV_DIR = "TRAINXRAY_DIR"
ENV_LAYERS = "TRAINXRAY_LAYERS"
ENV_OPERATORS = "TRAINXRAY_OPERATORS"
ENV_PROVENANCE = "TRAINXRAY_PROVENANCE"
ENV_MODE = "TRAINXRAY_MODE"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LiveProfilePublisher": ("trainxray.tracking", "LiveProfilePublisher"),
    "OperatorCapture": ("trainxray.operators", "OperatorCapture"),
    "ProfileMetricsOptions": ("trainxray.tracking", "ProfileMetricsOptions"),
    "TrainingTimeline": ("trainxray.semantics", "TrainingTimeline"),
    "capture": ("trainxray.cupti", "capture"),
    "compile_with_provenance": ("trainxray.compiler", "compile_with_provenance"),
    "export_capture": ("trainxray.cupti_report", "export_capture"),
    "publish_benchmark": ("trainxray.tracking", "publish_benchmark"),
    "publish_cupti_capture": ("trainxray.tracking", "publish_cupti_capture"),
    "publish_profile_dir": ("trainxray.tracking", "publish_profile_dir"),
    "training_profiler": ("trainxray.pytorch", "training_profiler"),
}

__all__ = [
    "ENV_DIR",
    "ENV_LAYERS",
    "ENV_MODE",
    "ENV_OPERATORS",
    "ENV_PROVENANCE",
    "LiveProfilePublisher",
    "OperatorCapture",
    "ProfileMetricsOptions",
    "TrainingTimeline",
    "__version__",
    "capture",
    "compile_with_provenance",
    "export_capture",
    "publish_benchmark",
    "publish_cupti_capture",
    "publish_profile_dir",
    "training_profiler",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
