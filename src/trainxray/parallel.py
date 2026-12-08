"""Parallel coordinates per rank (RFC P1 design 5), zero-code.

A post-import hook on ``torch.distributed.device_mesh`` records every
``DeviceMesh`` the script creates (FSDP2, tensor/sequence/expert parallel and
HSDP all build on it). At the first training step each rank writes
``parallel-PID.json``: its coordinate along every named mesh dimension,
e.g. ``{"dp": 0, "tp": 1}``, plus the dimension sizes. The diagnosis labels
ranks and culprits with these coordinates and groups ranks per dimension.
Frameworks that do not use DeviceMesh (Megatron's parallel_state, DeepSpeed)
are not read yet.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_coords: dict[str, int] = {}
_sizes: dict[str, int] = {}
_written = False


def _record_mesh(mesh: Any) -> None:
    """Read coordinates at creation: meshes are often temporaries."""
    names = getattr(mesh, "mesh_dim_names", None)
    if not names:
        return
    try:
        coordinate = mesh.get_coordinate()
        shape = tuple(mesh.mesh.shape)
    except Exception:
        return
    if coordinate is None:  # this rank is not part of the mesh
        return
    for name, value, size in zip(names, coordinate, shape):
        _coords.setdefault(str(name), int(value))
        _sizes.setdefault(str(name), int(size))


def patch_device_mesh(module: Any) -> None:
    cls = getattr(module, "DeviceMesh", None)
    if cls is None or getattr(cls, "_trainxray_tracked", False):
        return
    original = cls.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        try:
            _record_mesh(self)
        except Exception:
            pass

    cls.__init__ = __init__
    cls._trainxray_tracked = True


def coordinates() -> dict[str, Any]:
    return {"coords": dict(_coords), "sizes": dict(_sizes)}


def write_coordinates() -> None:
    """Called once from the first auto/manual training step."""
    global _written
    if _written:
        return
    _written = True
    directory = os.environ.get("TRAINXRAY_DIR")
    if not directory:
        return
    info = coordinates()
    if not info["coords"]:
        return
    info["rank"] = os.environ.get("RANK")
    (Path(directory) / f"parallel-{os.getpid()}.json").write_text(
        json.dumps(info) + "\n"
    )


def install() -> None:
    from trainxray.autosteps import after_import

    after_import("torch.distributed.device_mesh", patch_device_mesh)


def read_coordinates(capture_dir: Path) -> dict[int, dict[str, int]]:
    result = {}
    for path in capture_dir.glob("parallel-*.json"):
        try:
            result[int(path.stem.split("-", 1)[1])] = json.loads(path.read_text())[
                "coords"
            ]
        except (ValueError, KeyError, OSError):
            continue
    return result
