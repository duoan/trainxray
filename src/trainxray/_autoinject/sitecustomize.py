"""Injected by ``trainxray capture --auto-steps`` via PYTHONPATH.

Installs zero-code step detection, then runs any ``sitecustomize`` this file
shadows. Must never raise: a failure here would break the training script.
"""

import os
import sys


def _chain_shadowed_sitecustomize() -> None:
    import importlib.machinery
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["_trainxray_shadowed_sitecustomize"] = module
    spec.loader.exec_module(module)


try:
    from trainxray.autosteps import install_on_torch_import

    install_on_torch_import()
except Exception as exc:  # noqa: BLE001
    print(f"trainxray: auto-steps unavailable: {exc!r}", file=sys.stderr)

try:
    _chain_shadowed_sitecustomize()
except Exception as exc:  # noqa: BLE001
    print(f"trainxray: shadowed sitecustomize failed: {exc!r}", file=sys.stderr)
