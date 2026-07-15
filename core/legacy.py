from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


_CORE_DIR = Path(__file__).resolve().parent
_REDISTRICTING_PATH = _CORE_DIR / "_legacy_redistricting_runtime.py"


def _load_module(module_name: str, path: Path) -> ModuleType:
    if module_name in sys.modules:
        return sys.modules[module_name]

    if not path.exists():
        raise FileNotFoundError(f"Legacy implementation not found: {path}")

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

def load_redistricting_module() -> ModuleType:
    return _load_module("districtingGA._legacy_redistricting_runtime", _REDISTRICTING_PATH)
