"""Shared pytest setup.

* puts ``src/`` on ``sys.path`` so the tests run without ``pip install -e .``;
* stubs ``egmof.descriptors.get_all_descriptors`` when it cannot be imported (it needs
  molSimplify and pymatgen, which are only required for computing descriptors from CIF
  files, not for the models). Tests that need the real module skip themselves then.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import egmof.descriptors.get_all_descriptors  # noqa: F401
except ImportError:
    _stub = types.ModuleType("egmof.descriptors.get_all_descriptors")
    _stub.get_all_descriptors = None
    sys.modules["egmof.descriptors.get_all_descriptors"] = _stub
