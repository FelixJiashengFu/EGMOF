"""Shared pytest setup.

* puts ``src/`` on ``sys.path`` so the tests run without ``pip install -e .``;
* stubs ``egmof.descriptors.get_all_descriptors`` (it needs molSimplify and Zeo++, which
  are only required for computing descriptors from CIF files, not for the models).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if "egmof.descriptors.get_all_descriptors" not in sys.modules:
    _stub = types.ModuleType("egmof.descriptors.get_all_descriptors")
    _stub.get_all_descriptors = None
    sys.modules["egmof.descriptors.get_all_descriptors"] = _stub
