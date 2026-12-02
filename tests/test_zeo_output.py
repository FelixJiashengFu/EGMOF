"""Zeo++ output parsing, and the unit of the ``sa`` descriptor.

The models were trained with ``sa`` as accessible surface area per volume (m^2/cm^3).
``get_all_descriptors`` used to store the per-cell area (``ASA_A^2``) instead, so descriptors
computed by this repository did not match the training data.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from egmof.descriptors.zeo_output import parse_sa_line, zeo_field

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "egmof" / "desc2mof" / "data"

# Summary line of a Zeo++ `network -ha -sa 1.2 1.2 N EDI.cif` run (format of the Zeo++ docs).
SA_LINE = (
    "@ EDI.sa Unitcell_volume: 307.484   Density: 1.62239   ASA_A^2: 60.7713 "
    "ASA_m^2/cm^3: 1976.4 ASA_m^2/g: 1218.21 NASA_A^2: 0 NASA_m^2/cm^3: 0 NASA_m^2/g: 0"
)


def _stats(name: str) -> dict[str, float]:
    with open(DATA / name, newline="") as f:
        header, values = list(csv.reader(f))[:2]
    return {k: float(v) for k, v in zip(header[1:], values[1:])}


def test_sa_is_per_volume_and_not_confused_with_nasa() -> None:
    parsed = parse_sa_line(SA_LINE)
    assert parsed == {"sa": "1976.4", "cv": "307.484", "density": "1.62239"}
    # Zeo++'s per-volume value is the per-cell area divided by the cell volume (1 A^-1 = 1e4 m^2/cm^3).
    assert float(parsed["sa"]) == pytest.approx(60.7713 / 307.484 * 1e4, rel=1e-4)
    assert zeo_field(SA_LINE, "NASA_m^2/cm^3") == "0"


def test_field_name_must_match_whole_word() -> None:
    # NASA before ASA: a plain substring search would return NASA's value.
    assert zeo_field("@ x.sa NASA_m^2/cm^3: 0 ASA_m^2/cm^3: 1976.4", "ASA_m^2/cm^3") == "1976.4"
    with pytest.raises(KeyError, match="ASA_m"):
        zeo_field("@ x.sa NASA_m^2/cm^3: 0", "ASA_m^2/cm^3")


def test_missing_field_raises_key_error() -> None:
    with pytest.raises(KeyError, match="ASA_m"):
        zeo_field("@ x.sa Unitcell_volume: 1.0", "ASA_m^2/cm^3")


def test_training_sa_is_intensive() -> None:
    """A per-cell area would spread like the cell volume; the training `sa` does not."""
    mean, std = _stats("mean_all.csv"), _stats("std_all.csv")
    cv_sa = std["sa"] / mean["sa"]
    cv_cell = std["cv"] / mean["cv"]
    assert cv_sa < 0.5 < cv_cell, (cv_sa, cv_cell)
    # Typical volumetric surface areas of porous frameworks are 10^3 m^2/cm^3.
    assert 500 < mean["sa"] < 3000


def test_real_zeo_files_give_per_volume_sa_in_training_range() -> None:
    """The .sa files shipped with the builder examples are real Zeo++ output."""
    files = sorted((ROOT / "src" / "egmof" / "builder" / "examples" / "cifs").glob("*.sa"))
    assert files
    mean, std = _stats("mean_all.csv"), _stats("std_all.csv")
    for path in files:
        line = next(ln for ln in path.read_text().splitlines() if "ASA_A^2:" in ln)
        parsed = parse_sa_line(line)
        sa, cell = float(parsed["sa"]), float(parsed["cv"])
        assert sa == pytest.approx(float(zeo_field(line, "ASA_A^2")) / cell * 1e4, rel=1e-3), path.name
        assert abs(sa - mean["sa"]) < 3 * std["sa"], (path.name, sa)
