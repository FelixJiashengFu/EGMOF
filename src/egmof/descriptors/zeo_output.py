"""Parsing helpers for Zeo++ output files.

Kept free of heavy imports (molSimplify, pymatgen) so that they can be unit-tested.
"""

from __future__ import annotations

import re


def zeo_field(line: str, key: str) -> str:
    """Return the value that follows ``key:`` on one line of Zeo++ output.

    ``key`` must match a whole field name, so ``ASA_m^2/cm^3`` does not match inside
    ``NASA_m^2/cm^3`` (the non-accessible surface area printed later on the same line).

    Args:
        line: One line of a Zeo++ ``.sa`` or ``.vol`` file, for example
            ``@ EDI.sa Unitcell_volume: 307.484 Density: 1.62239 ASA_A^2: 60.7713 ...``.
        key: Field name without the trailing colon, e.g. ``"ASA_m^2/cm^3"``.

    Returns:
        The value as printed by Zeo++ (a string; the caller converts it).

    Raises:
        KeyError: If the field is not on the line.
    """
    match = re.search(rf"(?<![A-Za-z_]){re.escape(key)}:\s*(\S+)", line)
    if match is None:
        raise KeyError(f"{key!r} not found in Zeo++ line: {line.strip()!r}")
    return match.group(1)


def parse_sa_line(line: str) -> dict[str, str]:
    """Extract ``sa``, ``cv`` and ``density`` from the summary line of a ``.sa`` file.

    ``sa`` is the accessible surface area **per volume** (``ASA_m^2/cm^3``). That is the
    unit of the training data: ``desc2mof/data/mean_all.csv`` has ``sa`` = 1769 +- 783,
    an intensive quantity, whereas the per-cell ``ASA_A^2`` grows with the cell volume.
    The paper's Fig. 7a labels the same axis "SA [m^2/cm^3]".
    """
    return {
        "sa": zeo_field(line, "ASA_m^2/cm^3"),
        "cv": zeo_field(line, "Unitcell_volume"),
        "density": zeo_field(line, "Density"),
    }
