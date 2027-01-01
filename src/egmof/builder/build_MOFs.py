"""
code mofified from 'https://github.com/parkjunkil/MOFFUSION/blob/main/utils/build_materials.py'
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pormake as pm

from egmof.builder import __builder_dir__
from egmof.paths import get_bundled_new_bbs_dir

pm.log.disable_print()
pm.log.disable_file_print()

_BUILDING_BLOCK_NAME = re.compile(r"(?:Gen_|Custom_)?([NE])\d+")


def count_normal_atoms(bb):
    if bb is None:
        return 0
    return sum(symbol != "X" for symbol in bb.atoms.get_chemical_symbols())


def calculate_n_atoms_of_mof(_topology, _node_bbs, _edge_bbs):
    nt_counts = {}
    for nt in _topology.unique_node_types:
        n_nt = np.sum(_topology.node_types == nt)
        nt_counts[nt] = n_nt

    et_counts = {}
    for et in _topology.unique_edge_types:
        n_et = np.sum(np.all(_topology.edge_types == et[np.newaxis, :], axis=1))
        et_counts[tuple(et)] = n_et

    counts = 0
    for nt, bb in zip(_topology.unique_node_types, _node_bbs, strict=True):
        counts += nt_counts[nt] * count_normal_atoms(bb)

    for et, bb in _edge_bbs.items():
        counts += et_counts[et] * count_normal_atoms(bb)

    return counts


# Builder function
def name_to_mof(
    _mof_name: str,
    db: pm.Database | None = None,
    new_bb_dir: str | Path | None = None,
    max_atoms: int = 5000,
):
    if db is None:
        db = pm.Database()

    bundled_bb_dir = get_bundled_new_bbs_dir()
    overlay_bb_dir = Path(new_bb_dir) if new_bb_dir is not None else None
    if overlay_bb_dir is not None and overlay_bb_dir.resolve() == bundled_bb_dir.resolve():
        overlay_bb_dir = None

    _topo_name, *bb_names = _mof_name.split("+")
    if not _topo_name or _topo_name in {".", ".."} or any(
        separator in _topo_name for separator in ("/", "\\")
    ):
        raise ValueError(f"Invalid topology name: {_topo_name!r}")

    _node_bb_names = []
    _edge_bb_names = []
    for bb in bb_names:
        match = _BUILDING_BLOCK_NAME.fullmatch(bb)
        if match is None:
            raise ValueError(f"Invalid building block name: {bb!r}")
        if match[1] == "N":
            _node_bb_names.append(bb)
        else:
            _edge_bb_names.append(bb)

    _topology = db.get_topo(_topo_name)
    expected_nodes = len(_topology.unique_node_types)
    if len(_node_bb_names) != expected_nodes:
        raise ValueError(
            f"Topology {_topo_name!r} needs {expected_nodes} node blocks, "
            f"received {len(_node_bb_names)}"
        )
    expected_edges = len(_topology.unique_edge_types)
    if len(_edge_bb_names) > expected_edges:
        raise ValueError(
            f"Topology {_topo_name!r} supports {expected_edges} edge blocks, "
            f"received {len(_edge_bb_names)}"
        )
    overlay_bb_db = None
    bundled_bb_db = None

    def get_bb(name: str):
        nonlocal overlay_bb_db, bundled_bb_db
        if name.startswith(("Gen_", "Custom_")):
            filename = f"{name}.xyz"
            if overlay_bb_dir is not None and (overlay_bb_dir / filename).is_file():
                if overlay_bb_db is None:
                    overlay_bb_db = pm.Database(bb_dir=overlay_bb_dir)
                return overlay_bb_db.get_bb(filename)
            if bundled_bb_db is None:
                bundled_bb_db = pm.Database(bb_dir=bundled_bb_dir)
            return bundled_bb_db.get_bb(filename)
        return db.get_bb(f"{name}.xyz")

    _node_bbs = [get_bb(n) for n in _node_bb_names]

    _edge_bbs = {
        tuple(et): None if n == "E0" else get_bb(n)
        for et, n in zip(_topology.unique_edge_types, _edge_bb_names)
    }

    # Check # of atoms of target MOF.
    n_atoms = calculate_n_atoms_of_mof(_topology, _node_bbs, _edge_bbs)
    if n_atoms > max_atoms:
        return "Many Atoms"

    # Check COF.
    has_metal = False
    for _bb in _node_bbs + list(_edge_bbs.values()):
        if _bb is None:
            continue
        if _bb.has_metal:
            has_metal = True
    if not has_metal:
        return "COF"

    _builder = pm.Builder()
    node_bbs_by_type = dict(zip(_topology.unique_node_types, _node_bbs, strict=True))
    _mof = _builder.build_by_type(_topology, node_bbs_by_type, _edge_bbs)

    return _mof


def build_materials(
    candidate_file: str | Path,
    bb_dir: str | Path | None = None,
    topo_dir: str | Path | None = None,
    save_dir: str | Path | None = None,
    cutoff: float = 1e9,
    new_bb_dir: str | Path | None = None,
):
    # Default save_dir
    if save_dir is None:
        save_dir = Path.cwd() / "cifs"

    # Basic settings for accessing database of pormake
    if isinstance(bb_dir, str):
        bb_dir = Path(bb_dir)
    if isinstance(topo_dir, str):
        topo_dir = Path(topo_dir)

    db = pm.Database(bb_dir=bb_dir, topo_dir=topo_dir)

    # Directory validation
    candidate_path = Path(candidate_file).resolve()
    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate file does not exist: {candidate_path}")

    Path(save_dir).resolve().mkdir(exist_ok=True, parents=True)

    # Read MOF names
    with candidate_path.open(encoding="utf-8") as f:
        mof_names = [line.strip() for line in f if line.strip()]

    print(f"Found {len(mof_names)} MOFs to generate")
    print(f"Output directory: {save_dir}")
    print("Start generation.")

    # Generate all MOFs
    success_count = 0
    for name in mof_names:
        print(f"Generating: {name}", end=" ")

        try:
            mof = name_to_mof(name, db, new_bb_dir=new_bb_dir)

            if isinstance(mof, str):
                print(f"-> Skipped: {mof}")
                continue

            min_cell_length = np.min(mof.atoms.cell.cellpar()[:3])
            if min_cell_length < 4.5:
                print("-> Too small cell. Skip.")
                continue

            max_cell_length = np.max(mof.atoms.cell.cellpar()[:3])
            if max_cell_length >= cutoff:
                print(
                    f"-> Cell length {max_cell_length:.1f} >= cutoff ({cutoff}). Skip."
                )
                continue

            cif_path = Path(save_dir) / f"{name}.cif"
            mof.write_cif(str(cif_path))
            print(f"-> Saved: {cif_path.name}")
            success_count += 1

        except Exception as e:
            print(f"-> Error: {e}")

    print(f"\nEnd generation. Success: {success_count}/{len(mof_names)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="build_MOFs")
    parser.add_argument(
        "candidates",
        nargs="?",
        default=None,
        help="Path to candidate file (one MOF name per line)",
    )
    parser.add_argument("-b", "--bb-dir", "--building-block-dir", default=None)
    parser.add_argument("--new-bb-dir", help="Directory for Gen_ and Custom_ building blocks")
    parser.add_argument("-t", "--topo-dir", "--topology-dir", default=None)
    parser.add_argument(
        "-s",
        "--save-dir",
        type=str,
        default=None,
        help="Output directory for CIF files (default: ./cifs)",
    )
    parser.add_argument(
        "-co",
        "--cutoff",
        type=float,
        default=1e9,
        help="Max cell length threshold (default: 1e9, save all)",
    )

    args = parser.parse_args()

    if args.candidates is None:
        # Default: use generated_cif_list.txt
        args.candidates = f"{__builder_dir__}/examples/generated_cif_list.txt"

    build_materials(
        candidate_file=args.candidates,
        bb_dir=args.bb_dir,
        topo_dir=args.topo_dir,
        save_dir=args.save_dir,
        cutoff=args.cutoff,
        new_bb_dir=args.new_bb_dir,
    )
