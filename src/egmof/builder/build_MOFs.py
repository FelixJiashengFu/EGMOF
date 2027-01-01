"""
code mofified from 'https://github.com/parkjunkil/MOFFUSION/blob/main/utils/build_materials.py'
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import threading

import numpy as np
import pormake as pm

from egmof.builder import __builder_dir__

pm.log.disable_print()
pm.log.disable_file_print()

_BUILDING_BLOCK_NAME = re.compile(r"(?:Gen_|Custom_)?([NE])\d+")
_TOPO_LOAD_LOCK = threading.Lock()
_DEFAULT_MAX_WORKERS_CAP = 8


def _resolve_max_workers(max_workers: int | None) -> int:
    if max_workers is None:
        return min(os.cpu_count() or 1, _DEFAULT_MAX_WORKERS_CAP)
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    return int(max_workers)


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
    new_bb_db: pm.Database | None = None,
):
    if db is None:
        db = pm.Database()
    if new_bb_dir is None:
        new_bb_dir = f"{__builder_dir__}/new_bbs"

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

    with _TOPO_LOAD_LOCK:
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

    def get_bb(name: str):
        nonlocal new_bb_db
        if name.startswith(("Gen_", "Custom_")):
            if new_bb_db is None:
                new_bb_db = pm.Database(bb_dir=new_bb_dir)
            return new_bb_db.get_bb(f"{name}.xyz")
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
    max_workers: int | None = None,
):
    worker_count = _resolve_max_workers(max_workers)

    # Default save_dir
    if save_dir is None:
        save_dir = f"{__builder_dir__}/examples/cifs"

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

    save_dir_path = Path(save_dir).resolve()
    save_dir_path.mkdir(exist_ok=True, parents=True)

    # Read MOF names
    with candidate_path.open(encoding="utf-8") as f:
        mof_names = [line.strip() for line in f if line.strip()]

    print(f"Found {len(mof_names)} MOFs to generate")
    print(f"Output directory: {save_dir}")
    print("Start generation.")

    resolved_new_bb_dir = (
        Path(new_bb_dir) if new_bb_dir is not None else Path(__builder_dir__) / "new_bbs"
    )
    needs_new_bb_db = any(
        any(tok.startswith(("Gen_", "Custom_")) for tok in name.split("+")[1:])
        for name in mof_names
    )
    new_bb_db = pm.Database(bb_dir=resolved_new_bb_dir) if needs_new_bb_db else None

    def _build_one(name: str) -> tuple[bool, str]:
        try:
            mof = name_to_mof(
                name,
                db,
                new_bb_dir=resolved_new_bb_dir,
                new_bb_db=new_bb_db,
            )

            if isinstance(mof, str):
                return False, f"-> Skipped: {mof}"

            min_cell_length = np.min(mof.atoms.cell.cellpar()[:3])
            if min_cell_length < 4.5:
                return False, "-> Too small cell. Skip."

            max_cell_length = np.max(mof.atoms.cell.cellpar()[:3])
            if max_cell_length >= cutoff:
                return (
                    False,
                    f"-> Cell length {max_cell_length:.1f} >= cutoff ({cutoff}). Skip.",
                )

            cif_path = save_dir_path / f"{name}.cif"
            mof.write_cif(str(cif_path))
            return True, f"-> Saved: {cif_path.name}"

        except Exception as e:
            return False, f"-> Error: {e}"

    # Deduplicate unique MOF names to avoid concurrent writes to the same CIF path
    unique_names = list(dict.fromkeys(mof_names))
    if worker_count == 1 or len(unique_names) <= 1:
        results = {name: _build_one(name) for name in unique_names}
    else:
        with ThreadPoolExecutor(max_workers=min(worker_count, len(unique_names))) as pool:
            results = dict(zip(unique_names, pool.map(_build_one, unique_names), strict=True))

    success_count = 0
    for name in mof_names:
        ok, msg = results[name]
        print(f"Generating: {name} {msg}")
        if ok:
            success_count += 1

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
        help="Output directory for CIF files (default: examples/cifs)",
    )
    parser.add_argument(
        "-co",
        "--cutoff",
        type=float,
        default=1e9,
        help="Max cell length threshold (default: 1e9, save all)",
    )
    parser.add_argument(
        "-w",
        "--max-workers",
        type=int,
        default=None,
        help="Max parallel worker threads (default: bounded CPU count)",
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
        max_workers=args.max_workers,
    )
