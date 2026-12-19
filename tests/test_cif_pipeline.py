from __future__ import annotations

import csv
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit", reason="egmof.builder needs RDKit")
pytest.importorskip("pormake", reason="egmof.builder needs pormake")

import pormake as pm

from egmof.builder import build_MOFs, make_bbs, selfies2bb
from egmof.egmof import EGMOF


def _make_stub_egmof(df: pd.DataFrame) -> EGMOF:
    """Create an EGMOF instance without loading pretrained checkpoints."""
    inst = EGMOF.__new__(EGMOF)
    inst._generate = lambda **_kwargs: df.copy()
    return inst


def _make_fake_mof(cell_len: float = 12.0) -> SimpleNamespace:
    def _write_cif(path: str) -> None:
        Path(path).write_text(f"data_mock\n_cell_length_a {cell_len}\n", encoding="utf-8")

    return SimpleNamespace(
        atoms=SimpleNamespace(
            cell=SimpleNamespace(cellpar=lambda: np.array([cell_len, cell_len, cell_len, 90, 90, 90]))
        ),
        write_cif=_write_cif,
    )


def test_generate_deduplicates_selfies_from_csv_and_reuses_new_bb_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "egmof"
        / "builder"
        / "examples"
        / "SELFIES4CustomBB.csv"
    )
    with csv_path.open(encoding="utf-8") as f:
        selfies_rows = [row["SELFIES"] for row in csv.DictReader(f)]

    assert len(selfies_rows) == 100
    unique_expected = list(dict.fromkeys(selfies_rows))
    assert len(unique_expected) == 97  # 3 exact duplicate pairs in fixture

    # Include an edge SELFIES (2 [Lr]), a bad SELFIES (1 [Lr]), and special filter cases
    edge_selfies = "[Lr][C][Lr]"
    bad_selfies = "[C][Lr]"
    filenames = [f"pcu+{s}+E0" for s in selfies_rows]
    filenames.extend(
        [
            f"pcu+N1+{edge_selfies}",
            f"pcu+N2+{edge_selfies}",  # duplicate edge SELFIES
            f"pcu+N1+{bad_selfies}",  # invalid (<2 [Lr])
            "pcu+N1+E1",  # COF skip
            "pcu+N1+E2",  # Many Atoms skip
            "pcu+N1+E3",  # too small cell (< 4.5)
        ]
    )

    df_in = pd.DataFrame(
        {
            "filename": filenames,
            "wmse": np.linspace(0.01, 0.4, len(filenames)),
            "pred_value": np.linspace(1.0, 10.0, len(filenames)),
        }
    )

    decode_calls: list[tuple[str, str, int | None]] = []
    decode_lock = threading.Lock()

    def fake_decode(
        selfies_str: str,
        run_dir: str,
        out_xyz_name: str,
        omp_num_threads: int | None = None,
        **_kwargs,
    ) -> dict[str, str]:
        with decode_lock:
            decode_calls.append((selfies_str, out_xyz_name, omp_num_threads))
        out_path = Path(run_dir) / out_xyz_name
        out_path.write_text("1\n\nC 0 0 0\n", encoding="utf-8")
        return {"out": str(out_path)}

    monkeypatch.setattr(make_bbs, "find_xtb_bin", lambda: "/dummy/xtb")
    monkeypatch.setattr(make_bbs, "decode_selfies_to_xyz_opt", fake_decode)

    db_init_bb_dirs: list[Path | None] = []
    real_database = pm.Database

    class TrackingDatabase(real_database):
        def __init__(self, topo_dir=None, bb_dir=None):
            db_init_bb_dirs.append(Path(bb_dir) if bb_dir is not None else None)
            super().__init__(topo_dir=topo_dir, bb_dir=bb_dir)

    monkeypatch.setattr(pm, "Database", TrackingDatabase)

    seen_new_bb_dbs: list[object] = []

    def fake_name_to_mof(mof_name: str, db=None, new_bb_dir=None, new_bb_db=None, **_kwargs):
        seen_new_bb_dbs.append(new_bb_db)
        if mof_name == "pcu+N1+E1":
            return "COF"
        if mof_name == "pcu+N1+E2":
            return "Many Atoms"
        if mof_name == "pcu+N1+E3":
            return _make_fake_mof(cell_len=4.0)
        return _make_fake_mof(cell_len=12.0)

    monkeypatch.setattr(build_MOFs, "name_to_mof", fake_name_to_mof)

    cif_dir = tmp_path / "cifs"
    new_bb_dir = tmp_path / "new_bbs"
    egmof = _make_stub_egmof(df_in)

    result_df = egmof.generate(
        build_cif=True,
        cif_dir=cif_dir,
        new_bb_dir=new_bb_dir,
        max_workers=4,
    )

    # Exact DataFrame columns and row order preserved
    assert list(result_df.columns) == ["filename", "wmse", "pred_value", "cif"]
    assert result_df["filename"].tolist() == filenames

    # Each unique valid SELFIES decoded exactly once (97 from CSV + 1 edge = 98)
    decoded_selfies = [s for s, _, _ in decode_calls]
    assert len(decoded_selfies) == 98
    assert len(set(decoded_selfies)) == 98
    # OMP_NUM_THREADS=1 set for multi-worker xTB
    assert all(omp == 1 for _, _, omp in decode_calls)

    # Edge SELFIES allocated next Gen_E* sequentially after CSV edges and shared by both rows
    expected_edge_num = sum(1 for s in unique_expected if s.count("[Lr]") == 2) + 1
    assert result_df.iloc[100]["cif"] == f"pcu+N1+Gen_E{expected_edge_num}.cif"
    assert result_df.iloc[101]["cif"] == f"pcu+N2+Gen_E{expected_edge_num}.cif"
    # Invalid SELFIES, COF, Many Atoms, and small cell all yield None
    assert result_df.iloc[102]["cif"] is None
    assert result_df.iloc[103]["cif"] is None
    assert result_df.iloc[104]["cif"] is None
    assert result_df.iloc[105]["cif"] is None

    # pm.Database(bb_dir=new_bb_dir) instantiated exactly once for the whole batch
    custom_db_inits = [d for d in db_init_bb_dirs if d == new_bb_dir]
    assert len(custom_db_inits) == 1
    assert all(d is not None for d in seen_new_bb_dbs)
    assert len({id(d) for d in seen_new_bb_dbs}) == 1


def test_decode_selfies_parallel_xtb_scratch_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "shared_new_bbs"
    run_dir.mkdir()

    active_cwds: set[Path] = set()
    observed_envs: list[dict[str, str] | None] = []
    lock = threading.Lock()

    def fake_run(cmd, *, cwd, env=None, **_kwargs):
        cwd_path = Path(cwd).resolve()
        assert cwd_path != run_dir.resolve()
        with lock:
            assert cwd_path not in active_cwds, f"Concurrent cwd collision: {cwd_path}"
            active_cwds.add(cwd_path)
            observed_envs.append(env)
        try:
            # Create typical xTB scratch files in cwd
            seed_file = cwd_path / cmd[1]
            assert seed_file.is_file()
            time.sleep(0.02)
            shutil.copyfile(seed_file, cwd_path / "xtbopt.xyz")
            for scratch in ("xtb.out", "charges", "wbo", "xtbopt.log", "xtbrestart", ".xtboptok"):
                (cwd_path / scratch).write_text("scratch\n", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="normal termination of xtb\n")
        finally:
            with lock:
                active_cwds.remove(cwd_path)

    monkeypatch.setattr(selfies2bb.shutil, "which", lambda _bin: "/dummy/xtb")
    monkeypatch.setattr(selfies2bb.subprocess, "run", fake_run)

    jobs = [
        ("[Lr][C][Lr]", f"Gen_E{i}.xyz")
        for i in range(1, 9)
    ]

    def _worker(job: tuple[str, str]) -> dict[str, object]:
        s, out_name = job
        return selfies2bb.decode_selfies_to_xyz_opt(
            s,
            run_dir=str(run_dir),
            out_xyz_name=out_name,
            engine="xtb",
            xtb_bin="xtb",
            omp_num_threads=1,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, jobs))

    assert len(results) == 8
    assert all(env is not None and env.get("OMP_NUM_THREADS") == "1" for env in observed_envs)

    # Only the 8 final Gen_E*.xyz files should exist in run_dir; zero scratch files
    actual_files = sorted(p.name for p in run_dir.iterdir())
    expected_files = sorted(out_name for _, out_name in jobs)
    assert actual_files == expected_files
    for name in expected_files:
        content = (run_dir / name).read_text(encoding="utf-8")
        assert "X " in content


def test_decode_selfies_xtb_failure_leaves_no_partial_or_scratch_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "fail_dir"
    run_dir.mkdir()

    def fake_run_fail(cmd, *, cwd, **_kwargs):
        (Path(cwd) / "xtb.out").write_text("boom\n", encoding="utf-8")
        return SimpleNamespace(returncode=1, stdout="xTB error: convergence failed\n")

    monkeypatch.setattr(selfies2bb.shutil, "which", lambda _bin: "/dummy/xtb")
    monkeypatch.setattr(selfies2bb.subprocess, "run", fake_run_fail)

    with pytest.raises(RuntimeError, match="xTB optimization failed"):
        selfies2bb.decode_selfies_to_xyz_opt(
            "[Lr][C][Lr]",
            run_dir=str(run_dir),
            out_xyz_name="Gen_E1.xyz",
            engine="xtb",
            xtb_bin="xtb",
        )

    assert list(run_dir.iterdir()) == []


def test_make_bb_o1_counter_allocation_and_k2000_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pre-populate 2,000 Gen_E*.xyz files in new_bb_dir
    for i in range(1, 2001):
        (tmp_path / f"Gen_E{i}.xyz").touch()

    def fake_decode(selfies_str: str, run_dir: str, out_xyz_name: str, **_kwargs) -> dict[str, str]:
        return {"out": str(Path(run_dir) / out_xyz_name)}

    monkeypatch.setattr(make_bbs, "decode_selfies_to_xyz_opt", fake_decode)

    # Scan once with get_counters, then allocate 2,000 sequential names in O(1)
    t0 = time.perf_counter()
    e_counter, n_counter = make_bbs.get_counters(str(tmp_path))
    assert (e_counter, n_counter) == (2000, 0)

    get_counters_calls = 0
    real_get_counters = make_bbs.get_counters

    def guarded_get_counters(run_dir: str) -> tuple[int, int]:
        nonlocal get_counters_calls
        get_counters_calls += 1
        return real_get_counters(run_dir)

    monkeypatch.setattr(make_bbs, "get_counters", guarded_get_counters)

    counters = {"E": e_counter, "N": n_counter}
    allocated: list[str] = []
    for _ in range(2000):
        ok, bb_name = make_bbs.make_bb(
            "[Lr][C][Lr]",
            str(tmp_path),
            engine="mmff",
            counters=counters,
        )
        assert ok
        allocated.append(bb_name)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert get_counters_calls == 0
    assert allocated[0] == "Gen_E2001"
    assert allocated[-1] == "Gen_E4000"
    assert elapsed_ms < 300.0, f"O(1) counter allocation at K=2000 took {elapsed_ms:.2f} ms"


def test_build_materials_reuses_new_bb_db_and_parallel_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new_bb_dir = tmp_path / "new_bbs"
    new_bb_dir.mkdir()
    save_dir = tmp_path / "cifs"
    cand_file = tmp_path / "candidates.txt"
    cand_file.write_text(
        "pcu+N1+Gen_E1\n"
        "pcu+N2+Gen_E1\n"
        "pcu+N1+Gen_E1\n"
        "pcu+N1+Custom_E2\n"
        "pcu+N1+Gen_E3\n"
        "pcu+N1+Gen_E4\n",
        encoding="utf-8",
    )

    db_init_bb_dirs: list[Path | None] = []
    real_database = pm.Database

    class TrackingDatabase(real_database):
        def __init__(self, topo_dir=None, bb_dir=None):
            db_init_bb_dirs.append(Path(bb_dir) if bb_dir is not None else None)
            super().__init__(topo_dir=topo_dir, bb_dir=bb_dir)

    monkeypatch.setattr(build_MOFs.pm, "Database", TrackingDatabase)

    seen_new_bb_dbs: list[object] = []
    called_names: list[str] = []
    lock = threading.Lock()

    def fake_name_to_mof(mof_name: str, db=None, new_bb_dir=None, new_bb_db=None, **_kwargs):
        with lock:
            seen_new_bb_dbs.append(new_bb_db)
            called_names.append(mof_name)
        if mof_name.endswith("Gen_E3"):
            return "COF"
        if mof_name.endswith("Gen_E4"):
            return _make_fake_mof(cell_len=3.5)
        return _make_fake_mof(cell_len=10.0)

    monkeypatch.setattr(build_MOFs, "name_to_mof", fake_name_to_mof)

    build_MOFs.build_materials(
        candidate_file=cand_file,
        save_dir=save_dir,
        new_bb_dir=new_bb_dir,
        max_workers=4,
    )

    # pm.Database(bb_dir=new_bb_dir) initialized once for the whole batch
    custom_db_inits = [d for d in db_init_bb_dirs if d == new_bb_dir]
    assert len(custom_db_inits) == 1
    assert len({id(d) for d in seen_new_bb_dbs}) == 1
    assert seen_new_bb_dbs[0] is not None

    # Duplicate MOF built once (no concurrent write race), all 3 valid CIFs written
    assert sorted(p.name for p in save_dir.iterdir()) == [
        "pcu+N1+Custom_E2.cif",
        "pcu+N1+Gen_E1.cif",
        "pcu+N2+Gen_E1.cif",
    ]
    assert len(called_names) == 5  # 5 unique MOF names from 6 lines


def test_generate_parallel_workers_speedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unique_tokens = [f"[Lr]{'[C]' * i}[Lr]" for i in range(1, 9)]
    df_in = pd.DataFrame(
        {
            "filename": [f"pcu+N1+{tok}" for tok in unique_tokens],
            "wmse": [0.1] * len(unique_tokens),
            "pred_value": [5.0] * len(unique_tokens),
        }
    )

    def slow_decode(selfies_str: str, run_dir: str, out_xyz_name: str, **_kwargs) -> dict[str, str]:
        time.sleep(0.05)
        out_path = Path(run_dir) / out_xyz_name
        out_path.write_text("1\n\nC 0 0 0\n", encoding="utf-8")
        return {"out": str(out_path)}

    monkeypatch.setattr(make_bbs, "find_xtb_bin", lambda: "/dummy/xtb")
    monkeypatch.setattr(make_bbs, "decode_selfies_to_xyz_opt", slow_decode)
    monkeypatch.setattr(
        build_MOFs,
        "name_to_mof",
        lambda mof_name, **_kwargs: _make_fake_mof(cell_len=12.0),
    )

    egmof = _make_stub_egmof(df_in)

    t0 = time.perf_counter()
    df_serial = egmof.generate(
        build_cif=True,
        cif_dir=tmp_path / "cifs_serial",
        new_bb_dir=tmp_path / "bbs_serial",
        max_workers=1,
    )
    serial_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    df_parallel = egmof.generate(
        build_cif=True,
        cif_dir=tmp_path / "cifs_parallel",
        new_bb_dir=tmp_path / "bbs_parallel",
        max_workers=4,
    )
    parallel_time = time.perf_counter() - t1

    assert df_serial["cif"].tolist() == df_parallel["cif"].tolist()
    assert parallel_time < serial_time * 0.5, (
        f"Expected >2x speedup with 4 workers: serial={serial_time:.3f}s, parallel={parallel_time:.3f}s"
    )
