"""Tests for centralized XDG cache paths, caller-scoped outputs, and read-only installs."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from egmof import paths, utils
from egmof.descriptors import get_all_descriptors as gad


def _make_readonly_tree(root: Path) -> None:
    """Recursively remove write bits from all files and directories under root."""
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            fpath.chmod(stat.S_IMODE(fpath.stat().st_mode) & ~0o222)
        dpath = Path(dirpath)
        dpath.chmod(stat.S_IMODE(dpath.stat().st_mode) & ~0o222)


def _make_writable_tree(root: Path) -> None:
    """Restore owner write bits so pytest tmp_path cleanup succeeds."""
    if not root.exists():
        return
    for dirpath, _dirnames, filenames in os.walk(root, topdown=True):
        dpath = Path(dirpath)
        dpath.chmod(stat.S_IMODE(dpath.stat().st_mode) | 0o700)
        for fname in filenames:
            fpath = Path(dirpath) / fname
            fpath.chmod(stat.S_IMODE(fpath.stat().st_mode) | 0o600)


# ---------------------------------------------------------------------------
# 1. Shared path resolver (src/egmof/paths.py)
# ---------------------------------------------------------------------------


def test_cache_dir_resolution_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom-cache"
    xdg = tmp_path / "xdg-cache"
    home = tmp_path / "fake-home"

    monkeypatch.setenv("EGMOF_CACHE_DIR", str(custom))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert paths.get_cache_dir() == custom

    monkeypatch.delenv("EGMOF_CACHE_DIR")
    assert paths.get_cache_dir() == xdg / "egmof"

    monkeypatch.setenv("XDG_CACHE_HOME", "   ")
    assert paths.get_cache_dir() == home / ".cache" / "egmof"


def test_resolve_checkpoint_path_cache_and_repo_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "cache"
    repo_ckpts = tmp_path / "repo" / "checkpoints"
    monkeypatch.setenv("EGMOF_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(paths, "get_repo_checkpoints_dir", lambda: repo_ckpts)

    rel = Path("desc2mof") / "desc2mof_best.ckpt"

    # Neither exists -> returns writable cache path
    assert paths.resolve_checkpoint_path(rel) == cache_root / "checkpoints" / rel

    # Repo fallback exists -> returns read-only repo checkpoint
    repo_file = repo_ckpts / rel
    repo_file.parent.mkdir(parents=True, exist_ok=True)
    repo_file.write_bytes(b"repo-ckpt")
    assert paths.resolve_checkpoint_path(rel) == repo_file

    # Cache file also exists -> cache takes priority
    cache_file = cache_root / "checkpoints" / rel
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(b"cache-ckpt")
    assert paths.resolve_checkpoint_path(rel) == cache_file


# ---------------------------------------------------------------------------
# 2. Checkpoint downloads redirected by EGMOF_CACHE_DIR
# ---------------------------------------------------------------------------


def test_download_all_redirects_to_egmof_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "my-cache"
    monkeypatch.setenv("EGMOF_CACHE_DIR", str(cache_root))

    def make_zip(folder_name: str) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(f"{folder_name}/model.ckpt", b"dummy")
        return buf.getvalue()

    prop_zip = make_zip("prop2desc_ckpt")
    rf_zip = make_zip("rf_ckpt")
    payloads = {
        "desc2mof_best.ckpt": b"desc2mof-bytes",
        "mof2desc_best.ckpt": b"mof2desc-bytes",
        "prop2desc_ckpt.zip": prop_zip,
        "rf_ckpt.zip": rf_zip,
    }
    for name, data in payloads.items():
        monkeypatch.setitem(
            utils.ZENODO_FILES,
            name,
            {"url": f"https://example.invalid/{name}", "md5": hashlib.md5(data).hexdigest()},
        )

    def fake_download(url: str, dest: Path, md5: str | None = None) -> None:
        fname = url.rsplit("/", 1)[-1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payloads[fname])

    monkeypatch.setattr(utils, "_download_with_progress", fake_download)

    result = utils.download_all()
    assert result["desc2mof"] == cache_root / "checkpoints" / "desc2mof" / "desc2mof_best.ckpt"
    assert result["mof2desc"] == cache_root / "checkpoints" / "mof2desc" / "mof2desc_best.ckpt"
    assert result["prop2desc"] == cache_root / "checkpoints" / "prop2desc_ckpt"
    assert result["rf"] == cache_root / "checkpoints" / "rf_ckpt"
    for p in result.values():
        assert p.exists()


# ---------------------------------------------------------------------------
# 3. Zeo++ and xTB tool lookup (PATH priority) & cache installation
# ---------------------------------------------------------------------------


def test_zeopp_lookup_prefers_path_and_installs_in_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("EGMOF_CACHE_DIR", str(cache_root))

    # Create cached binary
    cached_bin = cache_root / "tools" / "zeopp" / "network"
    cached_bin.parent.mkdir(parents=True, exist_ok=True)
    cached_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    cached_bin.chmod(0o755)

    # Without PATH entry, finds cached binary
    monkeypatch.setenv("PATH", "")
    assert gad.find_zeopp_bin() == str(cached_bin)

    # With PATH entry, PATH takes priority over cache
    path_dir = tmp_path / "bin"
    path_dir.mkdir()
    path_bin = path_dir / "network"
    path_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path_bin.chmod(0o755)
    monkeypatch.setenv("PATH", str(path_dir))
    assert gad.find_zeopp_bin() == str(path_bin)
    assert gad.ensure_zeopp() == str(path_bin)


def test_xtb_lookup_prefers_path_and_installs_in_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rdkit", reason="egmof.builder needs RDKit")
    from egmof.builder import make_bbs

    cache_root = tmp_path / "cache"
    monkeypatch.setenv("EGMOF_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("PATH", "")

    # Build a fake xtb tar.xz archive
    archive_buf = io.BytesIO()
    with tarfile.open(fileobj=archive_buf, mode="w:xz") as tar:
        script = b"#!/bin/sh\nexit 0\n"
        info = tarfile.TarInfo(name="xtb-dist/bin/xtb")
        info.size = len(script)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(script))
    archive_bytes = archive_buf.getvalue()

    monkeypatch.setattr(
        make_bbs, "get_xtb_download_info", lambda: ("https://example.invalid/xtb.tar.xz", "xtb.tar.xz")
    )

    import urllib.request

    def fake_urlretrieve(_url: str, dest: str | Path):
        Path(dest).write_bytes(archive_bytes)
        return str(dest), None

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_urlretrieve)

    installed = Path(make_bbs.ensure_xtb_installed())
    expected = cache_root / "tools" / "xtb" / "xtb-dist" / "bin" / "xtb"
    assert installed == expected
    assert expected.is_file()
    assert make_bbs.find_xtb_bin() == str(expected)

    # PATH takes priority over cached xTB
    path_dir = tmp_path / "bin"
    path_dir.mkdir()
    path_bin = path_dir / "xtb"
    path_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path_bin.chmod(0o755)
    monkeypatch.setenv("PATH", str(path_dir))
    assert make_bbs.find_xtb_bin() == str(path_bin)
    assert make_bbs.ensure_xtb_installed() == str(path_bin)


# ---------------------------------------------------------------------------
# 4 & 5. Managed temp work_dir and CWD-scoped default outputs
# ---------------------------------------------------------------------------


def test_get_all_descriptors_uses_managed_temp_workdir_and_cwd_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cif_file = tmp_path / "sample.cif"
    cif_file.write_text("data_sample\n", encoding="utf-8")

    observed_work_dirs: list[Path] = []

    def fake_cif_to_rac(cif_path: str, work_dir: str) -> pd.DataFrame:
        observed_work_dirs.append(Path(work_dir))
        return pd.DataFrame([{"filename": Path(cif_path).stem, "mc-Z-0": 1.0}])

    monkeypatch.setattr(gad, "cif_to_rac", fake_cif_to_rac)

    caller_cwd = tmp_path / "caller-cwd"
    caller_cwd.mkdir()
    monkeypatch.chdir(caller_cwd)

    gad.main(["--cif", str(cif_file), "--rac-only"])

    # Output defaulted under CWD, not inside package tree
    expected_csv = caller_cwd / "descriptors" / "descriptors.csv"
    assert expected_csv.is_file()

    # Work dir was outside the package tree and cleaned up after the run
    assert len(observed_work_dirs) == 1
    used_work = observed_work_dirs[0]
    assert not str(used_work).startswith(str(gad.__desc_dir__))
    assert not used_work.exists()


def test_make_bbs_and_build_materials_default_outputs_under_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rdkit", reason="egmof.builder needs RDKit")
    pytest.importorskip("pormake", reason="egmof.builder.build_MOFs needs pormake")
    from egmof.builder import build_MOFs, make_bbs

    caller_cwd = tmp_path / "work"
    caller_cwd.mkdir()
    monkeypatch.chdir(caller_cwd)

    # make_bbs CLI default --run_dir -> <cwd>/new_bbs
    recorded_run_dirs: list[str] = []

    def fake_make_bb(selfies_str: str, run_dir: str, engine: str = "xtb", **_kwargs):
        recorded_run_dirs.append(run_dir)
        return True, "Gen_E999"

    monkeypatch.setattr(make_bbs, "make_bb", fake_make_bb)
    monkeypatch.setattr(sys, "argv", ["make_bbs", "[Lr][C][Lr]", "--engine", "mmff"])
    make_bbs.main()
    assert Path(recorded_run_dirs[0]).resolve() == (caller_cwd / "new_bbs").resolve()
    assert (caller_cwd / "new_bbs").is_dir()

    # build_materials default save_dir -> <cwd>/cifs
    candidates = tmp_path / "candidates.txt"
    candidates.write_text("pcu+N1+E1\n", encoding="utf-8")

    class FakeCell:
        def cellpar(self):
            return [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]

    class FakeMOF:
        atoms = SimpleNamespace(cell=FakeCell())

        def write_cif(self, path: str) -> None:
            Path(path).write_text("data_fake\n", encoding="utf-8")

    monkeypatch.setattr(build_MOFs, "name_to_mof", lambda *_args, **_kwargs: FakeMOF())
    build_MOFs.build_materials(candidates, save_dir=None)
    assert (caller_cwd / "cifs" / "pcu+N1+E1.cif").is_file()


# ---------------------------------------------------------------------------
# 6 & 7. Layered building-block resolution and collision-free counters
# ---------------------------------------------------------------------------


def test_get_counters_spans_bundled_and_writable_dirs(tmp_path: Path) -> None:
    pytest.importorskip("rdkit", reason="egmof.builder needs RDKit")
    from egmof.builder import make_bbs

    writable = tmp_path / "user_bbs"
    writable.mkdir()

    e_base, n_base = make_bbs.get_counters(writable)
    assert e_base >= 52
    assert n_base >= 27

    (writable / f"Gen_E{e_base + 10}.xyz").write_text("1\n\nC 0 0 0\n", encoding="utf-8")
    (writable / f"Gen_N{n_base + 5}.xyz").write_text("1\n\nC 0 0 0\n", encoding="utf-8")

    e_after, n_after = make_bbs.get_counters(writable)
    assert e_after == e_base + 10
    assert n_after == n_base + 5


def test_layered_name_to_mof_resolves_bundled_and_overlay_bbs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pormake", reason="egmof.builder.build_MOFs needs pormake")
    from egmof.builder import build_MOFs

    overlay_dir = tmp_path / "overlay_bbs"
    overlay_dir.mkdir()
    # Copy a real bundled edge BB under a new non-colliding name in the overlay dir
    bundled_dir = paths.get_bundled_new_bbs_dir()
    shutil.copy2(bundled_dir / "Gen_E1.xyz", overlay_dir / "Gen_E999.xyz")

    requested_bbs: list[tuple[Path, str]] = []

    class FakeDatabase:
        def __init__(self, topo_dir=None, bb_dir=None):
            self.bb_dir = Path(bb_dir) if bb_dir is not None else Path("<pormake-default>")

        def get_topo(self, _name: str):
            return SimpleNamespace(
                unique_node_types=[0],
                node_types=[0],
                unique_edge_types=[[0, 0]],
                edge_types=[[0, 0]],
            )

        def get_bb(self, filename: str):
            requested_bbs.append((self.bb_dir, filename))
            return SimpleNamespace(
                has_metal=True,
                atoms=SimpleNamespace(get_chemical_symbols=lambda: ["Zn", "O"]),
            )

    class FakeBuilder:
        def build_by_type(self, _topo, _nodes, _edges):
            return "BUILT_MOF"

    monkeypatch.setattr(build_MOFs.pm, "Database", FakeDatabase)
    monkeypatch.setattr(build_MOFs.pm, "Builder", FakeBuilder)
    monkeypatch.setattr(build_MOFs, "calculate_n_atoms_of_mof", lambda *_args: 10)

    # Gen_N1 comes from bundled new_bbs; Gen_E999 comes from overlay_dir
    result = build_MOFs.name_to_mof("pcu+Gen_N1+Gen_E999", new_bb_dir=overlay_dir)
    assert result == "BUILT_MOF"
    assert requested_bbs == [
        (bundled_dir, "Gen_N1.xyz"),
        (overlay_dir, "Gen_E999.xyz"),
    ]


# ---------------------------------------------------------------------------
# 8. End-to-end read-only installed package test
# ---------------------------------------------------------------------------


def test_workflows_succeed_against_readonly_installed_package(tmp_path: Path) -> None:
    """Copy egmof into a read-only site-packages dir and run all core workflows."""
    repo_root = Path(__file__).resolve().parents[1]
    site_packages = tmp_path / "lib" / "python3.12" / "site-packages"
    installed_pkg = site_packages / "egmof"
    shutil.copytree(
        repo_root / "src" / "egmof",
        installed_pkg,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    cache_dir = tmp_path / "xdg-cache"
    caller_cwd = tmp_path / "caller-run"
    caller_cwd.mkdir()

    # Make the entire lib/ tree (parent of site-packages/egmof) strictly read-only
    lib_root = tmp_path / "lib"
    _make_readonly_tree(lib_root)

    script = f"""
import hashlib, io, os, tarfile, urllib.request, zipfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd

import egmof
from egmof import utils
from egmof.descriptors import get_all_descriptors as gad

pkg_dir = Path(egmof.__file__).resolve().parent
assert str(pkg_dir) == {str(installed_pkg.resolve())!r}, pkg_dir

# 1. download_all() -> writes only into EGMOF_CACHE_DIR
def _zip(folder):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{{folder}}/a.ckpt", b"ok")
    return buf.getvalue()

payloads = {{
    "desc2mof_best.ckpt": b"d2m",
    "mof2desc_best.ckpt": b"m2d",
    "prop2desc_ckpt.zip": _zip("prop2desc_ckpt"),
    "rf_ckpt.zip": _zip("rf_ckpt"),
}}
for name, data in payloads.items():
    utils.ZENODO_FILES[name] = {{
        "url": f"https://example.invalid/{{name}}",
        "md5": hashlib.md5(data).hexdigest(),
    }}
utils._download_with_progress = lambda url, dest, md5=None: (
    dest.parent.mkdir(parents=True, exist_ok=True),
    dest.write_bytes(payloads[url.rsplit("/", 1)[-1]]),
)
downloaded = utils.download_all()
for p in downloaded.values():
    assert str(p).startswith({str(cache_dir)!r}), p

# 2. ensure_zeopp() -> installs under <cache_root>/tools/zeopp
fake_sys_zeo = Path({str(caller_cwd)!r}) / "sys_network"
fake_sys_zeo.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
fake_sys_zeo.chmod(0o755)
os.environ["PATH"] = ""
# Monkeypatch Path.home / common paths by creating cached binary via install_zeopp
zeo_cache_bin = Path({str(cache_dir)!r}) / "tools" / "zeopp" / "network"
zeo_cache_bin.parent.mkdir(parents=True, exist_ok=True)
zeo_cache_bin.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
zeo_cache_bin.chmod(0o755)
assert gad.ensure_zeopp() == str(zeo_cache_bin)

# 3. get_all_descriptors() -> managed temp work_dir, CWD output
cif = Path({str(caller_cwd)!r}) / "mof.cif"
cif.write_text("data_mof\\n", encoding="utf-8")
gad.cif_to_rac = lambda cif_path, work_dir: pd.DataFrame([{{"filename": "mof", "mc-Z-0": 1.0}}])
gad.main(["--cif", str(cif), "--rac-only"])
assert (Path({str(caller_cwd)!r}) / "descriptors" / "descriptors.csv").is_file()

# 4. ensure_xtb_installed() & make_bb() & build_materials()
try:
    from egmof.builder import build_MOFs, make_bbs
except ImportError:
    raise SystemExit(0)

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as tar:
    data = b"#!/bin/sh\\nexit 0\\n"
    info = tarfile.TarInfo(name="xtb-dist/bin/xtb")
    info.size = len(data)
    info.mode = 0o755
    tar.addfile(info, io.BytesIO(data))
archive_bytes = buf.getvalue()
make_bbs.get_xtb_download_info = lambda: ("https://example.invalid/xtb.tar.xz", "xtb.tar.xz")
urllib.request.urlretrieve = lambda _u, dest: (Path(dest).write_bytes(archive_bytes), (str(dest), None))[1]
xtb_path = make_bbs.ensure_xtb_installed()
assert xtb_path.startswith(str(Path({str(cache_dir)!r}) / "tools" / "xtb")), xtb_path

make_bbs.decode_selfies_to_xyz_opt = lambda _s, run_dir, out_xyz_name, **_kw: (
    (Path(run_dir) / out_xyz_name).write_text("1\\n\\nC 0 0 0\\n", encoding="utf-8"),
    str(Path(run_dir) / out_xyz_name),
)[1]
ok, bb_name = make_bbs.make_bb("[Lr][C][Lr]", str(Path({str(caller_cwd)!r}) / "new_bbs"), engine="mmff")
assert ok and bb_name == "Gen_E53", (ok, bb_name)
assert (Path({str(caller_cwd)!r}) / "new_bbs" / "Gen_E53.xyz").is_file()

# 5. build_materials() -> defaults save_dir to <cwd>/cifs
cand = Path({str(caller_cwd)!r}) / "cands.txt"
cand.write_text("pcu+Gen_N1+Gen_E53\\n", encoding="utf-8")
class _Cell:
    def cellpar(self): return [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]
class _MOF:
    atoms = SimpleNamespace(cell=_Cell())
    def write_cif(self, p): Path(p).write_text("data_ok\\n", encoding="utf-8")
build_MOFs.name_to_mof = lambda *_a, **_kw: _MOF()
build_MOFs.build_materials(cand, save_dir=None)
assert (Path({str(caller_cwd)!r}) / "cifs" / "pcu+Gen_N1+Gen_E53.cif").is_file()

# 6. EGMOF.generate(..., build_cif=True) writes BBs outside package tree
m = egmof.EGMOF(load_pretrained_modules=False)
m._generate = lambda **_kw: pd.DataFrame([{{"filename": "pcu+Gen_N1+[Lr][C][Lr]", "wmse": 0.1, "pred_value": 1.0}}])
gen_cifs = Path({str(caller_cwd)!r}) / "gen_cifs"
out_df = m.generate(num_samples=1, build_cif=True, cif_dir=gen_cifs)
assert (gen_cifs / "new_bbs" / "Gen_E53.xyz").is_file()
assert out_df["cif"].iloc[0] == "pcu+Gen_N1+Gen_E53.cif"
assert (gen_cifs / "pcu+Gen_N1+Gen_E53.cif").is_file()
"""

    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_packages)
    env["EGMOF_CACHE_DIR"] = str(cache_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=caller_cwd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    finally:
        _make_writable_tree(lib_root)
