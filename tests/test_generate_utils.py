from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit", reason="egmof.builder needs RDKit")

from egmof.builder import make_bbs
from egmof.descriptors import get_all_descriptors as gad


def test_get_xtb_download_info_platform_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(make_bbs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(make_bbs.platform, "machine", lambda: "x86_64")
    url, archive = make_bbs.get_xtb_download_info()
    assert "linux-x86_64" in url
    assert archive.endswith(".tar.xz")

    monkeypatch.setattr(make_bbs.platform, "system", lambda: "Windows")
    monkeypatch.setattr(make_bbs.platform, "machine", lambda: "AMD64")
    with pytest.raises(RuntimeError, match="Unsupported OS/architecture"):
        make_bbs.get_xtb_download_info()


def test_make_bb_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ok_bad, name_bad = make_bbs.make_bb("[C][Lr]", str(tmp_path), engine="mmff")
    assert (ok_bad, name_bad) == (False, "")

    calls: list[tuple[str, str]] = []

    def fake_decode(selfies_str: str, run_dir: str, out_xyz_name: str, **_kwargs) -> str:
        calls.append((selfies_str, out_xyz_name))
        out_path = Path(run_dir) / out_xyz_name
        out_path.write_text("1\n\nC 0 0 0\n", encoding="utf-8")
        return str(out_path)

    monkeypatch.setattr(make_bbs, "decode_selfies_to_xyz_opt", fake_decode)

    bundled_e, bundled_n = make_bbs.get_counters(str(tmp_path))
    assert bundled_e >= 52
    assert bundled_n >= 27

    ok_e, name_e = make_bbs.make_bb("[Lr][C][Lr]", str(tmp_path), engine="mmff")
    assert (ok_e, name_e) == (True, f"Gen_E{bundled_e + 1}")

    ok_n, name_n = make_bbs.make_bb("[Lr][C]([Lr])[Lr]", str(tmp_path), engine="mmff")
    assert (ok_n, name_n) == (True, f"Gen_N{bundled_n + 1}")
    assert len(calls) == 2


def test_cif_to_zeo_stages_in_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cif_dir = tmp_path / "cifs"
    work_dir = tmp_path / "work with spaces"
    cif_dir.mkdir()
    cif_path = cif_dir / "sample.cif"
    cif_path.write_text("data_sample\n", encoding="utf-8")

    def fake_run(cmd, *, cwd, **_kwargs):
        staged = Path(cmd[-1])
        assert staged.parent == work_dir.resolve()
        assert cwd == work_dir.resolve()
        if "-sa" in cmd:
            staged.with_suffix(".sa").write_text(
                "@ sample.sa Unitcell_volume: 1000.0   Density: 1.2   ASA_A^2: 250.0 "
                "ASA_m^2/cm^3: 2500.0 ASA_m^2/g: 2083.33 NASA_A^2: 0 NASA_m^2/cm^3: 0 "
                "NASA_m^2/g: 0\n",
                encoding="utf-8",
            )
        elif "-vol" in cmd:
            staged.with_suffix(".vol").write_text(
                "@ sample.vol AV_Volume_fraction: 0.45\n",
                encoding="utf-8",
            )
        elif "-res" in cmd:
            staged.with_suffix(".res").write_text(
                f"{staged} 10.0 5.0 8.0\n",
                encoding="utf-8",
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(gad.shutil, "which", lambda _: "/dummy/network")
    monkeypatch.setattr(gad.subprocess, "run", fake_run)

    sa, pv, res = gad.cif_to_zeo(str(cif_path), "network", str(work_dir))

    # sa is the accessible surface area per volume (m^2/cm^3), not the per-cell ASA_A^2.
    assert sa["sample"]["sa"] == "2500.0"
    assert pv["sample"]["vf"] == "0.45"
    assert res["sample"]["di"] == "10.0"
    assert not (cif_dir / "sample.sa").exists()
    assert not (cif_dir / "sample.vol").exists()
    assert not (cif_dir / "sample.res").exists()


def test_cif_to_zeo_does_not_reuse_failed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cif_path = tmp_path / "sample.cif"
    cif_path.write_text("data_sample\n", encoding="utf-8")
    old_output = cif_path.with_suffix(".sa")
    old_output.write_text("old output", encoding="utf-8")

    monkeypatch.setattr(gad.shutil, "which", lambda _: "/dummy/network")
    monkeypatch.setattr(
        gad.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="analysis error"),
    )

    with pytest.raises(RuntimeError, match="analysis error"):
        gad.cif_to_zeo(str(cif_path), "network", str(tmp_path))
    assert not old_output.exists()


def test_descriptor_cli_accepts_one_cif(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_calculate(**kwargs):
        calls.append(kwargs)
        return gad.pd.DataFrame()

    monkeypatch.setattr(gad, "get_all_descriptors", fake_calculate)
    gad.main(["--cif", "example.cif", "--rac-only"])
    assert calls[0]["cif_path"] == "example.cif"
    assert calls[0]["cif_dir"] is None
    assert calls[0]["rac_only"]

    with pytest.raises(SystemExit) as exc_info:
        gad.main(["--cif", "example.cif", "--cif_dir", "."])
    assert exc_info.value.code == 2
