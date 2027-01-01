from __future__ import annotations

import hashlib
import io
import re
import tarfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit", reason="egmof.builder needs RDKit")

from egmof.builder import make_bbs
from egmof.checksums import verify_sha256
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

    ok_e, name_e = make_bbs.make_bb("[Lr][C][Lr]", str(tmp_path), engine="mmff")
    assert (ok_e, name_e) == (True, "Gen_E1")

    ok_n, name_n = make_bbs.make_bb("[Lr][C]([Lr])[Lr]", str(tmp_path), engine="mmff")
    assert (ok_n, name_n) == (True, "Gen_N1")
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


def _build_tar_bytes(mode: str, members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode=mode) as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _start_payload_server(payload: bytes) -> tuple[ThreadingHTTPServer, int]:
    class PayloadHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), PayloadHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _make_local_redirect_opener(port: int) -> urllib.request.OpenerDirector:
    class LocalRedirectHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request):
            local_req = urllib.request.Request(
                f"http://127.0.0.1:{port}{req.selector}",
                headers=dict(req.header_items()),
            )
            return urllib.request.urlopen(local_req)

    return urllib.request.build_opener(LocalRedirectHTTPSHandler())


def test_verify_sha256(tmp_path: Path) -> None:
    sample = tmp_path / "payload.bin"
    data = b"egmof-checksum-test"
    sample.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()

    assert verify_sha256(sample, expected) == expected
    assert verify_sha256(sample, expected.upper()) == expected

    with pytest.raises(RuntimeError, match="SHA-256 checksum mismatch"):
        verify_sha256(sample, "0" * 64)

    with pytest.raises(ValueError, match="Invalid expected SHA-256 digest"):
        verify_sha256(sample, "not-a-digest")


def test_pinned_installer_constants() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", gad.ZEO_COMMIT_SHA)
    assert gad.ZEO_GITHUB_URL == (
        f"https://github.com/mharanczyk/zeoplusplus/archive/{gad.ZEO_COMMIT_SHA}.tar.gz"
    )
    assert re.fullmatch(r"[0-9a-f]{64}", gad.ZEO_ARCHIVE_SHA256)
    for asset_name, sha256 in make_bbs._XTB_ASSETS.values():
        assert asset_name.endswith(".tar.xz")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256)


def test_install_zeopp_rejects_tampered_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gad, "__desc_dir__", tmp_path)
    monkeypatch.setattr(gad.Path, "home", lambda: tmp_path / "home")

    make_called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal make_called
        make_called = True
        raise AssertionError("subprocess.run should not be called on tampered archive")

    monkeypatch.setattr(gad.subprocess, "run", fail_if_called)

    tampered_tar = _build_tar_bytes(
        "w:gz",
        {
            f"zeoplusplus-{gad.ZEO_COMMIT_SHA}/Makefile": b"all:\n\techo tampered > network\n",
        },
    )
    server, port = _start_payload_server(tampered_tar)
    previous_opener = urllib.request._opener
    urllib.request.install_opener(_make_local_redirect_opener(port))
    try:
        with pytest.raises(RuntimeError, match="SHA-256 checksum mismatch"):
            gad.install_zeopp(force=True)
    finally:
        urllib.request.install_opener(previous_opener)
        server.shutdown()
        server.server_close()

    zeopp_dir = tmp_path / "zeopp"
    assert not make_called
    assert not (zeopp_dir / "zeo.tar.gz").exists()
    assert not (zeopp_dir / f"zeoplusplus-{gad.ZEO_COMMIT_SHA}").exists()
    assert not (zeopp_dir / "network").exists()


def test_ensure_xtb_installed_rejects_tampered_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(make_bbs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(make_bbs.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(make_bbs, "__file__", str(tmp_path / "make_bbs.py"))

    tampered_tar = _build_tar_bytes(
        "w:xz",
        {
            "xtb-dist/bin/xtb": b"#!/bin/sh\necho tampered\n",
        },
    )
    server, port = _start_payload_server(tampered_tar)
    previous_opener = urllib.request._opener
    urllib.request.install_opener(_make_local_redirect_opener(port))
    try:
        with pytest.raises(RuntimeError, match="SHA-256 checksum mismatch"):
            make_bbs.ensure_xtb_installed(force=True)
    finally:
        urllib.request.install_opener(previous_opener)
        server.shutdown()
        server.server_close()

    assert not (tmp_path / "xtb-dist").exists()

