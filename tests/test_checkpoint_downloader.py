from __future__ import annotations

import hashlib
import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

from egmof import utils

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_task_ckpt.py"
SPEC = importlib.util.spec_from_file_location("download_task_ckpt", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


class Response(io.BytesIO):
    def __init__(self, body: bytes, status: int, headers: dict[str, str]):
        super().__init__(body)
        self.status = status
        self.headers = headers


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_download_zip_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: int):
    checkpoint = b"checkpoint data" * 4
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w", compression=compression) as archive:
        archive.writestr("model.ckpt", checkpoint)
        archive.comment = b"x" * 65535
    archive_data = archive_bytes.getvalue()

    def serve_range(request, timeout):
        first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        return Response(
            archive_data[first : last + 1],
            206,
            {"Content-Range": f"bytes {first}-{last}/{len(archive_data)}"},
        )

    monkeypatch.setattr(download.urllib.request, "urlopen", serve_range)
    dest = tmp_path / "model.ckpt"
    download.extract_zip_entry_via_range("test.zip", "model.ckpt", dest)
    assert dest.read_bytes() == checkpoint


def test_incomplete_download_does_not_create_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        download.urllib.request,
        "urlopen",
        lambda *args, **kwargs: Response(b"short", 200, {"Content-Length": "8"}),
    )
    with pytest.raises(RuntimeError, match="Incomplete download"):
        download.download_direct("https://example.com/model.ckpt", tmp_path / "model.ckpt")
    assert not list(tmp_path.iterdir())


def test_full_archive_response_is_rejected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        download.urllib.request,
        "urlopen",
        lambda *args, **kwargs: Response(b"whole archive", 200, {}),
    )
    with pytest.raises(RuntimeError, match="Server did not honor"):
        download._get_zip_size("https://example.com/test.zip")


def test_task_archive_preserves_nested_checkpoints_and_can_be_reused(tmp_path, monkeypatch):
    contents = io.BytesIO()
    with zipfile.ZipFile(contents, "w") as archive:
        archive.writestr("prop2desc_ckpt/task_a/best.ckpt", b"checkpoint A")
        archive.writestr("prop2desc_ckpt/task_b/best.ckpt", b"checkpoint B")
    data = contents.getvalue()
    info = {"url": "https://example.com/prop2desc_ckpt.zip", "md5": hashlib.md5(data).hexdigest()}
    monkeypatch.setitem(utils.ZENODO_FILES, "prop2desc_ckpt.zip", info)
    downloads = []

    def get_archive(url, dest, md5):
        downloads.append((url, md5))
        dest.write_bytes(data)

    monkeypatch.setattr(utils, "_download_with_progress", get_archive)
    extracted = utils.download_prop2desc(tmp_path)
    assert (extracted / "task_a" / "best.ckpt").read_bytes() == b"checkpoint A"
    assert (extracted / "task_b" / "best.ckpt").read_bytes() == b"checkpoint B"
    assert utils.download_prop2desc(tmp_path) == extracted
    assert downloads == [(info["url"], info["md5"])]
