from __future__ import annotations

import re
import struct
import tempfile
import urllib.request
import zlib
from pathlib import Path

ZENODO_FILES = "https://zenodo.org/records/19362907/files"
USER_AGENT = "egmof-experience/1.0"


def _range_request(url: str, first: int, last: int) -> urllib.request.Request:
    return urllib.request.Request(
        url, headers={"Range": f"bytes={first}-{last}", "User-Agent": USER_AGENT}
    )


def _check_range(response, first: int, last: int) -> int:
    content_range = response.headers.get("Content-Range", "")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
    if response.status != 206 or match is None:
        raise RuntimeError(f"Server did not honor bytes={first}-{last}")
    actual_first, actual_last, total = map(int, match.groups())
    if (actual_first, actual_last) != (first, last) or last >= total:
        raise RuntimeError(f"Unexpected Content-Range: {content_range}")
    return total


def _read_range(url: str, first: int, last: int) -> bytes:
    with urllib.request.urlopen(_range_request(url, first, last), timeout=60) as resp:
        _check_range(resp, first, last)
        size = last - first + 1
        data = resp.read(size + 1)
        if len(data) != size:
            raise RuntimeError(f"Expected {size} ZIP bytes, received {len(data)}")
        return data


def download_direct(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[GET ] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        _save_download(resp, dest, expected_bytes=total or None)


def _get_zip_size(url: str) -> int:
    with urllib.request.urlopen(_range_request(url, 0, 0), timeout=30) as resp:
        return _check_range(resp, 0, 0)


def _read_central_directory(url: str, total_size: int) -> bytes:
    # The end record includes a fixed 22-byte header and a comment up to 65535 bytes.
    tail_len = min(total_size, 22 + 65535)
    tail = _read_range(url, total_size - tail_len, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError("ZIP EOCD not found")
    cd_size, cd_offset = struct.unpack("<II", tail[eocd_pos + 12 : eocd_pos + 20])
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        locator_start = total_size - tail_len + eocd_pos - 20
        if locator_start < 0:
            raise RuntimeError("ZIP64 EOCD locator not found")
        locator = _read_range(url, locator_start, locator_start + 19)
        if locator[:4] != b"PK\x06\x07":
            raise RuntimeError("ZIP64 EOCD locator not found")
        eocd64_off = struct.unpack_from("<Q", locator, 8)[0]
        b64 = _read_range(url, eocd64_off, eocd64_off + 55)
        if b64[:4] != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD")
        cd_size, cd_offset = struct.unpack("<QQ", b64[40:56])
    if cd_size <= 0 or cd_offset + cd_size > total_size:
        raise RuntimeError("Invalid ZIP central directory range")
    return _read_range(url, cd_offset, cd_offset + cd_size - 1)


def _find_zip_entry(cd: bytes, target_name: str) -> tuple[int, int, int, int, int]:
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack("<H", cd[pos + 10 : pos + 12])[0]
        crc32 = struct.unpack_from("<I", cd, pos + 16)[0]
        comp_size, uncomp_size, fname_len, extra_len, comment_len = struct.unpack(
            "<IIHHH", cd[pos + 20 : pos + 34]
        )
        local_offset = struct.unpack("<I", cd[pos + 42 : pos + 46])[0]
        fname = cd[pos + 46 : pos + 46 + fname_len].decode("utf-8", "replace")
        extra = cd[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]

        # Parse ZIP64 extra field (tag 0x0001) if needed
        if 0xFFFFFFFF in (uncomp_size, comp_size, local_offset):
            epos = 0
            while epos + 4 <= len(extra):
                tag, esize = struct.unpack("<HH", extra[epos : epos + 4])
                payload = extra[epos + 4 : epos + 4 + esize]
                if tag == 0x0001:
                    idx = 0
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack("<Q", payload[idx : idx + 8])[0]
                        idx += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack("<Q", payload[idx : idx + 8])[0]
                        idx += 8
                    if local_offset == 0xFFFFFFFF:
                        local_offset = struct.unpack("<Q", payload[idx : idx + 8])[0]
                        idx += 8
                    break
                epos += 4 + esize

        if fname == target_name:
            return comp_method, comp_size, uncomp_size, local_offset, crc32
        pos += 46 + fname_len + extra_len + comment_len
    raise FileNotFoundError(f"Entry {target_name!r} not found in ZIP")


def _save_download(
    response,
    dest: Path,
    *,
    expected_bytes: int | None,
    compressed: bool = False,
    expected_output: int | None = None,
    expected_crc: int | None = None,
) -> None:
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if compressed else None
    downloaded = written = crc = 0
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as f:
            tmp = Path(f.name)
            while chunk := response.read(1024 * 1024):
                downloaded += len(chunk)
                if expected_bytes is not None and downloaded > expected_bytes:
                    raise RuntimeError(f"Downloaded more than {expected_bytes} bytes")
                data = decompressor.decompress(chunk) if decompressor else chunk
                written += len(data)
                if expected_output is not None and written > expected_output:
                    raise RuntimeError(f"ZIP entry expanded beyond {expected_output} bytes")
                if expected_crc is not None:
                    crc = zlib.crc32(data, crc)
                f.write(data)
                if expected_bytes:
                    pct = downloaded * 100.0 / expected_bytes
                    print(
                        f"\r        {downloaded / 1e6:.1f} / {expected_bytes / 1e6:.1f} "
                        f"MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()
        if not downloaded or (expected_bytes is not None and downloaded != expected_bytes):
            raise RuntimeError(f"Incomplete download: received {downloaded} of {expected_bytes} bytes")
        if decompressor is not None and (not decompressor.eof or decompressor.unused_data):
            raise RuntimeError("Invalid ZIP deflate stream")
        if expected_output is not None and written != expected_output:
            raise RuntimeError(f"Invalid ZIP entry size: received {written} of {expected_output} bytes")
        if expected_crc is not None and crc != expected_crc:
            raise RuntimeError("ZIP entry CRC32 mismatch")
        tmp.replace(dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def extract_zip_entry_via_range(zip_key: str, entry_name: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ZENODO_FILES}/{zip_key}"
    total_size = _get_zip_size(url)
    cd = _read_central_directory(url, total_size)
    comp_method, comp_size, uncomp_size, local_offset, crc32 = _find_zip_entry(cd, entry_name)
    if comp_method not in (0, 8):
        raise RuntimeError(f"Unsupported ZIP compression method: {comp_method}")

    lh = _read_range(url, local_offset, local_offset + 29)
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError("Invalid local file header")
    l_fname_len, l_extra_len = struct.unpack("<HH", lh[26:30])
    data_start = local_offset + 30 + l_fname_len + l_extra_len
    data_end = data_start + comp_size - 1
    if comp_size <= 0 or uncomp_size <= 0 or data_end >= total_size:
        raise RuntimeError("Invalid checkpoint range in ZIP")

    print(
        f"[RANGE] {zip_key}:{entry_name} "
        f"({comp_size / 1e6:.1f} MB compressed -> {uncomp_size / 1e6:.1f} MB) -> {dest}"
    )
    with urllib.request.urlopen(_range_request(url, data_start, data_end), timeout=180) as resp:
        _check_range(resp, data_start, data_end)
        _save_download(
            resp,
            dest,
            expected_bytes=comp_size,
            compressed=comp_method == 8,
            expected_output=uncomp_size,
            expected_crc=crc32,
        )
    print(f"[OK   ] Wrote {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    download_direct(
        f"{ZENODO_FILES}/desc2mof_best.ckpt",
        root / "checkpoints" / "desc2mof" / "desc2mof_best.ckpt",
    )
    download_direct(
        f"{ZENODO_FILES}/mof2desc_best.ckpt",
        root / "checkpoints" / "mof2desc" / "mof2desc_best.ckpt",
    )
    extract_zip_entry_via_range(
        "prop2desc_ckpt.zip",
        "prop2desc_ckpt/h2_uptake_5bar_77k/h2_uptake_5bar_77k_18463/best.ckpt",
        root / "checkpoints" / "prop2desc" / "h2uptake_18463_best.ckpt",
    )
    extract_zip_entry_via_range(
        "rf_ckpt.zip",
        "rf_ckpt/model_h2uptake_18463.pickle",
        root / "checkpoints" / "rf" / "model_h2uptake_18463.pickle",
    )
    print("[DONE] All H2 uptake (18463) checkpoints ready.")


if __name__ == "__main__":
    main()
