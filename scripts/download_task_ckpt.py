from __future__ import annotations

import struct
import urllib.request
import zlib
from pathlib import Path

ZENODO_API = "https://zenodo.org/api/records/19362907"
ZENODO_FILES = "https://zenodo.org/records/19362907/files"
USER_AGENT = "egmof-experience/1.0"


def _http_get(url: str, headers: dict[str, str] | None = None) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def download_direct(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[GET ] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded * 100.0 / total
                print(f"\r       {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
        print()
    tmp.replace(dest)


def _get_zip_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def _read_central_directory(url: str, total_size: int) -> bytes:
    tail_len = min(total_size, 65536)
    tail = _http_get(url, {"Range": f"bytes={total_size - tail_len}-{total_size - 1}"})
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError("ZIP EOCD not found")
    cd_size, cd_offset = struct.unpack("<II", tail[eocd_pos + 12 : eocd_pos + 20])
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07")
        if loc_pos == -1:
            raise RuntimeError("ZIP64 EOCD locator not found")
        eocd64_off = struct.unpack("<Q", tail[loc_pos + 8 : loc_pos + 16])[0]
        b64 = _http_get(url, {"Range": f"bytes={eocd64_off}-{eocd64_off + 55}"})
        cd_size, cd_offset = struct.unpack("<QQ", b64[40:56])
    return _http_get(url, {"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"})


def _find_zip_entry(cd: bytes, target_name: str) -> tuple[int, int, int, int]:
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack("<H", cd[pos + 10 : pos + 12])[0]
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
            return comp_method, comp_size, uncomp_size, local_offset
        pos += 46 + fname_len + extra_len + comment_len
    raise FileNotFoundError(f"Entry {target_name!r} not found in ZIP")


def extract_zip_entry_via_range(zip_key: str, entry_name: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ZENODO_FILES}/{zip_key}"
    total_size = _get_zip_size(url)
    cd = _read_central_directory(url, total_size)
    comp_method, comp_size, uncomp_size, local_offset = _find_zip_entry(cd, entry_name)

    lh = _http_get(url, {"Range": f"bytes={local_offset}-{local_offset + 29}"})
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError("Invalid local file header")
    l_fname_len, l_extra_len = struct.unpack("<HH", lh[26:30])
    data_start = local_offset + 30 + l_fname_len + l_extra_len
    data_end = data_start + comp_size - 1

    print(
        f"[RANGE] {zip_key}:{entry_name} "
        f"({comp_size / 1e6:.1f} MB compressed -> {uncomp_size / 1e6:.1f} MB) -> {dest}"
    )
    req = urllib.request.Request(
        url,
        headers={"Range": f"bytes={data_start}-{data_end}", "User-Agent": USER_AGENT},
    )
    tmp = dest.with_suffix(dest.suffix + ".part")
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if comp_method == 8 else None
    downloaded = 0
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            downloaded += len(chunk)
            if decompressor is not None:
                f.write(decompressor.decompress(chunk))
            else:
                f.write(chunk)
            pct = downloaded * 100.0 / comp_size
            print(f"\r        {downloaded / 1e6:.1f} / {comp_size / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
        if decompressor is not None:
            f.write(decompressor.flush())
        print()
    tmp.replace(dest)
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
