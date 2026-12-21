from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from egmof.builder.selfies2bb import decode_selfies_to_xyz_opt
from egmof.paths import get_bundled_new_bbs_dir, get_xtb_dir


XTB_VERSION = "6.7.1"
_XTB_ASSETS = {
    ("linux", "x86_64"): f"xtb-{XTB_VERSION}-linux-x86_64.tar.xz",
    ("linux", "amd64"): f"xtb-{XTB_VERSION}-linux-x86_64.tar.xz",
}


def get_xtb_download_info() -> tuple[str, str]:
    """Return (url, archive_filename) for the current OS/arch, or raise RuntimeError."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    asset = _XTB_ASSETS.get((system, machine))
    if asset is None:
        raise RuntimeError(
            f"Unsupported OS/architecture for automatic xTB download: {system}/{machine}. "
            "Please install xTB manually and ensure 'xtb' is available on PATH."
        )
    url = f"https://github.com/grimme-lab/xtb/releases/download/v{XTB_VERSION}/{asset}"
    return url, asset


def find_xtb_bin() -> str | None:
    path_bin = shutil.which("xtb")
    if path_bin:
        return path_bin
    exe_name = "xtb.exe" if platform.system().lower() == "windows" else "xtb"
    local_bin = get_xtb_dir() / "xtb-dist" / "bin" / exe_name
    if shutil.which(local_bin):
        return str(local_bin)
    return None


def ensure_xtb_installed(force: bool = False) -> str:
    if not force:
        existing = find_xtb_bin()
        if existing is not None:
            return existing

    xtb_dir = get_xtb_dir()
    exe_name = "xtb.exe" if platform.system().lower() == "windows" else "xtb"
    local_bin = xtb_dir / "xtb-dist" / "bin" / exe_name

    xtb_url, asset_name = get_xtb_download_info()
    print(f"[INFO] xTB not found. Downloading from {xtb_url}")
    try:
        import tarfile
        import urllib.request

        xtb_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="egmof-xtb-") as temp:
            archive = Path(temp) / asset_name
            urllib.request.urlretrieve(xtb_url, archive)
            with tarfile.open(archive, "r:xz") as tar:
                tar.extractall(xtb_dir, filter="data")
        if not shutil.which(local_bin):
            raise FileNotFoundError(f"xTB executable missing from release: {local_bin}")
        print(f"[INFO] xTB installed to {local_bin}")
        return str(local_bin)
    except Exception as e:
        raise RuntimeError(
            f"Failed to download/install xTB from {xtb_url}. "
            "Please install xTB manually and ensure 'xtb' is on PATH."
        ) from e


def get_counters(
    run_dir: str | Path,
    extra_dirs: Sequence[str | Path] | None = None,
) -> tuple[int, int]:
    """Parse existing Gen_E*.xyz / Gen_N*.xyz files across bundled and writable dirs."""
    e_counter, n_counter = 0, 0
    search_dirs: list[Path] = [get_bundled_new_bbs_dir(), Path(run_dir)]
    if extra_dirs:
        search_dirs.extend(Path(d) for d in extra_dirs)

    seen: set[Path] = set()
    for directory in search_dirs:
        resolved = directory.resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        for fname in os.listdir(resolved):
            m = re.fullmatch(r"Gen_E(\d+)\.xyz", fname)
            if m:
                e_counter = max(e_counter, int(m.group(1)))
            m = re.fullmatch(r"Gen_N(\d+)\.xyz", fname)
            if m:
                n_counter = max(n_counter, int(m.group(1)))
    return e_counter, n_counter


def make_bb(
    selfies_str: str,
    run_dir: str,
    engine: str = "xtb",
    xtb_bin: str | None = None,
) -> tuple[bool, str]:
    cn = selfies_str.count("[Lr]")
    if cn < 2:
        print(f"[SKIP] [Lr] count={cn} (expected >=2)")
        return False, ""

    e_counter, n_counter = get_counters(run_dir)

    if cn == 2:
        bb_type, num = "E", e_counter + 1
    else:
        bb_type, num = "N", n_counter + 1

    out_name = f"Gen_{bb_type}{num}.xyz"
    save_path = os.path.join(run_dir, out_name)

    if os.path.exists(save_path):
        print(f"[SKIP] Already exists: {out_name}")
        return True, out_name[:-4]

    if xtb_bin is None:
        if engine == "xtb":
            xtb_bin = find_xtb_bin() or ensure_xtb_installed()
        else:
            xtb_bin = "xtb"

    os.makedirs(run_dir, exist_ok=True)
    try:
        _ = decode_selfies_to_xyz_opt(
            selfies_str,
            run_dir=run_dir,
            out_xyz_name=out_name,
            xtb_bin=xtb_bin,
            engine=engine,
        )
        return True, out_name[:-4]
    except Exception as err:
        print(f"[FAIL] {out_name} — {err}")
        return False, ""


def main():
    parser = argparse.ArgumentParser(
        description="Generate building block XYZ from SELFIES"
    )
    parser.add_argument("selfies", help="SELFIES string")
    parser.add_argument(
        "--run_dir", default=None, help="Output directory (default: ./new_bbs)"
    )
    parser.add_argument(
        "--engine",
        default="xtb",
        choices=["xtb", "mmff", "uff"],
        help="Optimization engine",
    )
    args = parser.parse_args()

    if args.run_dir is None:
        args.run_dir = str(Path.cwd() / "new_bbs")
    os.makedirs(args.run_dir, exist_ok=True)

    print(f"[INFO] SELFIES: {args.selfies}")
    print(f"[INFO] run_dir: {args.run_dir}")
    print(f"[INFO] engine: {args.engine}")

    success, bb_name = make_bb(args.selfies, args.run_dir, args.engine)

    if success:
        print(f"\n[OK] {bb_name}.xyz")
    else:
        print("\n[FAIL] Generation failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
