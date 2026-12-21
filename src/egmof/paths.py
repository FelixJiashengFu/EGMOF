"""Centralized XDG cache and read-only package data path resolution."""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_ROOT_DIR = _PACKAGE_DIR.parents[1]


def get_cache_dir() -> Path:
    """Resolve the writable user cache root for EGMOF.

    Priority order:
      1. ``$EGMOF_CACHE_DIR``
      2. ``$XDG_CACHE_HOME/egmof``
      3. ``~/.cache/egmof``
    """
    env_cache = os.environ.get("EGMOF_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache).expanduser()

    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "egmof"

    return Path.home() / ".cache" / "egmof"


def get_checkpoints_dir() -> Path:
    """Return the writable cache directory for downloaded model checkpoints."""
    return get_cache_dir() / "checkpoints"


def get_repo_checkpoints_dir() -> Path:
    """Return the legacy editable-checkout checkpoints directory (read-only fallback)."""
    return _REPO_ROOT_DIR / "checkpoints"


def resolve_checkpoint_path(relative_path: str | Path) -> Path:
    """Resolve a checkpoint path under the cache root with read-only repo fallback.

    Checks the user cache directory first, then falls back to ``<repo_root>/checkpoints``
    when an editable checkout already contains the requested file or directory.
    If neither exists, returns the cache location so downloads and error messages
    target the writable cache root.
    """
    rel = Path(relative_path)
    cache_path = get_checkpoints_dir() / rel
    if cache_path.exists():
        return cache_path

    repo_path = get_repo_checkpoints_dir() / rel
    if repo_path.exists():
        return repo_path

    return cache_path


def get_tools_dir() -> Path:
    """Return the writable cache directory for downloaded/compiled external tools."""
    return get_cache_dir() / "tools"


def get_zeopp_dir() -> Path:
    """Return the writable cache directory for Zeo++."""
    return get_tools_dir() / "zeopp"


def get_xtb_dir() -> Path:
    """Return the writable cache directory for xTB."""
    return get_tools_dir() / "xtb"


def get_bundled_new_bbs_dir() -> Path:
    """Return the read-only bundled building-block directory inside the package."""
    return _PACKAGE_DIR / "builder" / "new_bbs"
