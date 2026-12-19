from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

_CHUNK_SIZE = 1024 * 1024
_HEX_CHARS = frozenset("0123456789abcdef")


def verify_sha256(path: str | Path, expected_hex: str) -> str:
    """Verify that *path* matches *expected_hex* (a 64-character hex SHA-256 digest).

    Returns the verified lowercase hex digest. Raises ``ValueError`` if
    *expected_hex* is malformed and ``RuntimeError`` on digest mismatch.
    """
    expected = expected_hex.strip().lower()
    if len(expected) != 64 or any(ch not in _HEX_CHARS for ch in expected):
        raise ValueError(f"Invalid expected SHA-256 digest: {expected_hex!r}")

    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
            hasher.update(chunk)

    actual = hasher.hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise RuntimeError(
            f"SHA-256 checksum mismatch for {file_path.name}: "
            f"expected {expected}, got {actual}"
        )
    return actual
