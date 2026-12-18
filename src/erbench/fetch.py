"""Download source files once, pinned and checksummed.

Source data is never committed to this repository. Each file is downloaded from its
publisher at a pinned version and checked against the SHA-256 recorded below, so every
run sees the same bytes.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(os.environ.get("ERBENCH_DATA", Path.cwd() / "data"))


@dataclass(frozen=True)
class Remote:
    url: str
    sha256: str | None  # None: not yet pinned (first download prints the hash)
    filename: str


def data_dir() -> Path:
    path = Path(os.environ.get("ERBENCH_DATA", DATA_DIR))
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(remote: Remote, subdir: str) -> Path:
    """Return a local path to ``remote``, downloading and verifying it if needed."""
    target_dir = data_dir() / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / remote.filename
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(remote.url, timeout=120) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(target)
    actual = sha256_of(target)
    if remote.sha256 is None:
        print(f"note: {remote.filename} is not pinned yet; sha256={actual}")
    elif actual != remote.sha256:
        target.unlink()
        raise RuntimeError(
            f"checksum mismatch for {remote.filename}: expected {remote.sha256}, got {actual}"
        )
    return target
