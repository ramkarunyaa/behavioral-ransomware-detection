"""Shannon entropy calculation helpers for real-time file monitoring."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Optional

MAX_SAMPLE_BYTES = 262_144  # 256 KiB cap for low-latency monitoring


def shannon_entropy_bytes(data: bytes) -> float:
    """Compute Shannon entropy in bits per byte (range 0.0 to 8.0)."""
    if not data:
        return 0.0
    length = len(data)
    counts = Counter(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def file_entropy(path: str | Path, max_bytes: int = MAX_SAMPLE_BYTES) -> Optional[float]:
    """Read up to `max_bytes` from `path` and return Shannon entropy, or None if unreadable."""
    p = Path(path)
    try:
        if not p.is_file():
            return None
        with p.open("rb") as fh:
            chunk = fh.read(max_bytes)
        if not chunk:
            return 0.0
        return round(shannon_entropy_bytes(chunk), 4)
    except (FileNotFoundError, PermissionError, IsADirectoryError, OSError):
        return None


def strip_known_extensions(name: str, extra_exts: frozenset[str]) -> str:
    """Return lowercase filename stem stripped of trailing suspicious ransomware extensions."""
    lower = name.lower()
    for ext in extra_exts:
        if lower.endswith(ext):
            return lower[: -len(ext)]
    return lower
