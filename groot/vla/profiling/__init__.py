"""DreamZero-owned profiling, capture, and evidence utilities."""

from __future__ import annotations

from pathlib import Path


def repository_root() -> Path:
    """Return the DreamZero checkout that owns this installed source tree."""
    return Path(__file__).resolve().parents[3]


def profiling_root() -> Path:
    """Return the repository-local profiling entry-script directory."""
    return repository_root() / "profiling"
