"""Portable, self-validating file and directory digests for profiling inputs."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath


FILE_DIGEST_ALGORITHM = "sha256"
TREE_DIGEST_ALGORITHM = "wam-tree-sha256-v1"
_RUNTIME_CACHE_DIRS = frozenset(
    {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)
_RUNTIME_DEBRIS_FILES = frozenset({".DS_Store"})


class ArtifactDigestError(ValueError):
    """Raised when an artifact or archived digest violates the portable contract."""


def _is_runtime_debris(relative: Path) -> bool:
    return (
        any(part in _RUNTIME_CACHE_DIRS for part in relative.parts)
        or relative.name in _RUNTIME_DEBRIS_FILES
        or relative.suffix in {".pyc", ".pyo"}
    )


def _matches_exclude(relative: Path, patterns: tuple[str, ...]) -> bool:
    value = relative.as_posix()
    for pattern in patterns:
        if fnmatch.fnmatchcase(value, pattern):
            return True
        if pattern.endswith("/**"):
            root_pattern = pattern[:-3].rstrip("/")
            if any(
                ancestor != Path(".")
                and fnmatch.fnmatchcase(ancestor.as_posix(), root_pattern)
                for ancestor in (relative, *relative.parents)
            ):
                return True
    return False


@dataclass(frozen=True, slots=True)
class DigestEntry:
    path: str
    type: str
    sha256: str | None = None
    size_bytes: int | None = None
    link_target: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            key: value
            for key, value in asdict(self).items()
            if value is not None
        }


@dataclass(frozen=True, slots=True)
class DigestResult:
    algorithm: str
    sha256: str
    size_bytes: int
    entries: tuple[DigestEntry, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "entries": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True, slots=True)
class ArtifactDigestDocument:
    artifact_id: str
    path: str
    exclude: tuple[str, ...]
    result: DigestResult

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "artifact_id": self.artifact_id,
            "path": self.path,
            "exclude": list(self.exclude),
            **self.result.to_dict(),
        }


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def digest_path(path: Path, *, exclude: tuple[str, ...] = ()) -> DigestResult:
    """Hash a regular file or directory using the campaign's stable inventory format."""
    if path.is_symlink():
        raise ArtifactDigestError(f"artifact root may not be a symlink: {path}")
    if path.is_file():
        digest, size = _sha256_file(path)
        return DigestResult(
            FILE_DIGEST_ALGORITHM,
            digest,
            size,
            (DigestEntry(".", "file", digest, size),),
        )
    if not path.is_dir():
        raise ArtifactDigestError(f"artifact path is neither a file nor directory: {path}")

    children: list[Path] = []

    def collect(directory: Path) -> None:
        for child in directory.iterdir():
            relative = child.relative_to(path)
            if _is_runtime_debris(relative) or _matches_exclude(relative, exclude):
                continue
            children.append(child)
            if not child.is_symlink() and child.is_dir():
                collect(child)

    collect(path)
    digest = hashlib.sha256()
    size = 0
    inventory: list[DigestEntry] = []
    for child in sorted(children, key=lambda item: item.relative_to(path).as_posix()):
        label = child.relative_to(path).as_posix()
        encoded = label.encode()
        if child.is_symlink():
            target = os.readlink(child)
            digest.update(b"L\0" + encoded + b"\0" + target.encode() + b"\0")
            inventory.append(DigestEntry(label, "symlink", link_target=target))
        elif child.is_file():
            child_digest, child_size = _sha256_file(child)
            digest.update(b"F\0" + encoded + b"\0" + child_digest.encode() + b"\0")
            inventory.append(DigestEntry(label, "file", child_digest, child_size))
            size += child_size
        elif child.is_dir():
            digest.update(b"D\0" + encoded + b"\0")
            inventory.append(DigestEntry(label, "directory"))
        else:
            raise ArtifactDigestError(f"unsupported artifact entry type: {child}")
    return DigestResult(TREE_DIGEST_ALGORITHM, digest.hexdigest(), size, tuple(inventory))


def build_digest_document(
    *,
    workspace: Path,
    artifact_id: str,
    path: Path,
    exclude: tuple[str, ...] = (),
) -> ArtifactDigestDocument:
    workspace = workspace.resolve(strict=True)
    path = path.resolve(strict=True)
    try:
        portable = path.relative_to(workspace).as_posix()
    except ValueError as error:
        raise ArtifactDigestError(
            f"artifact path resolves outside workspace: {path}"
        ) from error
    if not artifact_id:
        raise ArtifactDigestError("artifact id may not be empty")
    if len(exclude) != len(set(exclude)):
        raise ArtifactDigestError("exclude patterns must be unique")
    for pattern in exclude:
        parsed = PurePosixPath(pattern)
        if not pattern or parsed.is_absolute() or ".." in parsed.parts or "\\" in pattern:
            raise ArtifactDigestError(f"non-portable exclude pattern: {pattern!r}")
    return ArtifactDigestDocument(
        artifact_id=artifact_id,
        path=portable,
        exclude=exclude,
        result=digest_path(path, exclude=exclude),
    )


def validate_digest_document(
    data: Mapping[str, object],
    *,
    artifact_id: str | None = None,
    exclude: tuple[str, ...] | None = None,
) -> ArtifactDigestDocument:
    """Validate an archived digest and recompute its inventory digest."""
    if data.get("schema_version") != 1:
        raise ArtifactDigestError("unsupported artifact digest schema_version")
    observed_id = data.get("artifact_id")
    if not isinstance(observed_id, str) or not observed_id:
        raise ArtifactDigestError("artifact digest has an invalid artifact_id")
    if artifact_id is not None and observed_id != artifact_id:
        raise ArtifactDigestError(
            f"artifact digest id mismatch (expected {artifact_id!r}, got {observed_id!r})"
        )
    portable = data.get("path")
    if not isinstance(portable, str) or not portable or "\\" in portable:
        raise ArtifactDigestError("artifact digest has an invalid path")
    portable_path = PurePosixPath(portable)
    if portable_path.is_absolute() or ".." in portable_path.parts:
        raise ArtifactDigestError("artifact digest path must be workspace-relative")
    raw_exclude = data.get("exclude")
    if not isinstance(raw_exclude, list) or any(
        not isinstance(item, str) or not item for item in raw_exclude
    ):
        raise ArtifactDigestError("artifact digest exclude must be an array of globs")
    observed_exclude = tuple(raw_exclude)
    if exclude is not None and observed_exclude != exclude:
        raise ArtifactDigestError("artifact digest exclusion policy mismatch")
    algorithm = data.get("algorithm")
    expected_sha = data.get("sha256")
    expected_size = data.get("size_bytes")
    if algorithm not in {FILE_DIGEST_ALGORITHM, TREE_DIGEST_ALGORITHM}:
        raise ArtifactDigestError(f"unsupported artifact digest algorithm {algorithm!r}")
    if not isinstance(expected_sha, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha) is None:
        raise ArtifactDigestError("artifact digest has a malformed sha256")
    if type(expected_size) is not int or expected_size < 0:
        raise ArtifactDigestError("artifact digest has an invalid byte count")
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        raise ArtifactDigestError("artifact digest entries must be an array")

    entries: list[DigestEntry] = []
    labels: list[str] = []
    digest = hashlib.sha256()
    total_size = 0
    for raw in raw_entries:
        if not isinstance(raw, Mapping):
            raise ArtifactDigestError("artifact digest entry is not an object")
        label = raw.get("path")
        kind = raw.get("type")
        if not isinstance(label, str) or not label:
            raise ArtifactDigestError("artifact digest entry has an invalid path")
        labels.append(label)
        encoded = label.encode()
        if kind == "file":
            child_sha = raw.get("sha256")
            child_size = raw.get("size_bytes")
            if not isinstance(child_sha, str) or re.fullmatch(r"[0-9a-f]{64}", child_sha) is None:
                raise ArtifactDigestError(f"invalid file digest for {label!r}")
            if type(child_size) is not int or child_size < 0:
                raise ArtifactDigestError(f"invalid file size for {label!r}")
            entries.append(DigestEntry(label, "file", child_sha, child_size))
            total_size += child_size
            if algorithm == TREE_DIGEST_ALGORITHM:
                digest.update(b"F\0" + encoded + b"\0" + child_sha.encode() + b"\0")
        elif kind == "directory" and algorithm == TREE_DIGEST_ALGORITHM:
            entries.append(DigestEntry(label, "directory"))
            digest.update(b"D\0" + encoded + b"\0")
        elif kind == "symlink" and algorithm == TREE_DIGEST_ALGORITHM:
            target = raw.get("link_target")
            if not isinstance(target, str):
                raise ArtifactDigestError(f"invalid symlink target for {label!r}")
            entries.append(DigestEntry(label, "symlink", link_target=target))
            digest.update(b"L\0" + encoded + b"\0" + target.encode() + b"\0")
        else:
            raise ArtifactDigestError(f"unsupported digest entry type {kind!r}")
    if labels != sorted(labels) or len(labels) != len(set(labels)):
        raise ArtifactDigestError("artifact digest paths must be sorted and unique")
    if total_size != expected_size:
        raise ArtifactDigestError("artifact digest byte count mismatch")
    if algorithm == TREE_DIGEST_ALGORITHM and digest.hexdigest() != expected_sha:
        raise ArtifactDigestError("artifact digest inventory SHA-256 mismatch")
    if algorithm == FILE_DIGEST_ALGORITHM and (
        len(entries) != 1
        or entries[0].path != "."
        or entries[0].sha256 != expected_sha
    ):
        raise ArtifactDigestError("file digest inventory mismatch")
    return ArtifactDigestDocument(
        observed_id,
        portable,
        observed_exclude,
        DigestResult(algorithm, expected_sha, expected_size, tuple(entries)),
    )
