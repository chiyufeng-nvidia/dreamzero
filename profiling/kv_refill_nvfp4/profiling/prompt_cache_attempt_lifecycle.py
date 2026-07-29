#!/usr/bin/env python3
"""Fail-closed lifecycle operations for the prompt-cache A/B stage output."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path


COMPLETE_MARKER = "prompt_cache_complete.json"
GENERATED_FILES = frozenset(
    {
        "compare_rank0.log",
        "compare_rank1.log",
        "config.env",
        "engine_sha256.txt",
        "gpus.csv",
        "gpus.err",
        "prompt_cache_off.log",
        "prompt_cache_on.log",
        "prompt_cache_timing.json",
        "prompt_cache_timing.md",
        "servingsim_prompt_cache_off.npz",
        "servingsim_prompt_cache_off_rank1.npz",
        "servingsim_prompt_cache_on.npz",
        "servingsim_prompt_cache_on_rank1.npz",
        "source_sha256.txt",
        "timing_parser.log",
        "timing_summary.json",
        "timing_summary_generic.md",
    }
)
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class AttemptLifecycleError(RuntimeError):
    """Raised when retry cleanup or completion cannot be proven safe."""


def _resolved_paths(
    artifact_root: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    artifact_root = artifact_root.expanduser()
    output_dir = output_dir.expanduser()
    if not artifact_root.is_dir() or artifact_root.is_symlink():
        raise AttemptLifecycleError(
            "artifact root must be an existing non-symlink directory: "
            f"{artifact_root}"
        )
    root_resolved = artifact_root.resolve(strict=True)
    output_resolved = output_dir.resolve(strict=False)
    if output_resolved == root_resolved or root_resolved not in output_resolved.parents:
        raise AttemptLifecycleError(
            "prompt-cache output must resolve strictly below artifact root: "
            f"{output_dir}"
        )
    if output_dir.is_symlink():
        raise AttemptLifecycleError(
            f"prompt-cache output cannot be a symlink: {output_dir}"
        )
    return root_resolved, output_resolved


def _validated_output_dir(
    *,
    artifact_root: Path,
    output_dir: Path,
    manual_output: Path | None,
) -> Path:
    root_resolved, output_resolved = _resolved_paths(artifact_root, output_dir)
    relative = output_resolved.relative_to(root_resolved)
    parts = relative.parts
    workflow_layout = (
        len(parts) == 4
        and parts[0:2] == ("dreamzero", "runs")
        and RUN_ID_PATTERN.fullmatch(parts[2]) is not None
        and parts[3] == "prompt-cache-ab"
    )
    manual_layout = False
    if manual_output is not None:
        _, manual_resolved = _resolved_paths(artifact_root, manual_output)
        manual_layout = output_resolved == manual_resolved
    if not workflow_layout and not manual_layout:
        raise AttemptLifecycleError(
            "prompt-cache output must be the canonical "
            "dreamzero/runs/<run-id>/prompt-cache-ab stage directory or the "
            f"exact declared manual output: {output_resolved}"
        )
    return output_resolved


def _validated_entries(
    output_dir: Path,
    *,
    allow_complete_marker: bool,
) -> list[tuple[Path, int, int]]:
    validated: list[tuple[Path, int, int]] = []
    allowed = GENERATED_FILES | (
        {COMPLETE_MARKER} if allow_complete_marker else set()
    )
    for entry in sorted(output_dir.iterdir(), key=lambda item: item.name):
        entry_stat = entry.lstat()
        if entry.name == COMPLETE_MARKER and not allow_complete_marker:
            raise AttemptLifecycleError(
                "refusing to replace accepted prompt-cache evidence: "
                f"{entry}"
            )
        if entry.name not in allowed:
            raise AttemptLifecycleError(
                "refusing retry cleanup with unknown prompt-cache output entry: "
                f"{entry}"
            )
        if not stat.S_ISREG(entry_stat.st_mode):
            raise AttemptLifecycleError(
                "prompt-cache lifecycle accepts regular files only: "
                f"{entry}"
            )
        validated.append((entry, entry_stat.st_dev, entry_stat.st_ino))
    return validated


def _recheck_entries(entries: list[tuple[Path, int, int]]) -> None:
    for entry, expected_device, expected_inode in entries:
        current = entry.lstat()
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_dev != expected_device
            or current.st_ino != expected_inode
        ):
            raise AttemptLifecycleError(
                "prompt-cache output entry changed during lifecycle validation: "
                f"{entry}"
            )


def prepare_output_dir(
    *,
    artifact_root: Path,
    output_dir: Path,
    manual_output: Path | None = None,
) -> tuple[str, ...]:
    """Create an empty stage directory or clear one proven failed attempt."""

    output_resolved = _validated_output_dir(
        artifact_root=artifact_root,
        output_dir=output_dir,
        manual_output=manual_output,
    )
    if not output_resolved.exists():
        output_resolved.mkdir(parents=True)
        return ()
    if not output_resolved.is_dir() or output_resolved.is_symlink():
        raise AttemptLifecycleError(
            "prompt-cache output must be a non-symlink directory: "
            f"{output_resolved}"
        )

    validated = _validated_entries(
        output_resolved, allow_complete_marker=False
    )
    _recheck_entries(validated)
    for entry, _, _ in validated:
        entry.unlink()
    return tuple(entry.name for entry, _, _ in validated)


def _file_identity(path: Path) -> dict[str, str | int]:
    if not path.is_file() or path.is_symlink():
        raise AttemptLifecycleError(
            f"completion requires a non-symlink regular file: {path}"
        )
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {
        "filename": path.name,
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }


def _read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise AttemptLifecycleError(
            f"cannot read prompt-cache completion configuration: {path}"
        ) from error
    for line_number, line in enumerate(lines, 1):
        if not line or "=" not in line:
            raise AttemptLifecycleError(
                "prompt-cache completion config line "
                f"{line_number} is not key=value"
            )
        key, value = line.split("=", 1)
        if not key or key in values:
            raise AttemptLifecycleError(
                "prompt-cache completion config line "
                f"{line_number} has an empty/duplicate key"
            )
        values[key] = value
    return values


def mark_complete(
    *,
    artifact_root: Path,
    output_dir: Path,
    manual_output: Path | None = None,
) -> Path:
    """Atomically commit a marker after the complete output inventory exists."""

    output_resolved = _validated_output_dir(
        artifact_root=artifact_root,
        output_dir=output_dir,
        manual_output=manual_output,
    )
    if not output_resolved.is_dir() or output_resolved.is_symlink():
        raise AttemptLifecycleError(
            "prompt-cache output must be a non-symlink directory: "
            f"{output_resolved}"
        )
    entries = _validated_entries(
        output_resolved, allow_complete_marker=False
    )
    observed = {entry.name for entry, _, _ in entries}
    if observed != GENERATED_FILES:
        missing = sorted(GENERATED_FILES - observed)
        raise AttemptLifecycleError(
            f"prompt-cache completion output inventory is incomplete: {missing}"
        )
    _recheck_entries(entries)

    config = _read_env(output_resolved / "config.env")
    if (
        config.get("stage_id") != "prompt-cache-ab"
        or config.get("output_dir") != str(output_resolved)
        or not config.get("utc_finish")
    ):
        raise AttemptLifecycleError(
            "prompt-cache completion configuration does not bind the stage, "
            "resolved output directory, and finish time"
        )

    identities = [
        _file_identity(entry)
        for entry, _, _ in entries
    ]
    marker = output_resolved / COMPLETE_MARKER
    payload = {
        "schema_version": 1,
        "status": "complete",
        "stage_id": "prompt-cache-ab",
        "output_dir": str(output_resolved),
        "artifacts": identities,
    }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{COMPLETE_MARKER}.", dir=output_resolved
    )
    temporary_exists = True
    try:
        os.fchmod(descriptor, 0o644)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary_name, marker)
        except FileExistsError as error:
            raise AttemptLifecycleError(
                f"completion marker already exists; refusing overwrite: {marker}"
            ) from error
        except OSError as error:
            raise AttemptLifecycleError(
                f"cannot publish prompt-cache completion marker: {error}"
            ) from error
        os.unlink(temporary_name)
        temporary_exists = False
        try:
            directory_fd = os.open(output_resolved, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary_exists:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
    return marker


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-output-dir", "mark-complete"):
        command = commands.add_parser(name)
        command.add_argument("--artifact-root", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--manual-output", type=Path)
    return parser


def main() -> int:
    args = _parser().parse_args()
    common = {
        "artifact_root": args.artifact_root,
        "output_dir": args.output_dir,
        "manual_output": args.manual_output,
    }
    try:
        if args.command == "prepare-output-dir":
            removed = prepare_output_dir(**common)
            if removed:
                print(
                    "PROMPT_CACHE_RETRY_CLEANUP removed_known_files="
                    + ",".join(removed)
                )
            else:
                print("PROMPT_CACHE_RETRY_CLEANUP clean_output_dir")
        else:
            marker = mark_complete(**common)
            print(f"PROMPT_CACHE_OUTPUT_COMMITTED marker={marker}")
    except AttemptLifecycleError as error:
        print(f"FATAL: {error}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
