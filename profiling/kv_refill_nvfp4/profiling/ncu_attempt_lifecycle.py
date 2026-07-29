#!/usr/bin/env python3
"""Fail-closed lifecycle operations for one NCU capture directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path


COMPLETE_MARKER = "capture_complete.json"
COMPLETE_MARKER_TEMP = "capture_complete.json.tmp"
PROTECTED_EVIDENCE = frozenset({COMPLETE_MARKER})
COMMON_GENERATED_FILES = frozenset(
    {
        "aggregate_metrics.json",
        "analysis.md",
        "capture_manifest.env",
        COMPLETE_MARKER_TEMP,
        "checkpoint_digest.json",
        "client.log",
        "details.err",
        "details.txt",
        "details.txt.gz",
        "engine_sha256.txt",
        "gpu_inventory.csv",
        "hardware_identity.txt",
        "launch_metrics.csv",
        "launch_metrics.json",
        "native_analysis.md",
        "native_export_options.txt",
        "ncu_capabilities.json",
        "ncu_help.txt",
        "ncu_metrics.err",
        "ncu_metrics.txt",
        "ncu_sections.err",
        "ncu_sections.txt",
        "ncu_sets.err",
        "ncu_sets.txt",
        "ncu_smoke.txt",
        "ncu_target_process.json",
        "ncu_target_shutdown.json",
        "ncu_version.txt",
        "per_kernel_summary.csv",
        "per_kernel_summary.err",
        "per_launch_metrics.csv",
        "per_launch_metrics.err",
        "profile_input_digest.json",
        "rank_device_0.json",
        "raw_report.json",
        "recommendations.txt",
        "requested_summary_metrics.txt",
        "resolved_summary_metrics.txt",
        "runtime_stack_identity.txt",
        "selector_validation.json",
        "server.log",
        "software_identity.txt",
        "source.csv",
        "source.err",
        "source.txt",
        "source_csv.err",
        "source_sha256.txt",
        "source_validation.err",
        "tokenizer_snapshot_digest.json",
        "unsupported_summary_metrics.txt",
        "veloq_status.json",
        "veloq_summary.err",
        "veloq_summary.json",
        "wan_snapshot_digest.json",
    }
)
MODULES = frozenset({"denoise", "refill", "seed"})
TARGET_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class AttemptLifecycleError(RuntimeError):
    """Raised when retry cleanup cannot be proven safe."""


def _resolved_paths(
    artifact_root: Path,
    run_dir: Path,
) -> tuple[Path, Path]:
    artifact_root = artifact_root.expanduser()
    run_dir = run_dir.expanduser()
    if not artifact_root.is_dir() or artifact_root.is_symlink():
        raise AttemptLifecycleError(
            f"artifact root must be an existing non-symlink directory: {artifact_root}"
        )
    root_resolved = artifact_root.resolve(strict=True)
    run_resolved = run_dir.resolve(strict=False)
    if run_resolved == root_resolved or root_resolved not in run_resolved.parents:
        raise AttemptLifecycleError(
            f"run directory must resolve strictly below artifact root: {run_dir}"
        )
    if run_dir.is_symlink():
        raise AttemptLifecycleError(f"run directory cannot be a symlink: {run_dir}")
    return root_resolved, run_resolved


def _validate_contract_layout(
    *,
    root_resolved: Path,
    run_resolved: Path,
    target_id: str | None,
    cache_experiment: bool,
    cache_control: str,
) -> None:
    if target_id is None:
        return
    if TARGET_ID_PATTERN.fullmatch(target_id) is None:
        raise AttemptLifecycleError(f"invalid NCU target id: {target_id!r}")
    relative = run_resolved.relative_to(root_resolved)
    if cache_experiment:
        expected = ("ncu", "cache-sensitivity", "captures", cache_control)
    else:
        expected = ("ncu", "captures", target_id)
    if tuple(relative.parts[-len(expected) :]) != expected:
        suffix = "/".join(expected)
        raise AttemptLifecycleError(
            f"contract capture RUN_DIR must end in {suffix}: {run_resolved}"
        )


def _validated_run_dir(
    *,
    artifact_root: Path,
    run_dir: Path,
    target_id: str | None,
    cache_experiment: bool,
    cache_control: str,
) -> Path:
    if cache_control not in {"all", "none"}:
        raise AttemptLifecycleError(
            f"cache control must be all or none (got {cache_control!r})"
        )
    root_resolved, run_resolved = _resolved_paths(artifact_root, run_dir)
    _validate_contract_layout(
        root_resolved=root_resolved,
        run_resolved=run_resolved,
        target_id=target_id,
        cache_experiment=cache_experiment,
        cache_control=cache_control,
    )
    return run_resolved


def _generated_files(module: str) -> frozenset[str]:
    if module not in MODULES:
        raise AttemptLifecycleError(f"invalid NCU module: {module!r}")
    return COMMON_GENERATED_FILES | {f"ncu_unified_{module}.ncu-rep"}


def prepare_run_dir(
    *,
    artifact_root: Path,
    run_dir: Path,
    module: str,
    target_id: str | None = None,
    cache_experiment: bool = False,
    cache_control: str = "all",
) -> tuple[str, ...]:
    """Create an empty capture directory or remove one proven failed attempt.

    Every existing entry is validated before any unlink. Unknown entries,
    non-regular files, symlinks, and accepted-output indicators fail closed.
    """

    run_resolved = _validated_run_dir(
        artifact_root=artifact_root,
        run_dir=run_dir,
        target_id=target_id,
        cache_experiment=cache_experiment,
        cache_control=cache_control,
    )
    allowed = _generated_files(module)
    if not run_resolved.exists():
        run_resolved.mkdir(parents=True)
        return ()
    if not run_resolved.is_dir() or run_resolved.is_symlink():
        raise AttemptLifecycleError(
            f"run directory must be a non-symlink directory: {run_resolved}"
        )

    validated: list[tuple[Path, int, int]] = []
    for entry in sorted(run_resolved.iterdir(), key=lambda item: item.name):
        entry_stat = entry.lstat()
        if entry.name in PROTECTED_EVIDENCE:
            raise AttemptLifecycleError(
                f"refusing to replace accepted/finalized NCU evidence: {entry}"
            )
        if entry.name not in allowed:
            raise AttemptLifecycleError(
                f"refusing retry cleanup with unknown RUN_DIR entry: {entry}"
            )
        if not stat.S_ISREG(entry_stat.st_mode):
            raise AttemptLifecycleError(
                f"retry cleanup accepts regular files only: {entry}"
            )
        validated.append((entry, entry_stat.st_dev, entry_stat.st_ino))

    # Recheck identities before mutation. This does not make concurrent writers
    # supported; it makes an observed race fail rather than follow a replacement.
    for entry, expected_device, expected_inode in validated:
        current = entry.lstat()
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_dev != expected_device
            or current.st_ino != expected_inode
        ):
            raise AttemptLifecycleError(
                f"RUN_DIR entry changed during retry validation: {entry}"
            )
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
    if size <= 0:
        raise AttemptLifecycleError(f"completion requires a nonempty file: {path}")
    return {"filename": path.name, "sha256": digest.hexdigest(), "size_bytes": size}


def mark_complete(
    *,
    artifact_root: Path,
    run_dir: Path,
    module: str,
    target_id: str | None = None,
    cache_experiment: bool = False,
    cache_control: str = "all",
    contract_sha256: str = "",
) -> Path:
    """Atomically commit a validated marker after all capture exports pass."""

    run_resolved = _validated_run_dir(
        artifact_root=artifact_root,
        run_dir=run_dir,
        target_id=target_id,
        cache_experiment=cache_experiment,
        cache_control=cache_control,
    )
    if module not in MODULES:
        raise AttemptLifecycleError(f"invalid NCU module: {module!r}")
    if target_id is not None and SHA256_PATTERN.fullmatch(contract_sha256) is None:
        raise AttemptLifecycleError(
            "contract capture completion requires a lowercase contract SHA-256"
        )
    if target_id is None and contract_sha256:
        raise AttemptLifecycleError(
            "manual capture completion cannot declare a target contract SHA-256"
        )

    metadata_path = run_resolved / "raw_report.json"
    report_path = run_resolved / f"ncu_unified_{module}.ncu-rep"
    metadata_identity = _file_identity(metadata_path)
    report_identity = _file_identity(report_path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AttemptLifecycleError(
            f"raw report metadata is unreadable or invalid: {metadata_path}"
        ) from error
    if (
        metadata.get("schema_version") != 1
        or metadata.get("filename") != report_identity["filename"]
        or metadata.get("sha256") != report_identity["sha256"]
        or metadata.get("size_bytes") != report_identity["size_bytes"]
    ):
        raise AttemptLifecycleError(
            "raw_report.json does not bind the finalized native NCU report"
        )
    normalized = metadata.get("normalized_capture_configuration")
    if (
        not isinstance(normalized, dict)
        or normalized.get("ncu_wrapper_native_rc") != "0"
        or normalized.get("target_shutdown_policy") != "exact-pidfd-TERM"
    ):
        raise AttemptLifecycleError(
            "raw_report.json does not bind successful native NCU-wrapper "
            "completion and exact target shutdown"
        )
    reopen = metadata.get("native_reopen")
    if not isinstance(reopen, dict) or reopen.get("status") != "verified":
        raise AttemptLifecycleError(
            "raw_report.json does not prove the finalized NCU report reopened natively"
        )
    target_process_identity = _file_identity(
        run_resolved / "ncu_target_process.json"
    )
    target_shutdown_identity = _file_identity(
        run_resolved / "ncu_target_shutdown.json"
    )
    if (
        normalized.get("ncu_target_process_sha256")
        != target_process_identity["sha256"]
        or normalized.get("ncu_target_shutdown_sha256")
        != target_shutdown_identity["sha256"]
    ):
        raise AttemptLifecycleError(
            "raw_report.json does not bind the exact target-process artifacts"
        )
    binding = metadata.get("artifact_binding")
    capture_policy = (
        binding.get("capture_policy_artifacts")
        if isinstance(binding, dict)
        else None
    )
    expected_target_bindings = {
        "target_process_identity": {
            **target_process_identity,
            "authority": "capture-policy-exact-target-process-identity",
        },
        "target_process_shutdown": {
            **target_shutdown_identity,
            "authority": "capture-policy-exact-target-shutdown-record",
        },
    }
    if not isinstance(capture_policy, dict) or any(
        capture_policy.get(role) != expected
        for role, expected in expected_target_bindings.items()
    ):
        raise AttemptLifecycleError(
            "raw_report.json artifact binding does not retain the exact "
            "target-process identity and shutdown records"
        )

    marker = run_resolved / COMPLETE_MARKER
    marker_temp = run_resolved / COMPLETE_MARKER_TEMP
    payload = {
        "schema_version": 1,
        "status": "complete",
        "module": module,
        "target_id": target_id,
        "contract_sha256": contract_sha256 or None,
        "ncu_wrapper_native_rc": 0,
        "raw_report_metadata": metadata_identity,
        "native_report": report_identity,
    }
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(marker_temp, flags, 0o644)
    except FileExistsError as error:
        raise AttemptLifecycleError(
            f"completion marker temporary file already exists: {marker_temp}"
        ) from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Same-directory hard-link publication is atomic and never replaces
            # an existing marker. The temp inode is complete and fsynced first.
            os.link(marker_temp, marker, follow_symlinks=False)
        except FileExistsError as error:
            raise AttemptLifecycleError(
                f"completion marker already exists; refusing overwrite: {marker}"
            ) from error
        directory_flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            directory_flags |= os.O_DIRECTORY
        directory_fd = os.open(run_resolved, directory_flags)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        # Normal Python failures remove the incomplete temp. A hard process/node
        # interruption can leave this exact allowlisted temp for safe retry.
        try:
            marker_temp.unlink()
        except FileNotFoundError:
            pass
    return marker


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-run-dir", "mark-complete"):
        command = commands.add_parser(name)
        command.add_argument("--artifact-root", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--module", choices=sorted(MODULES), required=True)
        command.add_argument("--target-id")
        command.add_argument(
            "--cache-experiment",
            choices=("true", "false"),
            default="false",
        )
        command.add_argument(
            "--cache-control",
            choices=("all", "none"),
            default="all",
        )
        if name == "mark-complete":
            command.add_argument("--contract-sha256", default="")
    return parser


def main() -> int:
    args = _parser().parse_args()
    common = {
        "artifact_root": args.artifact_root,
        "run_dir": args.run_dir,
        "module": args.module,
        "target_id": args.target_id,
        "cache_experiment": args.cache_experiment == "true",
        "cache_control": args.cache_control,
    }
    try:
        if args.command == "prepare-run-dir":
            removed = prepare_run_dir(**common)
            if removed:
                print(
                    "NCU_RETRY_CLEANUP removed_known_files="
                    + ",".join(removed)
                )
            else:
                print("NCU_RETRY_CLEANUP clean_run_dir")
        else:
            marker = mark_complete(
                **common,
                contract_sha256=args.contract_sha256,
            )
            print(f"NCU_CAPTURE_COMMITTED marker={marker}")
    except AttemptLifecycleError as error:
        print(f"FATAL: {error}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
