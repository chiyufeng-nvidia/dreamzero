#!/usr/bin/env python3
"""Fail-closed retry lifecycle for unified ONNX and TensorRT build outputs."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any


RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
VARIANT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
PARTIAL_SUFFIX_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
EXTERNAL_DATA_FILENAME = "CausalWanModel.onnx_data"
INTERMEDIATE_ONNX_FILENAME = "CausalWanModel.onnx"
MANIFEST_FILENAME = "build_manifest.env"
INVENTORY_FILENAME = "onnx_sha256.txt"


class BuildAttemptError(RuntimeError):
    """Raised when build retry cleanup cannot be proven safe."""


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path.expanduser())))


def _require_safe_components(
    *,
    root: Path,
    target: Path,
    label: str,
    leaf_may_be_file: bool = False,
) -> None:
    """Reject aliases and special components below an already trusted root."""

    root_absolute = _absolute(root)
    target_absolute = _absolute(target)
    try:
        relative = target_absolute.relative_to(root_absolute)
    except ValueError as error:
        raise BuildAttemptError(
            f"{label} must be located below {root_absolute}: {target}"
        ) from error
    if relative == Path("."):
        return

    current = root_absolute
    for index, component in enumerate(relative.parts):
        current /= component
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            # Normalized paths cannot have an existing descendant below a
            # missing component, so there is nothing further to validate.
            break
        except OSError as error:
            raise BuildAttemptError(
                f"cannot inspect {label} component {current}: {error}"
            ) from error
        if stat.S_ISLNK(metadata.st_mode):
            raise BuildAttemptError(
                f"{label} cannot traverse a symlink below its trusted root: {current}"
            )
        is_leaf = index == len(relative.parts) - 1
        if stat.S_ISDIR(metadata.st_mode):
            continue
        if is_leaf and leaf_may_be_file and stat.S_ISREG(metadata.st_mode):
            continue
        raise BuildAttemptError(
            f"{label} component must be a real directory"
            + (" or regular-file leaf" if leaf_may_be_file else "")
            + f": {current}"
        )


def _expected_filenames(export_mode: str, variant: str) -> tuple[str, str]:
    if VARIANT_PATTERN.fullmatch(variant) is None:
        raise BuildAttemptError(f"invalid build variant: {variant!r}")
    if export_mode == "unified":
        return (
            "WanModel_unified_nvfp4.onnx",
            f"WanModel_unified_nvfp4_{variant}.trt",
        )
    if export_mode == "refill_v5":
        return (
            f"WanModel_refill_{variant}.onnx",
            f"WanModel_refill_{variant}.trt",
        )
    if export_mode == "v6":
        return (
            f"WanModel_unified_{variant}.onnx",
            f"WanModel_unified_{variant}.trt",
        )
    raise BuildAttemptError(f"invalid export mode: {export_mode!r}")


def _validate_kv_min(kv_min: str) -> None:
    if re.fullmatch(r"0|[1-9][0-9]*", kv_min) is None:
        raise BuildAttemptError(
            f"KV_MIN must be a canonical non-negative integer: {kv_min!r}"
        )


def _resolved_child(root: Path, child: Path, label: str) -> tuple[Path, Path]:
    root = root.expanduser()
    child = child.expanduser()
    if not root.is_dir() or root.is_symlink():
        raise BuildAttemptError(
            f"artifact root must be an existing non-symlink directory: {root}"
        )
    _require_safe_components(root=root, target=child, label=label)
    root_resolved = root.resolve(strict=True)
    child_resolved = child.resolve(strict=False)
    if child_resolved == root_resolved or root_resolved not in child_resolved.parents:
        raise BuildAttemptError(
            f"{label} must resolve strictly below artifact root: {child}"
        )
    if child.is_symlink():
        raise BuildAttemptError(f"{label} cannot be a symlink: {child}")
    return root_resolved, child_resolved


def _validated_paths(
    *,
    artifact_root: Path,
    run_dir: Path,
    onnx_path: Path,
    engine_path: Path,
    export_mode: str,
    variant: str,
    manual_run_dir: Path | None,
) -> tuple[Path, Path, Path]:
    onnx_name, engine_name = _expected_filenames(export_mode, variant)
    root_resolved, run_resolved = _resolved_child(
        artifact_root, run_dir, "build RUN_DIR"
    )
    relative = run_resolved.relative_to(root_resolved)
    parts = relative.parts
    workflow_layout = (
        len(parts) == 4
        and parts[0:2] == ("dreamzero", "runs")
        and RUN_ID_PATTERN.fullmatch(parts[2]) is not None
        and parts[3] == "build"
    )
    manual_layout = False
    if manual_run_dir is not None:
        _, manual_resolved = _resolved_child(
            artifact_root, manual_run_dir, "manual build directory"
        )
        manual_layout = run_resolved == manual_resolved
    if not workflow_layout and not manual_layout:
        raise BuildAttemptError(
            "build RUN_DIR must be the canonical "
            "dreamzero/runs/<run-id>/build directory or the exact declared "
            f"manual build directory: {run_resolved}"
        )

    onnx_locator = onnx_path.expanduser()
    engine_locator = engine_path.expanduser()
    _require_safe_components(
        root=run_dir,
        target=onnx_locator,
        label="ONNX path",
        leaf_may_be_file=True,
    )
    _require_safe_components(
        root=run_dir,
        target=engine_locator,
        label="engine path",
        leaf_may_be_file=True,
    )
    onnx_resolved = onnx_locator.resolve(strict=False)
    engine_resolved = engine_locator.resolve(strict=False)
    expected_onnx = run_resolved / f"exp_{variant}" / onnx_name
    expected_engine = run_resolved / engine_name
    if onnx_resolved != expected_onnx:
        raise BuildAttemptError(
            f"ONNX path must be the exact build output {expected_onnx}: {onnx_path}"
        )
    if engine_resolved != expected_engine:
        raise BuildAttemptError(
            f"engine path must be the exact build output {expected_engine}: {engine_path}"
        )
    return run_resolved, onnx_resolved, engine_resolved


def _entry_identity(path: Path) -> tuple[Path, int, int, int, int]:
    metadata = path.lstat()
    return (
        path,
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
    )


def _recheck(entries: list[tuple[Path, int, int, int, int]]) -> None:
    for path, device, inode, size, modified_ns in entries:
        current = path.lstat()
        if (
            current.st_dev != device
            or current.st_ino != inode
            or current.st_size != size
            or current.st_mtime_ns != modified_ns
        ):
            raise BuildAttemptError(
                f"build output changed during retry validation: {path}"
            )


def _scan_outputs(
    *,
    run_dir: Path,
    onnx_path: Path,
    engine_path: Path,
) -> tuple[
    list[tuple[Path, int, int, int, int]],
    list[Path],
    list[Path],
]:
    onnx_dir = onnx_path.parent
    allowed_top = {
        onnx_dir.name,
        INVENTORY_FILENAME,
        engine_path.name,
        f"{engine_path.name}.sha256",
        MANIFEST_FILENAME,
    }
    identities: list[tuple[Path, int, int, int, int]] = []
    engine_partials: list[Path] = []
    inventory_temporaries: list[Path] = []
    for entry in sorted(run_dir.iterdir(), key=lambda item: item.name):
        metadata = entry.lstat()
        if entry.name == onnx_dir.name:
            if not stat.S_ISDIR(metadata.st_mode):
                raise BuildAttemptError(
                    f"ONNX bundle path must be a real directory: {entry}"
                )
        elif entry.name.startswith(f"{engine_path.name}.partial."):
            suffix = entry.name.removeprefix(f"{engine_path.name}.partial.")
            if PARTIAL_SUFFIX_PATTERN.fullmatch(suffix) is None:
                raise BuildAttemptError(
                    f"engine partial has an unsafe suffix: {entry}"
                )
            if not stat.S_ISREG(metadata.st_mode):
                raise BuildAttemptError(
                    f"engine partial must be a regular file: {entry}"
                )
            engine_partials.append(entry)
        elif entry.name.startswith(f"{engine_path.name}.sha256.partial."):
            suffix = entry.name.removeprefix(
                f"{engine_path.name}.sha256.partial."
            )
            if PARTIAL_SUFFIX_PATTERN.fullmatch(suffix) is None:
                raise BuildAttemptError(
                    f"engine sidecar partial has an unsafe suffix: {entry}"
                )
            if not stat.S_ISREG(metadata.st_mode):
                raise BuildAttemptError(
                    f"engine sidecar partial must be a regular file: {entry}"
                )
            engine_partials.append(entry)
        elif entry.name.startswith(f"{MANIFEST_FILENAME}.partial."):
            suffix = entry.name.removeprefix(f"{MANIFEST_FILENAME}.partial.")
            if PARTIAL_SUFFIX_PATTERN.fullmatch(suffix) is None:
                raise BuildAttemptError(
                    f"build manifest partial has an unsafe suffix: {entry}"
                )
            if not stat.S_ISREG(metadata.st_mode):
                raise BuildAttemptError(
                    f"build manifest partial must be a regular file: {entry}"
                )
            engine_partials.append(entry)
        elif entry.name.startswith(".onnx_inventory.current."):
            suffix = entry.name.removeprefix(".onnx_inventory.current.")
            if PARTIAL_SUFFIX_PATTERN.fullmatch(suffix) is None:
                raise BuildAttemptError(
                    f"ONNX inventory temporary has an unsafe suffix: {entry}"
                )
            if not stat.S_ISREG(metadata.st_mode):
                raise BuildAttemptError(
                    f"ONNX inventory temporary must be a regular file: {entry}"
                )
            inventory_temporaries.append(entry)
        elif entry.name not in allowed_top:
            raise BuildAttemptError(
                f"refusing retry cleanup with unexpected build entry: {entry}"
            )
        elif not stat.S_ISREG(metadata.st_mode):
            raise BuildAttemptError(
                f"build output must be a regular file: {entry}"
            )
        identities.append(_entry_identity(entry))

    if onnx_dir.is_dir() and not onnx_dir.is_symlink():
        allowed_onnx = {
            onnx_path.name,
            INTERMEDIATE_ONNX_FILENAME,
            EXTERNAL_DATA_FILENAME,
        }
        for entry in sorted(onnx_dir.iterdir(), key=lambda item: item.name):
            metadata = entry.lstat()
            if entry.name not in allowed_onnx:
                raise BuildAttemptError(
                    f"refusing retry cleanup with unexpected ONNX bundle entry: {entry}"
                )
            if not stat.S_ISREG(metadata.st_mode):
                raise BuildAttemptError(
                    f"ONNX bundle entries must be regular files: {entry}"
                )
            identities.append(_entry_identity(entry))
    return identities, engine_partials, inventory_temporaries


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_onnx_bundle(
    run_dir: Path,
    onnx_path: Path,
) -> dict[str, Any] | None:
    inventory = run_dir / INVENTORY_FILENAME
    external_data = onnx_path.parent / EXTERNAL_DATA_FILENAME
    expected_files = (external_data, onnx_path)
    if (
        not inventory.is_file()
        or inventory.is_symlink()
        or any(
            not path.is_file() or path.is_symlink() or path.stat().st_size <= 0
            for path in expected_files
        )
    ):
        return None
    observed_names = {
        path.name for path in onnx_path.parent.iterdir()
    }
    if observed_names != {path.name for path in expected_files}:
        return None
    rows = [
        f"{_sha256(path)}  {path.name}\n"
        for path in sorted(expected_files, key=lambda item: item.name)
    ]
    expected_inventory = "".join(rows).encode("utf-8")
    try:
        observed_inventory = inventory.read_bytes()
    except OSError:
        return None
    if observed_inventory != expected_inventory:
        return None
    return {
        "onnx_sha256": _sha256(onnx_path),
        "onnx_bundle_sha256": hashlib.sha256(expected_inventory).hexdigest(),
    }


def _read_manifest(path: Path) -> dict[str, str] | None:
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    for line in lines:
        if not line or "=" not in line:
            return None
        key, value = line.split("=", 1)
        if not key or key in values:
            return None
        values[key] = value
    return values


def _verified_engine_publication(
    *,
    run_dir: Path,
    engine_path: Path,
    export_mode: str,
    variant: str,
    kv_min: str,
    onnx_identity: dict[str, Any] | None,
) -> dict[str, str] | None:
    sidecar = Path(f"{engine_path}.sha256")
    manifest_path = run_dir / MANIFEST_FILENAME
    if (
        onnx_identity is None
        or not engine_path.is_file()
        or engine_path.is_symlink()
        or engine_path.stat().st_size <= 0
        or not sidecar.is_file()
        or sidecar.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.is_symlink()
    ):
        return None
    engine_sha256 = _sha256(engine_path)
    try:
        sidecar_text = sidecar.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None
    if sidecar_text != f"{engine_sha256}  {engine_path}\n":
        return None
    manifest = _read_manifest(manifest_path)
    expected_keys = {
        "run_id",
        "export_mode",
        "variant",
        "kv_min",
        "onnx_sha256",
        "onnx_bundle_sha256",
        "engine_sha256",
    }
    if (
        manifest is None
        or set(manifest) != expected_keys
        or RUN_ID_PATTERN.fullmatch(manifest["run_id"]) is None
        or manifest["export_mode"] != export_mode
        or manifest["variant"] != variant
        or manifest["kv_min"] != kv_min
        or manifest["onnx_sha256"] != onnx_identity["onnx_sha256"]
        or manifest["onnx_bundle_sha256"]
        != onnx_identity["onnx_bundle_sha256"]
        or manifest["engine_sha256"] != engine_sha256
    ):
        return None
    return {
        "engine_sha256": engine_sha256,
        "onnx_sha256": str(onnx_identity["onnx_sha256"]),
        "onnx_bundle_sha256": str(onnx_identity["onnx_bundle_sha256"]),
    }


def prepare_build_outputs(
    *,
    artifact_root: Path,
    run_dir: Path,
    onnx_path: Path,
    engine_path: Path,
    export_mode: str,
    variant: str,
    kv_min: str,
    manual_run_dir: Path | None = None,
) -> dict[str, Any]:
    """Preserve only a verified ONNX bundle and clear exact build residue."""

    _validate_kv_min(kv_min)
    run_resolved, onnx_resolved, engine_resolved = _validated_paths(
        artifact_root=artifact_root,
        run_dir=run_dir,
        onnx_path=onnx_path,
        engine_path=engine_path,
        export_mode=export_mode,
        variant=variant,
        manual_run_dir=manual_run_dir,
    )
    if not run_resolved.exists():
        run_resolved.mkdir(parents=True)
    if not run_resolved.is_dir() or run_resolved.is_symlink():
        raise BuildAttemptError(
            f"build RUN_DIR must be a non-symlink directory: {run_resolved}"
        )

    identities, engine_partials, inventory_temporaries = _scan_outputs(
        run_dir=run_resolved,
        onnx_path=onnx_resolved,
        engine_path=engine_resolved,
    )
    onnx_identity = _verified_onnx_bundle(run_resolved, onnx_resolved)
    engine_identity = _verified_engine_publication(
        run_dir=run_resolved,
        engine_path=engine_resolved,
        export_mode=export_mode,
        variant=variant,
        kv_min=kv_min,
        onnx_identity=onnx_identity,
    )
    _recheck(identities)

    removed: list[str] = []
    for path in sorted(
        (*engine_partials, *inventory_temporaries),
        key=lambda item: item.name,
    ):
        path.unlink()
        removed.append(path.relative_to(run_resolved).as_posix())

    publication_paths = (
        engine_resolved,
        Path(f"{engine_resolved}.sha256"),
        run_resolved / MANIFEST_FILENAME,
    )
    publication_present = any(path.exists() for path in publication_paths)
    for path in publication_paths:
        if path.exists():
            path.unlink()
            removed.append(path.relative_to(run_resolved).as_posix())

    if onnx_identity is None:
        if onnx_resolved.parent.is_dir():
            for path in sorted(
                onnx_resolved.parent.iterdir(), key=lambda item: item.name
            ):
                path.unlink()
                removed.append(path.relative_to(run_resolved).as_posix())
        inventory = run_resolved / INVENTORY_FILENAME
        if inventory.exists():
            inventory.unlink()
            removed.append(inventory.name)
        onnx_status = "reset-for-export"
    else:
        onnx_status = "verified-reuse"
    onnx_resolved.parent.mkdir(exist_ok=True)

    return {
        "onnx_status": onnx_status,
        "engine_status": (
            "removed-verified-publication"
            if engine_identity is not None
            else "removed-incomplete-publication"
            if publication_present
            else "no-publication"
        ),
        "removed": sorted(removed),
    }


def validate_complete_build(
    *,
    artifact_root: Path,
    run_dir: Path,
    onnx_path: Path,
    engine_path: Path,
    export_mode: str,
    variant: str,
    kv_min: str,
    manual_run_dir: Path | None = None,
) -> dict[str, str]:
    """Validate the exact final ONNX, engine, sidecar, and manifest closure."""

    _validate_kv_min(kv_min)
    run_resolved, onnx_resolved, engine_resolved = _validated_paths(
        artifact_root=artifact_root,
        run_dir=run_dir,
        onnx_path=onnx_path,
        engine_path=engine_path,
        export_mode=export_mode,
        variant=variant,
        manual_run_dir=manual_run_dir,
    )
    if not run_resolved.is_dir() or run_resolved.is_symlink():
        raise BuildAttemptError(
            f"build RUN_DIR must be a non-symlink directory: {run_resolved}"
        )
    identities, engine_partials, inventory_temporaries = _scan_outputs(
        run_dir=run_resolved,
        onnx_path=onnx_resolved,
        engine_path=engine_resolved,
    )
    if engine_partials or inventory_temporaries:
        raise BuildAttemptError(
            "complete build cannot retain engine/inventory temporary files"
        )
    expected_top = {
        onnx_resolved.parent.name,
        INVENTORY_FILENAME,
        engine_resolved.name,
        f"{engine_resolved.name}.sha256",
        MANIFEST_FILENAME,
    }
    if {path.name for path in run_resolved.iterdir()} != expected_top:
        raise BuildAttemptError("complete build has an invalid top-level inventory")
    onnx_identity = _verified_onnx_bundle(run_resolved, onnx_resolved)
    if onnx_identity is None:
        raise BuildAttemptError("complete build lacks a verified ONNX bundle")
    engine_identity = _verified_engine_publication(
        run_dir=run_resolved,
        engine_path=engine_resolved,
        export_mode=export_mode,
        variant=variant,
        kv_min=kv_min,
        onnx_identity=onnx_identity,
    )
    if engine_identity is None:
        raise BuildAttemptError(
            "complete build engine publication is not content-bound"
        )
    _recheck(identities)
    return engine_identity


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-build-outputs", "validate-complete-build"):
        command = commands.add_parser(name)
        command.add_argument("--artifact-root", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--onnx-path", type=Path, required=True)
        command.add_argument("--engine-path", type=Path, required=True)
        command.add_argument(
            "--export-mode",
            choices=("unified", "refill_v5", "v6"),
            required=True,
        )
        command.add_argument("--variant", required=True)
        command.add_argument("--kv-min", required=True)
        command.add_argument("--manual-run-dir", type=Path)
    return parser


def main() -> int:
    args = _parser().parse_args()
    common = {
        "artifact_root": args.artifact_root,
        "run_dir": args.run_dir,
        "onnx_path": args.onnx_path,
        "engine_path": args.engine_path,
        "export_mode": args.export_mode,
        "variant": args.variant,
        "kv_min": args.kv_min,
        "manual_run_dir": args.manual_run_dir,
    }
    try:
        if args.command == "prepare-build-outputs":
            result = prepare_build_outputs(**common)
            print(
                "BUILD_RETRY_PREPARED "
                f"onnx={result['onnx_status']} "
                f"engine={result['engine_status']} "
                f"removed={','.join(result['removed']) or 'none'}"
            )
        else:
            result = validate_complete_build(**common)
            print(
                "BUILD_OUTPUT_VALIDATED "
                f"onnx_bundle_sha256={result['onnx_bundle_sha256']} "
                f"engine_sha256={result['engine_sha256']}"
            )
    except BuildAttemptError as error:
        print(f"FATAL: {error}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
