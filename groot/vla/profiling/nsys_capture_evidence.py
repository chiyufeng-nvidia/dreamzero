"""Fail-closed validation for exact NSys target-process completion evidence."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any


IDENTITY_FILENAME = "nsys_target_processes.json"
INTENT_FILENAME = "nsys_graceful_shutdown_intent.json"
SHUTDOWN_FILENAME = "nsys_target_shutdown.json"
IDENTITY_KIND = "dreamzero.profiler-target-process-set-identity"
INTENT_KIND = "dreamzero.profiler-target-process-set-shutdown-intent"
SHUTDOWN_KIND = "dreamzero.profiler-target-process-set-shutdown"
TARGET_SHUTDOWN_POLICY = "exact-pidfd-set-SIGUSR1-authorized-exit0"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_PROCESS_KEYS = {"pid", "ppid", "starttime_ticks", "uid", "cmdline_sha256"}
_INTENT_TARGET_KEYS = {
    "rank",
    "pid",
    "starttime_ticks",
    "rank_device_path",
    "rank_device_sha256",
}
_RANK_DEVICE_KEYS = {
    "schema_version",
    "rank",
    "local_rank",
    "world_size",
    "expected_world_size",
    "pid",
    "logical_cuda_device",
    "cuda_visible_selector",
    "gpu_uuid",
    "device_name",
}


class NsysCaptureEvidenceError(ValueError):
    """Raised when an NSys capture does not prove exact-process completion."""


def _exact_keys(value: Mapping[str, Any], expected: set[str], context: str) -> None:
    observed = set(value)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise NsysCaptureEvidenceError(
            f"{context} has an invalid field inventory "
            f"(missing={missing}, extra={extra})"
        )


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise NsysCaptureEvidenceError(f"{context} must be an object")
    return value


def _object_rows(value: Any, context: str) -> list[Mapping[str, Any]]:
    if not isinstance(value, list) or not all(
        isinstance(row, Mapping) for row in value
    ):
        raise NsysCaptureEvidenceError(f"{context} must be an array of objects")
    return list(value)


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise NsysCaptureEvidenceError(
            f"{context} must be an integer of at least {minimum}"
        )
    return value


def _sha256_value(value: Any, context: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise NsysCaptureEvidenceError(
            f"{context} must be a lowercase SHA-256"
        )
    return value


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _regular_file(path: Path, context: str) -> Path:
    if not path.is_file() or path.is_symlink():
        raise NsysCaptureEvidenceError(
            f"{context} must be a non-symlink regular file: {path}"
        )
    if path.stat().st_size <= 0:
        raise NsysCaptureEvidenceError(f"{context} is empty: {path}")
    return path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path, context: str) -> Mapping[str, Any]:
    _regular_file(path, context)
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8", errors="strict"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NsysCaptureEvidenceError(
            f"cannot read {context} {path}: {error}"
        ) from error
    return _mapping(payload, context)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise NsysCaptureEvidenceError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _portable_source_path(value: Any, basename: str, context: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise NsysCaptureEvidenceError(f"{context} must be a nonempty path")
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or path.as_posix() != value
        or path.name != basename
        or ".." in path.parts
    ):
        raise NsysCaptureEvidenceError(
            f"{context} must be a normalized absolute path ending in {basename!r}"
        )
    return value


def _process_identity(value: Any, context: str) -> dict[str, Any]:
    record = _mapping(value, context)
    _exact_keys(record, _PROCESS_KEYS, context)
    return {
        "pid": _integer(record.get("pid"), f"{context}.pid", minimum=1),
        "ppid": _integer(record.get("ppid"), f"{context}.ppid"),
        "starttime_ticks": _integer(
            record.get("starttime_ticks"),
            f"{context}.starttime_ticks",
        ),
        "uid": _integer(record.get("uid"), f"{context}.uid"),
        "cmdline_sha256": _sha256_value(
            record.get("cmdline_sha256"),
            f"{context}.cmdline_sha256",
        ),
    }


def _rank_device_record(
    value: Any,
    *,
    rank: int,
    expected_world_size: int,
    expected_cuda_selector: str,
    context: str,
) -> dict[str, Any]:
    record = _mapping(value, context)
    _exact_keys(record, _RANK_DEVICE_KEYS, context)
    expected = {
        "schema_version": 1,
        "rank": rank,
        "local_rank": rank,
        "world_size": expected_world_size,
        "expected_world_size": expected_world_size,
        "logical_cuda_device": rank,
        "cuda_visible_selector": expected_cuda_selector,
    }
    for key, expected_value in expected.items():
        if record.get(key) != expected_value:
            raise NsysCaptureEvidenceError(
                f"{context}.{key}={record.get(key)!r}, expected {expected_value!r}"
            )
    pid = _integer(record.get("pid"), f"{context}.pid", minimum=1)
    gpu_uuid = record.get("gpu_uuid")
    device_name = record.get("device_name")
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-"):
        raise NsysCaptureEvidenceError(f"{context}.gpu_uuid must start with 'GPU-'")
    if not isinstance(device_name, str) or not device_name.startswith("NVIDIA GB200"):
        raise NsysCaptureEvidenceError(
            f"{context}.device_name: expected NVIDIA GB200 hardware"
        )
    return {**dict(record), "pid": pid}


def _manifest_integer(
    manifest: Mapping[str, str],
    key: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    value = manifest.get(key)
    if not isinstance(value, str) or re.fullmatch(r"0|[1-9][0-9]*", value) is None:
        raise NsysCaptureEvidenceError(
            f"capture manifest {key} must be a canonical nonnegative integer"
        )
    parsed = int(value)
    if parsed < minimum or (maximum is not None and parsed > maximum):
        bounds = (
            f"{minimum}..{maximum}" if maximum is not None else f"at least {minimum}"
        )
        raise NsysCaptureEvidenceError(
            f"capture manifest {key} must be {bounds}"
        )
    return parsed


def _validate_rank_device_sources(
    root: Path,
    *,
    expected_world_size: int,
    expected_cuda_selectors: Sequence[str],
    expected_aggregate_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    bindings: list[dict[str, Any]] = []
    for rank in range(expected_world_size):
        path = _regular_file(
            root / f"rank_device_{rank}.json",
            f"rank {rank} device identity",
        )
        record = _rank_device_record(
            _load_json(path, f"rank {rank} device identity"),
            rank=rank,
            expected_world_size=expected_world_size,
            expected_cuda_selector=expected_cuda_selectors[rank],
            context=f"rank {rank} device identity",
        )
        records.append(record)
        bindings.append(
            {
                "rank": rank,
                "pid": record["pid"],
                "sha256": _file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    if len({row["pid"] for row in records}) != expected_world_size:
        raise NsysCaptureEvidenceError("rank/device records repeat a worker PID")
    if len({row["gpu_uuid"] for row in records}) != expected_world_size:
        raise NsysCaptureEvidenceError(
            "rank/device records did not use distinct physical/logical GPUs"
        )

    aggregate_path = _regular_file(
        root / "rank_device_identity.json",
        "aggregate rank/device identity",
    )
    if _file_sha256(aggregate_path) != expected_aggregate_sha256:
        raise NsysCaptureEvidenceError(
            "capture manifest rank_device_identity_sha256 does not match "
            "rank_device_identity.json"
        )
    aggregate = _load_json(aggregate_path, "aggregate rank/device identity")
    _exact_keys(
        aggregate,
        {"schema_version", "hardware_class", "world_size", "ranks"},
        "aggregate rank/device identity",
    )
    if (
        aggregate.get("schema_version") != 1
        or aggregate.get("hardware_class") != "NVIDIA GB200"
        or aggregate.get("world_size") != expected_world_size
        or aggregate.get("ranks") != records
    ):
        raise NsysCaptureEvidenceError(
            "aggregate rank/device identity does not exactly bind the per-rank records"
        )
    return records, bindings


def validate_nsys_capture_completion(
    root: Path,
    manifest: Mapping[str, str],
) -> dict[str, Any]:
    """Validate native NSys completion and exact PIDFD target-set shutdown."""

    if manifest.get("nsys_wrapper_native_rc") != "0":
        raise NsysCaptureEvidenceError(
            "capture manifest nsys_wrapper_native_rc must be 0"
        )
    if manifest.get("target_shutdown_policy") != TARGET_SHUTDOWN_POLICY:
        raise NsysCaptureEvidenceError(
            "capture manifest target_shutdown_policy must be "
            f"{TARGET_SHUTDOWN_POLICY!r}"
        )
    world_size = _manifest_integer(manifest, "world_size", minimum=1)
    if _manifest_integer(
        manifest,
        "launcher_expected_world_size",
        minimum=1,
    ) != world_size:
        raise NsysCaptureEvidenceError(
            "capture manifest launcher_expected_world_size does not match world_size"
        )
    selector_text = manifest.get("profile_gpu_devices")
    if not isinstance(selector_text, str):
        raise NsysCaptureEvidenceError(
            "capture manifest profile_gpu_devices must identify the rank selectors"
        )
    selectors = selector_text.split(",")
    if (
        len(selectors) != world_size
        or any(not selector or selector != selector.strip() for selector in selectors)
        or len(set(selectors)) != world_size
    ):
        raise NsysCaptureEvidenceError(
            "capture manifest profile_gpu_devices must contain one distinct "
            "canonical selector per rank"
        )
    port = _manifest_integer(
        manifest,
        "profile_server_port",
        minimum=1,
        maximum=65535,
    )
    if manifest.get("profile_server_health_path") != "/healthz":
        raise NsysCaptureEvidenceError(
            "capture manifest profile_server_health_path must be '/healthz'"
        )
    identity_manifest_sha = _sha256_value(
        manifest.get("nsys_target_processes_sha256"),
        "capture manifest nsys_target_processes_sha256",
    )
    intent_manifest_sha = _sha256_value(
        manifest.get("nsys_graceful_shutdown_intent_sha256"),
        "capture manifest nsys_graceful_shutdown_intent_sha256",
    )
    shutdown_manifest_sha = _sha256_value(
        manifest.get("nsys_target_shutdown_sha256"),
        "capture manifest nsys_target_shutdown_sha256",
    )
    rank_identity_manifest_sha = _sha256_value(
        manifest.get("rank_device_identity_sha256"),
        "capture manifest rank_device_identity_sha256",
    )

    root = root.resolve()
    rank_records, local_rank_bindings = _validate_rank_device_sources(
        root,
        expected_world_size=world_size,
        expected_cuda_selectors=selectors,
        expected_aggregate_sha256=rank_identity_manifest_sha,
    )
    identity_path = _regular_file(
        root / IDENTITY_FILENAME,
        "exact NSys target-process identity",
    )
    identity_sha = _file_sha256(identity_path)
    if identity_sha != identity_manifest_sha:
        raise NsysCaptureEvidenceError(
            "capture manifest nsys_target_processes_sha256 does not match "
            f"{IDENTITY_FILENAME}"
        )
    identity = _load_json(identity_path, "exact NSys target-process identity")
    _exact_keys(
        identity,
        {
            "schema_version",
            "kind",
            "captured_at_unix_ns",
            "launcher_path",
            "port",
            "expected_world_size",
            "rank_devices",
            "wrapper",
            "targets",
            "target_set_binding_sha256",
        },
        "exact NSys target-process identity",
    )
    if (
        identity.get("schema_version") != 1
        or identity.get("kind") != IDENTITY_KIND
    ):
        raise NsysCaptureEvidenceError(
            "exact NSys target-process identity has an unsupported schema/kind"
        )
    captured_at = _integer(
        identity.get("captured_at_unix_ns"),
        "exact NSys target-process identity captured_at_unix_ns",
        minimum=1,
    )
    launcher_path = _portable_source_path(
        identity.get("launcher_path"),
        "profile_launcher_unified.py",
        "exact NSys target-process identity launcher_path",
    )
    if identity.get("port") != port:
        raise NsysCaptureEvidenceError(
            "exact NSys target-process identity port does not match "
            "capture manifest profile_server_port"
        )
    if identity.get("expected_world_size") != world_size:
        raise NsysCaptureEvidenceError(
            "exact NSys target-process identity expected_world_size does not "
            "match the capture manifest"
        )

    rank_bindings = _object_rows(
        identity.get("rank_devices"),
        "exact NSys target-process identity rank_devices",
    )
    if len(rank_bindings) != world_size:
        raise NsysCaptureEvidenceError(
            "exact NSys target-process identity has the wrong rank-device count"
        )
    normalized_rank_bindings: list[dict[str, Any]] = []
    for rank, (binding, local) in enumerate(
        zip(rank_bindings, local_rank_bindings)
    ):
        context = f"exact NSys target-process identity rank_devices[{rank}]"
        _exact_keys(binding, {"path", "rank", "pid", "sha256", "size_bytes"}, context)
        source_path = _portable_source_path(
            binding.get("path"),
            f"rank_device_{rank}.json",
            f"{context}.path",
        )
        expected = {
            **local,
            "path": source_path,
        }
        if dict(binding) != expected:
            raise NsysCaptureEvidenceError(
                f"{context} does not bind the local rank-device record"
            )
        normalized_rank_bindings.append(dict(binding))

    wrapper = _process_identity(
        identity.get("wrapper"),
        "exact NSys target-process identity wrapper",
    )
    raw_targets = _object_rows(
        identity.get("targets"),
        "exact NSys target-process identity targets",
    )
    if len(raw_targets) != world_size:
        raise NsysCaptureEvidenceError(
            "exact NSys target-process identity has the wrong target count"
        )
    targets: list[dict[str, Any]] = []
    for rank, raw_target in enumerate(raw_targets):
        context = f"exact NSys target-process identity targets[{rank}]"
        _exact_keys(
            raw_target,
            {"rank", "target", "ancestor_chain", "ancestor_binding_sha256"},
            context,
        )
        if raw_target.get("rank") != rank:
            raise NsysCaptureEvidenceError(
                f"{context}.rank must preserve canonical rank order"
            )
        target = _process_identity(raw_target.get("target"), f"{context}.target")
        raw_chain = _object_rows(
            raw_target.get("ancestor_chain"),
            f"{context}.ancestor_chain",
        )
        if len(raw_chain) < 2:
            raise NsysCaptureEvidenceError(
                f"{context}.ancestor_chain must bind the target through its wrapper"
            )
        chain = [
            _process_identity(row, f"{context}.ancestor_chain[{index}]")
            for index, row in enumerate(raw_chain)
        ]
        if target != chain[0] or wrapper != chain[-1]:
            raise NsysCaptureEvidenceError(
                f"{context} endpoints do not match its target/wrapper identities"
            )
        if target["pid"] != rank_records[rank]["pid"]:
            raise NsysCaptureEvidenceError(
                f"{context}.target PID does not match rank_device_{rank}.json"
            )
        if target["pid"] == wrapper["pid"]:
            raise NsysCaptureEvidenceError(
                f"{context} selects the NSys wrapper as a worker target"
            )
        if len({row["pid"] for row in chain}) != len(chain):
            raise NsysCaptureEvidenceError(
                f"{context}.ancestor_chain repeats a PID"
            )
        if any(
            child["ppid"] != parent["pid"]
            for child, parent in zip(chain, chain[1:])
        ):
            raise NsysCaptureEvidenceError(
                f"{context}.ancestor_chain has a broken parent edge"
            )
        if any(row["uid"] != wrapper["uid"] for row in chain):
            raise NsysCaptureEvidenceError(
                f"{context}.ancestor_chain crosses effective UIDs"
            )
        expected_chain_sha = _canonical_sha256(chain)
        if raw_target.get("ancestor_binding_sha256") != expected_chain_sha:
            raise NsysCaptureEvidenceError(
                f"{context}.ancestor_binding_sha256 is invalid"
            )
        targets.append(
            {
                "rank": rank,
                "target": target,
                "ancestor_chain": chain,
                "ancestor_binding_sha256": expected_chain_sha,
            }
        )
    if len({row["target"]["pid"] for row in targets}) != world_size:
        raise NsysCaptureEvidenceError(
            "exact NSys target-process identity repeats a target PID"
        )
    target_set_sha = _canonical_sha256(targets)
    if identity.get("target_set_binding_sha256") != target_set_sha:
        raise NsysCaptureEvidenceError(
            "exact NSys target-process identity target-set binding is invalid"
        )

    intent_path = _regular_file(
        root / INTENT_FILENAME,
        "authorized NSys graceful-shutdown intent",
    )
    intent_sha = _file_sha256(intent_path)
    if intent_sha != intent_manifest_sha:
        raise NsysCaptureEvidenceError(
            "capture manifest nsys_graceful_shutdown_intent_sha256 does not "
            f"match {INTENT_FILENAME}"
        )
    intent = _load_json(
        intent_path,
        "authorized NSys graceful-shutdown intent",
    )
    _exact_keys(
        intent,
        {
            "schema_version",
            "kind",
            "recorded_at_unix_ns",
            "identity_path",
            "identity_sha256",
            "expected_world_size",
            "signal",
            "target_set_binding_sha256",
            "targets",
        },
        "authorized NSys graceful-shutdown intent",
    )
    if (
        intent.get("schema_version") != 1
        or intent.get("kind") != INTENT_KIND
    ):
        raise NsysCaptureEvidenceError(
            "authorized NSys graceful-shutdown intent has an unsupported "
            "schema/kind"
        )
    intent_recorded_at = _integer(
        intent.get("recorded_at_unix_ns"),
        "authorized NSys graceful-shutdown intent recorded_at_unix_ns",
        minimum=1,
    )
    if intent_recorded_at < captured_at:
        raise NsysCaptureEvidenceError(
            "authorized NSys graceful-shutdown intent predates target "
            "identity capture"
        )
    normalized_intent_identity_path = _portable_source_path(
        intent.get("identity_path"),
        IDENTITY_FILENAME,
        "authorized NSys graceful-shutdown intent identity_path",
    )
    if intent.get("identity_sha256") != identity_sha:
        raise NsysCaptureEvidenceError(
            "authorized NSys graceful-shutdown intent identity_sha256 does "
            f"not bind {IDENTITY_FILENAME}"
        )
    if intent.get("expected_world_size") != world_size:
        raise NsysCaptureEvidenceError(
            "authorized NSys graceful-shutdown intent expected_world_size "
            "does not match the capture manifest"
        )
    if intent.get("signal") != "SIGUSR1":
        raise NsysCaptureEvidenceError(
            "authorized NSys graceful-shutdown intent signal must be SIGUSR1"
        )
    if intent.get("target_set_binding_sha256") != target_set_sha:
        raise NsysCaptureEvidenceError(
            "authorized NSys graceful-shutdown intent target-set binding is "
            "invalid"
        )
    intent_targets = _object_rows(
        intent.get("targets"),
        "authorized NSys graceful-shutdown intent targets",
    )
    if len(intent_targets) != world_size:
        raise NsysCaptureEvidenceError(
            "authorized NSys graceful-shutdown intent has the wrong target count"
        )
    normalized_intent_targets: list[dict[str, Any]] = []
    for rank, row in enumerate(intent_targets):
        context = f"authorized NSys graceful-shutdown intent targets[{rank}]"
        _exact_keys(row, _INTENT_TARGET_KEYS, context)
        normalized_rank_device_path = _portable_source_path(
            row.get("rank_device_path"),
            f"rank_device_{rank}.json",
            f"{context}.rank_device_path",
        )
        normalized_row = {
            "rank": _integer(row.get("rank"), f"{context}.rank"),
            "pid": _integer(row.get("pid"), f"{context}.pid", minimum=1),
            "starttime_ticks": _integer(
                row.get("starttime_ticks"),
                f"{context}.starttime_ticks",
            ),
            "rank_device_path": normalized_rank_device_path,
            "rank_device_sha256": _sha256_value(
                row.get("rank_device_sha256"),
                f"{context}.rank_device_sha256",
            ),
        }
        expected_row = {
            "rank": rank,
            "pid": targets[rank]["target"]["pid"],
            "starttime_ticks": targets[rank]["target"]["starttime_ticks"],
            "rank_device_path": normalized_rank_bindings[rank]["path"],
            "rank_device_sha256": normalized_rank_bindings[rank]["sha256"],
        }
        if normalized_row != expected_row:
            raise NsysCaptureEvidenceError(
                f"{context} does not bind the captured rank target and "
                "rank-device record"
            )
        normalized_intent_targets.append(normalized_row)

    shutdown_path = _regular_file(
        root / SHUTDOWN_FILENAME,
        "exact NSys target shutdown",
    )
    shutdown_sha = _file_sha256(shutdown_path)
    if shutdown_sha != shutdown_manifest_sha:
        raise NsysCaptureEvidenceError(
            "capture manifest nsys_target_shutdown_sha256 does not match "
            f"{SHUTDOWN_FILENAME}"
        )
    shutdown = _load_json(shutdown_path, "exact NSys target shutdown")
    _exact_keys(
        shutdown,
        {
            "schema_version",
            "kind",
            "recorded_at_unix_ns",
            "identity_path",
            "identity_sha256",
            "intent_path",
            "intent_sha256",
            "signal",
            "targets",
        },
        "exact NSys target shutdown",
    )
    if (
        shutdown.get("schema_version") != 1
        or shutdown.get("kind") != SHUTDOWN_KIND
    ):
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown has an unsupported schema/kind"
        )
    recorded_at = _integer(
        shutdown.get("recorded_at_unix_ns"),
        "exact NSys target shutdown recorded_at_unix_ns",
        minimum=1,
    )
    if recorded_at < captured_at:
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown predates target identity capture"
        )
    if recorded_at < intent_recorded_at:
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown predates authorized graceful-shutdown "
            "intent"
        )
    normalized_shutdown_identity_path = _portable_source_path(
        shutdown.get("identity_path"),
        IDENTITY_FILENAME,
        "exact NSys target shutdown identity_path",
    )
    if normalized_shutdown_identity_path != normalized_intent_identity_path:
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown identity_path does not match the "
            "authorized graceful-shutdown intent"
        )
    if shutdown.get("identity_sha256") != identity_sha:
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown identity_sha256 does not bind "
            f"{IDENTITY_FILENAME}"
        )
    _portable_source_path(
        shutdown.get("intent_path"),
        INTENT_FILENAME,
        "exact NSys target shutdown intent_path",
    )
    if shutdown.get("intent_sha256") != intent_sha:
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown intent_sha256 does not bind "
            f"{INTENT_FILENAME}"
        )
    if shutdown.get("signal") != "SIGUSR1":
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown signal must be SIGUSR1"
        )
    shutdown_targets = _object_rows(
        shutdown.get("targets"),
        "exact NSys target shutdown targets",
    )
    if len(shutdown_targets) != world_size:
        raise NsysCaptureEvidenceError(
            "exact NSys target shutdown has the wrong target count"
        )
    normalized_shutdown: list[dict[str, Any]] = []
    for rank, row in enumerate(shutdown_targets):
        context = f"exact NSys target shutdown targets[{rank}]"
        _exact_keys(row, {"rank", "pid", "status"}, context)
        if row.get("status") != "signaled":
            raise NsysCaptureEvidenceError(
                f"{context}.status must be 'signaled'"
            )
        shutdown_rank = _integer(row.get("rank"), f"{context}.rank")
        shutdown_pid = _integer(
            row.get("pid"),
            f"{context}.pid",
            minimum=1,
        )
        if (
            shutdown_rank != rank
            or shutdown_pid != targets[rank]["target"]["pid"]
        ):
            raise NsysCaptureEvidenceError(
                f"{context} does not bind the captured rank target"
            )
        normalized_shutdown.append(
            {
                "rank": shutdown_rank,
                "pid": shutdown_pid,
                "status": "signaled",
            }
        )

    normalized_intent = {
        "schema_version": 1,
        "kind": INTENT_KIND,
        "recorded_at_unix_ns": intent_recorded_at,
        "identity_path": normalized_intent_identity_path,
        "identity_sha256": identity_sha,
        "expected_world_size": world_size,
        "signal": "SIGUSR1",
        "target_set_binding_sha256": target_set_sha,
        "targets": normalized_intent_targets,
    }
    return {
        "nsys_wrapper_native_rc": 0,
        "target_shutdown_policy": TARGET_SHUTDOWN_POLICY,
        "profile_server_port": port,
        "profile_server_health_path": "/healthz",
        "launcher_path": launcher_path,
        "identity_sha256": identity_sha,
        "intent_sha256": intent_sha,
        "shutdown_sha256": shutdown_sha,
        "rank_devices": normalized_rank_bindings,
        "wrapper": wrapper,
        "targets": targets,
        "intent": normalized_intent,
        "intent_targets": normalized_intent_targets,
        "shutdown_targets": normalized_shutdown,
    }
