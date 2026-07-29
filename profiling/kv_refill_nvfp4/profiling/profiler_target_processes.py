#!/usr/bin/env python3
"""Capture and safely signal an exact rank-bound profiler target process set.

Profiler wrapper command lines can contain the policy launcher's path and port,
so substring-based process matching can terminate the wrapper or an unrelated
job.  This helper discovers only direct Python invocations of the exact
launcher below one known profiler wrapper, requires their PID set to equal the
supplied rank/device records, records every target-to-wrapper ancestry chain,
and later revalidates the full set before signaling through Linux pidfds.

For multi-rank shutdown, all pidfds are opened and every live process identity
is revalidated before the first signal is delivered.  The operation fails
closed on PID reuse, changed command lines, changed UIDs, changed parent edges,
changed rank/device records, or an unexpected launcher process.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Callable

import ncu_target_process as exact
import profile_graceful_shutdown as graceful


SCHEMA_VERSION = 1
IDENTITY_KIND = "dreamzero.profiler-target-process-set-identity"
SHUTDOWN_KIND = "dreamzero.profiler-target-process-set-shutdown"
IDENTITY_FILENAME = "nsys_target_processes.json"
SHUTDOWN_FILENAME = "nsys_target_shutdown.json"
INTENT_FILENAME = graceful.INTENT_FILENAME
INTENT_KIND = graceful.INTENT_KIND
MAX_WORLD_SIZE = 1024

PidfdOpen = Callable[[int], object]
PidfdSend = Callable[[object, int], None]
PidfdClose = Callable[[object], None]


TargetProcessSetError = exact.TargetProcessError


class TargetProcessSetNotFoundError(TargetProcessSetError):
    """Raised when the expected exact target set is not live yet."""


def _expected_world_size(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= MAX_WORLD_SIZE
    ):
        raise TargetProcessSetError(
            f"expected world size must be an integer in 1..{MAX_WORLD_SIZE}"
        )
    return value


def _normalized_absolute_path(path: Path, *, context: str) -> Path:
    if not path.is_absolute() or Path(os.path.normpath(path)) != path:
        raise TargetProcessSetError(
            f"{context} must be an absolute normalized path"
        )
    return path


def _read_rank_device(
    path: Path,
    *,
    expected_world_size: int,
) -> dict[str, object]:
    path = _normalized_absolute_path(path, context="rank-device path")
    raw, opened = exact._read_regular_file_bytes(
        path,
        context="rank-device record",
        limit=exact.MAX_RECORD_BYTES,
    )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TargetProcessSetError(
            f"rank-device record is not valid JSON: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise TargetProcessSetError(
            f"rank-device record must contain a JSON object: {path}"
        )
    expected_fields = {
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
    if set(payload) != expected_fields:
        raise TargetProcessSetError(
            f"rank-device record has unexpected fields: {path}"
        )
    rank = payload.get("rank")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < expected_world_size
    ):
        raise TargetProcessSetError(
            f"rank-device record has an invalid rank: {path}"
        )
    expected_integer_values = {
        "schema_version": 1,
        "local_rank": rank,
        "world_size": expected_world_size,
        "expected_world_size": expected_world_size,
        "logical_cuda_device": rank,
    }
    for field, expected_value in expected_integer_values.items():
        value = payload.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value != expected_value
        ):
            raise TargetProcessSetError(
                f"rank {rank} device record has invalid {field}: {value!r}"
            )
    pid = exact._positive_pid(
        payload.get("pid"),
        label=f"rank {rank} device PID",
    )
    selector = payload.get("cuda_visible_selector")
    gpu_uuid = payload.get("gpu_uuid")
    device_name = payload.get("device_name")
    if (
        not isinstance(selector, str)
        or not selector
        or selector.strip() != selector
        or "," in selector
    ):
        raise TargetProcessSetError(
            f"rank {rank} device record has an invalid physical GPU selector"
        )
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-"):
        raise TargetProcessSetError(
            f"rank {rank} device record has an invalid GPU UUID"
        )
    if (
        not isinstance(device_name, str)
        or not device_name.startswith("NVIDIA GB200")
    ):
        raise TargetProcessSetError(
            f"rank {rank} device record is not NVIDIA GB200"
        )
    return {
        "path": str(path),
        "rank": rank,
        "pid": pid,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": opened.st_size,
        "_gpu_uuid": gpu_uuid,
    }


def _read_rank_devices(
    paths: list[Path],
    *,
    expected_world_size: int,
) -> list[dict[str, object]]:
    expected_world_size = _expected_world_size(expected_world_size)
    if len(paths) != expected_world_size:
        raise TargetProcessSetError(
            "rank-device path count does not equal expected world size "
            f"({len(paths)} != {expected_world_size})"
        )
    records = [
        _read_rank_device(path, expected_world_size=expected_world_size)
        for path in paths
    ]
    records.sort(key=lambda item: int(item["rank"]))
    expected_ranks = list(range(expected_world_size))
    observed_ranks = [int(item["rank"]) for item in records]
    if observed_ranks != expected_ranks:
        raise TargetProcessSetError(
            "rank-device records must identify every rank exactly once"
        )
    gpu_uuids = [str(item["_gpu_uuid"]) for item in records]
    if len(set(gpu_uuids)) != len(gpu_uuids):
        raise TargetProcessSetError(
            "rank-device records bind more than one rank to the same GPU UUID"
        )
    pids = [int(item["pid"]) for item in records]
    if len(set(pids)) != len(pids):
        raise TargetProcessSetError(
            "rank-device records bind more than one rank to the same PID"
        )
    for item in records:
        del item["_gpu_uuid"]
    return records


def _require_exact_matches(
    matches: tuple[exact.ProcessSnapshot, ...],
    *,
    rank_devices: list[dict[str, object]],
    wrapper_pid: int,
) -> dict[int, exact.ProcessSnapshot]:
    expected_pids = {int(item["pid"]) for item in rank_devices}
    observed = {snapshot.pid: snapshot for snapshot in matches}
    if not observed:
        raise TargetProcessSetNotFoundError(
            "no live direct launcher process matched the exact path/--port "
            f"below profiler wrapper PID {wrapper_pid}"
        )
    if set(observed) != expected_pids:
        missing = sorted(expected_pids - set(observed))
        unexpected = sorted(set(observed) - expected_pids)
        if missing and not unexpected and len(observed) < len(expected_pids):
            raise TargetProcessSetNotFoundError(
                "the exact rank-bound launcher set is not live yet "
                f"(missing PIDs {missing})"
            )
        raise TargetProcessSetError(
            "live exact launcher PID set differs from rank-device bindings "
            f"(missing={missing}, unexpected={unexpected})"
        )
    return observed


def _assert_stable_match_sets(
    first: dict[int, exact.ProcessSnapshot],
    second: dict[int, exact.ProcessSnapshot],
) -> None:
    if set(first) != set(second):
        raise TargetProcessSetError(
            "matching target PID set changed across stable discovery scans"
        )
    for pid in sorted(first):
        if not exact._same_process_instance(first[pid], second[pid]):
            raise TargetProcessSetError(
                f"matching target PID {pid} changed across discovery scans"
            )


def _target_set_binding_sha256(targets: list[dict[str, object]]) -> str:
    return hashlib.sha256(exact._canonical_json(targets)).hexdigest()


def _revalidate_chain(
    *,
    proc_root: Path,
    chain: list[dict[str, object]],
    owner_uid: int,
    launcher_path: str,
    port: int,
    rank: int,
) -> exact.ProcessSnapshot:
    target_pid = int(chain[0]["pid"])
    for index, expected in enumerate(chain):
        pid = int(expected["pid"])
        try:
            current = exact._read_process_snapshot(proc_root, pid)
        except exact.ProcessGoneError as error:
            raise TargetProcessSetError(
                f"rank {rank} recorded process PID {pid} is no longer live"
            ) from error
        exact._assert_snapshot_matches(
            current,
            expected,
            context=(
                f"rank {rank} target"
                if index == 0
                else "profiler wrapper"
                if index == len(chain) - 1
                else f"rank {rank} ancestor PID {pid}"
            ),
            compare_parent=index < len(chain) - 1,
        )
        if current.uid != owner_uid:
            raise TargetProcessSetError(
                f"rank {rank} recorded PID {pid} has a different job UID"
            )
        if index < len(chain) - 1 and current.ppid != chain[index + 1]["pid"]:
            raise TargetProcessSetError(
                f"rank {rank} recorded ancestor edge from PID {pid} changed"
            )
    target = exact._read_process_snapshot(proc_root, target_pid)
    exact._assert_snapshot_matches(
        target,
        chain[0],
        context=f"rank {rank} target",
        compare_parent=True,
    )
    if not exact._matches_exact_target(
        target,
        launcher_path=launcher_path,
        port=port,
    ):
        raise TargetProcessSetError(
            f"rank {rank} target no longer matches the exact launcher/port"
        )
    return target


def capture_target_process_set(
    *,
    wrapper_pid: int,
    launcher_path: Path | str,
    port: int,
    rank_device_paths: list[Path],
    expected_world_size: int,
    output_path: Path,
    proc_root: Path = exact.DEFAULT_PROC_ROOT,
    owner_uid: int | None = None,
) -> dict[str, object]:
    """Capture a stable exact launcher set and atomically write its identity."""

    wrapper_pid = exact._positive_pid(wrapper_pid, label="wrapper PID")
    launcher = exact._validated_launcher_path(launcher_path)
    port = exact._validated_port(port)
    expected_world_size = _expected_world_size(expected_world_size)
    if owner_uid is None:
        owner_uid = os.geteuid()
    if (
        isinstance(owner_uid, bool)
        or not isinstance(owner_uid, int)
        or owner_uid < 0
    ):
        raise TargetProcessSetError("owner UID must be a non-negative integer")
    rank_devices = _read_rank_devices(
        rank_device_paths,
        expected_world_size=expected_world_size,
    )
    try:
        wrapper = exact._read_process_snapshot(proc_root, wrapper_pid)
    except exact.ProcessGoneError as error:
        raise TargetProcessSetError(
            f"profiler wrapper PID {wrapper_pid} is not live"
        ) from error
    if wrapper.uid != owner_uid:
        raise TargetProcessSetError(
            "profiler wrapper effective UID differs from the job UID"
        )

    first = _require_exact_matches(
        exact._matching_descendants(
            proc_root=proc_root,
            wrapper=wrapper,
            launcher_path=launcher,
            port=port,
            owner_uid=owner_uid,
        ),
        rank_devices=rank_devices,
        wrapper_pid=wrapper_pid,
    )
    second = _require_exact_matches(
        exact._matching_descendants(
            proc_root=proc_root,
            wrapper=wrapper,
            launcher_path=launcher,
            port=port,
            owner_uid=owner_uid,
        ),
        rank_devices=rank_devices,
        wrapper_pid=wrapper_pid,
    )
    _assert_stable_match_sets(first, second)

    targets: list[dict[str, object]] = []
    for rank_device in rank_devices:
        rank = int(rank_device["rank"])
        target = second[int(rank_device["pid"])]
        if target.pid == wrapper_pid:
            raise TargetProcessSetError(
                f"rank {rank} cannot bind the profiler wrapper as its target"
            )
        chain = exact._build_ancestor_chain(
            proc_root=proc_root,
            target=target,
            wrapper=wrapper,
            owner_uid=owner_uid,
        )
        chain_payload = [exact._identity_payload(snapshot) for snapshot in chain]
        targets.append(
            {
                "rank": rank,
                "target": chain_payload[0],
                "ancestor_chain": chain_payload,
                "ancestor_binding_sha256": exact._ancestor_binding_sha256(
                    chain_payload
                ),
            }
        )

    # Re-read every rank record and every target chain after all chains have
    # been built, so no early rank can change while a later rank is inspected.
    rank_devices_recheck = _read_rank_devices(
        rank_device_paths,
        expected_world_size=expected_world_size,
    )
    if rank_devices_recheck != rank_devices:
        raise TargetProcessSetError(
            "rank-device records changed during target-set capture"
        )
    for target in targets:
        _revalidate_chain(
            proc_root=proc_root,
            chain=target["ancestor_chain"],
            owner_uid=owner_uid,
            launcher_path=launcher,
            port=port,
            rank=int(target["rank"]),
        )

    wrapper_payload = exact._identity_payload(wrapper)
    targets.sort(key=lambda item: int(item["rank"]))
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": IDENTITY_KIND,
        "captured_at_unix_ns": time.time_ns(),
        "launcher_path": launcher,
        "port": port,
        "expected_world_size": expected_world_size,
        "rank_devices": rank_devices,
        "wrapper": wrapper_payload,
        "targets": targets,
        "target_set_binding_sha256": _target_set_binding_sha256(targets),
    }
    exact._write_json_atomic(output_path, payload)
    return payload


def _identity_record(
    path: Path,
) -> tuple[dict[str, object], bytes]:
    raw, _ = exact._read_regular_file_bytes(
        path,
        context="target-set identity record",
        limit=exact.MAX_RECORD_BYTES,
    )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TargetProcessSetError(
            "target-set identity record is not valid JSON"
        ) from error
    if not isinstance(payload, dict):
        raise TargetProcessSetError(
            "target-set identity record must contain a JSON object"
        )
    expected_fields = {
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
    }
    if set(payload) != expected_fields:
        raise TargetProcessSetError(
            "target-set identity record has unexpected fields"
        )
    schema_version = payload.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
        or payload.get("kind") != IDENTITY_KIND
    ):
        raise TargetProcessSetError(
            "target-set identity record schema/kind is unsupported"
        )
    captured_at = payload.get("captured_at_unix_ns")
    if (
        isinstance(captured_at, bool)
        or not isinstance(captured_at, int)
        or captured_at <= 0
    ):
        raise TargetProcessSetError(
            "target-set identity capture timestamp is invalid"
        )
    launcher = payload.get("launcher_path")
    if not isinstance(launcher, str):
        raise TargetProcessSetError(
            "target-set identity launcher path is invalid"
        )
    exact._validated_launcher_path(launcher)
    exact._validated_port(payload.get("port"))
    world_size = _expected_world_size(payload.get("expected_world_size"))

    raw_rank_devices = payload.get("rank_devices")
    if (
        not isinstance(raw_rank_devices, list)
        or len(raw_rank_devices) != world_size
    ):
        raise TargetProcessSetError(
            "target-set identity rank-device bindings are invalid"
        )
    rank_devices: list[dict[str, object]] = []
    for index, value in enumerate(raw_rank_devices):
        if not isinstance(value, dict) or set(value) != {
            "path",
            "rank",
            "pid",
            "sha256",
            "size_bytes",
        }:
            raise TargetProcessSetError(
                f"rank-device binding {index} has unexpected fields"
            )
        bound_path = value.get("path")
        rank = value.get("rank")
        pid = value.get("pid")
        digest = value.get("sha256")
        size_bytes = value.get("size_bytes")
        if not isinstance(bound_path, str):
            raise TargetProcessSetError(
                f"rank-device binding {index} path is invalid"
            )
        _normalized_absolute_path(
            Path(bound_path),
            context=f"rank-device binding {index} path",
        )
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank != index
        ):
            raise TargetProcessSetError(
                "rank-device bindings must be sorted by exact rank"
            )
        exact._positive_pid(pid, label=f"rank-device binding {rank} PID")
        if (
            not isinstance(digest, str)
            or exact.SHA256_PATTERN.fullmatch(digest) is None
        ):
            raise TargetProcessSetError(
                f"rank-device binding {rank} SHA-256 is invalid"
            )
        if (
            isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes <= 0
        ):
            raise TargetProcessSetError(
                f"rank-device binding {rank} size is invalid"
            )
        rank_devices.append(value)
    if len({int(item["pid"]) for item in rank_devices}) != world_size:
        raise TargetProcessSetError(
            "target-set rank-device bindings repeat a PID"
        )

    wrapper = exact._identity_from_payload(
        payload.get("wrapper"),
        context="wrapper",
    )
    raw_targets = payload.get("targets")
    if not isinstance(raw_targets, list) or len(raw_targets) != world_size:
        raise TargetProcessSetError(
            "target-set identity target records are invalid"
        )
    targets: list[dict[str, object]] = []
    for index, value in enumerate(raw_targets):
        if not isinstance(value, dict) or set(value) != {
            "rank",
            "target",
            "ancestor_chain",
            "ancestor_binding_sha256",
        }:
            raise TargetProcessSetError(
                f"target-set record {index} has unexpected fields"
            )
        rank = value.get("rank")
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank != index
        ):
            raise TargetProcessSetError(
                "target-set records must be sorted by exact rank"
            )
        raw_chain = value.get("ancestor_chain")
        if not isinstance(raw_chain, list) or len(raw_chain) < 2:
            raise TargetProcessSetError(
                f"rank {rank} must bind target through at least one wrapper"
            )
        chain = [
            exact._identity_from_payload(
                entry,
                context=f"rank {rank} ancestor_chain[{chain_index}]",
            )
            for chain_index, entry in enumerate(raw_chain)
        ]
        target = exact._identity_from_payload(
            value.get("target"),
            context=f"rank {rank} target",
        )
        if target != chain[0] or wrapper != chain[-1]:
            raise TargetProcessSetError(
                f"rank {rank} target/wrapper does not match chain endpoints"
            )
        if target["pid"] != rank_devices[rank]["pid"]:
            raise TargetProcessSetError(
                f"rank {rank} target PID differs from rank-device binding"
            )
        if target["pid"] == wrapper["pid"]:
            raise TargetProcessSetError(
                f"rank {rank} selects the profiler wrapper as target"
            )
        if len({entry["pid"] for entry in chain}) != len(chain):
            raise TargetProcessSetError(
                f"rank {rank} ancestor chain repeats a PID"
            )
        for current, parent in zip(chain, chain[1:]):
            if current["ppid"] != parent["pid"]:
                raise TargetProcessSetError(
                    f"rank {rank} ancestor chain has a broken parent edge"
                )
        binding = value.get("ancestor_binding_sha256")
        if (
            not isinstance(binding, str)
            or exact.SHA256_PATTERN.fullmatch(binding) is None
            or binding != exact._ancestor_binding_sha256(chain)
        ):
            raise TargetProcessSetError(
                f"rank {rank} ancestor binding is invalid"
            )
        targets.append(
            {
                "rank": rank,
                "target": target,
                "ancestor_chain": chain,
                "ancestor_binding_sha256": binding,
            }
        )
    if len({int(item["target"]["pid"]) for item in targets}) != world_size:
        raise TargetProcessSetError("target-set records repeat a target PID")
    target_set_binding = payload.get("target_set_binding_sha256")
    if (
        not isinstance(target_set_binding, str)
        or exact.SHA256_PATTERN.fullmatch(target_set_binding) is None
        or target_set_binding != _target_set_binding_sha256(targets)
    ):
        raise TargetProcessSetError(
            "target-set aggregate binding is invalid"
        )
    payload["rank_devices"] = rank_devices
    payload["wrapper"] = wrapper
    payload["targets"] = targets
    return payload, raw


def _already_exited_result(
    *,
    rank: int,
    pid: int,
    reason: str,
) -> dict[str, object]:
    return {
        "rank": rank,
        "pid": pid,
        "status": "already-exited",
        "reason": reason,
    }


def _graceful_shutdown_intent(
    *,
    identity_path: Path,
    identity_raw: bytes,
    record: dict[str, object],
) -> dict[str, object]:
    rank_devices = record["rank_devices"]
    targets = record["targets"]
    if not isinstance(rank_devices, list) or not isinstance(targets, list):
        raise TargetProcessSetError(
            "validated target-set identity has invalid rank bindings"
        )
    intent_targets: list[dict[str, object]] = []
    for rank, (target_record, rank_device) in enumerate(
        zip(targets, rank_devices)
    ):
        if not isinstance(target_record, dict) or not isinstance(
            rank_device, dict
        ):
            raise TargetProcessSetError(
                f"validated rank {rank} identity binding is invalid"
            )
        target = target_record["target"]
        if not isinstance(target, dict):
            raise TargetProcessSetError(
                f"validated rank {rank} target identity is invalid"
            )
        intent_targets.append(
            {
                "rank": rank,
                "pid": int(target["pid"]),
                "starttime_ticks": int(target["starttime_ticks"]),
                "rank_device_path": str(rank_device["path"]),
                "rank_device_sha256": str(rank_device["sha256"]),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": INTENT_KIND,
        "recorded_at_unix_ns": time.time_ns(),
        "identity_path": str(identity_path),
        "identity_sha256": hashlib.sha256(identity_raw).hexdigest(),
        "expected_world_size": int(record["expected_world_size"]),
        "signal": signal.Signals(signal.SIGUSR1).name,
        "target_set_binding_sha256": str(
            record["target_set_binding_sha256"]
        ),
        "targets": intent_targets,
    }


def signal_target_process_set(
    *,
    identity_path: Path,
    wrapper_pid: int,
    launcher_path: Path | str,
    port: int,
    rank_device_paths: list[Path],
    expected_world_size: int,
    output_path: Path,
    signal_number: int = signal.SIGTERM,
    intent_path: Path | None = None,
    proc_root: Path = exact.DEFAULT_PROC_ROOT,
    owner_uid: int | None = None,
    pidfd_open: PidfdOpen = exact._default_pidfd_open,
    pidfd_send: PidfdSend = exact._default_pidfd_send,
    pidfd_close: PidfdClose = exact._default_pidfd_close,
) -> dict[str, object]:
    """Revalidate the full captured set, then signal only its exact instances."""

    identity_path = _normalized_absolute_path(
        identity_path,
        context="identity path",
    )
    wrapper_pid = exact._positive_pid(wrapper_pid, label="wrapper PID")
    launcher = exact._validated_launcher_path(launcher_path)
    port = exact._validated_port(port)
    expected_world_size = _expected_world_size(expected_world_size)
    try:
        signal_name = signal.Signals(signal_number).name
    except (TypeError, ValueError) as error:
        raise TargetProcessSetError("signal number is invalid") from error
    if signal_number <= 0:
        raise TargetProcessSetError("signal number must be positive")
    graceful_shutdown = signal_number == signal.SIGUSR1
    if graceful_shutdown:
        if intent_path is None:
            raise TargetProcessSetError(
                "SIGUSR1 requires an explicit graceful intent output path"
            )
        intent_path = _normalized_absolute_path(
            intent_path,
            context="graceful intent output path",
        )
    elif intent_path is not None:
        raise TargetProcessSetError(
            "a graceful intent output is valid only with SIGUSR1"
        )
    if owner_uid is None:
        owner_uid = os.geteuid()
    if (
        isinstance(owner_uid, bool)
        or not isinstance(owner_uid, int)
        or owner_uid < 0
    ):
        raise TargetProcessSetError("owner UID must be a non-negative integer")

    record, identity_raw = _identity_record(identity_path)
    if record["launcher_path"] != launcher:
        raise TargetProcessSetError(
            "identity record launcher path differs from expected"
        )
    if record["port"] != port:
        raise TargetProcessSetError(
            "identity record port differs from expected"
        )
    if record["expected_world_size"] != expected_world_size:
        raise TargetProcessSetError(
            "identity record world size differs from expected"
        )
    current_rank_devices = _read_rank_devices(
        rank_device_paths,
        expected_world_size=expected_world_size,
    )
    if current_rank_devices != record["rank_devices"]:
        raise TargetProcessSetError(
            "rank-device records no longer match captured bindings"
        )
    wrapper = record["wrapper"]
    targets = record["targets"]
    if wrapper["pid"] != wrapper_pid:
        raise TargetProcessSetError(
            "identity record wrapper PID differs from expected"
        )
    if wrapper["uid"] != owner_uid:
        raise TargetProcessSetError(
            "recorded wrapper effective UID differs from the job UID"
        )

    pidfds: dict[int, object] = {}
    results: dict[int, dict[str, object]] = {}
    live_targets: list[dict[str, object]] = []
    intent_raw: bytes | None = None
    try:
        # Open every pidfd before any process validation or signal delivery.
        # This ensures all later signals address the process instances that
        # existed at the beginning of this all-rank operation.
        for target_record in targets:
            rank = int(target_record["rank"])
            target = target_record["target"]
            pid = int(target["pid"])
            try:
                pidfds[rank] = pidfd_open(pid)
            except ProcessLookupError:
                results[rank] = _already_exited_result(
                    rank=rank,
                    pid=pid,
                    reason="target PID is no longer present",
                )
            except OSError as error:
                if error.errno == errno.ESRCH:
                    results[rank] = _already_exited_result(
                        rank=rank,
                        pid=pid,
                        reason="target PID is no longer present",
                    )
                else:
                    raise TargetProcessSetError(
                        f"cannot open pidfd for rank {rank} PID {pid}: {error}"
                    ) from error

        # Revalidate every still-live chain before the first signal.  A target
        # that has exited after pidfd_open is harmless and is recorded as such.
        for target_record in targets:
            rank = int(target_record["rank"])
            if rank not in pidfds:
                continue
            target = target_record["target"]
            pid = int(target["pid"])
            try:
                initial_stat = exact._read_process_stat(proc_root, pid)
            except exact.ProcessGoneError:
                results[rank] = _already_exited_result(
                    rank=rank,
                    pid=pid,
                    reason="target exited after pidfd open",
                )
                continue
            if initial_stat.starttime_ticks != target["starttime_ticks"]:
                raise TargetProcessSetError(
                    f"rank {rank} PID reuse detected before signal"
                )
            if initial_stat.state in exact.TERMINAL_STATES:
                results[rank] = _already_exited_result(
                    rank=rank,
                    pid=pid,
                    reason=f"target is terminal ({initial_stat.state})",
                )
                continue
            _revalidate_chain(
                proc_root=proc_root,
                chain=target_record["ancestor_chain"],
                owner_uid=owner_uid,
                launcher_path=launcher,
                port=port,
                rank=rank,
            )
            live_targets.append(target_record)

        # Narrow every live target's validation-to-signal window only after all
        # chains have passed, still before the first delivery.
        final_live_targets: list[dict[str, object]] = []
        for target_record in live_targets:
            rank = int(target_record["rank"])
            target = target_record["target"]
            pid = int(target["pid"])
            try:
                current = exact._read_process_snapshot(proc_root, pid)
            except exact.ProcessGoneError:
                results[rank] = _already_exited_result(
                    rank=rank,
                    pid=pid,
                    reason="target exited immediately before signal",
                )
                continue
            exact._assert_snapshot_matches(
                current,
                target,
                context=f"rank {rank} target",
                compare_parent=True,
            )
            if not exact._matches_exact_target(
                current,
                launcher_path=launcher,
                port=port,
            ):
                raise TargetProcessSetError(
                    f"rank {rank} target no longer matches launcher/port"
                )
            final_live_targets.append(target_record)

        final_rank_devices = _read_rank_devices(
            rank_device_paths,
            expected_world_size=expected_world_size,
        )
        if final_rank_devices != record["rank_devices"]:
            raise TargetProcessSetError(
                "rank-device records changed before signal delivery"
            )
        identity_raw_recheck, _ = exact._read_regular_file_bytes(
            identity_path,
            context="target-set identity record",
            limit=exact.MAX_RECORD_BYTES,
        )
        if identity_raw_recheck != identity_raw:
            raise TargetProcessSetError(
                "target-set identity record changed before signal delivery"
            )

        if graceful_shutdown:
            if (
                len(final_live_targets) != expected_world_size
                or results
            ):
                raise TargetProcessSetError(
                    "SIGUSR1 requires every exact rank target to remain live"
                )
            if intent_path is None:  # narrowed above
                raise TargetProcessSetError(
                    "SIGUSR1 graceful intent path is unavailable"
                )
            intent = _graceful_shutdown_intent(
                identity_path=identity_path,
                identity_raw=identity_raw,
                record=record,
            )
            # This atomic writer fsyncs the temporary file, replaces the final
            # path, and fsyncs its parent directory.  No SIGUSR1 is delivered
            # until the exact committed bytes have been read back.
            exact._write_json_atomic(intent_path, intent)
            intent_raw, _ = exact._read_regular_file_bytes(
                intent_path,
                context="graceful-shutdown intent",
                limit=exact.MAX_RECORD_BYTES,
            )
            try:
                committed_intent = json.loads(intent_raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise TargetProcessSetError(
                    "committed graceful-shutdown intent is invalid JSON"
                ) from error
            if committed_intent != intent:
                raise TargetProcessSetError(
                    "graceful-shutdown intent changed before signal delivery"
                )

        for target_record in final_live_targets:
            rank = int(target_record["rank"])
            pid = int(target_record["target"]["pid"])
            try:
                pidfd_send(pidfds[rank], signal_number)
            except ProcessLookupError:
                results[rank] = _already_exited_result(
                    rank=rank,
                    pid=pid,
                    reason="target exited before pidfd signal delivery",
                )
            except OSError as error:
                if error.errno == errno.ESRCH:
                    results[rank] = _already_exited_result(
                        rank=rank,
                        pid=pid,
                        reason="target exited before pidfd signal delivery",
                    )
                else:
                    raise TargetProcessSetError(
                        f"pidfd signal failed for rank {rank} PID {pid}: {error}"
                    ) from error
            else:
                results[rank] = {
                    "rank": rank,
                    "pid": pid,
                    "status": "signaled",
                }
    finally:
        for pidfd in pidfds.values():
            pidfd_close(pidfd)

    if set(results) != set(range(expected_world_size)):
        raise TargetProcessSetError(
            "shutdown did not produce one result for every expected rank"
        )
    if graceful_shutdown and any(
        result.get("status") != "signaled" for result in results.values()
    ):
        raise TargetProcessSetError(
            "SIGUSR1 graceful shutdown did not signal every exact rank target"
        )
    shutdown: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": SHUTDOWN_KIND,
        "recorded_at_unix_ns": time.time_ns(),
        "identity_path": str(identity_path),
        "identity_sha256": hashlib.sha256(identity_raw).hexdigest(),
        "signal": signal_name,
        "targets": [results[rank] for rank in range(expected_world_size)],
    }
    if graceful_shutdown:
        if intent_path is None or intent_raw is None:
            raise TargetProcessSetError(
                "SIGUSR1 shutdown lacks its committed graceful intent"
            )
        shutdown["intent_path"] = str(intent_path)
        shutdown["intent_sha256"] = hashlib.sha256(intent_raw).hexdigest()
    exact._write_json_atomic(output_path, shutdown)
    return shutdown


def _parse_signal(value: str) -> int:
    normalized = value.upper()
    if not normalized.startswith("SIG"):
        normalized = f"SIG{normalized}"
    try:
        number = int(getattr(signal, normalized))
        signal.Signals(number)
    except (AttributeError, TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"unsupported signal: {value}"
        ) from error
    if number <= 0:
        raise argparse.ArgumentTypeError("signal must be positive")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    capture = commands.add_parser("capture")
    capture.add_argument("--wrapper-pid", type=int, required=True)
    capture.add_argument("--launcher-path", type=Path, required=True)
    capture.add_argument("--port", type=int, required=True)
    capture.add_argument(
        "--rank-device",
        type=Path,
        action="append",
        required=True,
    )
    capture.add_argument("--expected-world-size", type=int, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--timeout-seconds", type=float, default=0.0)
    capture.add_argument("--poll-seconds", type=float, default=0.2)

    deliver = commands.add_parser("signal")
    deliver.add_argument("--identity", type=Path, required=True)
    deliver.add_argument("--wrapper-pid", type=int, required=True)
    deliver.add_argument("--launcher-path", type=Path, required=True)
    deliver.add_argument("--port", type=int, required=True)
    deliver.add_argument(
        "--rank-device",
        type=Path,
        action="append",
        required=True,
    )
    deliver.add_argument("--expected-world-size", type=int, required=True)
    deliver.add_argument("--signal", type=_parse_signal, default=signal.SIGTERM)
    deliver.add_argument("--intent-output", type=Path)
    deliver.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "capture":
            if (
                not isinstance(args.timeout_seconds, float)
                or args.timeout_seconds < 0
                or not math.isfinite(args.timeout_seconds)
                or not isinstance(args.poll_seconds, float)
                or args.poll_seconds <= 0
                or not math.isfinite(args.poll_seconds)
            ):
                raise TargetProcessSetError(
                    "capture timeout must be non-negative and poll positive"
                )
            deadline = time.monotonic() + args.timeout_seconds
            while True:
                try:
                    payload = capture_target_process_set(
                        wrapper_pid=args.wrapper_pid,
                        launcher_path=args.launcher_path,
                        port=args.port,
                        rank_device_paths=args.rank_device,
                        expected_world_size=args.expected_world_size,
                        output_path=args.output,
                    )
                    break
                except TargetProcessSetNotFoundError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(
                        min(
                            args.poll_seconds,
                            max(0.0, deadline - time.monotonic()),
                        )
                    )
            summary = {
                "status": "captured",
                "target_pids": [
                    target["target"]["pid"] for target in payload["targets"]
                ],
                "wrapper_pid": payload["wrapper"]["pid"],
                "identity_path": str(args.output),
                "target_set_binding_sha256": payload[
                    "target_set_binding_sha256"
                ],
            }
        else:
            payload = signal_target_process_set(
                identity_path=args.identity,
                wrapper_pid=args.wrapper_pid,
                launcher_path=args.launcher_path,
                port=args.port,
                rank_device_paths=args.rank_device,
                expected_world_size=args.expected_world_size,
                output_path=args.output,
                signal_number=args.signal,
                intent_path=args.intent_output,
            )
            summary = {
                "status": "recorded",
                "shutdown_path": str(args.output),
                "targets": payload["targets"],
            }
    except exact.TargetProcessError as error:
        print(f"FATAL: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
