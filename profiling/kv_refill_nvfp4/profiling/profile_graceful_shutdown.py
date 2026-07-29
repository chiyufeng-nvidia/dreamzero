#!/usr/bin/env python3
"""Identity-bound graceful shutdown for DreamZero profiling workers.

The NSys controller writes one exact, all-rank shutdown intent immediately
before delivering ``SIGUSR1`` through already-open pidfds.  Each worker accepts
that otherwise-fatal signal only when the intent, captured target-set identity,
rank-device record, current PID/starttime, and completed local profiling window
all agree.  Every failed check restores the default SIGUSR1 action and
re-delivers the signal to the current process, preserving nonzero signal
termination.  No SIGTERM handler is installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import threading
from pathlib import Path
from typing import Callable

import ncu_target_process as exact


SCHEMA_VERSION = 1
INTENT_KIND = "dreamzero.profiler-target-process-set-shutdown-intent"
INTENT_FILENAME = "nsys_graceful_shutdown_intent.json"
INTENT_PATH_ENV = "PROFILE_GRACEFUL_SHUTDOWN_INTENT"
TARGET_SET_IDENTITY_KIND = "dreamzero.profiler-target-process-set-identity"
MAX_WORLD_SIZE = 1024

DonePredicate = Callable[[], bool]


class GracefulShutdownError(RuntimeError):
    """Raised when a graceful-shutdown signal is not exactly authorized."""


def _normalized_absolute_path(path: Path, *, context: str) -> Path:
    if not path.is_absolute() or Path(os.path.normpath(path)) != path:
        raise GracefulShutdownError(
            f"{context} must be an absolute normalized path"
        )
    return path


def _positive_integer(value: object, *, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GracefulShutdownError(f"{context} must be a positive integer")
    return value


def _world_size(value: object) -> int:
    value = _positive_integer(value, context="expected world size")
    if value > MAX_WORLD_SIZE:
        raise GracefulShutdownError(
            f"expected world size must not exceed {MAX_WORLD_SIZE}"
        )
    return value


def _sha256(value: object, *, context: str) -> str:
    if (
        not isinstance(value, str)
        or exact.SHA256_PATTERN.fullmatch(value) is None
    ):
        raise GracefulShutdownError(f"{context} must be a lowercase SHA-256")
    return value


def _read_json_record(
    path: Path,
    *,
    context: str,
) -> tuple[dict[str, object], bytes]:
    try:
        raw, _ = exact._read_regular_file_bytes(
            path,
            context=context,
            limit=exact.MAX_RECORD_BYTES,
        )
    except exact.TargetProcessError as error:
        raise GracefulShutdownError(str(error)) from error
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GracefulShutdownError(f"{context} is not valid JSON") from error
    if not isinstance(value, dict):
        raise GracefulShutdownError(f"{context} must contain a JSON object")
    return value, raw


def _rank_device_identity(
    value: object,
    *,
    expected_rank: int,
    expected_world_size: int,
    expected_pid: int,
) -> dict[str, object]:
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
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise GracefulShutdownError(
            "rank-device identity has unexpected fields"
        )
    expected_integers = {
        "schema_version": SCHEMA_VERSION,
        "rank": expected_rank,
        "local_rank": expected_rank,
        "world_size": expected_world_size,
        "expected_world_size": expected_world_size,
        "pid": expected_pid,
        "logical_cuda_device": expected_rank,
    }
    for field, expected in expected_integers.items():
        observed = value.get(field)
        if (
            isinstance(observed, bool)
            or not isinstance(observed, int)
            or observed != expected
        ):
            raise GracefulShutdownError(
                f"rank-device identity has invalid {field}: {observed!r}"
            )
    selector = value.get("cuda_visible_selector")
    gpu_uuid = value.get("gpu_uuid")
    device_name = value.get("device_name")
    if not isinstance(selector, str) or not selector:
        raise GracefulShutdownError(
            "rank-device identity has an invalid physical selector"
        )
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-"):
        raise GracefulShutdownError(
            "rank-device identity has an invalid GPU UUID"
        )
    if (
        not isinstance(device_name, str)
        or not device_name.startswith("NVIDIA GB200")
    ):
        raise GracefulShutdownError(
            "rank-device identity is not NVIDIA GB200"
        )
    return value


def _self_starttime_ticks(*, proc_root: Path, pid: int) -> int:
    try:
        observed = exact._read_process_stat(proc_root, pid)
    except exact.TargetProcessError as error:
        raise GracefulShutdownError(
            f"cannot read current process identity: {error}"
        ) from error
    if observed.pid != pid or observed.state in exact.TERMINAL_STATES:
        raise GracefulShutdownError("current process identity is not live")
    return observed.starttime_ticks


def _intent_record(path: Path) -> tuple[dict[str, object], bytes]:
    payload, raw = _read_json_record(path, context="graceful-shutdown intent")
    expected_fields = {
        "schema_version",
        "kind",
        "recorded_at_unix_ns",
        "identity_path",
        "identity_sha256",
        "expected_world_size",
        "signal",
        "target_set_binding_sha256",
        "targets",
    }
    if set(payload) != expected_fields:
        raise GracefulShutdownError(
            "graceful-shutdown intent has unexpected fields"
        )
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("kind") != INTENT_KIND
    ):
        raise GracefulShutdownError(
            "graceful-shutdown intent schema/kind is unsupported"
        )
    _positive_integer(
        payload.get("recorded_at_unix_ns"),
        context="intent timestamp",
    )
    if payload.get("signal") != signal.Signals(signal.SIGUSR1).name:
        raise GracefulShutdownError("graceful-shutdown intent signal is not SIGUSR1")
    identity_path = payload.get("identity_path")
    if not isinstance(identity_path, str):
        raise GracefulShutdownError("intent identity path is invalid")
    _normalized_absolute_path(
        Path(identity_path),
        context="intent identity path",
    )
    _sha256(payload.get("identity_sha256"), context="intent identity hash")
    _sha256(
        payload.get("target_set_binding_sha256"),
        context="intent target-set hash",
    )
    world_size = _world_size(payload.get("expected_world_size"))
    targets = payload.get("targets")
    if not isinstance(targets, list) or len(targets) != world_size:
        raise GracefulShutdownError(
            "intent targets do not equal the expected world size"
        )
    expected_target_fields = {
        "rank",
        "pid",
        "starttime_ticks",
        "rank_device_path",
        "rank_device_sha256",
    }
    seen_pids: set[int] = set()
    for expected_rank, target in enumerate(targets):
        if not isinstance(target, dict) or set(target) != expected_target_fields:
            raise GracefulShutdownError(
                f"intent target {expected_rank} has unexpected fields"
            )
        rank = target.get("rank")
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank != expected_rank
        ):
            raise GracefulShutdownError(
                "intent targets must be sorted by exact rank"
            )
        pid = _positive_integer(
            target.get("pid"),
            context=f"intent rank {rank} PID",
        )
        if pid in seen_pids:
            raise GracefulShutdownError("intent targets repeat a PID")
        seen_pids.add(pid)
        starttime = target.get("starttime_ticks")
        if (
            isinstance(starttime, bool)
            or not isinstance(starttime, int)
            or starttime < 0
        ):
            raise GracefulShutdownError(
                f"intent rank {rank} starttime is invalid"
            )
        rank_device_path = target.get("rank_device_path")
        if not isinstance(rank_device_path, str):
            raise GracefulShutdownError(
                f"intent rank {rank} rank-device path is invalid"
            )
        _normalized_absolute_path(
            Path(rank_device_path),
            context=f"intent rank {rank} rank-device path",
        )
        _sha256(
            target.get("rank_device_sha256"),
            context=f"intent rank {rank} rank-device hash",
        )
    return payload, raw


def _target_set_identity(
    path: Path,
    *,
    expected_sha256: str,
    expected_world_size: int,
    expected_target_set_sha256: str,
) -> tuple[dict[str, object], bytes]:
    payload, raw = _read_json_record(path, context="target-set identity")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise GracefulShutdownError(
            "target-set identity hash differs from the intent"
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
        raise GracefulShutdownError(
            "target-set identity has unexpected fields"
        )
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("kind") != TARGET_SET_IDENTITY_KIND
    ):
        raise GracefulShutdownError(
            "target-set identity schema/kind is unsupported"
        )
    if payload.get("expected_world_size") != expected_world_size:
        raise GracefulShutdownError(
            "target-set identity world size differs from the intent"
        )
    binding = _sha256(
        payload.get("target_set_binding_sha256"),
        context="target-set identity aggregate hash",
    )
    targets = payload.get("targets")
    if not isinstance(targets, list) or len(targets) != expected_world_size:
        raise GracefulShutdownError(
            "target-set identity targets do not equal the world size"
        )
    if hashlib.sha256(exact._canonical_json(targets)).hexdigest() != binding:
        raise GracefulShutdownError(
            "target-set identity aggregate hash is invalid"
        )
    if binding != expected_target_set_sha256:
        raise GracefulShutdownError(
            "target-set identity aggregate hash differs from the intent"
        )
    rank_devices = payload.get("rank_devices")
    if (
        not isinstance(rank_devices, list)
        or len(rank_devices) != expected_world_size
    ):
        raise GracefulShutdownError(
            "target-set rank-device bindings do not equal the world size"
        )
    return payload, raw


def validate_shutdown_intent(
    *,
    intent_path: Path,
    rank_device_identity: dict[str, object],
    rank_device_path: Path,
    profiler_done: DonePredicate,
    proc_root: Path = exact.DEFAULT_PROC_ROOT,
    pid: int | None = None,
) -> dict[str, object]:
    """Validate that SIGUSR1 authorizes this exact, completed rank instance."""

    intent_path = _normalized_absolute_path(
        intent_path,
        context="graceful-shutdown intent path",
    )
    rank_device_path = _normalized_absolute_path(
        rank_device_path,
        context="rank-device path",
    )
    if pid is None:
        pid = os.getpid()
    pid = _positive_integer(pid, context="current PID")

    intent, _ = _intent_record(intent_path)
    expected_world_size = _world_size(intent["expected_world_size"])
    rank = rank_device_identity.get("rank")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < expected_world_size
    ):
        raise GracefulShutdownError("current rank identity has an invalid rank")
    _rank_device_identity(
        rank_device_identity,
        expected_rank=rank,
        expected_world_size=expected_world_size,
        expected_pid=pid,
    )

    persisted_rank_device, rank_device_raw = _read_json_record(
        rank_device_path,
        context=f"rank {rank} device identity",
    )
    if persisted_rank_device != rank_device_identity:
        raise GracefulShutdownError(
            "persisted rank-device identity differs from the launch record"
        )
    rank_device_sha256 = hashlib.sha256(rank_device_raw).hexdigest()

    identity_path = _normalized_absolute_path(
        Path(str(intent["identity_path"])),
        context="intent identity path",
    )
    identity, _ = _target_set_identity(
        identity_path,
        expected_sha256=str(intent["identity_sha256"]),
        expected_world_size=expected_world_size,
        expected_target_set_sha256=str(
            intent["target_set_binding_sha256"]
        ),
    )
    targets = identity["targets"]
    rank_devices = identity["rank_devices"]
    intent_targets = intent["targets"]
    if not isinstance(targets, list):  # narrowed by _target_set_identity
        raise GracefulShutdownError("target-set identity targets are invalid")
    if not isinstance(rank_devices, list):
        raise GracefulShutdownError(
            "target-set rank-device bindings are invalid"
        )
    if not isinstance(intent_targets, list):
        raise GracefulShutdownError("intent targets are invalid")

    expected_intent_targets: list[dict[str, object]] = []
    for expected_rank in range(expected_world_size):
        target_record = targets[expected_rank]
        rank_binding = rank_devices[expected_rank]
        if (
            not isinstance(target_record, dict)
            or target_record.get("rank") != expected_rank
            or not isinstance(target_record.get("target"), dict)
            or not isinstance(rank_binding, dict)
            or rank_binding.get("rank") != expected_rank
        ):
            raise GracefulShutdownError(
                "target-set identity rank bindings are malformed or unsorted"
            )
        target_identity = target_record["target"]
        target_pid = _positive_integer(
            target_identity.get("pid"),
            context=f"target-set rank {expected_rank} PID",
        )
        starttime = target_identity.get("starttime_ticks")
        if (
            isinstance(starttime, bool)
            or not isinstance(starttime, int)
            or starttime < 0
        ):
            raise GracefulShutdownError(
                f"target-set rank {expected_rank} starttime is invalid"
            )
        bound_pid = _positive_integer(
            rank_binding.get("pid"),
            context=f"target-set rank {expected_rank} device PID",
        )
        bound_path = rank_binding.get("path")
        if not isinstance(bound_path, str):
            raise GracefulShutdownError(
                f"target-set rank {expected_rank} device path is invalid"
            )
        _normalized_absolute_path(
            Path(bound_path),
            context=f"target-set rank {expected_rank} device path",
        )
        bound_sha256 = _sha256(
            rank_binding.get("sha256"),
            context=f"target-set rank {expected_rank} device hash",
        )
        if target_pid != bound_pid:
            raise GracefulShutdownError(
                f"target-set rank {expected_rank} PID bindings differ"
            )
        expected_intent_targets.append(
            {
                "rank": expected_rank,
                "pid": target_pid,
                "starttime_ticks": starttime,
                "rank_device_path": bound_path,
                "rank_device_sha256": bound_sha256,
            }
        )
    if intent_targets != expected_intent_targets:
        raise GracefulShutdownError(
            "intent targets differ from the captured target-set identity"
        )

    local_intent_target = intent_targets[rank]
    local_rank_binding = rank_devices[rank]
    if (
        local_intent_target["pid"] != pid
        or local_intent_target["rank_device_path"] != str(rank_device_path)
        or local_intent_target["rank_device_sha256"] != rank_device_sha256
        or local_rank_binding.get("path") != str(rank_device_path)
        or local_rank_binding.get("sha256") != rank_device_sha256
    ):
        raise GracefulShutdownError(
            "intent does not bind the current rank-device identity"
        )
    current_starttime = _self_starttime_ticks(proc_root=proc_root, pid=pid)
    if local_intent_target["starttime_ticks"] != current_starttime:
        raise GracefulShutdownError(
            "intent does not bind the current process starttime"
        )
    try:
        done = profiler_done()
    except Exception as error:
        raise GracefulShutdownError(
            f"cannot verify the local profiler completion state: {error}"
        ) from error
    if done is not True:
        raise GracefulShutdownError(
            "local _DZPROF.done is not true; graceful exit is premature"
        )
    return intent


def _default_intent_path() -> Path:
    explicit = os.environ.get(INTENT_PATH_ENV)
    if explicit is not None:
        return _normalized_absolute_path(
            Path(explicit),
            context=INTENT_PATH_ENV,
        )
    profile_dir = os.environ.get("PROFILE_DIR")
    if not profile_dir:
        raise GracefulShutdownError(
            f"{INTENT_PATH_ENV} or PROFILE_DIR is required"
        )
    directory = _normalized_absolute_path(
        Path(profile_dir),
        context="PROFILE_DIR",
    )
    return directory / INTENT_FILENAME


def _unblock_and_reraise(signal_number: int) -> None:
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal_number})
    os.kill(os.getpid(), signal_number)
    # The default action is process termination.  Retain a nonzero fallback if
    # a test double or unusual runtime prevents signal delivery.
    os._exit(128 + signal_number)


def block_sigusr1_for_sigwait() -> None:
    """Block SIGUSR1 before heavy imports so every later thread inherits it."""

    if not hasattr(signal, "pthread_sigmask") or not hasattr(signal, "sigwait"):
        raise GracefulShutdownError(
            "identity-bound graceful shutdown requires pthread_sigmask/sigwait"
        )
    if signal.getsignal(signal.SIGUSR1) != signal.SIG_DFL:
        raise GracefulShutdownError(
            "SIGUSR1 must retain its default fatal disposition"
        )
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})


def install_sigusr1_shutdown_watcher(
    *,
    rank_device_identity: dict[str, object],
    rank_device_path: Path,
    profiler_done: DonePredicate,
    intent_path: Path | None = None,
    proc_root: Path = exact.DEFAULT_PROC_ROOT,
) -> threading.Thread:
    """Start the sole SIGUSR1 waiter, leaving SIGTERM entirely untouched."""

    if intent_path is None:
        intent_path = _default_intent_path()
    intent_path = _normalized_absolute_path(
        intent_path,
        context="graceful-shutdown intent path",
    )
    rank_device_path = _normalized_absolute_path(
        rank_device_path,
        context="rank-device path",
    )
    if not hasattr(signal, "pthread_sigmask") or not hasattr(signal, "sigwait"):
        raise GracefulShutdownError(
            "identity-bound graceful shutdown requires pthread_sigmask/sigwait"
        )
    current_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    if signal.SIGUSR1 not in current_mask:
        raise GracefulShutdownError(
            "SIGUSR1 must be blocked before starting the shutdown watcher"
        )
    rank = rank_device_identity.get("rank")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise GracefulShutdownError(
            "rank-device identity has an invalid rank"
        )

    def _watch_sigusr1() -> None:
        signal_number = signal.sigwait({signal.SIGUSR1})
        if signal_number != signal.SIGUSR1:
            _unblock_and_reraise(signal_number)
        try:
            validate_shutdown_intent(
                intent_path=intent_path,
                rank_device_identity=rank_device_identity,
                rank_device_path=rank_device_path,
                profiler_done=profiler_done,
                proc_root=proc_root,
            )
        except Exception as error:
            message = (
                "[profile-process] rejecting unauthorized SIGUSR1: "
                f"{error}\n"
            )
            try:
                os.write(2, message.encode("utf-8", errors="replace"))
            except OSError:
                pass
            _unblock_and_reraise(signal.SIGUSR1)
        marker = (
            f"[profile-process] rank={rank} "
            "authorized graceful SIGUSR1 exit0\n"
        )
        try:
            os.write(1, marker.encode("ascii"))
        except OSError:
            pass
        os._exit(0)

    watcher = threading.Thread(
        target=_watch_sigusr1,
        name=f"dreamzero-profile-sigusr1-rank{rank}",
        daemon=True,
    )
    watcher.start()
    return watcher


__all__ = [
    "GracefulShutdownError",
    "INTENT_FILENAME",
    "INTENT_KIND",
    "INTENT_PATH_ENV",
    "SCHEMA_VERSION",
    "block_sigusr1_for_sigwait",
    "install_sigusr1_shutdown_watcher",
    "validate_shutdown_intent",
]
