#!/usr/bin/env python3
"""Capture and safely signal the exact policy process below an NCU wrapper.

The NCU command line and the ``torch.distributed.run`` parent both contain the
policy launcher's path and arguments.  Substring matching (for example
``pkill -f``) can therefore signal the profiler or its launcher rather than the
single policy worker.  This helper:

* accepts only a direct Python-script invocation of the exact launcher path;
* requires exactly one live matching descendant of the supplied NCU PID;
* atomically records the process instance and its complete ancestry to NCU;
* revalidates every recorded identity before signaling through a Linux pidfd.

The pidfd binds the signal to the process instance that was validated.  A PID
that has been reused, an altered command line, a changed UID, or a changed
ancestor chain fails closed.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
import platform
import re
import signal
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, NamedTuple


SCHEMA_VERSION = 1
RECORD_KIND = "dreamzero.ncu-target-process-identity"
IDENTITY_FILENAME = "ncu_target_process.json"
DEFAULT_PROC_ROOT = Path("/proc")
MAX_RECORD_BYTES = 1024 * 1024
TERMINAL_STATES = frozenset({"Z", "X", "x"})
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
PYTHON_BASENAME_PATTERN = re.compile(
    rb"python(?:[0-9]+(?:\.[0-9]+)*)?(?:-dbg)?"
)
PYTHON_FLAGS_WITHOUT_VALUE = frozenset(
    {
        b"-b",
        b"-B",
        b"-d",
        b"-E",
        b"-i",
        b"-I",
        b"-O",
        b"-OO",
        b"-P",
        b"-q",
        b"-R",
        b"-s",
        b"-S",
        b"-u",
        b"-v",
        b"-V",
        b"-x",
    }
)
PYTHON_FLAGS_WITH_VALUE = frozenset(
    {b"-W", b"-X", b"--check-hash-based-pycs"}
)


class TargetProcessError(RuntimeError):
    """Raised when an exact target cannot be proven or safely signaled."""


class TargetNotFoundError(TargetProcessError):
    """Raised when no live exact target descendant is present."""


class AmbiguousTargetError(TargetProcessError):
    """Raised when more than one live exact target descendant is present."""


class ProcessGoneError(TargetProcessError):
    """Internal indication that a process disappeared during observation."""


class ProcessStat(NamedTuple):
    pid: int
    ppid: int
    state: str
    starttime_ticks: int


class ProcessSnapshot(NamedTuple):
    pid: int
    ppid: int
    state: str
    starttime_ticks: int
    uid: int
    cmdline: bytes
    cmdline_sha256: str


PidfdOpen = Callable[[int], object]
PidfdSend = Callable[[object, int], None]
PidfdClose = Callable[[object], None]
PIDFD_SYSCALL_NUMBERS = {
    # Linux uses the same numbers for these newer syscalls in the x86_64 and
    # asm-generic (including aarch64) syscall tables.  No guessed architecture
    # fallback is permitted.
    "aarch64": {"pidfd_send_signal": 424, "pidfd_open": 434},
    "arm64": {"pidfd_send_signal": 424, "pidfd_open": 434},
    "x86_64": {"pidfd_send_signal": 424, "pidfd_open": 434},
    "amd64": {"pidfd_send_signal": 424, "pidfd_open": 434},
}


def _positive_pid(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TargetProcessError(f"{label} must be a positive integer")
    return value


def _validated_port(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= 65535
    ):
        raise TargetProcessError("port must be an integer in 1..65535")
    return value


def _validated_launcher_path(path: Path | str) -> str:
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raw = os.fsdecode(raw)
    if "\x00" in raw:
        raise TargetProcessError("launcher path cannot contain NUL")
    if not os.path.isabs(raw):
        raise TargetProcessError("launcher path must be absolute")
    if os.path.normpath(raw) != raw:
        raise TargetProcessError(
            "launcher path must be normalized for exact argv matching"
        )
    return raw


def _read_limited(path: Path, *, limit: int) -> bytes:
    try:
        with path.open("rb") as stream:
            payload = stream.read(limit + 1)
    except (FileNotFoundError, NotADirectoryError, ProcessLookupError) as error:
        raise ProcessGoneError(f"process entry disappeared: {path}") from error
    except OSError as error:
        if error.errno in {errno.ENOENT, errno.ESRCH}:
            raise ProcessGoneError(f"process entry disappeared: {path}") from error
        raise TargetProcessError(f"cannot read process entry: {path}: {error}") from error
    if len(payload) > limit:
        raise TargetProcessError(f"process entry exceeds {limit} bytes: {path}")
    return payload


def _read_process_stat(proc_root: Path, pid: int) -> ProcessStat:
    raw = _read_limited(proc_root / str(pid) / "stat", limit=64 * 1024)
    opening = raw.find(b"(")
    closing = raw.rfind(b") ")
    if opening <= 0 or closing <= opening:
        raise TargetProcessError(f"malformed /proc stat for PID {pid}")
    try:
        observed_pid = int(raw[:opening].strip())
        fields = raw[closing + 2 :].split()
        # fields[0] is proc(5) field 3 (state), so field 22 is index 19.
        if len(fields) < 20:
            raise ValueError("too few stat fields")
        state = fields[0].decode("ascii")
        ppid = int(fields[1])
        starttime_ticks = int(fields[19])
    except (UnicodeDecodeError, ValueError) as error:
        raise TargetProcessError(f"malformed /proc stat for PID {pid}") from error
    if (
        observed_pid != pid
        or len(state) != 1
        or ppid < 0
        or starttime_ticks < 0
    ):
        raise TargetProcessError(f"invalid /proc stat identity for PID {pid}")
    return ProcessStat(pid, ppid, state, starttime_ticks)


def _read_effective_uid(proc_root: Path, pid: int) -> int:
    raw = _read_limited(proc_root / str(pid) / "status", limit=1024 * 1024)
    uid_lines = [line for line in raw.splitlines() if line.startswith(b"Uid:")]
    if len(uid_lines) != 1:
        raise TargetProcessError(f"PID {pid} status lacks one exact Uid field")
    fields = uid_lines[0].split()
    if len(fields) != 5:
        raise TargetProcessError(f"PID {pid} has a malformed Uid field")
    try:
        uids = tuple(int(field) for field in fields[1:])
    except ValueError as error:
        raise TargetProcessError(f"PID {pid} has a malformed Uid field") from error
    if any(uid < 0 for uid in uids):
        raise TargetProcessError(f"PID {pid} has a negative UID")
    # Linux permission checks use the effective identity.  All four UIDs remain
    # covered indirectly by the process command/starttime identity; this field
    # deliberately records the effective UID that authorizes the signal.
    return uids[1]


def _read_process_snapshot(proc_root: Path, pid: int) -> ProcessSnapshot:
    before = _read_process_stat(proc_root, pid)
    if before.state in TERMINAL_STATES:
        raise ProcessGoneError(f"PID {pid} is terminal ({before.state})")
    uid = _read_effective_uid(proc_root, pid)
    cmdline = _read_limited(
        proc_root / str(pid) / "cmdline",
        limit=1024 * 1024,
    )
    if not cmdline:
        raise TargetProcessError(f"live PID {pid} has an empty command line")
    after = _read_process_stat(proc_root, pid)
    if (
        after.starttime_ticks != before.starttime_ticks
        or after.ppid != before.ppid
    ):
        raise TargetProcessError(
            f"PID {pid} identity or parent changed during observation"
        )
    if after.state in TERMINAL_STATES:
        raise ProcessGoneError(f"PID {pid} became terminal ({after.state})")
    return ProcessSnapshot(
        pid=pid,
        ppid=after.ppid,
        state=after.state,
        starttime_ticks=after.starttime_ticks,
        uid=uid,
        cmdline=cmdline,
        cmdline_sha256=hashlib.sha256(cmdline).hexdigest(),
    )


def _argv(cmdline: bytes) -> tuple[bytes, ...]:
    parts = cmdline.split(b"\0")
    if parts and parts[-1] == b"":
        parts.pop()
    if not parts or any(part == b"" for part in parts):
        return ()
    return tuple(parts)


def _direct_python_script_index(
    argv: tuple[bytes, ...],
    launcher: bytes,
) -> int | None:
    """Return the direct script index, excluding NCU/torchrun wrappers."""

    if not argv:
        return None
    if argv[0] == launcher:
        return 0
    basename = argv[0].rsplit(b"/", 1)[-1]
    if PYTHON_BASENAME_PATTERN.fullmatch(basename) is None:
        return None
    index = 1
    while index < len(argv):
        token = argv[index]
        if token == launcher:
            return index
        # ``-m`` and ``-c`` are intentionally absent: a module/command wrapper
        # that later mentions the launcher is not the policy worker.
        if token in PYTHON_FLAGS_WITHOUT_VALUE:
            index += 1
            continue
        if token in PYTHON_FLAGS_WITH_VALUE:
            index += 2
            continue
        if (
            (token.startswith(b"-W") or token.startswith(b"-X"))
            and len(token) > 2
        ):
            index += 1
            continue
        return None
    return None


def _matches_exact_target(
    snapshot: ProcessSnapshot,
    *,
    launcher_path: str,
    port: int,
) -> bool:
    argv = _argv(snapshot.cmdline)
    launcher = os.fsencode(launcher_path)
    script_index = _direct_python_script_index(argv, launcher)
    if script_index is None:
        return False
    if sum(token == launcher for token in argv) != 1:
        return False
    arguments = argv[script_index + 1 :]
    if any(token.startswith(b"--port=") for token in arguments):
        return False
    positions = [
        index for index, token in enumerate(arguments) if token == b"--port"
    ]
    if len(positions) != 1:
        return False
    position = positions[0]
    if position + 1 >= len(arguments):
        return False
    return arguments[position + 1] == str(port).encode("ascii")


def _identity_payload(snapshot: ProcessSnapshot) -> dict[str, object]:
    return {
        "pid": snapshot.pid,
        "ppid": snapshot.ppid,
        "starttime_ticks": snapshot.starttime_ticks,
        "uid": snapshot.uid,
        "cmdline_sha256": snapshot.cmdline_sha256,
    }


def _same_process_instance(
    left: ProcessSnapshot,
    right: ProcessSnapshot,
    *,
    compare_parent: bool = True,
) -> bool:
    return (
        left.pid == right.pid
        and left.starttime_ticks == right.starttime_ticks
        and left.uid == right.uid
        and left.cmdline_sha256 == right.cmdline_sha256
        and (not compare_parent or left.ppid == right.ppid)
    )


def _enumerate_stats(proc_root: Path) -> dict[int, ProcessStat]:
    try:
        entries = tuple(proc_root.iterdir())
    except OSError as error:
        raise TargetProcessError(f"cannot enumerate {proc_root}: {error}") from error
    result: dict[int, ProcessStat] = {}
    for entry in entries:
        if not entry.name.isascii() or not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        if pid <= 0:
            continue
        try:
            observed = _read_process_stat(proc_root, pid)
        except ProcessGoneError:
            continue
        result[pid] = observed
    return result


def _is_descendant(
    pid: int,
    *,
    wrapper_pid: int,
    stats: dict[int, ProcessStat],
) -> bool:
    seen: set[int] = set()
    current = pid
    while current != wrapper_pid:
        if current in seen:
            raise TargetProcessError("cycle observed in process parent chain")
        seen.add(current)
        observed = stats.get(current)
        if observed is None or observed.ppid <= 0:
            return False
        current = observed.ppid
    return pid != wrapper_pid


def _matching_descendants(
    *,
    proc_root: Path,
    wrapper: ProcessSnapshot,
    launcher_path: str,
    port: int,
    owner_uid: int,
) -> tuple[ProcessSnapshot, ...]:
    current_wrapper = _read_process_snapshot(proc_root, wrapper.pid)
    if not _same_process_instance(
        current_wrapper,
        wrapper,
        compare_parent=False,
    ):
        raise TargetProcessError("NCU wrapper identity changed during discovery")
    stats = _enumerate_stats(proc_root)
    mapped_wrapper = stats.get(wrapper.pid)
    if (
        mapped_wrapper is None
        or mapped_wrapper.starttime_ticks != wrapper.starttime_ticks
        or mapped_wrapper.state in TERMINAL_STATES
    ):
        raise TargetProcessError("NCU wrapper disappeared during discovery")

    matches: list[ProcessSnapshot] = []
    for pid in sorted(stats):
        if not _is_descendant(pid, wrapper_pid=wrapper.pid, stats=stats):
            continue
        try:
            snapshot = _read_process_snapshot(proc_root, pid)
        except ProcessGoneError:
            continue
        if _matches_exact_target(
            snapshot,
            launcher_path=launcher_path,
            port=port,
        ):
            if snapshot.uid != owner_uid:
                raise TargetProcessError(
                    f"matching PID {pid} effective UID differs from the job UID"
                )
            matches.append(snapshot)
    return tuple(matches)


def _require_one_match(
    matches: tuple[ProcessSnapshot, ...],
    *,
    wrapper_pid: int,
) -> ProcessSnapshot:
    if not matches:
        raise TargetNotFoundError(
            "no live direct launcher process matched the exact path/--port "
            f"below NCU wrapper PID {wrapper_pid}; the wrapper itself is never eligible"
        )
    if len(matches) > 1:
        pids = ", ".join(str(match.pid) for match in matches)
        raise AmbiguousTargetError(
            "multiple live direct launcher descendants matched the exact "
            f"path/--port below NCU wrapper PID {wrapper_pid}: {pids}"
        )
    return matches[0]


def _build_ancestor_chain(
    *,
    proc_root: Path,
    target: ProcessSnapshot,
    wrapper: ProcessSnapshot,
    owner_uid: int,
) -> tuple[ProcessSnapshot, ...]:
    chain = [target]
    seen = {target.pid}
    current = target
    while current.pid != wrapper.pid:
        if current.ppid <= 0:
            raise TargetProcessError(
                "target parent chain ended before reaching the NCU wrapper"
            )
        if current.ppid in seen:
            raise TargetProcessError("cycle observed in target ancestor chain")
        try:
            parent = _read_process_snapshot(proc_root, current.ppid)
        except ProcessGoneError as error:
            raise TargetProcessError(
                "target ancestor disappeared before identity capture"
            ) from error
        if parent.uid != owner_uid:
            raise TargetProcessError(
                f"ancestor PID {parent.pid} effective UID differs from the job UID"
            )
        chain.append(parent)
        seen.add(parent.pid)
        current = parent
        if len(chain) > 4096:
            raise TargetProcessError("target ancestor chain is unreasonably deep")
    if not _same_process_instance(
        chain[-1],
        wrapper,
        compare_parent=False,
    ):
        raise TargetProcessError(
            "target ancestor chain reached a changed NCU wrapper instance"
        )

    # Re-read every process after constructing the chain.  Parent relationships
    # through the target-to-wrapper edge must remain identical; the wrapper's
    # own parent is outside the recorded binding and may legitimately change.
    for index, recorded in enumerate(chain):
        try:
            current = _read_process_snapshot(proc_root, recorded.pid)
        except ProcessGoneError as error:
            raise TargetProcessError(
                f"PID {recorded.pid} disappeared before identity commit"
            ) from error
        compare_parent = index < len(chain) - 1
        if not _same_process_instance(
            current,
            recorded,
            compare_parent=compare_parent,
        ):
            raise TargetProcessError(
                f"PID {recorded.pid} changed before identity commit"
            )
        if compare_parent and current.ppid != chain[index + 1].pid:
            raise TargetProcessError(
                f"PID {recorded.pid} no longer has the recorded ancestor"
            )
    return tuple(chain)


def _canonical_json(payload: object) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _ancestor_binding_sha256(chain: list[dict[str, object]]) -> str:
    return hashlib.sha256(_canonical_json(chain)).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    parent = path.parent
    if not parent.is_dir() or parent.is_symlink():
        raise TargetProcessError(
            f"identity output parent must be a non-symlink directory: {parent}"
        )
    try:
        existing = path.lstat()
    except FileNotFoundError:
        existing = None
    if existing is not None and not stat.S_ISREG(existing.st_mode):
        raise TargetProcessError(
            f"identity output must not replace a non-regular file: {path}"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=parent,
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o644)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            directory_flags |= os.O_DIRECTORY
        directory_fd = os.open(parent, directory_flags)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _read_regular_file_bytes(
    path: Path,
    *,
    context: str,
    limit: int,
) -> tuple[bytes, os.stat_result]:
    try:
        observed = path.lstat()
    except FileNotFoundError as error:
        raise TargetProcessError(f"{context} does not exist: {path}") from error
    if not stat.S_ISREG(observed.st_mode):
        raise TargetProcessError(
            f"{context} must be a non-symlink regular file: {path}"
        )
    if observed.st_size <= 0 or observed.st_size > limit:
        raise TargetProcessError(f"{context} has an invalid size")

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise TargetProcessError(f"cannot open {context}: {path}") from error
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_dev != observed.st_dev
            or opened.st_ino != observed.st_ino
        ):
            raise TargetProcessError(f"{context} changed while opening")
        chunks: list[bytes] = []
        remaining = limit + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        if (
            after.st_dev != opened.st_dev
            or after.st_ino != opened.st_ino
            or after.st_size != opened.st_size
        ):
            raise TargetProcessError(f"{context} changed while reading")
    finally:
        os.close(descriptor)
    if len(raw) > limit:
        raise TargetProcessError(f"{context} exceeds the size limit")
    return raw, opened


def _read_rank_device_identity(path: Path) -> dict[str, object]:
    if not path.is_absolute() or Path(os.path.normpath(path)) != path:
        raise TargetProcessError(
            "rank-device path must be absolute and normalized"
        )
    raw, opened = _read_regular_file_bytes(
        path,
        context="rank-device record",
        limit=MAX_RECORD_BYTES,
    )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TargetProcessError("rank-device record is not valid JSON") from error
    if not isinstance(payload, dict):
        raise TargetProcessError("rank-device record must contain a JSON object")
    exact_fields = {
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
    if set(payload) != exact_fields:
        raise TargetProcessError("rank-device record has unexpected fields")
    expected_integer_values = {
        "schema_version": 1,
        "rank": 0,
        "local_rank": 0,
        "world_size": 1,
        "expected_world_size": 1,
        "logical_cuda_device": 0,
    }
    for field, expected in expected_integer_values.items():
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value != expected:
            raise TargetProcessError(
                f"rank-device record has invalid {field}: {value!r}"
            )
    if payload.get("cuda_visible_selector") != "0":
        raise TargetProcessError(
            "rank-device record has invalid cuda_visible_selector: "
            f"{payload.get('cuda_visible_selector')!r}"
        )
    pid = _positive_pid(payload.get("pid"), label="rank-device PID")
    gpu_uuid = payload.get("gpu_uuid")
    device_name = payload.get("device_name")
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-"):
        raise TargetProcessError("rank-device record has an invalid GPU UUID")
    if not isinstance(device_name, str) or not device_name:
        raise TargetProcessError("rank-device record has an invalid device name")
    return {
        "path": str(path),
        "pid": pid,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": opened.st_size,
    }


def capture_target_identity(
    *,
    wrapper_pid: int,
    launcher_path: Path | str,
    port: int,
    rank_device_path: Path,
    output_path: Path,
    proc_root: Path = DEFAULT_PROC_ROOT,
    owner_uid: int | None = None,
) -> dict[str, object]:
    """Capture one stable exact target and atomically write its identity."""

    wrapper_pid = _positive_pid(wrapper_pid, label="wrapper PID")
    launcher = _validated_launcher_path(launcher_path)
    port = _validated_port(port)
    if owner_uid is None:
        owner_uid = os.geteuid()
    if (
        isinstance(owner_uid, bool)
        or not isinstance(owner_uid, int)
        or owner_uid < 0
    ):
        raise TargetProcessError("owner UID must be a non-negative integer")

    rank_device = _read_rank_device_identity(rank_device_path)
    try:
        wrapper = _read_process_snapshot(proc_root, wrapper_pid)
    except ProcessGoneError as error:
        raise TargetProcessError(
            f"NCU wrapper PID {wrapper_pid} is not live"
        ) from error
    if wrapper.uid != owner_uid:
        raise TargetProcessError(
            "NCU wrapper effective UID differs from the job UID"
        )

    first = _require_one_match(
        _matching_descendants(
            proc_root=proc_root,
            wrapper=wrapper,
            launcher_path=launcher,
            port=port,
            owner_uid=owner_uid,
        ),
        wrapper_pid=wrapper_pid,
    )
    second = _require_one_match(
        _matching_descendants(
            proc_root=proc_root,
            wrapper=wrapper,
            launcher_path=launcher,
            port=port,
            owner_uid=owner_uid,
        ),
        wrapper_pid=wrapper_pid,
    )
    if not _same_process_instance(first, second):
        raise TargetProcessError(
            "matching target changed across the stable discovery scans"
        )
    if second.pid == wrapper_pid:
        raise TargetProcessError("refusing to record the NCU wrapper as its target")
    if second.pid != rank_device["pid"]:
        raise TargetProcessError(
            "unique launcher PID does not equal rank_device_0.json PID "
            f"(launcher={second.pid}, rank-device={rank_device['pid']})"
        )

    chain = _build_ancestor_chain(
        proc_root=proc_root,
        target=second,
        wrapper=wrapper,
        owner_uid=owner_uid,
    )
    rank_device_recheck = _read_rank_device_identity(rank_device_path)
    if rank_device_recheck != rank_device:
        raise TargetProcessError(
            "rank-device record changed during target identity capture"
        )
    chain_payload = [_identity_payload(snapshot) for snapshot in chain]
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": RECORD_KIND,
        "captured_at_unix_ns": time.time_ns(),
        "launcher_path": launcher,
        "port": port,
        "rank_device": rank_device,
        "target": chain_payload[0],
        "wrapper": chain_payload[-1],
        "ancestor_chain": chain_payload,
        "ancestor_binding_sha256": _ancestor_binding_sha256(chain_payload),
    }
    _write_json_atomic(output_path, payload)
    return payload


def _identity_from_payload(
    value: object,
    *,
    context: str,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TargetProcessError(f"{context} identity must be an object")
    expected = {
        "pid",
        "ppid",
        "starttime_ticks",
        "uid",
        "cmdline_sha256",
    }
    if set(value) != expected:
        raise TargetProcessError(f"{context} identity has unexpected fields")
    pid = _positive_pid(value.get("pid"), label=f"{context} PID")
    ppid = value.get("ppid")
    starttime = value.get("starttime_ticks")
    uid = value.get("uid")
    digest = value.get("cmdline_sha256")
    if isinstance(ppid, bool) or not isinstance(ppid, int) or ppid < 0:
        raise TargetProcessError(f"{context} PPID must be non-negative")
    if (
        isinstance(starttime, bool)
        or not isinstance(starttime, int)
        or starttime < 0
    ):
        raise TargetProcessError(f"{context} starttime must be non-negative")
    if isinstance(uid, bool) or not isinstance(uid, int) or uid < 0:
        raise TargetProcessError(f"{context} UID must be non-negative")
    if not isinstance(digest, str) or SHA256_PATTERN.fullmatch(digest) is None:
        raise TargetProcessError(f"{context} command hash is invalid")
    return {
        "pid": pid,
        "ppid": ppid,
        "starttime_ticks": starttime,
        "uid": uid,
        "cmdline_sha256": digest,
    }


def _read_identity_record(path: Path) -> dict[str, object]:
    raw, _ = _read_regular_file_bytes(
        path,
        context="identity record",
        limit=MAX_RECORD_BYTES,
    )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TargetProcessError("identity record is not valid JSON") from error
    if not isinstance(payload, dict):
        raise TargetProcessError("identity record must contain a JSON object")
    expected_fields = {
        "schema_version",
        "kind",
        "captured_at_unix_ns",
        "launcher_path",
        "port",
        "rank_device",
        "target",
        "wrapper",
        "ancestor_chain",
        "ancestor_binding_sha256",
    }
    if set(payload) != expected_fields:
        raise TargetProcessError("identity record has unexpected fields")
    schema_version = payload.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
        or payload.get("kind") != RECORD_KIND
    ):
        raise TargetProcessError("identity record schema/kind is unsupported")
    captured_at = payload.get("captured_at_unix_ns")
    if (
        isinstance(captured_at, bool)
        or not isinstance(captured_at, int)
        or captured_at <= 0
    ):
        raise TargetProcessError("identity record capture timestamp is invalid")
    launcher = payload.get("launcher_path")
    if not isinstance(launcher, str):
        raise TargetProcessError("identity record launcher path is invalid")
    _validated_launcher_path(launcher)
    _validated_port(payload.get("port"))
    raw_rank_device = payload.get("rank_device")
    if not isinstance(raw_rank_device, dict):
        raise TargetProcessError("identity record rank-device binding is invalid")
    if set(raw_rank_device) != {"path", "pid", "sha256", "size_bytes"}:
        raise TargetProcessError(
            "identity record rank-device binding has unexpected fields"
        )
    rank_device_path = raw_rank_device.get("path")
    rank_device_pid = raw_rank_device.get("pid")
    rank_device_sha256 = raw_rank_device.get("sha256")
    rank_device_size = raw_rank_device.get("size_bytes")
    if (
        not isinstance(rank_device_path, str)
        or not Path(rank_device_path).is_absolute()
        or Path(os.path.normpath(rank_device_path)) != Path(rank_device_path)
    ):
        raise TargetProcessError(
            "identity record rank-device path is invalid"
        )
    _positive_pid(rank_device_pid, label="bound rank-device PID")
    if (
        not isinstance(rank_device_sha256, str)
        or SHA256_PATTERN.fullmatch(rank_device_sha256) is None
    ):
        raise TargetProcessError(
            "identity record rank-device SHA-256 is invalid"
        )
    if (
        isinstance(rank_device_size, bool)
        or not isinstance(rank_device_size, int)
        or rank_device_size <= 0
    ):
        raise TargetProcessError("identity record rank-device size is invalid")

    raw_chain = payload.get("ancestor_chain")
    if not isinstance(raw_chain, list) or len(raw_chain) < 2:
        raise TargetProcessError(
            "identity record must bind target through at least one wrapper"
        )
    chain = [
        _identity_from_payload(entry, context=f"ancestor_chain[{index}]")
        for index, entry in enumerate(raw_chain)
    ]
    target = _identity_from_payload(payload.get("target"), context="target")
    wrapper = _identity_from_payload(payload.get("wrapper"), context="wrapper")
    if target != chain[0] or wrapper != chain[-1]:
        raise TargetProcessError(
            "target/wrapper records do not match the ancestor-chain endpoints"
        )
    if target["pid"] == wrapper["pid"]:
        raise TargetProcessError("identity record selects the NCU wrapper as target")
    if target["pid"] != rank_device_pid:
        raise TargetProcessError(
            "identity target PID differs from the bound rank-device PID"
        )
    if len({entry["pid"] for entry in chain}) != len(chain):
        raise TargetProcessError("identity record ancestor chain repeats a PID")
    for current, parent in zip(chain, chain[1:]):
        if current["ppid"] != parent["pid"]:
            raise TargetProcessError(
                "identity record ancestor chain has a broken parent edge"
            )
    binding = payload.get("ancestor_binding_sha256")
    if (
        not isinstance(binding, str)
        or SHA256_PATTERN.fullmatch(binding) is None
        or binding != _ancestor_binding_sha256(chain)
    ):
        raise TargetProcessError("identity record ancestor binding is invalid")

    payload["target"] = target
    payload["wrapper"] = wrapper
    payload["ancestor_chain"] = chain
    return payload


def _assert_snapshot_matches(
    snapshot: ProcessSnapshot,
    expected: dict[str, object],
    *,
    context: str,
    compare_parent: bool,
) -> None:
    if snapshot.pid != expected["pid"]:
        raise TargetProcessError(f"{context} PID changed")
    if snapshot.starttime_ticks != expected["starttime_ticks"]:
        raise TargetProcessError(
            f"{context} PID reuse detected: starttime changed"
        )
    if snapshot.uid != expected["uid"]:
        raise TargetProcessError(f"{context} effective UID changed")
    if snapshot.cmdline_sha256 != expected["cmdline_sha256"]:
        raise TargetProcessError(f"{context} command line changed")
    if compare_parent and snapshot.ppid != expected["ppid"]:
        raise TargetProcessError(f"{context} parent changed")


def _load_linux_libc() -> object:
    if sys.platform != "linux":
        raise TargetProcessError(
            "exact-instance signaling requires Linux pidfd support"
        )
    try:
        return ctypes.CDLL(None, use_errno=True)
    except OSError as error:
        raise TargetProcessError(
            f"cannot load the Linux process libc for pidfd operations: {error}"
        ) from error


def _raise_pidfd_errno(operation: str) -> None:
    error_number = ctypes.get_errno()
    if error_number <= 0:
        error_number = errno.EIO
    raise OSError(error_number, f"{operation} failed: {os.strerror(error_number)}")


def _validated_pidfd_syscall_number(operation: str, machine: str) -> int:
    normalized = machine.lower()
    numbers = PIDFD_SYSCALL_NUMBERS.get(normalized)
    if numbers is None or operation not in numbers:
        raise TargetProcessError(
            f"no validated Linux {operation} syscall number for architecture "
            f"{machine!r}"
        )
    return numbers[operation]


def _pidfd_open_via_libc(
    pid: int,
    *,
    libc: object | None = None,
    machine: str | None = None,
) -> int:
    """Open a pidfd through exported libc or a validated Linux syscall."""

    if libc is None:
        libc = _load_linux_libc()
    try:
        function = getattr(libc, "pidfd_open")
    except AttributeError:
        function = None
    if function is not None:
        function.argtypes = [ctypes.c_int, ctypes.c_uint]
        function.restype = ctypes.c_int
        descriptor = int(function(pid, 0))
    else:
        try:
            syscall = getattr(libc, "syscall")
        except AttributeError as error:
            raise TargetProcessError(
                "libc exports neither pidfd_open nor syscall"
            ) from error
        syscall.restype = ctypes.c_long
        number = _validated_pidfd_syscall_number(
            "pidfd_open",
            machine or platform.machine(),
        )
        descriptor = int(
            syscall(
                ctypes.c_long(number),
                ctypes.c_int(pid),
                ctypes.c_uint(0),
            )
        )
    if descriptor < 0:
        _raise_pidfd_errno("pidfd_open")
    return descriptor


def _pidfd_send_via_libc(
    pidfd: int,
    signal_number: int,
    *,
    libc: object | None = None,
    machine: str | None = None,
) -> None:
    """Send through exported libc or a validated Linux pidfd syscall."""

    if libc is None:
        libc = _load_linux_libc()
    try:
        function = getattr(libc, "pidfd_send_signal")
    except AttributeError:
        function = None
    if function is not None:
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        function.restype = ctypes.c_int
        result = int(function(pidfd, signal_number, None, 0))
    else:
        try:
            syscall = getattr(libc, "syscall")
        except AttributeError as error:
            raise TargetProcessError(
                "libc exports neither pidfd_send_signal nor syscall"
            ) from error
        syscall.restype = ctypes.c_long
        number = _validated_pidfd_syscall_number(
            "pidfd_send_signal",
            machine or platform.machine(),
        )
        result = int(
            syscall(
                ctypes.c_long(number),
                ctypes.c_int(pidfd),
                ctypes.c_int(signal_number),
                ctypes.c_void_p(),
                ctypes.c_uint(0),
            )
        )
    if result < 0:
        _raise_pidfd_errno("pidfd_send_signal")
    if result != 0:
        raise TargetProcessError(
            f"pidfd_send_signal returned unexpected result {result}"
        )


def _default_pidfd_open(pid: int) -> object:
    opener = getattr(os, "pidfd_open", None)
    if opener is not None:
        return opener(pid, 0)
    return _pidfd_open_via_libc(pid)


def _default_pidfd_send(pidfd: object, signal_number: int) -> None:
    sender = getattr(signal, "pidfd_send_signal", None)
    if sender is not None:
        sender(pidfd, signal_number, None, 0)
        return
    if not isinstance(pidfd, int):
        raise TargetProcessError(
            "pidfd implementation returned a non-integer fd"
        )
    _pidfd_send_via_libc(pidfd, signal_number)


def _default_pidfd_close(pidfd: object) -> None:
    if not isinstance(pidfd, int):
        raise TargetProcessError("pidfd implementation returned a non-integer fd")
    os.close(pidfd)


def _already_exited(
    *,
    pid: int,
    signal_number: int,
    reason: str,
) -> dict[str, object]:
    return {
        "status": "already-exited",
        "pid": pid,
        "signal": signal.Signals(signal_number).name,
        "reason": reason,
    }


def signal_recorded_target(
    *,
    identity_path: Path,
    wrapper_pid: int,
    launcher_path: Path | str,
    port: int,
    rank_device_path: Path,
    signal_number: int = signal.SIGTERM,
    proc_root: Path = DEFAULT_PROC_ROOT,
    owner_uid: int | None = None,
    pidfd_open: PidfdOpen = _default_pidfd_open,
    pidfd_send: PidfdSend = _default_pidfd_send,
    pidfd_close: PidfdClose = _default_pidfd_close,
) -> dict[str, object]:
    """Validate the captured identity and signal only that process instance."""

    wrapper_pid = _positive_pid(wrapper_pid, label="wrapper PID")
    launcher = _validated_launcher_path(launcher_path)
    port = _validated_port(port)
    try:
        signal_name = signal.Signals(signal_number).name
    except (TypeError, ValueError) as error:
        raise TargetProcessError("signal number is invalid") from error
    if signal_number <= 0:
        raise TargetProcessError("signal number must be positive")
    if owner_uid is None:
        owner_uid = os.geteuid()
    if (
        isinstance(owner_uid, bool)
        or not isinstance(owner_uid, int)
        or owner_uid < 0
    ):
        raise TargetProcessError("owner UID must be a non-negative integer")

    record = _read_identity_record(identity_path)
    if record["launcher_path"] != launcher:
        raise TargetProcessError("identity record launcher path differs from expected")
    if record["port"] != port:
        raise TargetProcessError("identity record port differs from expected")
    bound_rank_device = record["rank_device"]
    assert isinstance(bound_rank_device, dict)
    if bound_rank_device["path"] != str(rank_device_path):
        raise TargetProcessError(
            "identity record rank-device path differs from expected"
        )
    current_rank_device = _read_rank_device_identity(rank_device_path)
    if current_rank_device != bound_rank_device:
        raise TargetProcessError(
            "rank-device record no longer matches the captured binding"
        )
    wrapper = record["wrapper"]
    target = record["target"]
    chain = record["ancestor_chain"]
    assert isinstance(wrapper, dict)
    assert isinstance(target, dict)
    assert isinstance(chain, list)
    if wrapper["pid"] != wrapper_pid:
        raise TargetProcessError("identity record wrapper PID differs from expected")
    if target["uid"] != owner_uid or wrapper["uid"] != owner_uid:
        raise TargetProcessError(
            "recorded target/wrapper effective UID differs from the job UID"
        )

    target_pid = int(target["pid"])
    try:
        pidfd = pidfd_open(target_pid)
    except ProcessLookupError:
        return _already_exited(
            pid=target_pid,
            signal_number=signal_number,
            reason="target PID is no longer present",
        )
    except OSError as error:
        if error.errno == errno.ESRCH:
            return _already_exited(
                pid=target_pid,
                signal_number=signal_number,
                reason="target PID is no longer present",
            )
        raise TargetProcessError(
            f"cannot open pidfd for target PID {target_pid}: {error}"
        ) from error

    try:
        try:
            initial_stat = _read_process_stat(proc_root, target_pid)
        except ProcessGoneError:
            return _already_exited(
                pid=target_pid,
                signal_number=signal_number,
                reason="target exited after pidfd open",
            )
        if initial_stat.starttime_ticks != target["starttime_ticks"]:
            raise TargetProcessError(
                "target PID reuse detected before signal: starttime changed"
            )
        if initial_stat.state in TERMINAL_STATES:
            return _already_exited(
                pid=target_pid,
                signal_number=signal_number,
                reason=f"target is terminal ({initial_stat.state})",
            )

        for index, expected in enumerate(chain):
            pid = int(expected["pid"])
            try:
                current = _read_process_snapshot(proc_root, pid)
            except ProcessGoneError as error:
                if index == 0:
                    return _already_exited(
                        pid=target_pid,
                        signal_number=signal_number,
                        reason="target exited during identity validation",
                    )
                raise TargetProcessError(
                    f"recorded ancestor PID {pid} is no longer live"
                ) from error
            _assert_snapshot_matches(
                current,
                expected,
                context=(
                    "target"
                    if index == 0
                    else "NCU wrapper"
                    if index == len(chain) - 1
                    else f"ancestor PID {pid}"
                ),
                compare_parent=index < len(chain) - 1,
            )
            if current.uid != owner_uid:
                raise TargetProcessError(
                    f"recorded process PID {pid} effective UID differs from the job UID"
                )
            if index < len(chain) - 1 and current.ppid != chain[index + 1]["pid"]:
                raise TargetProcessError(
                    f"recorded ancestor edge from PID {pid} changed"
                )

        # The target is re-read after all ancestors to narrow the validation-to-
        # signal window.  pidfd_send_signal then addresses this exact process
        # instance even if its numeric PID is concurrently recycled.
        try:
            current_target = _read_process_snapshot(proc_root, target_pid)
        except ProcessGoneError:
            return _already_exited(
                pid=target_pid,
                signal_number=signal_number,
                reason="target exited immediately before signal",
            )
        _assert_snapshot_matches(
            current_target,
            target,
            context="target",
            compare_parent=True,
        )
        if not _matches_exact_target(
            current_target,
            launcher_path=launcher,
            port=port,
        ):
            raise TargetProcessError(
                "target no longer matches the exact launcher path/--port"
            )
        try:
            pidfd_send(pidfd, signal_number)
        except ProcessLookupError:
            return _already_exited(
                pid=target_pid,
                signal_number=signal_number,
                reason="target exited before pidfd signal delivery",
            )
        except OSError as error:
            if error.errno == errno.ESRCH:
                return _already_exited(
                    pid=target_pid,
                    signal_number=signal_number,
                    reason="target exited before pidfd signal delivery",
                )
            raise TargetProcessError(
                f"pidfd signal delivery failed for PID {target_pid}: {error}"
            ) from error
    finally:
        pidfd_close(pidfd)
    return {
        "status": "signaled",
        "pid": target_pid,
        "signal": signal_name,
    }


def _parse_signal(value: str) -> int:
    normalized = value.upper()
    if not normalized.startswith("SIG"):
        normalized = f"SIG{normalized}"
    try:
        number = int(getattr(signal, normalized))
        signal.Signals(number)
    except (AttributeError, TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"unsupported signal: {value}") from error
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
    capture.add_argument("--rank-device", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--timeout-seconds", type=float, default=0.0)
    capture.add_argument("--poll-seconds", type=float, default=0.2)

    deliver = commands.add_parser("signal")
    deliver.add_argument("--identity", type=Path, required=True)
    deliver.add_argument("--wrapper-pid", type=int, required=True)
    deliver.add_argument("--launcher-path", type=Path, required=True)
    deliver.add_argument("--port", type=int, required=True)
    deliver.add_argument("--rank-device", type=Path, required=True)
    deliver.add_argument("--signal", type=_parse_signal, default=signal.SIGTERM)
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
                raise TargetProcessError(
                    "capture timeout must be non-negative and poll interval positive"
                )
            deadline = time.monotonic() + args.timeout_seconds
            while True:
                try:
                    payload = capture_target_identity(
                        wrapper_pid=args.wrapper_pid,
                        launcher_path=args.launcher_path,
                        port=args.port,
                        rank_device_path=args.rank_device,
                        output_path=args.output,
                    )
                    break
                except TargetNotFoundError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(
                        min(args.poll_seconds, max(0.0, deadline - time.monotonic()))
                    )
            summary = {
                "status": "captured",
                "pid": payload["target"]["pid"],
                "wrapper_pid": payload["wrapper"]["pid"],
                "identity_path": str(args.output),
                "ancestor_binding_sha256": payload[
                    "ancestor_binding_sha256"
                ],
            }
        else:
            summary = signal_recorded_target(
                identity_path=args.identity,
                wrapper_pid=args.wrapper_pid,
                launcher_path=args.launcher_path,
                port=args.port,
                rank_device_path=args.rank_device,
                signal_number=args.signal,
            )
    except TargetProcessError as error:
        print(f"FATAL: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
