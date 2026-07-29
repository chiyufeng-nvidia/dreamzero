"""Normalize a diagnostic Nsight Systems capture without broadening claims.

The input directory is the output of ``profile_nsys_unified.sbatch`` in
``NSYS_CAPTURE_MODE=diagnostic``.  VeloQ JSON remains the row-level evidence;
this module verifies that every list is complete and emits a compact,
content-addressed summary.  CUDA activity-interval union is deliberately not
reported as hardware utilization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .nsys_capture_evidence import (
    IDENTITY_FILENAME as _TARGET_IDENTITY_FILENAME,
    INTENT_FILENAME as _TARGET_INTENT_FILENAME,
    SHUTDOWN_FILENAME as _TARGET_SHUTDOWN_FILENAME,
    NsysCaptureEvidenceError,
    validate_nsys_capture_completion,
)


RECORD_KIND = "dreamzero.nsys-diagnostics"
VELOQ_SCHEMA = "v1"
VELOQ_SOURCE = {"kind": "nsys", "version": "v3"}

_SHA256_FIELDS = (
    "engine_sha256",
    "source_bundle_sha256",
    "profile_input_bundle_sha256",
    "checkpoint_bundle_sha256",
    "wan_snapshot_bundle_sha256",
    "tokenizer_snapshot_bundle_sha256",
    "hardware_bundle_sha256",
    "runtime_stack_sha256",
    "software_bundle_sha256",
)
_TABLES = {
    "memcpy": "CUPTI_ACTIVITY_KIND_MEMCPY",
    "memset": "CUPTI_ACTIVITY_KIND_MEMSET",
}
_FILES = {
    "summary": ("veloq_summary.json", "nsys.summary"),
    "action_windows": ("veloq_action_slices.json", "nsys.slices"),
    "concurrency": ("veloq_diagnostic_concurrency.json", "nsys.concurrency"),
    "gaps": ("veloq_diagnostic_gaps.json", "nsys.gaps"),
    "memcpy": ("veloq_diagnostic_memcpy.json", "nsys.search"),
    "memset": ("veloq_diagnostic_memset.json", "nsys.search"),
    "graph_nodes": ("veloq_diagnostic_graph_nodes.json", "nsys.search"),
    "graphs": ("veloq_diagnostic_graph_replays.json", "nsys.graph-replays"),
    "gpu_metrics": ("veloq_diagnostic_gpu_metrics.json", "nsys.metrics"),
}
_QUERY_CONTRACT = "nsys_diagnostic_query_contract.json"
_MAX_GPU_METRIC_GAP_CADENCES = 2.0
_GRAPH_REPLAY_QUERY = "graph-replays"
_GRAPH_NODE_FALLBACK = "node-search-fallback"
_GRAPH_NODE_FALLBACK_REASON = (
    "node-mode-graph-replay-grouping-unavailable"
)
_GPU_METRICS_PROBE_DIR = "gpu_metrics_probe"
_GPU_METRICS_PROBE_RESULT_FIELDS = {
    "native_rc",
    "report_status",
    "veloq_rc",
    "capability_status",
    "probe_status",
    "reason_code",
}


class NsysDiagnosticError(ValueError):
    """Raised when diagnostic evidence is incomplete or inconsistent."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise NsysDiagnosticError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicates,
        )
    except FileNotFoundError as error:
        raise NsysDiagnosticError(f"missing {label}: {path}") from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NsysDiagnosticError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise NsysDiagnosticError(f"{label} must contain a JSON object")
    return payload


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise NsysDiagnosticError(f"{context} must be an object")
    return value


def _rows(value: Any, context: str) -> list[Mapping[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(row, Mapping) for row in value):
        raise NsysDiagnosticError(f"{context} must be an array of objects")
    return value


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise NsysDiagnosticError(f"{context} must be a nonempty string")
    return value


def _integer(value: Any, context: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise NsysDiagnosticError(f"{context} must be an integer")
    if minimum is not None and value < minimum:
        raise NsysDiagnosticError(f"{context} must be at least {minimum}")
    return value


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NsysDiagnosticError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise NsysDiagnosticError(f"{context} must be finite")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.is_symlink():
        raise NsysDiagnosticError(f"{label} must be a regular file: {path}")
    if path.stat().st_size <= 0:
        raise NsysDiagnosticError(f"{label} is empty: {path}")
    return path


def _artifact(path: Path, role: str) -> dict[str, Any]:
    _regular_file(path, role)
    return {
        "role": role,
        "filename": path.name,
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _parse_manifest(path: Path) -> dict[str, str]:
    manifest: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise NsysDiagnosticError(f"cannot read capture manifest {path}: {error}") from error
    for line_number, line in enumerate(lines, 1):
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise NsysDiagnosticError(
                f"capture manifest line {line_number} is not key=value"
            )
        key, value = line.split("=", 1)
        if not key or key in manifest:
            raise NsysDiagnosticError(
                f"capture manifest line {line_number} has an empty/duplicate key"
            )
        manifest[key] = value
    return manifest


def _parse_probe_result(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise NsysDiagnosticError(
            f"cannot read GPU-metrics probe result {path}: {error}"
        ) from error
    for line_number, line in enumerate(lines, 1):
        if "=" not in line:
            raise NsysDiagnosticError(
                "GPU-metrics probe result line "
                f"{line_number} is not key=value"
            )
        key, value = line.split("=", 1)
        if not key or key in result:
            raise NsysDiagnosticError(
                "GPU-metrics probe result line "
                f"{line_number} has an empty/duplicate key"
            )
        result[key] = value
    if set(result) != _GPU_METRICS_PROBE_RESULT_FIELDS:
        raise NsysDiagnosticError(
            "GPU-metrics probe result has an invalid field inventory"
        )
    return result


def _probe_return_code(value: str, context: str) -> int:
    if not re.fullmatch(r"0|[1-9][0-9]*", value):
        raise NsysDiagnosticError(f"{context} must be a nonnegative return code")
    result = int(value)
    if result > 255:
        raise NsysDiagnosticError(f"{context} exceeds the shell return-code range")
    return result


def _gpu_metrics_probe_provenance(
    root: Path,
    manifest: Mapping[str, str],
    *,
    requested_devices: str,
    actual_devices: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    required_text = manifest.get("gpu_metrics_required")
    if required_text not in {"true", "false"}:
        raise NsysDiagnosticError(
            "capture manifest gpu_metrics_required must be true or false"
        )
    required = required_text == "true"
    status = manifest.get("gpu_metrics_probe_status")
    reason_code = manifest.get("gpu_metrics_reason_code")
    native_text = manifest.get("gpu_metrics_probe_native_rc")
    report_status = manifest.get("gpu_metrics_probe_report_status")
    veloq_text = manifest.get("gpu_metrics_probe_veloq_rc")
    capability_status = manifest.get(
        "gpu_metrics_probe_capability_status"
    )
    if not all(
        isinstance(value, str)
        for value in (
            status,
            reason_code,
            native_text,
            report_status,
            veloq_text,
            capability_status,
        )
    ):
        raise NsysDiagnosticError(
            "capture manifest lacks complete GPU-metrics probe provenance"
        )

    probe_dir = root / _GPU_METRICS_PROBE_DIR
    if requested_devices == "none":
        expected = {
            "required": False,
            "actual_devices": "none",
            "status": "not-requested",
            "reason_code": "gpu-metrics-devices-none",
            "native_text": "not-run",
            "report_status": "not-requested",
            "veloq_text": "not-run",
            "capability_status": "not-checked",
        }
        observed = {
            "required": required,
            "actual_devices": actual_devices,
            "status": status,
            "reason_code": reason_code,
            "native_text": native_text,
            "report_status": report_status,
            "veloq_text": veloq_text,
            "capability_status": capability_status,
        }
        if observed != expected:
            raise NsysDiagnosticError(
                "unrequested GPU metrics have incoherent probe provenance"
            )
        if probe_dir.exists():
            raise NsysDiagnosticError(
                "GPU-metrics probe evidence exists although metrics were not requested"
            )
        return (
            {
                "required": False,
                "requested_devices": "none",
                "actual_devices": "none",
                "status": "not-requested",
                "reason_code": "gpu-metrics-devices-none",
                "native_exit_code": None,
                "report_status": "not-requested",
                "veloq_exit_code": None,
                "capability_status": "not-checked",
            },
            [],
        )

    if status not in {"available", "not-captured"}:
        raise NsysDiagnosticError(
            "requested GPU metrics have a non-normalizable probe status"
        )
    if required and status != "available":
        raise NsysDiagnosticError(
            "required GPU metrics cannot normalize without an available probe"
        )
    if not probe_dir.is_dir() or probe_dir.is_symlink():
        raise NsysDiagnosticError(
            "requested GPU metrics require a regular probe evidence directory"
        )

    result_path = _regular_file(
        probe_dir / "probe_result.env", "GPU-metrics probe result"
    )
    native_path = _regular_file(
        probe_dir / "native_exit_code.txt",
        "GPU-metrics native exit code",
    )
    probe_result = _parse_probe_result(result_path)
    manifest_result = {
        "native_rc": native_text,
        "report_status": report_status,
        "veloq_rc": veloq_text,
        "capability_status": capability_status,
        "probe_status": status,
        "reason_code": reason_code,
    }
    if probe_result != manifest_result:
        raise NsysDiagnosticError(
            "GPU-metrics probe result does not match the capture manifest"
        )

    native_rc = _probe_return_code(
        native_text, "capture manifest gpu_metrics_probe_native_rc"
    )
    if native_path.read_text(encoding="utf-8", errors="strict") != (
        f"{native_text}\n"
    ):
        raise NsysDiagnosticError(
            "GPU-metrics native exit-code evidence does not match the manifest"
        )

    artifacts = [
        _artifact(result_path, "gpu_metrics_probe_result"),
        _artifact(native_path, "gpu_metrics_probe_native_exit_code"),
    ]
    report_path = probe_dir / "probe.nsys-rep"
    summary_path = probe_dir / "veloq_summary.json"
    veloq_rc: int | None = None
    if report_status == "missing":
        if report_path.exists() or summary_path.exists():
            raise NsysDiagnosticError(
                "GPU-metrics probe has stale report/VeloQ evidence"
            )
        if veloq_text != "not-run" or capability_status != "not-checked":
            raise NsysDiagnosticError(
                "missing GPU-metrics report must not claim VeloQ capability work"
            )
    elif report_status == "nonempty":
        _regular_file(report_path, "GPU-metrics probe report")
        artifacts.append(
            _artifact(report_path, "gpu_metrics_probe_report")
        )
        veloq_rc = _probe_return_code(
            veloq_text, "capture manifest gpu_metrics_probe_veloq_rc"
        )
        if not summary_path.is_file() or summary_path.is_symlink():
            raise NsysDiagnosticError(
                "GPU-metrics VeloQ summary must be a regular file"
            )
        summary_size = summary_path.stat().st_size
        if summary_size > 0:
            artifacts.append(
                _artifact(summary_path, "gpu_metrics_probe_veloq_summary")
            )
        if veloq_rc != 0:
            if capability_status != "not-checked":
                raise NsysDiagnosticError(
                    "failed GPU-metrics VeloQ query cannot claim a capability result"
                )
        elif summary_size == 0:
            if capability_status != "summary-empty":
                raise NsysDiagnosticError(
                    "empty GPU-metrics VeloQ summary has incoherent capability status"
                )
        else:
            summary = _load_json(
                summary_path, "GPU-metrics probe VeloQ summary"
            )
            data = summary.get("data")
            auxiliary = (
                data.get("auxiliary")
                if isinstance(data, Mapping)
                else None
            )
            capabilities = (
                auxiliary.get("capabilities")
                if isinstance(auxiliary, Mapping)
                else None
            )
            derived = (
                "available"
                if (
                    "error" not in summary
                    and isinstance(capabilities, Mapping)
                    and capabilities.get("has_gpu_metrics") is True
                )
                else "unavailable"
            )
            if capability_status != derived:
                raise NsysDiagnosticError(
                    "GPU-metrics probe capability status disagrees with VeloQ"
                )
    else:
        raise NsysDiagnosticError(
            "capture manifest GPU-metrics report status is invalid"
        )

    probe_succeeded = (
        native_rc == 0
        and report_status == "nonempty"
        and veloq_rc == 0
        and capability_status == "available"
    )
    if status == "available":
        if (
            not probe_succeeded
            or actual_devices != requested_devices
            or actual_devices == "none"
            or reason_code != ""
        ):
            raise NsysDiagnosticError(
                "available GPU metrics have incoherent probe provenance"
            )
    elif (
        required
        or actual_devices != "none"
        or reason_code != "gpu-metrics-probe-failed"
        or probe_succeeded
    ):
        raise NsysDiagnosticError(
            "optional GPU-metrics non-capture lacks coherent failure evidence"
        )

    return (
        {
            "required": required,
            "requested_devices": requested_devices,
            "actual_devices": actual_devices,
            "status": status,
            **({"reason_code": reason_code} if reason_code else {}),
            "native_exit_code": native_rc,
            "report_status": report_status,
            "veloq_exit_code": veloq_rc,
            "capability_status": capability_status,
        },
        artifacts,
    )


def _manifest_sha(manifest: Mapping[str, str], key: str) -> str:
    value = manifest.get(key)
    if not isinstance(value, str) or len(value) != 64:
        raise NsysDiagnosticError(f"capture manifest {key} must be a SHA-256")
    try:
        int(value, 16)
    except ValueError as error:
        raise NsysDiagnosticError(
            f"capture manifest {key} must be a lowercase SHA-256"
        ) from error
    if value.lower() != value:
        raise NsysDiagnosticError(
            f"capture manifest {key} must be a lowercase SHA-256"
        )
    return value


def _query_contract(path: Path, *, gpu_enabled: bool) -> dict[str, Any]:
    payload = _load_json(path, "diagnostic query contract")
    schema_version = payload.get("schema_version")
    if schema_version == 1:
        expected_keys = {
            "schema_version",
            "row_limit",
            "graph_top_nodes_limit",
            "gpu_metrics_enabled",
            "queries",
        }
        graph_replay_policy = _GRAPH_REPLAY_QUERY
    elif schema_version == 2:
        expected_keys = {
            "schema_version",
            "row_limit",
            "graph_top_nodes_limit",
            "gpu_metrics_enabled",
            "graph_replay_policy",
            "queries",
        }
        graph_replay_policy = payload.get("graph_replay_policy")
        if graph_replay_policy != _GRAPH_NODE_FALLBACK:
            raise NsysDiagnosticError(
                "diagnostic query contract has an unsupported graph replay policy"
            )
    else:
        raise NsysDiagnosticError("diagnostic query contract has an invalid schema")
    if set(payload) != expected_keys:
        raise NsysDiagnosticError("diagnostic query contract has an invalid schema")
    row_limit = _integer(payload.get("row_limit"), "query row_limit", minimum=100_000)
    top_nodes = _integer(
        payload.get("graph_top_nodes_limit"),
        "query graph_top_nodes_limit",
        minimum=1,
    )
    if top_nodes > row_limit:
        raise NsysDiagnosticError("graph top-node limit exceeds the query row limit")
    if payload.get("gpu_metrics_enabled") is not gpu_enabled:
        raise NsysDiagnosticError(
            "query contract GPU-metric policy disagrees with the capture manifest"
        )
    queries = _mapping(payload.get("queries"), "query contract queries")
    limit = str(row_limit)
    top = str(top_nodes)
    expected: dict[str, list[str]] = {
        "action_windows": [
            "nsys", "slices", "TRACE",
            "--name-regex", "^action_chunk[0-9]+$", "--all-devices",
            "--sort", "start:asc", "--limit", limit, "--format", "json",
        ],
        "concurrency": [
            "nsys", "concurrency", "TRACE", "--all-devices",
            "--limit", limit, "--format", "json",
        ],
        "gaps": [
            "nsys", "gaps", "TRACE", "--scope", "device", "--all-devices",
            "--min-duration", "1ns", "--sort", "start:asc",
            "--limit", limit, "--format", "json",
        ],
        "memcpy": [
            "nsys", "search", "TRACE", "--type", "memcpy", "--all-devices",
            "--with-nvtx", "--sort", "start:asc", "--limit", limit,
            "--format", "json",
        ],
        "memset": [
            "nsys", "search", "TRACE", "--type", "memset", "--all-devices",
            "--with-nvtx", "--sort", "start:asc", "--limit", limit,
            "--format", "json",
        ],
        "graph_nodes": [
            "nsys", "search", "TRACE", "--type", "graph_node",
            "--all-devices", "--sort", "start:asc", "--limit", limit,
            "--format", "json",
        ],
        "gpu_metrics": [
            "nsys", "metrics", "TRACE", "--type", "gpu",
            "--sort", "name:asc", "--limit", limit, "--format", "json",
        ],
    }
    if graph_replay_policy == _GRAPH_REPLAY_QUERY:
        expected["graphs"] = [
            "nsys", "graph-replays", "TRACE", "--all-devices",
            "--sort", "start:asc", "--top-nodes", top,
            "--limit", limit, "--format", "json",
        ]
    if dict(queries) != expected:
        raise NsysDiagnosticError("diagnostic query argv contract is not canonical")
    return {
        "row_limit": row_limit,
        "graph_top_nodes_limit": top_nodes,
        "graph_replay_policy": graph_replay_policy,
    }


def _complete_list(data: Mapping[str, Any], context: str) -> list[Mapping[str, Any]]:
    rows = _rows(data.get("rows"), f"{context}.rows")
    count = _integer(data.get("count"), f"{context}.count", minimum=0)
    total = _integer(data.get("total_matched"), f"{context}.total_matched", minimum=0)
    if count != len(rows):
        raise NsysDiagnosticError(
            f"{context}.count={count} but {len(rows)} rows were retained"
        )
    if total != count:
        raise NsysDiagnosticError(
            f"{context} is truncated: retained {count} of {total} rows"
        )
    keys = [row.get("key") for row in rows]
    if any(not isinstance(key, str) or not key for key in keys):
        raise NsysDiagnosticError(f"{context} rows require stable keys")
    if len(keys) != len(set(keys)):
        raise NsysDiagnosticError(f"{context} contains duplicate row keys")
    return rows


def _envelope(
    path: Path,
    command: str,
    report: Path,
    expected_trace: tuple[str, int, int] | None,
) -> tuple[Mapping[str, Any], tuple[str, int, int]]:
    payload = _load_json(path, path.name)
    if payload.get("schema") != VELOQ_SCHEMA:
        raise NsysDiagnosticError(f"{path.name} has unsupported VeloQ schema")
    if payload.get("source") != VELOQ_SOURCE:
        raise NsysDiagnosticError(f"{path.name} has unsupported VeloQ NSys source")
    if payload.get("command") != command:
        raise NsysDiagnosticError(
            f"{path.name} command={payload.get('command')!r}, expected {command!r}"
        )
    if "error" in payload:
        raise NsysDiagnosticError(f"{path.name} contains a VeloQ error envelope")
    trace = _mapping(payload.get("trace"), f"{path.name}.trace")
    if trace.get("kind") != "nsys":
        raise NsysDiagnosticError(f"{path.name}.trace.kind must be 'nsys'")
    trace_path = _string(trace.get("path"), f"{path.name}.trace.path")
    if Path(trace_path).name != report.name:
        raise NsysDiagnosticError(f"{path.name} refers to a different NSys report")
    if Path(trace_path).is_absolute() and Path(trace_path).resolve() != report.resolve():
        raise NsysDiagnosticError(f"{path.name} trace path does not resolve to the report")
    span = _mapping(payload.get("trace_span"), f"{path.name}.trace_span")
    origin = _integer(span.get("origin_ns"), f"{path.name}.trace_span.origin_ns")
    duration = _integer(
        span.get("span_ns"), f"{path.name}.trace_span.span_ns", minimum=1
    )
    trace_identity = (trace_path, origin, duration)
    if expected_trace is not None and trace_identity != expected_trace:
        raise NsysDiagnosticError(f"{path.name} does not describe the same trace/span")
    data = _mapping(payload.get("data"), f"{path.name}.data")
    return data, trace_identity


def _summary(
    data: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, int]]:
    rows = _complete_list(data, "veloq summary")
    table_counts: dict[str, int] = {}
    for index, row in enumerate(rows):
        name = _string(row.get("name"), f"summary.rows[{index}].name")
        if name in table_counts:
            raise NsysDiagnosticError(f"summary repeats table {name!r}")
        table_counts[name] = _integer(
            row.get("row_count"), f"summary table {name}.row_count", minimum=0
        )
    auxiliary = _mapping(data.get("auxiliary"), "summary.auxiliary")
    raw_capabilities = _mapping(
        auxiliary.get("capabilities"), "summary.auxiliary.capabilities"
    )
    required = (
        "has_kernels",
        "has_memcpy",
        "has_memset",
        "has_nvtx",
        "has_runtime",
        "has_cuda_contexts",
        "has_graph_nodes",
        "has_graph_trace",
        "has_gpu_metrics",
    )
    capabilities: dict[str, bool] = {}
    for name in required:
        value = raw_capabilities.get(name)
        if not isinstance(value, bool):
            raise NsysDiagnosticError(f"summary capability {name} must be boolean")
        capabilities[name] = value
    if not capabilities["has_kernels"]:
        raise NsysDiagnosticError("diagnostic trace has no CUDA kernel activity")
    for capability, table in (
        ("has_memcpy", _TABLES["memcpy"]),
        ("has_memset", _TABLES["memset"]),
    ):
        present = table_counts.get(table, 0) > 0
        if capabilities[capability] != present:
            raise NsysDiagnosticError(
                f"summary capability {capability} disagrees with table {table}"
            )
    return capabilities, table_counts


def _concurrency(data: Mapping[str, Any]) -> dict[str, Any]:
    rows = _complete_list(data, "veloq concurrency")
    devices = []
    device_ids: set[int] = set()
    for index, row in enumerate(rows):
        context = f"concurrency.rows[{index}]"
        device = _integer(row.get("device_id"), f"{context}.device_id", minimum=0)
        if device in device_ids:
            raise NsysDiagnosticError(f"concurrency repeats device {device}")
        device_ids.add(device)
        summed = _integer(row.get("sum_busy_ns"), f"{context}.sum_busy_ns", minimum=0)
        covered = _integer(
            row.get("union_busy_ns"), f"{context}.union_busy_ns", minimum=0
        )
        overlap = _integer(row.get("overlap_ns"), f"{context}.overlap_ns", minimum=0)
        if summed - covered != overlap or covered > summed:
            raise NsysDiagnosticError(f"{context} has inconsistent interval arithmetic")
        compute_copy = _mapping(
            row.get("compute_vs_copy"), f"{context}.compute_vs_copy"
        )
        streams = _rows(row.get("streams"), f"{context}.streams")
        stream_ids: set[int] = set()
        for stream_index, stream in enumerate(streams):
            stream_context = f"{context}.streams[{stream_index}]"
            stream_id = _integer(
                stream.get("stream_id"), f"{stream_context}.stream_id", minimum=0
            )
            if stream_id in stream_ids:
                raise NsysDiagnosticError(
                    f"{context} repeats CUDA stream {stream_id}"
                )
            stream_ids.add(stream_id)
            stream_sum = _integer(
                stream.get("sum_busy_ns"),
                f"{stream_context}.sum_busy_ns",
                minimum=0,
            )
            stream_union = _integer(
                stream.get("union_busy_ns"),
                f"{stream_context}.union_busy_ns",
                minimum=0,
            )
            stream_overlap = _integer(
                stream.get("overlap_ns"),
                f"{stream_context}.overlap_ns",
                minimum=0,
            )
            _integer(
                stream.get("max_concurrency"),
                f"{stream_context}.max_concurrency",
                minimum=0,
            )
            if stream_sum - stream_union != stream_overlap:
                raise NsysDiagnosticError(
                    f"{stream_context} has inconsistent interval arithmetic"
                )
        devices.append(
            {
                "device_id": device,
                "sum_activity_duration_ns": summed,
                "covered_activity_interval_ns": covered,
                "overlap_duration_ns": overlap,
                "max_concurrent_activities": _integer(
                    row.get("max_concurrency"),
                    f"{context}.max_concurrency",
                    minimum=0,
                ),
                "stream_count": len(streams),
                "compute_interval_ns": _integer(
                    compute_copy.get("compute_union_ns"),
                    f"{context}.compute_union_ns",
                    minimum=0,
                ),
                "copy_interval_ns": _integer(
                    compute_copy.get("copy_union_ns"),
                    f"{context}.copy_union_ns",
                    minimum=0,
                ),
                "compute_copy_overlap_ns": _integer(
                    compute_copy.get("compute_copy_overlap_ns"),
                    f"{context}.compute_copy_overlap_ns",
                    minimum=0,
                ),
            }
        )
    return {
        "semantics": "GPU activity-interval coverage; not hardware utilization",
        "hardware_utilization": False,
        "devices": sorted(devices, key=lambda row: row["device_id"]),
    }


def _action_windows(
    data: Mapping[str, Any],
    *,
    first_action_chunk: int,
    action_chunk_count: int,
) -> dict[str, Any]:
    rows = _complete_list(data, "veloq action-window slices")
    expected_chunks = set(
        range(first_action_chunk, first_action_chunk + action_chunk_count)
    )
    by_device: dict[int, list[dict[str, Any]]] = {}
    seen: set[tuple[int, int]] = set()
    for index, row in enumerate(rows):
        context = f"action_windows.rows[{index}]"
        name = _string(row.get("name"), f"{context}.name")
        match = re.fullmatch(r"action_chunk(\d+)", name)
        if match is None or int(match.group(1)) not in expected_chunks:
            raise NsysDiagnosticError(f"{context} has unexpected range {name!r}")
        action_chunk = int(match.group(1))
        row_id = _string(row.get("row_id"), f"{context}.row_id")
        _string(row.get("key"), f"{context}.key")
        cpu = _mapping(row.get("cpu"), f"{context}.cpu")
        start = _integer(cpu.get("start_ns"), f"{context}.cpu.start_ns")
        end = _integer(cpu.get("end_ns"), f"{context}.cpu.end_ns")
        duration = _integer(
            cpu.get("duration_ns"), f"{context}.cpu.duration_ns", minimum=1
        )
        launcher_global_tid = _integer(
            cpu.get("global_tid"), f"{context}.cpu.global_tid", minimum=0
        )
        if end - start != duration:
            raise NsysDiagnosticError(f"{context} has inconsistent CPU bounds")
        gpu_attributed = _rows(
            row.get("gpu_attributed"), f"{context}.gpu_attributed"
        )
        if not gpu_attributed:
            raise NsysDiagnosticError(f"{context} has no GPU-attributed activity")
        device_ids = {
            _integer(
                item.get("device_id"),
                f"{context}.gpu_attributed.device_id",
                minimum=0,
            )
            for item in gpu_attributed
        }
        if len(device_ids) != 1:
            raise NsysDiagnosticError(
                f"{context} spans multiple devices and cannot identify one CFG rank"
            )
        device_id = next(iter(device_ids))
        identity = (device_id, action_chunk)
        if identity in seen:
            raise NsysDiagnosticError(
                f"action windows repeat device {device_id} action_chunk{action_chunk}"
            )
        seen.add(identity)
        by_device.setdefault(device_id, []).append(
            {
                "action_chunk": action_chunk,
                "start_ns": start,
                "end_ns": end,
                "duration_ns": duration,
                "row_id": row_id,
                "launcher_global_tid": launcher_global_tid,
            }
        )
    if len(by_device) != 2:
        raise NsysDiagnosticError(
            f"action windows must cover two rank devices, found {sorted(by_device)}"
        )
    for device_id, windows in by_device.items():
        if {window["action_chunk"] for window in windows} != expected_chunks:
            raise NsysDiagnosticError(
                f"device {device_id} action windows do not cover "
                f"{sorted(expected_chunks)}"
            )
        ordered = sorted(windows, key=lambda window: window["start_ns"])
        if any(
            left["end_ns"] > right["start_ns"]
            for left, right in zip(ordered, ordered[1:])
        ):
            raise NsysDiagnosticError(
                f"device {device_id} action windows overlap"
            )
        by_device[device_id] = ordered
    return {
        "scope": "captured-action-chunks",
        "first_action_chunk": first_action_chunk,
        "action_chunk_count": action_chunk_count,
        "devices": [
            {"device_id": device_id, "windows": windows}
            for device_id, windows in sorted(by_device.items())
        ],
    }


def _gaps(
    data: Mapping[str, Any],
    *,
    action_windows: Mapping[str, Any],
) -> dict[str, Any]:
    rows = _complete_list(data, "veloq gaps")
    if data.get("scope") != "device":
        raise NsysDiagnosticError("diagnostic gaps must use per-device scope")
    minimum = _integer(data.get("min_ns"), "gaps.min_ns", minimum=0)
    windows_by_device = {
        int(record["device_id"]): list(record["windows"])
        for record in action_windows["devices"]
    }
    normalized = []
    total = 0
    excluded_rows = 0
    excluded_duration = 0
    for index, row in enumerate(rows):
        context = f"gaps.rows[{index}]"
        start = _integer(row.get("start_ns"), f"{context}.start_ns")
        end = _integer(row.get("end_ns"), f"{context}.end_ns")
        duration = _integer(row.get("duration_ns"), f"{context}.duration_ns", minimum=0)
        if end - start != duration or duration < minimum:
            raise NsysDiagnosticError(f"{context} has inconsistent bounds/minimum")
        device_id = _integer(
            row.get("device_id"), f"{context}.device_id", minimum=0
        )
        if row.get("stream_id") is not None:
            raise NsysDiagnosticError(f"{context} is not a device-scope gap")
        if device_id not in windows_by_device:
            raise NsysDiagnosticError(
                f"{context} refers to device {device_id} without action windows"
            )
        previous = _mapping(row.get("prev"), f"{context}.prev")
        following = _mapping(row.get("next"), f"{context}.next")
        neighbors: dict[str, dict[str, Any]] = {}
        for neighbor, expected, label in (
            (previous, start, "prev"),
            (following, end, "next"),
        ):
            row_id = _string(
                neighbor.get("row_id"), f"{context}.{label}.row_id"
            )
            name = _string(neighbor.get("name"), f"{context}.{label}.name")
            timestamp = _integer(
                neighbor.get("timestamp_ns"), f"{context}.{label}.timestamp_ns"
            )
            stream_id = _integer(
                neighbor.get("stream_id"),
                f"{context}.{label}.stream_id",
                minimum=0,
            )
            if timestamp != expected:
                raise NsysDiagnosticError(
                    f"{context}.{label}.timestamp_ns does not match the gap boundary"
                )
            neighbors[label] = {
                "row_id": row_id,
                "name": name,
                "timestamp_ns": timestamp,
                "stream_id": stream_id,
            }
        matching_windows = [
            window
            for window in windows_by_device[device_id]
            if window["start_ns"] <= start and end <= window["end_ns"]
        ]
        if not matching_windows:
            excluded_rows += 1
            excluded_duration += duration
            continue
        if len(matching_windows) != 1:
            raise NsysDiagnosticError(
                f"{context} is contained by multiple action windows"
            )
        window = matching_windows[0]
        total += duration
        normalized.append(
            {
                "device_id": device_id,
                "action_chunk": window["action_chunk"],
                "action_window_row_id": window["row_id"],
                "launcher_global_tid": window["launcher_global_tid"],
                "start_ns": start,
                "end_ns": end,
                "duration_ns": duration,
                "previous": neighbors["prev"],
                "next": neighbors["next"],
            }
        )
    largest = sorted(
        normalized,
        key=lambda row: (
            -row["duration_ns"],
            row["device_id"],
            row["start_ns"],
        ),
    )
    per_device = []
    for device_id in sorted(windows_by_device):
        device_rows = [
            row for row in normalized if row["device_id"] == device_id
        ]
        per_device.append(
            {
                "device_id": device_id,
                "gap_count": len(device_rows),
                "total_qualifying_gap_ns": sum(
                    row["duration_ns"] for row in device_rows
                ),
            }
        )
    return {
        "scope": "device-within-captured-action-windows",
        "minimum_duration_ns": minimum,
        "raw_device_scope_gap_count": len(rows),
        "raw_device_scope_gap_ns": sum(
            _integer(row.get("duration_ns"), "gaps.duration_ns", minimum=0)
            for row in rows
        ),
        "excluded_outside_action_windows_count": excluded_rows,
        "excluded_outside_action_windows_ns": excluded_duration,
        "gap_count": len(normalized),
        "total_qualifying_gap_ns": total,
        "per_device": per_device,
        "largest_gaps": largest[:20],
        "largest_gaps_truncated": len(largest) > 20,
    }


def _transfers(
    data: Mapping[str, Any],
    *,
    kind: str,
    expected_count: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    rows = _complete_list(data, f"veloq {kind} search")
    if len(rows) != expected_count:
        raise NsysDiagnosticError(
            f"{kind} search retained {len(rows)} rows; summary reports {expected_count}"
        )
    bytes_values: list[int] = []
    duration_values: list[int] = []
    direction_values: list[str] = []
    nvtx_groups: dict[str, dict[str, Any]] = {}
    launcher_groups: dict[tuple[int, int | None, int | None], dict[str, Any]] = {}
    nvtx_present = 0
    launcher_present = 0
    for index, row in enumerate(rows):
        context = f"{kind}.rows[{index}]"
        if row.get("type") != kind:
            raise NsysDiagnosticError(f"{context}.type is not {kind!r}")
        row_id = _string(row.get("row_id"), f"{context}.row_id")
        if row.get("key") != row_id or not row_id.startswith(f"{kind}:"):
            raise NsysDiagnosticError(f"{context} has an invalid stable row identity")
        _integer(row.get("start_ns"), f"{context}.start_ns")
        duration_ns = _integer(
            row.get("duration_ns"), f"{context}.duration_ns", minimum=0
        )
        duration_values.append(duration_ns)
        for axis in ("device_id", "stream_id"):
            if row.get(axis) is not None:
                _integer(row[axis], f"{context}.{axis}", minimum=0)
        global_tid = row.get("global_tid")
        if global_tid is not None:
            launcher_tid = _integer(
                global_tid, f"{context}.global_tid", minimum=0
            )
            launcher_present += 1
            device_id = (
                _integer(row["device_id"], f"{context}.device_id", minimum=0)
                if row.get("device_id") is not None
                else None
            )
            stream_id = (
                _integer(row["stream_id"], f"{context}.stream_id", minimum=0)
                if row.get("stream_id") is not None
                else None
            )
            launcher_key = (launcher_tid, device_id, stream_id)
            launcher = launcher_groups.setdefault(
                launcher_key,
                {
                    "launcher_global_tid": launcher_tid,
                    "device_id": device_id,
                    "stream_id": stream_id,
                    "row_count": 0,
                    "duration_ns": 0,
                },
            )
            launcher["row_count"] += 1
            launcher["duration_ns"] += duration_ns
        raw_bytes = row.get("bytes")
        byte_count: int | None = None
        if type(raw_bytes) is int:
            if raw_bytes < 0:
                raise NsysDiagnosticError(f"{context}.bytes cannot be negative")
            byte_count = raw_bytes
            bytes_values.append(byte_count)
        direction: str | None = None
        if kind == "memcpy":
            raw_direction = row.get("copy_kind_name")
            if isinstance(raw_direction, str) and raw_direction:
                direction = raw_direction
                direction_values.append(direction)
        raw_nvtx = row.get("nvtx_context")
        if raw_nvtx is not None:
            nvtx = _mapping(raw_nvtx, f"{context}.nvtx_context")
            name = _string(nvtx.get("name"), f"{context}.nvtx_context.name")
            _string(nvtx.get("range_id"), f"{context}.nvtx_context.range_id")
            _integer(nvtx.get("depth"), f"{context}.nvtx_context.depth", minimum=0)
            if nvtx.get("iter_index") is not None:
                _integer(
                    nvtx.get("iter_index"),
                    f"{context}.nvtx_context.iter_index",
                    minimum=0,
                )
            nvtx_present += 1
            group = nvtx_groups.setdefault(
                name,
                {
                    "nvtx_name": name,
                    "row_count": 0,
                    "duration_ns": 0,
                    "byte_rows": 0,
                    "bytes": 0,
                    "directions": {},
                },
            )
            group["row_count"] += 1
            group["duration_ns"] += duration_ns
            if byte_count is not None:
                group["byte_rows"] += 1
                group["bytes"] += byte_count
            if direction is not None:
                group["directions"][direction] = (
                    group["directions"].get(direction, 0) + 1
                )
    byte_complete = len(bytes_values) == len(rows)
    direction_complete = kind != "memcpy" or len(direction_values) == len(rows)
    total_duration_ns = sum(duration_values)
    result: dict[str, Any] = {
        "row_count": len(rows),
        "row_coverage": "complete",
        "byte_field_coverage": {
            "present_rows": len(bytes_values),
            "expected_rows": len(rows),
            "complete": byte_complete,
        },
        "duration_field_coverage": {
            "present_rows": len(duration_values),
            "expected_rows": len(rows),
            "positive_rows": sum(duration > 0 for duration in duration_values),
            "complete": len(duration_values) == len(rows),
        },
        "nvtx_attribution": {
            "present_rows": nvtx_present,
            "expected_rows": len(rows),
            "complete": nvtx_present == len(rows),
            "groups": [
                {
                    **{key: value for key, value in group.items() if key != "directions"},
                    "byte_field_complete": group["byte_rows"] == group["row_count"],
                    "directions": [
                        {"direction": direction, "count": count}
                        for direction, count in sorted(group["directions"].items())
                    ],
                }
                for _name, group in sorted(nvtx_groups.items())
            ],
        },
        "launcher_identity": {
            "present_rows": launcher_present,
            "expected_rows": len(rows),
            "complete": launcher_present == len(rows),
            "groups": [
                group
                for _identity, group in sorted(
                    launcher_groups.items(),
                    key=lambda item: (
                        item[0][0],
                        -1 if item[0][1] is None else item[0][1],
                        -1 if item[0][2] is None else item[0][2],
                    ),
                )
            ],
        },
    }
    capability: dict[str, Any]
    if not rows:
        result["byte_aggregation"] = "unavailable"
        result["reason_code"] = "no-transfer-rows"
        capability = {
            "status": "unavailable",
            "reason_code": "no-transfer-rows",
        }
        rate_capability = {
            "status": "unavailable",
            "reason_code": "no-transfer-rows",
        }
    elif byte_complete and direction_complete:
        result["total_bytes"] = sum(bytes_values)
        result["total_duration_ns"] = total_duration_ns
        if total_duration_ns > 0:
            result["effective_bytes_per_second"] = (
                result["total_bytes"] * 1_000_000_000.0 / total_duration_ns
            )
            result["effective_rate_semantics"] = (
                "aggregate bytes divided by summed transfer duration; not hardware bandwidth"
            )
            rate_capability = {"status": "available"}
        else:
            result["effective_rate_aggregation"] = "unavailable"
            result["effective_rate_reason_code"] = "zero-summed-transfer-duration"
            rate_capability = {
                "status": "qualified",
                "reason_code": "zero-summed-transfer-duration",
            }
        if kind == "memcpy":
            by_direction: dict[str, dict[str, int]] = {}
            for direction, byte_count, duration_ns in zip(
                direction_values, bytes_values, duration_values, strict=True
            ):
                bucket = by_direction.setdefault(
                    direction,
                    {"count": 0, "bytes": 0, "duration_ns": 0},
                )
                bucket["count"] += 1
                bucket["bytes"] += byte_count
                bucket["duration_ns"] += duration_ns
            result["directions"] = [
                {
                    "direction": direction,
                    **values,
                    **(
                        {
                            "effective_bytes_per_second": (
                                values["bytes"]
                                * 1_000_000_000.0
                                / values["duration_ns"]
                            )
                        }
                        if values["duration_ns"] > 0
                        else {}
                    ),
                }
                for direction, values in sorted(by_direction.items())
            ]
        capability = {"status": "available"}
    else:
        result["byte_aggregation"] = "unavailable"
        result["reason_code"] = (
            "byte-field-incomplete"
            if not byte_complete
            else "copy-direction-incomplete"
        )
        capability = {
            "status": "qualified",
            "reason_code": result["reason_code"],
        }
        rate_capability = {
            "status": "qualified",
            "reason_code": result["reason_code"],
        }
    return result, capability, rate_capability


def _transfer_nvtx_capability(
    memcpy: Mapping[str, Any],
    memset: Mapping[str, Any],
    *,
    prerequisites: bool,
) -> dict[str, Any]:
    if not prerequisites:
        return {
            "status": "unavailable",
            "reason_code": "nvtx-runtime-context-prerequisite-missing",
        }
    records = []
    for kind, transfer in (("memcpy", memcpy), ("memset", memset)):
        attribution = _mapping(
            transfer.get("nvtx_attribution"), f"{kind}.nvtx_attribution"
        )
        records.append(
            (
                _integer(
                    attribution.get("present_rows"),
                    f"{kind}.nvtx_attribution.present_rows",
                    minimum=0,
                ),
                _integer(
                    attribution.get("expected_rows"),
                    f"{kind}.nvtx_attribution.expected_rows",
                    minimum=0,
                ),
            )
        )
    present = sum(item[0] for item in records)
    expected = sum(item[1] for item in records)
    if any(observed > total for observed, total in records):
        raise NsysDiagnosticError("transfer NVTX attribution coverage is inconsistent")
    if expected == 0:
        return {"status": "unavailable", "reason_code": "no-transfer-rows"}
    if present == expected:
        return {"status": "available"}
    if present:
        return {
            "status": "qualified",
            "reason_code": "partial-transfer-nvtx-attribution",
        }
    return {
        "status": "unavailable",
        "reason_code": "transfer-nvtx-attribution-not-present",
    }


def _graphs(
    data: Mapping[str, Any] | None,
    node_data: Mapping[str, Any],
    *,
    graph_nodes_present: bool,
    graph_trace_present: bool,
    graph_replay_policy: str,
    expected_top_nodes_limit: int,
) -> dict[str, Any]:
    node_rows = _complete_list(node_data, "veloq graph-node search")
    operator_totals: dict[str, dict[str, int]] = {}
    for index, row in enumerate(node_rows):
        if row.get("type") != "graph_node":
            raise NsysDiagnosticError(
                f"graph_nodes.rows[{index}].type is not 'graph_node'"
            )
        row_id = _string(row.get("row_id"), f"graph_nodes.rows[{index}].row_id")
        if row.get("key") != row_id or not row_id.startswith("graph_node:"):
            raise NsysDiagnosticError(
                f"graph_nodes.rows[{index}] has an invalid stable row identity"
            )
        name = _string(row.get("name"), f"graph_nodes.rows[{index}].name")
        _integer(row.get("start_ns"), f"graph_nodes.rows[{index}].start_ns")
        duration_ns = _integer(
            row.get("duration_ns"),
            f"graph_nodes.rows[{index}].duration_ns",
            minimum=0,
        )
        operator = operator_totals.setdefault(
            name,
            {"count": 0, "sum_duration_ns": 0, "max_duration_ns": 0},
        )
        operator["count"] += 1
        operator["sum_duration_ns"] += duration_ns
        operator["max_duration_ns"] = max(
            operator["max_duration_ns"], duration_ns
        )
    if node_rows and not graph_nodes_present:
        raise NsysDiagnosticError(
            "graph-node capability disagrees with retained graph-node events"
        )

    if graph_replay_policy == _GRAPH_NODE_FALLBACK:
        if data is not None:
            raise NsysDiagnosticError(
                "node-search fallback must not consume graph-replay evidence"
            )
        if not graph_nodes_present or graph_trace_present:
            raise NsysDiagnosticError(
                "node-search fallback requires node-mode graph capability only"
            )
        if not node_rows:
            raise NsysDiagnosticError(
                "node-search fallback requires retained graph-node events"
            )
        rows: list[Mapping[str, Any]] = []
        top_nodes_limit = expected_top_nodes_limit
        capture_mode = "graph_nodes"
        replay_reason_code = _GRAPH_NODE_FALLBACK_REASON
    elif graph_replay_policy == _GRAPH_REPLAY_QUERY:
        if data is None:
            raise NsysDiagnosticError(
                "graph-replays query policy requires graph-replay evidence"
            )
        rows = _complete_list(data, "veloq graph replays")
        top_nodes_limit = _integer(
            data.get("top_nodes_limit"),
            "graph_replays.top_nodes_limit",
            minimum=1,
        )
        if top_nodes_limit != expected_top_nodes_limit:
            raise NsysDiagnosticError(
                "graph replay top-node limit disagrees with the query contract"
            )
        capture_mode = data.get("capture_mode")
        if capture_mode not in {"graph_trace", "graph_nodes", "none"}:
            raise NsysDiagnosticError("graph replay capture_mode is unsupported")
        if graph_nodes_present != (capture_mode == "graph_nodes"):
            raise NsysDiagnosticError(
                "graph replay capture mode disagrees with graph-node capability"
            )
        if graph_trace_present != (capture_mode == "graph_trace"):
            raise NsysDiagnosticError(
                "graph replay capture mode disagrees with graph-trace capability"
            )
        replay_reason_code = "no-replays" if not rows else None
    else:
        raise NsysDiagnosticError("unsupported graph replay policy")
    events = 0
    decomposed = 0
    devices: set[int] = set()
    for index, row in enumerate(rows):
        context = f"graph_replays.rows[{index}]"
        if row.get("capture_mode") != capture_mode:
            raise NsysDiagnosticError(f"{context}.capture_mode is inconsistent")
        devices.add(_integer(row.get("device_id"), f"{context}.device_id", minimum=0))
        events += _integer(row.get("event_count"), f"{context}.event_count", minimum=0)
        decomposition = row.get("decomposition_available")
        if not isinstance(decomposition, bool):
            raise NsysDiagnosticError(
                f"{context}.decomposition_available must be boolean"
            )
        decomposed += int(decomposition)
    return {
        "capture_mode": capture_mode,
        "graph_node_capture_available": graph_nodes_present,
        "graph_nodes_present": bool(node_rows),
        "graph_node_event_count": len(node_rows),
        "replay_count": len(rows),
        "decomposed_replay_count": decomposed,
        "events_grouped_into_replays": events,
        "device_ids": sorted(devices),
        "retained_nodes_per_replay": f"top-{top_nodes_limit}",
        "node_decomposition_complete": False,
        **(
            {"replay_grouping_reason_code": replay_reason_code}
            if replay_reason_code is not None
            else {}
        ),
        "operator_census": {
            "row_coverage": "complete",
            "distinct_operators": len(operator_totals),
            "rows": [
                {"name": name, **values}
                for name, values in sorted(
                    operator_totals.items(),
                    key=lambda item: (-item[1]["sum_duration_ns"], item[0]),
                )
            ],
        },
        "phase_attribution": {
            "status": "unavailable",
            "reason_code": "graph-node-events-have-no-launch-nvtx-projection",
        },
    }


def _gpu_metrics(
    data: Mapping[str, Any],
    *,
    trace_origin_ns: int,
    trace_span_ns: int,
    requested_frequency_hz: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if data.get("source") != "gpu":
        raise NsysDiagnosticError("GPU metrics envelope does not have source='gpu'")
    rows = _complete_list(data, "veloq GPU metrics")
    if not rows:
        raise NsysDiagnosticError("GPU metric capture contains no counters")
    auxiliary = _mapping(data.get("auxiliary"), "gpu_metrics.auxiliary")
    buckets = auxiliary.get("buckets")
    if buckets != []:
        raise NsysDiagnosticError("GPU metric summary unexpectedly contains buckets")
    common = _mapping(auxiliary.get("common"), "gpu_metrics.auxiliary.common")
    if common.get("trace_origin_ns") != trace_origin_ns:
        raise NsysDiagnosticError("GPU metric trace origin is inconsistent")
    if common.get("trace_span_ns") != [
        trace_origin_ns,
        trace_origin_ns + trace_span_ns,
    ]:
        raise NsysDiagnosticError("GPU metric trace span is inconsistent")
    if common.get("bucket_ns") is not None:
        raise NsysDiagnosticError("GPU metric evidence must be the summary view")
    coverage = _mapping(common.get("coverage"), "gpu_metrics.coverage")
    covered = _integer(coverage.get("covered_ns"), "gpu_metrics.covered_ns", minimum=0)
    trace_ns = _integer(coverage.get("trace_ns"), "gpu_metrics.trace_ns", minimum=1)
    samples = _integer(
        coverage.get("samples_total"), "gpu_metrics.samples_total", minimum=1
    )
    ratio = _number(coverage.get("ratio"), "gpu_metrics.ratio")
    if trace_ns != trace_span_ns or not 0 <= ratio <= 1:
        raise NsysDiagnosticError("GPU metric coverage disagrees with the trace span")
    expected_ratio = min(1.0, covered / trace_ns)
    if not math.isclose(ratio, expected_ratio, rel_tol=1e-9, abs_tol=1e-9):
        raise NsysDiagnosticError("GPU metric coverage ratio is inconsistent")
    normalized_counters = []
    identities: set[tuple[int, int]] = set()
    row_sample_total = 0
    for index, row in enumerate(rows):
        context = f"gpu_metrics.rows[{index}]"
        type_id = _integer(row.get("type_id"), f"{context}.type_id")
        metric_id = _integer(row.get("metric_id"), f"{context}.metric_id")
        identity = (type_id, metric_id)
        if identity in identities:
            raise NsysDiagnosticError(f"GPU metric identity {identity} is duplicated")
        identities.add(identity)
        counter_samples = _integer(
            row.get("samples"), f"{context}.samples", minimum=1
        )
        row_sample_total += counter_samples
        minimum = _number(row.get("min"), f"{context}.min")
        maximum = _number(row.get("max"), f"{context}.max")
        mean = _number(row.get("mean"), f"{context}.mean")
        p50 = _number(row.get("p50"), f"{context}.p50")
        p95 = _number(row.get("p95"), f"{context}.p95")
        p99 = _number(row.get("p99"), f"{context}.p99")
        if (
            not minimum <= mean <= maximum
            or not minimum <= p50 <= p95 <= p99 <= maximum
        ):
            raise NsysDiagnosticError(f"{context} summary statistics are inconsistent")
        counter = {
            "type_id": type_id,
            "metric_id": metric_id,
            "name": _string(row.get("name"), f"{context}.name"),
            "aggregation": _string(row.get("agg"), f"{context}.agg"),
            "samples": counter_samples,
            "minimum": minimum,
            "mean": mean,
            "p50": p50,
            "p95": p95,
            "p99": p99,
            "maximum": maximum,
        }
        unit = row.get("unit")
        if unit is not None:
            counter["unit"] = _string(unit, f"{context}.unit")
        normalized_counters.append(counter)
    if row_sample_total != samples:
        raise NsysDiagnosticError(
            "GPU metric coverage samples_total does not equal per-counter samples"
        )
    requested_cadence_ns = 1_000_000_000.0 / requested_frequency_hz
    coverage_record = {
        "samples_total": samples,
        "covered_ns": covered,
        "trace_ns": trace_ns,
        "ratio": ratio,
        "requested_frequency_hz": requested_frequency_hz,
        "requested_cadence_ns": requested_cadence_ns,
        "maximum_accepted_gap_cadences": _MAX_GPU_METRIC_GAP_CADENCES,
    }
    max_gap_ns: int | None = None
    if "max_gap_ns" in coverage:
        if coverage["max_gap_ns"] is not None:
            max_gap_ns = _integer(
                coverage["max_gap_ns"], "gpu_metrics.max_gap_ns", minimum=0
            )
            coverage_record["max_gap_ns"] = max_gap_ns
            coverage_record["max_gap_to_requested_cadence_ratio"] = (
                max_gap_ns / requested_cadence_ns
            )
    result = {
        "capture_status": "available",
        "coverage": coverage_record,
        "counters": sorted(
            normalized_counters,
            key=lambda row: (row["type_id"], row["metric_id"], row["name"]),
        ),
    }
    coverage_reasons = []
    if ratio < 0.9:
        coverage_reasons.append("coverage-ratio-below-0.9")
    if max_gap_ns is None:
        coverage_reasons.append("max-gap-not-reported")
    elif max_gap_ns / requested_cadence_ns > _MAX_GPU_METRIC_GAP_CADENCES:
        coverage_reasons.append("max-gap-exceeds-requested-cadence")
    if not coverage_reasons:
        capability = {"status": "available"}
    else:
        capability = {
            "status": "qualified",
            "reason_code": "+".join(coverage_reasons),
        }
    return result, capability


def normalize_nsys_diagnostics(directory: Path) -> dict[str, Any]:
    """Validate one diagnostic directory and return deterministic compact JSON."""

    root = directory.resolve()
    if not root.is_dir():
        raise NsysDiagnosticError(f"diagnostic directory does not exist: {directory}")
    manifest_path = _regular_file(root / "capture_manifest.txt", "capture manifest")
    manifest = _parse_manifest(manifest_path)
    if manifest.get("nsys_capture_mode") != "diagnostic":
        raise NsysDiagnosticError("capture manifest is not NSYS_CAPTURE_MODE=diagnostic")
    if manifest.get("cuda_graph_trace") != "node":
        raise NsysDiagnosticError("diagnostic capture must use cuda_graph_trace=node")
    try:
        capture_completion = validate_nsys_capture_completion(root, manifest)
    except NsysCaptureEvidenceError as error:
        raise NsysDiagnosticError(
            f"invalid NSys capture completion evidence: {error}"
        ) from error
    gpu_devices = _string(
        manifest.get("gpu_metrics_devices"), "capture manifest gpu_metrics_devices"
    )
    gpu_enabled = gpu_devices != "none"
    gpu_requested_devices = _string(
        manifest.get("gpu_metrics_requested_devices"),
        "capture manifest gpu_metrics_requested_devices",
    )
    gpu_probe, gpu_probe_artifacts = _gpu_metrics_probe_provenance(
        root,
        manifest,
        requested_devices=gpu_requested_devices,
        actual_devices=gpu_devices,
    )
    gpu_frequency = int(
        _string(
            manifest.get("gpu_metrics_frequency"),
            "capture manifest gpu_metrics_frequency",
        )
    )
    if gpu_frequency <= 0:
        raise NsysDiagnosticError(
            "capture manifest gpu_metrics_frequency must be positive"
        )
    first_action_chunk = int(
        _string(
            manifest.get("warmup_action_chunks"),
            "capture manifest warmup_action_chunks",
        )
    )
    action_chunk_count = int(
        _string(
            manifest.get("profile_action_chunks"),
            "capture manifest profile_action_chunks",
        )
    )
    if first_action_chunk < 0 or action_chunk_count <= 0:
        raise NsysDiagnosticError("capture manifest action-window bounds are invalid")
    identity = {field: _manifest_sha(manifest, field) for field in _SHA256_FIELDS}
    query_path = _regular_file(root / _QUERY_CONTRACT, "diagnostic query contract")
    query_policy = _query_contract(query_path, gpu_enabled=gpu_enabled)

    reports = [path for path in root.glob("*.nsys-rep") if path.is_file()]
    if len(reports) != 1:
        raise NsysDiagnosticError(
            f"diagnostic directory must contain exactly one .nsys-rep, found {len(reports)}"
        )
    report = _regular_file(reports[0], "NSys report")

    source_artifacts = [
        _artifact(report, "nsys_report"),
        _artifact(manifest_path, "manifest"),
        _artifact(query_path, "query_contract"),
        _artifact(
            root / _TARGET_IDENTITY_FILENAME,
            "target_process_set_identity",
        ),
        _artifact(
            root / _TARGET_INTENT_FILENAME,
            "target_process_set_shutdown_intent",
        ),
        _artifact(
            root / _TARGET_SHUTDOWN_FILENAME,
            "target_process_set_shutdown",
        ),
        _artifact(root / "rank_device_0.json", "rank_device_0"),
        _artifact(root / "rank_device_1.json", "rank_device_1"),
        _artifact(root / "rank_device_identity.json", "rank_device_identity"),
        *gpu_probe_artifacts,
    ]
    loaded: dict[str, Mapping[str, Any]] = {}
    trace_identity: tuple[str, int, int] | None = None
    for role in (
        "summary",
        "action_windows",
        "concurrency",
        "gaps",
        "memcpy",
        "memset",
        "graph_nodes",
    ):
        filename, command = _FILES[role]
        path = _regular_file(root / filename, role)
        data, trace_identity = _envelope(
            path, command, report, trace_identity
        )
        loaded[role] = data
        source_artifacts.append(_artifact(path, role))
    assert trace_identity is not None

    capabilities, table_counts = _summary(loaded["summary"])
    graph_replay_policy = query_policy["graph_replay_policy"]
    graph_replays_path = root / _FILES["graphs"][0]
    if graph_replay_policy == _GRAPH_NODE_FALLBACK:
        if (
            not capabilities["has_graph_nodes"]
            or capabilities["has_graph_trace"]
        ):
            raise NsysDiagnosticError(
                "node-search fallback requires node-mode graph capability only"
            )
        if graph_replays_path.exists():
            raise NsysDiagnosticError(
                "graph-replay JSON exists under the node-search fallback policy "
                "(stale evidence)"
            )
    else:
        graph_data, trace_identity = _envelope(
            _regular_file(graph_replays_path, "graphs"),
            _FILES["graphs"][1],
            report,
            trace_identity,
        )
        loaded["graphs"] = graph_data
        source_artifacts.append(_artifact(graph_replays_path, "graphs"))

    gpu_path = root / _FILES["gpu_metrics"][0]
    if gpu_enabled:
        _regular_file(gpu_path, "GPU metrics")
        gpu_data, trace_identity = _envelope(
            gpu_path,
            _FILES["gpu_metrics"][1],
            report,
            trace_identity,
        )
        loaded["gpu_metrics"] = gpu_data
        source_artifacts.append(_artifact(gpu_path, "gpu_metrics"))
    elif gpu_path.exists():
        raise NsysDiagnosticError(
            "GPU metrics JSON exists although gpu_metrics_devices=none (stale evidence)"
        )

    action_windows = _action_windows(
        loaded["action_windows"],
        first_action_chunk=first_action_chunk,
        action_chunk_count=action_chunk_count,
    )
    activity_intervals = _concurrency(loaded["concurrency"])
    if {
        row["device_id"] for row in activity_intervals["devices"]
    } != {
        row["device_id"] for row in action_windows["devices"]
    }:
        raise NsysDiagnosticError(
            "action-window devices do not match concurrency devices"
        )
    memcpy_count = table_counts.get(_TABLES["memcpy"], 0)
    memset_count = table_counts.get(_TABLES["memset"], 0)
    memcpy, memcpy_capability, memcpy_rate_capability = _transfers(
        loaded["memcpy"], kind="memcpy", expected_count=memcpy_count
    )
    memset, memset_capability, memset_rate_capability = _transfers(
        loaded["memset"], kind="memset", expected_count=memset_count
    )
    graphs = _graphs(
        loaded.get("graphs"),
        loaded["graph_nodes"],
        graph_nodes_present=capabilities["has_graph_nodes"],
        graph_trace_present=capabilities["has_graph_trace"],
        graph_replay_policy=graph_replay_policy,
        expected_top_nodes_limit=query_policy["graph_top_nodes_limit"],
    )

    if gpu_enabled:
        if not capabilities["has_gpu_metrics"]:
            raise NsysDiagnosticError(
                "GPU metrics were requested but the trace lacks GPU metric tables"
            )
        gpu_metrics, gpu_capability = _gpu_metrics(
            loaded["gpu_metrics"],
            trace_origin_ns=trace_identity[1],
            trace_span_ns=trace_identity[2],
            requested_frequency_hz=gpu_frequency,
        )
    else:
        if capabilities["has_gpu_metrics"]:
            raise NsysDiagnosticError(
                "trace has GPU metrics although the manifest says they were disabled"
            )
        gpu_metrics = {
            "capture_status": "not-captured",
            "reason_code": (
                manifest.get("gpu_metrics_reason_code")
                if gpu_requested_devices != "none"
                else "gpu-metrics-devices-none"
            )
            or "gpu-metrics-not-captured",
            "requested_devices": gpu_requested_devices,
            "requested_frequency_hz": gpu_frequency,
            "counters": [],
        }
        gpu_capability = {
            "status": "not-captured",
            "reason_code": gpu_metrics["reason_code"],
        }
    gpu_metrics["probe"] = gpu_probe

    capability_records = {
        "activity_interval_coverage": {
            "status": "available",
            "claim_boundary": "not-hardware-utilization",
        },
        "device_action_window_gaps": {"status": "available"},
        "memcpy_rows": {
            "status": "available" if capabilities["has_memcpy"] else "unavailable",
            **({} if capabilities["has_memcpy"] else {"reason_code": "table-absent"}),
        },
        "memcpy_bytes_and_directions": memcpy_capability,
        "memcpy_effective_rate": memcpy_rate_capability,
        "memset_rows": {
            "status": "available" if capabilities["has_memset"] else "unavailable",
            **({} if capabilities["has_memset"] else {"reason_code": "table-absent"}),
        },
        "memset_bytes": memset_capability,
        "memset_effective_rate": memset_rate_capability,
        "transfer_nvtx_attribution": _transfer_nvtx_capability(
            memcpy,
            memset,
            prerequisites=all(
                capabilities[name]
                for name in ("has_nvtx", "has_runtime", "has_cuda_contexts")
            ),
        ),
        "graph_nodes": (
            {"status": "available"}
            if capabilities["has_graph_nodes"]
            else {"status": "unavailable", "reason_code": "table-absent"}
        ),
        "graph_node_operators": (
            {"status": "available"}
            if capabilities["has_graph_nodes"]
            else {"status": "unavailable", "reason_code": "table-absent"}
        ),
        "graph_node_phase_attribution": {
            "status": "unavailable",
            "reason_code": "graph-node-events-have-no-launch-nvtx-projection",
        },
        "graph_replays": {
            "status": "available" if graphs["replay_count"] else "unavailable",
            **(
                {}
                if graphs["replay_count"]
                else {
                    "reason_code": graphs.get(
                        "replay_grouping_reason_code", "no-replays"
                    )
                }
            ),
        },
        "gpu_metrics": gpu_capability,
    }
    return {
        "schema_version": 1,
        "record_kind": RECORD_KIND,
        "status": "verified-diagnostic-evidence",
        "source_identity": {
            "hash_algorithm": "sha256",
            "capture": identity,
            "capture_completion": {
                "nsys_wrapper_native_rc": capture_completion[
                    "nsys_wrapper_native_rc"
                ],
                "target_shutdown_policy": capture_completion[
                    "target_shutdown_policy"
                ],
                "profile_server_port": capture_completion[
                    "profile_server_port"
                ],
                "profile_server_health_path": capture_completion[
                    "profile_server_health_path"
                ],
                "target_processes_sha256": capture_completion[
                    "identity_sha256"
                ],
                "target_shutdown_intent_sha256": capture_completion[
                    "intent_sha256"
                ],
                "target_shutdown_sha256": capture_completion[
                    "shutdown_sha256"
                ],
                "target_shutdown_intent": capture_completion["intent"],
                "targets": [
                    {
                        "rank": target["rank"],
                        "pid": target["target"]["pid"],
                        "shutdown_status": capture_completion[
                            "shutdown_targets"
                        ][target["rank"]]["status"],
                    }
                    for target in capture_completion["targets"]
                ],
            },
            "artifacts": sorted(source_artifacts, key=lambda item: item["role"]),
        },
        "trace": {
            "source_kind": "nsys",
            "source_version": VELOQ_SOURCE["version"],
            "origin_ns": trace_identity[1],
            "span_ns": trace_identity[2],
            "capture_mode": "diagnostic",
            "cuda_graph_trace": "node",
            "diagnostic_row_limit": query_policy["row_limit"],
            "graph_replay_policy": graph_replay_policy,
        },
        "capabilities": capability_records,
        "activity_interval_coverage": activity_intervals,
        "captured_action_windows": action_windows,
        "device_action_window_gaps": _gaps(
            loaded["gaps"], action_windows=action_windows
        ),
        "transfers": {"memcpy": memcpy, "memset": memset},
        "cuda_graphs": graphs,
        "gpu_metrics": gpu_metrics,
    }


def write_diagnostics(path: Path, payload: Mapping[str, Any]) -> None:
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        payload = normalize_nsys_diagnostics(args.diagnostic_dir)
        write_diagnostics(args.output, payload)
    except NsysDiagnosticError as error:
        parser.exit(2, f"FATAL: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
