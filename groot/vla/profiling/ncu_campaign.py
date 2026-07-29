"""Validate targeted Nsight Compute evidence into one deterministic campaign.

The campaign contract is intentionally separate from scheduler and storage
configuration.  Each target record binds itself to the exact contract bytes and
contains the post-close raw-report identity, native reopen result, per-launch
metadata, and native numeric measurements.  VeloQ compatibility is recorded but
is never used as the measurement authority.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from .ncu_source import parse_source_correlation_csv


CONTRACT_RECORD_KIND = "dreamzero.ncu-target-contract"
EVIDENCE_RECORD_KIND = "dreamzero.ncu-target-evidence"
CAMPAIGN_RECORD_KIND = "dreamzero.ncu-campaign"
NATIVE_AUTHORITY = "native-ncu-cli-per-launch-export"
NCU_TOOL = "NVIDIA Nsight Compute"
RAW_REPORT_RESOLVER_RECORD_KIND = "wam-study.ncu-raw-report-resolver"
SELECTOR_INVENTORY_RECORD_KIND = "dreamzero.ncu-selector-inventory-validation"
SELECTOR_LAUNCH_INVENTORY_FILENAME = "selector_launch_inventory.json"
SELECTOR_LAUNCH_INVENTORY_RECORD_KIND = (
    "dreamzero.nsys-selector-launch-inventory"
)
SELECTOR_LAUNCH_ATTRIBUTION_POLICY = (
    "intersection of VeloQ kernel row IDs across rank-0 action, "
    "middle, phase, and shape NVTX scopes"
)
SAFE_DETAILS_JOIN_METHODS = frozenset(
    {
        "native_launch_id",
        "unique_kernel_device_context_shape",
        "identical_nvtx_duplicate_kernel_device_context_shape",
        "semantic_nvtx_consensus_duplicate_kernel_device_context_shape",
    }
)

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_ACTION_CHUNK = re.compile(r"^(?:action_)?chunk-?(\d+)$")
_OPAQUE_COMPILED_HASH = re.compile(r"0x[0-9a-fA-F]{16,}")
_CONTRACT_KEYS = {
    "schema_version",
    "record_kind",
    "study_id",
    "contract_id",
    "golden_config_id",
    "scope",
    "capture_policy",
    "cache_policy",
    "identity_policy",
    "capabilities",
    "targets",
}
_SCOPE_KEYS = {
    "kind",
    "phase_wide",
    "serving_latency_eligible",
    "duration_semantics",
}
_CAPTURE_POLICY_KEYS = {
    "capture_mode",
    "world_size",
    "warmup_action_chunks",
    "captured_action_chunks",
    "captured_chunk_start",
    "captured_chunk_end",
    "ncu_set",
    "graph_profiling",
    "cache_control",
    "cache_experiment",
    "replay_mode",
    "launch_skip",
    "clock_control",
    "numeric_authority",
}
_CACHE_POLICY_KEYS = {
    "policy_id",
    "enabled",
    "key_policy",
    "max_entries",
    "active_window_state",
    "prompt_cache_enabled_markers",
    "pre_window_misses",
    "prompt_cache_disabled_markers",
    "active_text_encoder_kernel_launches",
}
_IDENTITY_SHA_FIELDS = (
    "config_sha256",
    "study_source_sha256",
    "dreamzero_source_sha256",
    "source_bundle_sha256",
    "engine_sha256",
    "checkpoint_bundle_sha256",
    "wan_snapshot_bundle_sha256",
    "tokenizer_snapshot_bundle_sha256",
    "profile_input_bundle_sha256",
    "runtime_stack_sha256",
    "gpu_device_signature_sha256",
)
_IDENTITY_OPTIONAL_FIELDS = ("dreamzero_git_commit",)
_IDENTITY_KEYS = {
    "golden_config_id",
    *_IDENTITY_SHA_FIELDS,
    *_IDENTITY_OPTIONAL_FIELDS,
}
_TARGET_KEYS = {
    "id",
    "module",
    "action_chunk",
    "phase",
    "shape",
    "kernel",
    "expected_launches",
}
_EVIDENCE_KEYS = {
    "schema_version",
    "record_kind",
    "contract_id",
    "contract_sha256",
    "target_id",
    "execution_id",
    "selector_validation",
    "profiled_device_identity",
    "observed_kernel_groups",
    "identity",
    "capture_policy",
    "cache_policy",
    "capture_completion",
    "raw_report",
    "native_validation",
    "veloq",
    "target_capabilities",
    "launches",
}
_PROFILED_DEVICE_IDENTITY_KEYS = {
    "model_class",
    "gpu_name",
    "gpu_uuid_sha256",
    "host_sha256",
}
_SELECTOR_VALIDATION_KEYS = {
    "schema_version",
    "record_kind",
    "contract_id",
    "contract_sha256",
    "inventory_sha256",
    "representative_job_id",
    "target_id",
    "action_chunk",
    "kernel_filter",
    "matched_distinct_kernel_names",
    "matched_distinct_name_count",
    "maximum_kernel_instances",
    "action_chunk_instances",
    "phase_range_instances",
    "shape_range_instances",
}
_LAUNCH_KEYS = {
    "launch_index",
    "kernel_name",
    "grid",
    "block",
    "action_chunk",
    "phase",
    "shape",
    "nvtx_stack",
    "metrics",
    "native_identity",
    "native_metrics",
    "details_join_method",
}

_NATIVE_LAUNCH_KEY_FIELDS = (
    "launch_id",
    "process_id",
    "device",
    "context",
    "stream",
    "kernel",
    "grid",
    "block",
)
_NATIVE_LAUNCH_REQUIRED_KEYS = {
    "key",
    "launch_id",
    "process_id",
    "process_name",
    "host_name",
    "device",
    "context",
    "stream",
    "kernel",
    "grid",
    "block",
    "cc",
    "range",
    "metrics",
    "nvtx_stack",
    "launch_index",
    "details_join",
}
_NATIVE_LAUNCH_OPTIONAL_KEYS = {
    "native_nvtx_range",
    "action_chunk",
    "phase",
    "shape_phase",
    "expected_kv",
}
_NATIVE_IDENTITY_KEYS = {
    "launch_id",
    "process_id",
    "process_name",
    "host_name",
    "device",
    "context",
    "stream",
    "compute_capability",
}
_RICH_METRIC_FAMILIES = (
    "l1",
    "l2",
    "dram",
    "shared",
    "stalls",
    "resources",
    "scheduler",
    "instruction",
    "pipeline",
)


class NcuCampaignError(ValueError):
    """Raised when contract or campaign evidence is incomplete or inconsistent."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise NcuCampaignError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicates,
        )
    except FileNotFoundError as error:
        raise NcuCampaignError(f"missing {label}: {path}") from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NcuCampaignError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise NcuCampaignError(f"{label} must contain a JSON object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity(path: Path) -> dict[str, Any]:
    return {
        "filename": path.name,
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _validate_artifact_identity_record(
    raw: Any,
    context: str,
    *,
    expected_filename: str | None = None,
    minimum_size: int = 1,
) -> dict[str, Any]:
    record = _mapping(raw, context)
    _exact_keys(record, {"filename", "sha256", "size_bytes"}, context)
    filename = _nonempty_string(record.get("filename"), f"{context}.filename")
    if PurePosixPath(filename).name != filename or "\\" in filename:
        raise NcuCampaignError(f"{context}.filename must be a basename")
    if expected_filename is not None and filename != expected_filename:
        raise NcuCampaignError(
            f"{context}.filename={filename!r}, expected {expected_filename!r}"
        )
    return {
        "filename": filename,
        "sha256": _sha256(record.get("sha256"), f"{context}.sha256"),
        "size_bytes": _integer(
            record.get("size_bytes"),
            f"{context}.size_bytes",
            minimum=minimum_size,
        ),
    }


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _deterministic_json_artifact_identity(
    value: Mapping[str, Any],
    *,
    filename: str,
) -> dict[str, Any]:
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    return {
        "filename": filename,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "size_bytes": len(encoded),
    }


def _details_content_identity(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
    except (OSError, gzip.BadGzipFile) as error:
        raise NcuCampaignError(f"cannot hash details export content {path}: {error}") from error
    return {
        "filename": path.name.removesuffix(".gz"),
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise NcuCampaignError(f"{context} must be an object")
    return value


def _sequence(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise NcuCampaignError(f"{context} must be an array")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], context: str) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        raise NcuCampaignError(f"{context} fields are invalid ({', '.join(details)})")


def _nonempty_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise NcuCampaignError(f"{context} must be a nonempty string")
    return value


def _identifier(value: Any, context: str) -> str:
    result = _nonempty_string(value, context)
    if _ID.fullmatch(result) is None:
        raise NcuCampaignError(f"{context} is not a portable identifier: {result!r}")
    return result


def _sha256(value: Any, context: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise NcuCampaignError(f"{context} must be a lowercase SHA-256")
    return value


def _integer(value: Any, context: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise NcuCampaignError(f"{context} must be an integer")
    if minimum is not None and value < minimum:
        raise NcuCampaignError(f"{context} must be at least {minimum}")
    return value


def _finite(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NcuCampaignError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise NcuCampaignError(f"{context} must be finite")
    return result


def _validate_portable_locator(locator: Any, raw_sha256: str, context: str) -> dict[str, str]:
    record = _mapping(locator, context)
    _exact_keys(record, {"kind", "value"}, context)
    kind = record.get("kind")
    value = _nonempty_string(record.get("value"), f"{context}.value")
    if kind == "workspace-relative":
        if "\\" in value or "\0" in value:
            raise NcuCampaignError(f"{context}.value is not a portable path")
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
            raise NcuCampaignError(f"{context}.value is not a portable relative path")
    elif kind == "content-addressed":
        if value != f"sha256:{raw_sha256}":
            raise NcuCampaignError(
                f"{context}.value must equal the raw report content address"
            )
    elif kind == "external":
        if "\0" in value or "\n" in value or "\r" in value:
            raise NcuCampaignError(f"{context}.value is not a portable external locator")
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value) is None:
            raise NcuCampaignError(
                f"{context}.value must be an explicitly schemed external locator"
            )
    else:
        raise NcuCampaignError(
            f"{context}.kind must be 'workspace-relative', 'content-addressed', "
            "or 'external'"
        )
    return {"kind": str(kind), "value": value}


def _validate_declared_locator(value: Any, raw_sha256: str, context: str) -> str:
    """Validate the exact capture-side ``NCU_RAW_REPORT_LOCATOR`` value."""

    locator = _nonempty_string(value, context)
    if "\0" in locator or "\n" in locator or "\r" in locator:
        raise NcuCampaignError(f"{context} contains a forbidden control character")
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", locator) is None:
        raise NcuCampaignError(f"{context} must contain an explicit locator scheme")
    content_address = locator.removeprefix("content-addressed:")
    if content_address.startswith("sha256:") and content_address != f"sha256:{raw_sha256}":
        raise NcuCampaignError(f"{context} content address does not match raw report SHA-256")
    return locator


def _validate_metric_capability(
    capability_id: str,
    raw: Any,
) -> dict[str, Any]:
    context = f"contract capability {capability_id!r}"
    spec = _mapping(raw, context)
    scope = spec.get("scope")
    requirement = spec.get("requirement")
    if scope == "target":
        _exact_keys(
            spec,
            {"scope", "requirement", "evidence_kind"},
            context,
        )
        if requirement != "optional":
            raise NcuCampaignError(f"{context} target qualification must be optional")
        _nonempty_string(spec.get("evidence_kind"), f"{context}.evidence_kind")
        return dict(spec)
    if scope != "per-launch":
        raise NcuCampaignError(f"{context}.scope must be per-launch or target")
    if requirement not in {"required", "optional"}:
        raise NcuCampaignError(f"{context}.requirement must be required or optional")
    required = {
        "scope",
        "requirement",
        "metric_name",
        "unit",
        "minimum",
        "minimum_inclusive",
        "semantic_role",
    }
    allowed = required | {"maximum", "maximum_inclusive"}
    missing = sorted(required - set(spec))
    extra = sorted(set(spec) - allowed)
    if missing or extra:
        raise NcuCampaignError(
            f"{context} fields are invalid (missing={missing}, extra={extra})"
        )
    _nonempty_string(spec.get("metric_name"), f"{context}.metric_name")
    _nonempty_string(spec.get("unit"), f"{context}.unit")
    _nonempty_string(spec.get("semantic_role"), f"{context}.semantic_role")
    minimum = _finite(spec.get("minimum"), f"{context}.minimum")
    if not isinstance(spec.get("minimum_inclusive"), bool):
        raise NcuCampaignError(f"{context}.minimum_inclusive must be boolean")
    has_maximum = "maximum" in spec or "maximum_inclusive" in spec
    if has_maximum and not {"maximum", "maximum_inclusive"}.issubset(spec):
        raise NcuCampaignError(f"{context} maximum fields must be specified together")
    if has_maximum:
        maximum = _finite(spec["maximum"], f"{context}.maximum")
        if maximum < minimum:
            raise NcuCampaignError(f"{context}.maximum cannot be below minimum")
        if not isinstance(spec["maximum_inclusive"], bool):
            raise NcuCampaignError(f"{context}.maximum_inclusive must be boolean")
    return dict(spec)


def _validate_target(raw: Any, capture: Mapping[str, Any], index: int) -> dict[str, Any]:
    context = f"contract target {index}"
    target = _mapping(raw, context)
    _exact_keys(target, _TARGET_KEYS, context)
    target_id = _identifier(target.get("id"), f"{context}.id")
    module = target.get("module")
    if module not in {"denoise", "refill"}:
        raise NcuCampaignError(f"{context}.module must be denoise or refill")
    action_chunk = _integer(target.get("action_chunk"), f"{context}.action_chunk", minimum=0)
    if not capture["captured_chunk_start"] <= action_chunk <= capture["captured_chunk_end"]:
        raise NcuCampaignError(f"{context}.action_chunk is outside the capture window")
    expected_phase = "blk.dit_denoise" if module == "denoise" else "blk.dit_kv_refill"
    if target.get("phase") != expected_phase:
        raise NcuCampaignError(f"{context}.phase does not match module {module}")
    shape = _mapping(target.get("shape"), f"{context}.shape")
    _exact_keys(shape, {"phase", "kv"}, f"{context}.shape")
    if shape.get("phase") != module:
        raise NcuCampaignError(f"{context}.shape.phase does not match module")
    _integer(shape.get("kv"), f"{context}.shape.kv", minimum=0)
    cycle_position = action_chunk % 4
    expected_kv_by_module = {
        "denoise": {0: 2640, 1: 4400, 2: 6160, 3: 880},
        "refill": {0: 880, 1: 2640, 2: 4400},
    }
    expected_kv = expected_kv_by_module[module].get(cycle_position)
    if expected_kv is None or shape.get("kv") != expected_kv:
        raise NcuCampaignError(
            f"{context}.shape.kv does not match {module} action-chunk cycle "
            f"position {cycle_position}"
        )
    kernel = _mapping(target.get("kernel"), f"{context}.kernel")
    _exact_keys(kernel, {"family", "filter"}, f"{context}.kernel")
    _nonempty_string(kernel.get("family"), f"{context}.kernel.family")
    kernel_filter = _nonempty_string(kernel.get("filter"), f"{context}.kernel.filter")
    if kernel_filter.startswith("regex:"):
        selector = kernel_filter.removeprefix("regex:")
        try:
            re.compile(selector)
        except re.error as error:
            raise NcuCampaignError(f"{context}.kernel.filter has invalid regex: {error}") from error
        if not selector.startswith("^") or not selector.endswith("$"):
            raise NcuCampaignError(
                f"{context}.kernel.filter must be an anchored family selector"
            )
        if _OPAQUE_COMPILED_HASH.search(selector):
            raise NcuCampaignError(
                f"{context}.kernel.filter cannot pin an opaque compiled hash"
            )
    else:
        raise NcuCampaignError(
            f"{context}.kernel.filter must be a reviewed regex family selector"
        )
    _integer(target.get("expected_launches"), f"{context}.expected_launches", minimum=1)
    return {
        "id": target_id,
        "module": module,
        "action_chunk": action_chunk,
        "phase": expected_phase,
        "shape": dict(shape),
        "kernel": dict(kernel),
        "expected_launches": target["expected_launches"],
    }


def _validate_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    _exact_keys(contract, _CONTRACT_KEYS, "NCU contract")
    if contract.get("schema_version") != 1:
        raise NcuCampaignError("NCU contract schema_version must be 1")
    if contract.get("record_kind") != CONTRACT_RECORD_KIND:
        raise NcuCampaignError(f"NCU contract record_kind must be {CONTRACT_RECORD_KIND!r}")
    study_id = _identifier(contract.get("study_id"), "contract.study_id")
    contract_id = _identifier(contract.get("contract_id"), "contract.contract_id")
    golden_config_id = _identifier(
        contract.get("golden_config_id"), "contract.golden_config_id"
    )

    scope = _mapping(contract.get("scope"), "contract.scope")
    _exact_keys(scope, _SCOPE_KEYS, "contract.scope")
    if (
        scope.get("kind") != "targeted-single-rank-launch-strata"
        or scope.get("phase_wide") is not False
        or scope.get("serving_latency_eligible") is not False
    ):
        raise NcuCampaignError("contract.scope must remain targeted and latency-ineligible")
    _nonempty_string(scope.get("duration_semantics"), "contract.scope.duration_semantics")

    capture = _mapping(contract.get("capture_policy"), "contract.capture_policy")
    _exact_keys(capture, _CAPTURE_POLICY_KEYS, "contract.capture_policy")
    for key in (
        "world_size",
        "warmup_action_chunks",
        "captured_action_chunks",
        "captured_chunk_start",
        "captured_chunk_end",
        "launch_skip",
    ):
        _integer(capture.get(key), f"contract.capture_policy.{key}", minimum=0)
    if capture["world_size"] != 1:
        raise NcuCampaignError("targeted NCU contract must use world_size=1")
    if capture["warmup_action_chunks"] <= 0 or capture["warmup_action_chunks"] % 4:
        raise NcuCampaignError("NCU warmup must be a positive multiple of four chunks")
    if capture["captured_action_chunks"] <= 0 or capture["captured_action_chunks"] % 4:
        raise NcuCampaignError("NCU capture count must be a positive multiple of four chunks")
    if (
        capture["captured_chunk_start"] != capture["warmup_action_chunks"]
        or capture["captured_chunk_end"] - capture["captured_chunk_start"] + 1
        != capture["captured_action_chunks"]
    ):
        raise NcuCampaignError("NCU capture bounds do not match warmup/capture counts")
    expected_capture_values = {
        "capture_mode": "stratum",
        "graph_profiling": "node",
        "replay_mode": "kernel",
        "launch_skip": 0,
        "clock_control": "base",
        "numeric_authority": NATIVE_AUTHORITY,
    }
    for key, expected in expected_capture_values.items():
        if capture.get(key) != expected:
            raise NcuCampaignError(
                f"contract.capture_policy.{key} must be {expected!r}"
            )
    if capture.get("ncu_set") not in {"summary", "full", "source"}:
        raise NcuCampaignError(
            "contract.capture_policy.ncu_set must be 'summary', 'full', or 'source'"
        )
    if capture.get("cache_control") not in {"all", "none"}:
        raise NcuCampaignError(
            "contract.capture_policy.cache_control must be explicitly 'all' or 'none'"
        )
    if not isinstance(capture.get("cache_experiment"), bool):
        raise NcuCampaignError(
            "contract.capture_policy.cache_experiment must be a boolean"
        )

    cache = _mapping(contract.get("cache_policy"), "contract.cache_policy")
    _exact_keys(cache, _CACHE_POLICY_KEYS, "contract.cache_policy")
    _identifier(cache.get("policy_id"), "contract.cache_policy.policy_id")
    _nonempty_string(cache.get("key_policy"), "contract.cache_policy.key_policy")
    if cache.get("enabled") is not True or cache.get("active_window_state") != "warmed-hit-only":
        raise NcuCampaignError("NCU cache policy must describe a warmed hit-only window")
    _integer(cache.get("max_entries"), "contract.cache_policy.max_entries", minimum=1)
    for key in (
        "prompt_cache_enabled_markers",
        "pre_window_misses",
        "prompt_cache_disabled_markers",
        "active_text_encoder_kernel_launches",
    ):
        _integer(cache.get(key), f"contract.cache_policy.{key}", minimum=0)
    if (
        cache["prompt_cache_enabled_markers"] != 1
        or cache["pre_window_misses"] != 2
        or cache["prompt_cache_disabled_markers"] != 0
        or cache["active_text_encoder_kernel_launches"] != 0
    ):
        raise NcuCampaignError("NCU cache marker contract does not describe the local-CFG harness")

    identity_policy = _mapping(
        contract.get("identity_policy"), "contract.identity_policy"
    )
    _exact_keys(
        identity_policy,
        {
            "required_sha256_fields",
            "optional_fields",
            "required_gpu_model_class",
            "match",
        },
        "contract.identity_policy",
    )
    if identity_policy.get("required_sha256_fields") != list(_IDENTITY_SHA_FIELDS):
        raise NcuCampaignError("contract identity SHA fields do not match schema")
    if identity_policy.get("optional_fields") != list(_IDENTITY_OPTIONAL_FIELDS):
        raise NcuCampaignError("contract optional identity fields do not match schema")
    if identity_policy.get("required_gpu_model_class") != "GB200":
        raise NcuCampaignError(
            "contract identity policy must require the GB200 GPU model class"
        )
    if identity_policy.get("match") != "exact-across-targets":
        raise NcuCampaignError("contract identity policy must require exact matching")

    raw_capabilities = _mapping(contract.get("capabilities"), "contract.capabilities")
    if not raw_capabilities:
        raise NcuCampaignError("contract.capabilities must not be empty")
    capabilities: dict[str, dict[str, Any]] = {}
    for capability_id, raw in raw_capabilities.items():
        _identifier(capability_id, "contract capability id")
        capabilities[capability_id] = _validate_metric_capability(capability_id, raw)
    required_metric_ids = {
        "gpu_duration",
        "sm_sol",
        "memory_sol",
        "achieved_occupancy",
    }
    if not required_metric_ids.issubset(capabilities):
        missing_capabilities = sorted(required_metric_ids - set(capabilities))
        raise NcuCampaignError(
            f"contract lacks required measurement capabilities {missing_capabilities}"
        )
    if capabilities["gpu_duration"].get("semantic_role") != "weighting-only":
        raise NcuCampaignError("gpu_duration must remain weighting-only")
    if (
        "source_correlation" not in capabilities
        or capabilities["source_correlation"].get("scope") != "target"
    ):
        raise NcuCampaignError("contract must qualify source_correlation separately")

    raw_targets = _sequence(contract.get("targets"), "contract.targets")
    if not raw_targets:
        raise NcuCampaignError("contract.targets must not be empty")
    targets = [
        _validate_target(raw, capture, index) for index, raw in enumerate(raw_targets)
    ]
    target_ids = [target["id"] for target in targets]
    if len(target_ids) != len(set(target_ids)):
        raise NcuCampaignError("contract target IDs must be unique")
    return {
        "schema_version": 1,
        "record_kind": CONTRACT_RECORD_KIND,
        "study_id": study_id,
        "contract_id": contract_id,
        "golden_config_id": golden_config_id,
        "scope": dict(scope),
        "capture_policy": dict(capture),
        "cache_policy": dict(cache),
        "identity_policy": dict(identity_policy),
        "capabilities": capabilities,
        "targets": targets,
    }


def _validate_identity(
    raw: Any,
    contract: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    identity = _mapping(raw, context)
    _exact_keys(identity, _IDENTITY_KEYS, context)
    if identity.get("golden_config_id") != contract["golden_config_id"]:
        raise NcuCampaignError(f"{context}.golden_config_id does not match the contract")
    for field in _IDENTITY_SHA_FIELDS:
        _sha256(identity.get(field), f"{context}.{field}")
    commit = identity.get("dreamzero_git_commit")
    if commit is not None and (
        not isinstance(commit, str) or _GIT_COMMIT.fullmatch(commit) is None
    ):
        raise NcuCampaignError(
            f"{context}.dreamzero_git_commit must be null or a lowercase 40-character commit"
        )
    return dict(identity)


def _validate_profiled_device_identity(
    raw: Any,
    contract: Mapping[str, Any],
    context: str,
) -> dict[str, str]:
    identity = _mapping(raw, context)
    _exact_keys(identity, _PROFILED_DEVICE_IDENTITY_KEYS, context)
    required_class = str(contract["identity_policy"]["required_gpu_model_class"])
    model_class = _nonempty_string(identity.get("model_class"), f"{context}.model_class")
    if model_class != required_class:
        raise NcuCampaignError(
            f"{context}.model_class={model_class!r}, expected {required_class!r}"
        )
    gpu_name = _nonempty_string(identity.get("gpu_name"), f"{context}.gpu_name")
    if re.search(rf"(?<![A-Za-z0-9]){re.escape(required_class)}(?![A-Za-z0-9])", gpu_name) is None:
        raise NcuCampaignError(
            f"{context}.gpu_name={gpu_name!r} is not a {required_class} device"
        )
    return {
        "model_class": model_class,
        "gpu_name": gpu_name,
        "gpu_uuid_sha256": _sha256(
            identity.get("gpu_uuid_sha256"), f"{context}.gpu_uuid_sha256"
        ),
        "host_sha256": _sha256(
            identity.get("host_sha256"), f"{context}.host_sha256"
        ),
    }


def _validate_rank_device_identity(
    path: Path,
    *,
    manifest: Mapping[str, str],
    profiled_device_identity: Mapping[str, str],
) -> dict[str, Any]:
    """Validate the launcher's rank-0-to-physical-GPU provenance record."""

    raw = _load_json(path, "rank/device identity")
    record = _mapping(raw, "rank/device identity")
    expected_keys = {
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
    _exact_keys(record, expected_keys, "rank/device identity")
    for key, expected in (
        ("schema_version", 1),
        ("rank", 0),
        ("local_rank", 0),
        ("world_size", 1),
        ("expected_world_size", 1),
        ("logical_cuda_device", 0),
        ("cuda_visible_selector", "0"),
    ):
        if record.get(key) != expected:
            raise NcuCampaignError(
                f"rank/device identity {key}={record.get(key)!r}, expected {expected!r}"
            )
    pid = record.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise NcuCampaignError("rank/device identity pid must be a positive integer")
    gpu_uuid = _nonempty_string(
        record.get("gpu_uuid"), "rank/device identity gpu_uuid"
    )
    if not gpu_uuid.startswith("GPU-"):
        raise NcuCampaignError("rank/device identity gpu_uuid must start with 'GPU-'")
    gpu_name = _nonempty_string(
        record.get("device_name"), "rank/device identity device_name"
    )
    if gpu_name != profiled_device_identity["gpu_name"]:
        raise NcuCampaignError(
            "rank/device identity device_name does not match the profiled GPU"
        )
    gpu_uuid_sha256 = hashlib.sha256(gpu_uuid.encode("utf-8")).hexdigest()
    if gpu_uuid_sha256 != profiled_device_identity["gpu_uuid_sha256"]:
        raise NcuCampaignError(
            "rank/device identity GPU UUID does not match the profiled GPU"
        )
    if _sha256_file(path) != manifest.get("rank_device_0_sha256"):
        raise NcuCampaignError(
            "capture manifest rank_device_0_sha256 does not match rank_device_0.json"
        )
    return dict(record)


def _validate_target_process_provenance(
    identity_path: Path,
    shutdown_path: Path,
    *,
    rank_device_path: Path,
    rank_device: Mapping[str, Any],
    manifest: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the immutable exact-process identity and shutdown outcome."""

    if _sha256_file(identity_path) != manifest.get("ncu_target_process_sha256"):
        raise NcuCampaignError(
            "capture manifest ncu_target_process_sha256 does not match "
            "ncu_target_process.json"
        )
    if _sha256_file(shutdown_path) != manifest.get("ncu_target_shutdown_sha256"):
        raise NcuCampaignError(
            "capture manifest ncu_target_shutdown_sha256 does not match "
            "ncu_target_shutdown.json"
        )
    _manifest_value(
        manifest,
        "target_shutdown_policy",
        "exact-pidfd-TERM",
    )

    identity = _mapping(
        _load_json(identity_path, "exact NCU target-process identity"),
        "exact NCU target-process identity",
    )
    identity_keys = {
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
    _exact_keys(identity, identity_keys, "exact NCU target-process identity")
    if (
        identity.get("schema_version") != 1
        or identity.get("kind") != "dreamzero.ncu-target-process-identity"
    ):
        raise NcuCampaignError(
            "exact NCU target-process identity has an unsupported schema/kind"
        )
    _integer(
        identity.get("captured_at_unix_ns"),
        "exact NCU target-process identity captured_at_unix_ns",
        minimum=1,
    )
    launcher_path = _nonempty_string(
        identity.get("launcher_path"),
        "exact NCU target-process identity launcher_path",
    )
    launcher = Path(launcher_path)
    if (
        not launcher.is_absolute()
        or launcher.as_posix() != launcher_path
        or launcher.name != "profile_launcher_unified.py"
    ):
        raise NcuCampaignError(
            "exact NCU target-process identity launcher_path is not the "
            "normalized profiling launcher"
        )
    port = _integer(
        identity.get("port"),
        "exact NCU target-process identity port",
        minimum=1,
    )
    if port > 65535:
        raise NcuCampaignError(
            "exact NCU target-process identity port must be in 1..65535"
        )
    _manifest_value(manifest, "profile_server_port", str(port))
    _manifest_value(manifest, "profile_server_health_path", "/healthz")

    rank_binding = _mapping(
        identity.get("rank_device"),
        "exact NCU target-process identity rank_device",
    )
    _exact_keys(
        rank_binding,
        {"path", "pid", "sha256", "size_bytes"},
        "exact NCU target-process identity rank_device",
    )
    expected_rank_binding = {
        "path": str(rank_device_path),
        "pid": rank_device["pid"],
        "sha256": _sha256_file(rank_device_path),
        "size_bytes": rank_device_path.stat().st_size,
    }
    if dict(rank_binding) != expected_rank_binding:
        raise NcuCampaignError(
            "exact NCU target-process identity rank_device binding does not "
            "match rank_device_0.json"
        )

    def process_identity(raw: Any, context: str) -> dict[str, Any]:
        record = _mapping(raw, context)
        _exact_keys(
            record,
            {"pid", "ppid", "starttime_ticks", "uid", "cmdline_sha256"},
            context,
        )
        return {
            "pid": _integer(record.get("pid"), f"{context}.pid", minimum=1),
            "ppid": _integer(record.get("ppid"), f"{context}.ppid", minimum=0),
            "starttime_ticks": _integer(
                record.get("starttime_ticks"),
                f"{context}.starttime_ticks",
                minimum=0,
            ),
            "uid": _integer(record.get("uid"), f"{context}.uid", minimum=0),
            "cmdline_sha256": _sha256(
                record.get("cmdline_sha256"),
                f"{context}.cmdline_sha256",
            ),
        }

    raw_chain = _sequence(
        identity.get("ancestor_chain"),
        "exact NCU target-process identity ancestor_chain",
    )
    if len(raw_chain) < 2:
        raise NcuCampaignError(
            "exact NCU target-process identity must bind target through its wrapper"
        )
    chain = [
        process_identity(
            raw,
            f"exact NCU target-process identity ancestor_chain[{index}]",
        )
        for index, raw in enumerate(raw_chain)
    ]
    target = process_identity(
        identity.get("target"),
        "exact NCU target-process identity target",
    )
    wrapper = process_identity(
        identity.get("wrapper"),
        "exact NCU target-process identity wrapper",
    )
    if target != chain[0] or wrapper != chain[-1]:
        raise NcuCampaignError(
            "exact NCU target-process identity endpoints do not match its chain"
        )
    if target["pid"] != rank_device["pid"] or target["pid"] == wrapper["pid"]:
        raise NcuCampaignError(
            "exact NCU target-process identity does not select the rank-0 "
            "worker below a distinct wrapper"
        )
    if len({record["pid"] for record in chain}) != len(chain):
        raise NcuCampaignError(
            "exact NCU target-process identity ancestor chain repeats a PID"
        )
    if len({record["uid"] for record in chain}) != 1:
        raise NcuCampaignError(
            "exact NCU target-process identity ancestor chain crosses a UID boundary"
        )
    if any(
        current["ppid"] != parent["pid"]
        for current, parent in zip(chain, chain[1:])
    ):
        raise NcuCampaignError(
            "exact NCU target-process identity ancestor chain has a broken edge"
        )
    expected_binding = hashlib.sha256(
        json.dumps(
            chain,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if identity.get("ancestor_binding_sha256") != expected_binding:
        raise NcuCampaignError(
            "exact NCU target-process identity ancestor binding is invalid"
        )

    shutdown = _mapping(
        _load_json(shutdown_path, "exact NCU target shutdown"),
        "exact NCU target shutdown",
    )
    status = shutdown.get("status")
    expected_shutdown_keys = (
        {"status", "pid", "signal"}
        if status == "signaled"
        else {"status", "pid", "signal", "reason"}
        if status == "already-exited"
        else set()
    )
    if not expected_shutdown_keys:
        raise NcuCampaignError("exact NCU target shutdown status is unsupported")
    _exact_keys(shutdown, expected_shutdown_keys, "exact NCU target shutdown")
    if (
        shutdown.get("pid") != target["pid"]
        or shutdown.get("signal") != "SIGTERM"
    ):
        raise NcuCampaignError(
            "exact NCU target shutdown does not bind SIGTERM to the captured target"
        )
    if status == "already-exited":
        _nonempty_string(
            shutdown.get("reason"),
            "exact NCU target shutdown reason",
        )
    return dict(identity), dict(shutdown)


def _validate_selector_validation(
    raw: Any,
    *,
    contract: Mapping[str, Any],
    contract_sha256: str,
    target: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    record = _mapping(raw, context)
    _exact_keys(record, _SELECTOR_VALIDATION_KEYS, context)
    if (
        record.get("schema_version") != 1
        or record.get("record_kind") != SELECTOR_INVENTORY_RECORD_KIND
    ):
        raise NcuCampaignError(f"{context} has an unsupported schema/record kind")
    expected = {
        "contract_id": contract["contract_id"],
        "contract_sha256": contract_sha256,
        "target_id": target["id"],
        "action_chunk": target["action_chunk"],
        "kernel_filter": target["kernel"]["filter"],
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise NcuCampaignError(
                f"{context}.{key}={record.get(key)!r}, expected {value!r}"
            )
    inventory_sha256 = _sha256(
        record.get("inventory_sha256"), f"{context}.inventory_sha256"
    )
    representative_job_id = _identifier(
        record.get("representative_job_id"),
        f"{context}.representative_job_id",
    )
    names = [
        _nonempty_string(name, f"{context}.matched_distinct_kernel_names[{index}]")
        for index, name in enumerate(
            _sequence(
                record.get("matched_distinct_kernel_names"),
                f"{context}.matched_distinct_kernel_names",
            )
        )
    ]
    if names != sorted(set(names)):
        raise NcuCampaignError(
            f"{context}.matched_distinct_kernel_names must be sorted and unique"
        )
    name_count = _integer(
        record.get("matched_distinct_name_count"),
        f"{context}.matched_distinct_name_count",
        minimum=1,
    )
    if name_count != len(names):
        raise NcuCampaignError(
            f"{context}.matched_distinct_name_count does not match its names"
        )
    selector = re.compile(str(target["kernel"]["filter"]).removeprefix("regex:"))
    if any(selector.fullmatch(name) is None for name in names):
        raise NcuCampaignError(
            f"{context} contains a kernel outside the target selector"
        )
    if target["kernel"]["family"] == "kv-repack-mega-fusion" and name_count != 1:
        raise NcuCampaignError(
            f"{context} must resolve the KV-repack selector to exactly one kernel name"
        )
    maximum_instances = _integer(
        record.get("maximum_kernel_instances"),
        f"{context}.maximum_kernel_instances",
        minimum=1,
    )
    if maximum_instances < int(target["expected_launches"]):
        raise NcuCampaignError(
            f"{context} exposes at most {maximum_instances} launches, fewer than "
            f"the target's {target['expected_launches']}"
        )
    range_instances = {}
    for key in (
        "action_chunk_instances",
        "phase_range_instances",
        "shape_range_instances",
    ):
        range_instances[key] = _integer(
            record.get(key), f"{context}.{key}", minimum=1
        )
    return {
        "schema_version": 1,
        "record_kind": SELECTOR_INVENTORY_RECORD_KIND,
        "contract_id": str(contract["contract_id"]),
        "contract_sha256": contract_sha256,
        "inventory_sha256": inventory_sha256,
        "representative_job_id": representative_job_id,
        "target_id": str(target["id"]),
        "action_chunk": int(target["action_chunk"]),
        "kernel_filter": str(target["kernel"]["filter"]),
        "matched_distinct_kernel_names": names,
        "matched_distinct_name_count": name_count,
        "maximum_kernel_instances": maximum_instances,
        **range_instances,
    }


def _validate_raw_report(raw: Any, context: str) -> dict[str, Any]:
    record = _mapping(raw, context)
    required = {"locator", "sha256", "size_bytes", "native_reopen"}
    allowed = required | {"declared_locator"}
    missing = sorted(required - set(record))
    extra = sorted(set(record) - allowed)
    if missing or extra:
        raise NcuCampaignError(
            f"{context} fields are invalid (missing={missing}, extra={extra})"
        )
    raw_sha = _sha256(record.get("sha256"), f"{context}.sha256")
    size = _integer(record.get("size_bytes"), f"{context}.size_bytes", minimum=1)
    locator = _validate_portable_locator(record.get("locator"), raw_sha, f"{context}.locator")
    declared_locator = None
    if "declared_locator" in record:
        declared_locator = _validate_declared_locator(
            record.get("declared_locator"), raw_sha, f"{context}.declared_locator"
        )
        if locator["kind"] == "external" and locator["value"] != declared_locator:
            raise NcuCampaignError(
                f"{context}.locator must preserve the exact declared external locator"
            )
    reopen = _mapping(record.get("native_reopen"), f"{context}.native_reopen")
    reopen_keys = {
        "status",
        "tool",
        "tool_version",
        "raw_sha256_after_reopen",
        "numeric_export_sha256",
        "numeric_export_size_bytes",
        "details_export_sha256",
        "details_export_size_bytes",
        "structured_launch_export_sha256",
        "structured_launch_export_size_bytes",
        "capture_binding_manifest_sha256",
        "capture_binding_manifest_size_bytes",
        "aggregate_export_sha256",
        "aggregate_export_size_bytes",
        "source_correlation_export_sha256",
        "source_correlation_export_size_bytes",
        "source_correlation_rows",
    }
    _exact_keys(reopen, reopen_keys, f"{context}.native_reopen")
    if reopen.get("status") != "pass":
        raise NcuCampaignError(f"{context}.native_reopen.status must be pass")
    if reopen.get("tool") != NCU_TOOL:
        raise NcuCampaignError(f"{context}.native_reopen.tool must be {NCU_TOOL!r}")
    tool_version = _nonempty_string(
        reopen.get("tool_version"), f"{context}.native_reopen.tool_version"
    )
    after = _sha256(
        reopen.get("raw_sha256_after_reopen"),
        f"{context}.native_reopen.raw_sha256_after_reopen",
    )
    if after != raw_sha:
        raise NcuCampaignError(f"{context} raw report hash changed across native reopen")
    numeric_sha = _sha256(
        reopen.get("numeric_export_sha256"),
        f"{context}.native_reopen.numeric_export_sha256",
    )
    numeric_size = _integer(
        reopen.get("numeric_export_size_bytes"),
        f"{context}.native_reopen.numeric_export_size_bytes",
        minimum=1,
    )
    details_sha = _sha256(
        reopen.get("details_export_sha256"),
        f"{context}.native_reopen.details_export_sha256",
    )
    details_size = _integer(
        reopen.get("details_export_size_bytes"),
        f"{context}.native_reopen.details_export_size_bytes",
        minimum=1,
    )
    structured_sha = _sha256(
        reopen.get("structured_launch_export_sha256"),
        f"{context}.native_reopen.structured_launch_export_sha256",
    )
    structured_size = _integer(
        reopen.get("structured_launch_export_size_bytes"),
        f"{context}.native_reopen.structured_launch_export_size_bytes",
        minimum=1,
    )
    capture_binding_sha = _sha256(
        reopen.get("capture_binding_manifest_sha256"),
        f"{context}.native_reopen.capture_binding_manifest_sha256",
    )
    capture_binding_size = _integer(
        reopen.get("capture_binding_manifest_size_bytes"),
        f"{context}.native_reopen.capture_binding_manifest_size_bytes",
        minimum=1,
    )
    aggregate_sha = _sha256(
        reopen.get("aggregate_export_sha256"),
        f"{context}.native_reopen.aggregate_export_sha256",
    )
    aggregate_size = _integer(
        reopen.get("aggregate_export_size_bytes"),
        f"{context}.native_reopen.aggregate_export_size_bytes",
        minimum=1,
    )
    source_sha_raw = reopen.get("source_correlation_export_sha256")
    source_size_raw = reopen.get("source_correlation_export_size_bytes")
    source_rows = _integer(
        reopen.get("source_correlation_rows"),
        f"{context}.native_reopen.source_correlation_rows",
        minimum=0,
    )
    if source_sha_raw is None:
        if source_size_raw is not None or source_rows != 0:
            raise NcuCampaignError(
                f"{context}.native_reopen source correlation identity is incomplete"
            )
        source_sha = None
        source_size = None
    else:
        source_sha = _sha256(
            source_sha_raw,
            f"{context}.native_reopen.source_correlation_export_sha256",
        )
        source_size = _integer(
            source_size_raw,
            f"{context}.native_reopen.source_correlation_export_size_bytes",
            minimum=0,
        )
        if source_rows > 0 and source_size == 0:
            raise NcuCampaignError(
                f"{context}.native_reopen measured source correlation export is empty"
            )
    result = {
        "locator": locator,
        "sha256": raw_sha,
        "size_bytes": size,
        "native_reopen": {
            "status": "pass",
            "tool": NCU_TOOL,
            "tool_version": tool_version,
            "raw_sha256_after_reopen": after,
            "numeric_export_sha256": numeric_sha,
            "numeric_export_size_bytes": numeric_size,
            "details_export_sha256": details_sha,
            "details_export_size_bytes": details_size,
            "structured_launch_export_sha256": structured_sha,
            "structured_launch_export_size_bytes": structured_size,
            "capture_binding_manifest_sha256": capture_binding_sha,
            "capture_binding_manifest_size_bytes": capture_binding_size,
            "aggregate_export_sha256": aggregate_sha,
            "aggregate_export_size_bytes": aggregate_size,
            "source_correlation_export_sha256": source_sha,
            "source_correlation_export_size_bytes": source_size,
            "source_correlation_rows": source_rows,
        },
    }
    if declared_locator is not None:
        result["declared_locator"] = declared_locator
    return result


def _validate_capture_completion_record(
    raw: Any,
    *,
    target: Mapping[str, Any],
    contract_sha256: str,
    raw_metadata_identity: Mapping[str, Any],
    native_report_identity: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    record = _mapping(raw, context)
    _exact_keys(
        record,
        {
            "schema_version",
            "status",
            "module",
            "target_id",
            "contract_sha256",
            "ncu_wrapper_native_rc",
            "raw_report_metadata",
            "native_report",
        },
        context,
    )
    if record.get("schema_version") != 1:
        raise NcuCampaignError(f"{context}.schema_version must be 1")
    if record.get("status") != "complete":
        raise NcuCampaignError(f"{context}.status must be complete")
    if record.get("module") != target["module"]:
        raise NcuCampaignError(f"{context}.module does not match the target")
    if record.get("target_id") != target["id"]:
        raise NcuCampaignError(f"{context}.target_id does not match the target")
    if record.get("contract_sha256") != contract_sha256:
        raise NcuCampaignError(
            f"{context}.contract_sha256 does not match the contract bytes"
        )
    if record.get("ncu_wrapper_native_rc") != 0:
        raise NcuCampaignError(
            f"{context}.ncu_wrapper_native_rc must prove native success"
        )
    raw_metadata = _validate_artifact_identity_record(
        record.get("raw_report_metadata"),
        f"{context}.raw_report_metadata",
        expected_filename="raw_report.json",
    )
    if raw_metadata != dict(raw_metadata_identity):
        raise NcuCampaignError(
            f"{context}.raw_report_metadata does not match raw_report.json"
        )
    native_report = _validate_artifact_identity_record(
        record.get("native_report"),
        f"{context}.native_report",
        expected_filename=f"ncu_unified_{target['module']}.ncu-rep",
    )
    if native_report != dict(native_report_identity):
        raise NcuCampaignError(
            f"{context}.native_report does not match the native NCU report"
        )
    return {
        "schema_version": 1,
        "status": "complete",
        "module": str(target["module"]),
        "target_id": str(target["id"]),
        "contract_sha256": contract_sha256,
        "ncu_wrapper_native_rc": 0,
        "raw_report_metadata": raw_metadata,
        "native_report": native_report,
    }


def _validate_capture_completion(
    raw: Any,
    *,
    target: Mapping[str, Any],
    contract_sha256: str,
    raw_metadata_identity: Mapping[str, Any],
    native_report_identity: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    completion = _mapping(raw, context)
    _exact_keys(completion, {"artifact", "record"}, context)
    artifact = _validate_artifact_identity_record(
        completion.get("artifact"),
        f"{context}.artifact",
        expected_filename="capture_complete.json",
    )
    record = _validate_capture_completion_record(
        completion.get("record"),
        target=target,
        contract_sha256=contract_sha256,
        raw_metadata_identity=raw_metadata_identity,
        native_report_identity=native_report_identity,
        context=f"{context}.record",
    )
    expected_artifact = _deterministic_json_artifact_identity(
        record,
        filename="capture_complete.json",
    )
    if artifact != expected_artifact:
        raise NcuCampaignError(
            f"{context}.artifact identity does not bind the deterministic "
            "serialized record bytes"
        )
    return {"artifact": artifact, "record": record}


def _validate_native_validation(
    raw: Any,
    expected_launches: int,
    raw_report: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    validation = _mapping(raw, context)
    expected_keys = {
        "status",
        "numeric_authority",
        "details_launches",
        "numeric_export_launches",
        "structured_launches",
        "details_join_methods",
        "artifact_digest_binding",
    }
    _exact_keys(validation, expected_keys, context)
    if validation.get("status") != "pass":
        raise NcuCampaignError(f"{context}.status must be pass")
    if validation.get("numeric_authority") != NATIVE_AUTHORITY:
        raise NcuCampaignError(f"{context} does not identify native numeric authority")
    for key in ("details_launches", "numeric_export_launches", "structured_launches"):
        count = _integer(validation.get(key), f"{context}.{key}", minimum=0)
        if count != expected_launches:
            raise NcuCampaignError(
                f"{context}.{key}={count}, expected {expected_launches}"
            )
    join_methods = _sequence(
        validation.get("details_join_methods"), f"{context}.details_join_methods"
    )
    if (
        not join_methods
        or not all(isinstance(method, str) for method in join_methods)
        or set(join_methods) - SAFE_DETAILS_JOIN_METHODS
        or join_methods != sorted(set(join_methods))
    ):
        raise NcuCampaignError(
            f"{context}.details_join_methods must be a sorted, nonempty set of safe joins"
        )
    binding = _mapping(
        validation.get("artifact_digest_binding"),
        f"{context}.artifact_digest_binding",
    )
    binding_keys = {
        "raw_report_sha256",
        "numeric_export_sha256",
        "details_export_sha256",
        "structured_launch_export_sha256",
        "capture_binding_manifest_sha256",
        "aggregate_export_sha256",
        "source_correlation_export_sha256",
    }
    _exact_keys(binding, binding_keys, f"{context}.artifact_digest_binding")
    reopen = raw_report["native_reopen"]
    expected_binding = {
        "raw_report_sha256": raw_report["sha256"],
        "numeric_export_sha256": reopen["numeric_export_sha256"],
        "details_export_sha256": reopen["details_export_sha256"],
        "structured_launch_export_sha256": reopen[
            "structured_launch_export_sha256"
        ],
        "capture_binding_manifest_sha256": reopen[
            "capture_binding_manifest_sha256"
        ],
        "aggregate_export_sha256": reopen["aggregate_export_sha256"],
        "source_correlation_export_sha256": reopen[
            "source_correlation_export_sha256"
        ],
    }
    for field, expected in expected_binding.items():
        raw_actual = binding.get(field)
        actual = (
            None
            if expected is None and raw_actual is None
            else _sha256(raw_actual, f"{context}.artifact_digest_binding.{field}")
        )
        if actual != expected:
            raise NcuCampaignError(
                f"{context}.artifact_digest_binding.{field} does not match raw_report"
            )
    return {
        **dict(validation),
        "details_join_methods": list(join_methods),
        "artifact_digest_binding": expected_binding,
    }


def _validate_veloq(raw: Any, context: str) -> dict[str, Any]:
    record = _mapping(raw, context)
    _exact_keys(record, {"status", "tool_version", "reason_code"}, context)
    status = record.get("status")
    if status not in {"compatible", "incompatible", "not-run"}:
        raise NcuCampaignError(f"{context}.status is unsupported: {status!r}")
    tool_version = record.get("tool_version")
    if tool_version is not None and (not isinstance(tool_version, str) or not tool_version):
        raise NcuCampaignError(f"{context}.tool_version must be null or nonempty")
    reason = record.get("reason_code")
    if status == "compatible":
        if reason is not None:
            raise NcuCampaignError(f"{context}.reason_code must be null when compatible")
    elif not isinstance(reason, str) or not reason:
        raise NcuCampaignError(f"{context}.reason_code is required for {status}")
    return {
        "status": status,
        "tool_version": tool_version,
        "reason_code": reason,
    }


def _validate_qualification(
    raw: Any,
    capability_id: str,
    spec: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    record = _mapping(raw, context)
    status = record.get("status")
    if status == "measured":
        _exact_keys(record, {"status", "evidence_sha256", "record_count"}, context)
        return {
            "status": "measured",
            "evidence_sha256": _sha256(
                record.get("evidence_sha256"), f"{context}.evidence_sha256"
            ),
            "record_count": _integer(
                record.get("record_count"), f"{context}.record_count", minimum=1
            ),
        }
    if status in {"unavailable", "not-requested"}:
        _exact_keys(record, {"status", "reason_code"}, context)
        reason = _nonempty_string(record.get("reason_code"), f"{context}.reason_code")
        if spec.get("requirement") == "required":
            raise NcuCampaignError(
                f"required target capability {capability_id!r} is {status}"
            )
        return {"status": status, "reason_code": reason}
    raise NcuCampaignError(f"{context}.status is unsupported: {status!r}")


def _metric_value_in_bounds(value: float, spec: Mapping[str, Any], context: str) -> None:
    minimum = float(spec["minimum"])
    if value < minimum or (value == minimum and not spec["minimum_inclusive"]):
        relation = ">=" if spec["minimum_inclusive"] else ">"
        raise NcuCampaignError(f"{context} must be {relation} {minimum}")
    if "maximum" in spec:
        maximum = float(spec["maximum"])
        if value > maximum or (value == maximum and not spec["maximum_inclusive"]):
            relation = "<=" if spec["maximum_inclusive"] else "<"
            raise NcuCampaignError(f"{context} must be {relation} {maximum}")


def _validate_metric(
    raw: Any,
    capability_id: str,
    spec: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    record = _mapping(raw, context)
    status = record.get("status")
    if status == "measured":
        _exact_keys(record, {"status", "metric_name", "unit", "value"}, context)
        if record.get("metric_name") != spec["metric_name"]:
            raise NcuCampaignError(
                f"{context}.metric_name does not match capability {capability_id!r}"
            )
        if record.get("unit") != spec["unit"]:
            raise NcuCampaignError(
                f"{context}.unit={record.get('unit')!r}, expected {spec['unit']!r}"
            )
        value = _finite(record.get("value"), f"{context}.value")
        _metric_value_in_bounds(value, spec, f"{context}.value")
        return {
            "status": "measured",
            "metric_name": spec["metric_name"],
            "unit": spec["unit"],
            "value": value,
        }
    if status in {"unavailable", "not-requested"}:
        _exact_keys(record, {"status", "reason_code"}, context)
        reason = _nonempty_string(record.get("reason_code"), f"{context}.reason_code")
        if spec.get("requirement") == "required":
            raise NcuCampaignError(
                f"required launch capability {capability_id!r} is {status}"
            )
        return {"status": status, "reason_code": reason}
    raise NcuCampaignError(f"{context}.status is unsupported: {status!r}")


def _kernel_matches(kernel_name: str, kernel_filter: str) -> bool:
    if kernel_filter.startswith("regex:"):
        return re.search(kernel_filter.removeprefix("regex:"), kernel_name) is not None
    return kernel_name == kernel_filter


def _validate_dimensions(raw: Any, context: str) -> list[int]:
    dimensions = _sequence(raw, context)
    if len(dimensions) != 3:
        raise NcuCampaignError(f"{context} must contain exactly three dimensions")
    return [
        _integer(value, f"{context}[{index}]", minimum=1)
        for index, value in enumerate(dimensions)
    ]


def _nullable_native_string(value: Any, context: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise NcuCampaignError(f"{context} must be null or a string")
    return value or None


def _validate_native_identity(raw: Any, context: str) -> dict[str, str | None]:
    identity = _mapping(raw, context)
    _exact_keys(identity, _NATIVE_IDENTITY_KEYS, context)
    return {
        "launch_id": _nonempty_string(identity.get("launch_id"), f"{context}.launch_id"),
        **{
            field: _nullable_native_string(identity.get(field), f"{context}.{field}")
            for field in (
                "process_id",
                "process_name",
                "host_name",
                "device",
                "context",
                "stream",
                "compute_capability",
            )
        },
    }


def _validate_native_metric(raw: Any, metric_name: str, context: str) -> dict[str, Any]:
    metric = _mapping(raw, context)
    required = {
        "metric_name",
        "semantic",
        "family",
        "kind",
        "canonical_unit",
        "aggregation",
        "raw",
    }
    allowed = required | {"value", "unit", "ambiguous"}
    missing = sorted(required - set(metric))
    extra = sorted(set(metric) - allowed)
    if missing or extra:
        raise NcuCampaignError(
            f"{context} fields are invalid (missing={missing}, extra={extra})"
        )
    if metric.get("metric_name") != metric_name:
        raise NcuCampaignError(f"{context}.metric_name does not match its map key")
    semantic = _nonempty_string(metric.get("semantic"), f"{context}.semantic")
    family = _nonempty_string(metric.get("family"), f"{context}.family")
    kind = metric.get("kind")
    if kind not in {"duration", "bytes", "percentage", "count", "ratio", "rate", "raw"}:
        raise NcuCampaignError(f"{context}.kind is unsupported: {kind!r}")
    aggregation = metric.get("aggregation")
    if aggregation not in {"sum", "duration_weighted_mean", "mean", "none"}:
        raise NcuCampaignError(
            f"{context}.aggregation is unsupported: {aggregation!r}"
        )
    canonical_unit = _nullable_native_string(
        metric.get("canonical_unit"), f"{context}.canonical_unit"
    )
    raw_rows = _sequence(metric.get("raw"), f"{context}.raw")
    if not raw_rows:
        raise NcuCampaignError(f"{context}.raw must retain at least one native row")
    normalized_raw: list[dict[str, Any]] = []
    for index, raw_row in enumerate(raw_rows):
        row_context = f"{context}.raw[{index}]"
        row = _mapping(raw_row, row_context)
        required_row = {"value", "unit", "source_row"}
        allowed_row = required_row | {"section"}
        missing_row = sorted(required_row - set(row))
        extra_row = sorted(set(row) - allowed_row)
        if missing_row or extra_row:
            raise NcuCampaignError(
                f"{row_context} fields are invalid "
                f"(missing={missing_row}, extra={extra_row})"
            )
        raw_value = row.get("value")
        raw_unit = row.get("unit")
        if not isinstance(raw_value, str) or not isinstance(raw_unit, str):
            raise NcuCampaignError(
                f"{row_context}.value/unit must preserve native strings"
            )
        normalized_row: dict[str, Any] = {
            "value": raw_value,
            "unit": raw_unit,
            "source_row": _integer(
                row.get("source_row"), f"{row_context}.source_row", minimum=1
            ),
        }
        if "section" in row:
            normalized_row["section"] = _nonempty_string(
                row.get("section"), f"{row_context}.section"
            )
        normalized_raw.append(normalized_row)

    has_value = "value" in metric
    has_unit = "unit" in metric
    if has_value != has_unit:
        raise NcuCampaignError(f"{context}.value and .unit must be present together")
    normalized: dict[str, Any] = {
        "metric_name": metric_name,
        "semantic": semantic,
        "family": family,
        "kind": kind,
        "canonical_unit": canonical_unit,
        "aggregation": aggregation,
        "raw": normalized_raw,
    }
    if has_value:
        if kind == "raw":
            raise NcuCampaignError(f"{context} raw metrics cannot claim a normalized value")
        value = _finite(metric.get("value"), f"{context}.value")
        unit = metric.get("unit")
        if unit is not None and not isinstance(unit, str):
            raise NcuCampaignError(f"{context}.unit must be null or a string")
        if unit != canonical_unit:
            raise NcuCampaignError(
                f"{context}.unit must match the descriptor canonical_unit"
            )
        normalized.update({"value": value, "unit": unit})
    if "ambiguous" in metric:
        if metric.get("ambiguous") is not True or has_value:
            raise NcuCampaignError(
                f"{context}.ambiguous must be true and cannot accompany a value"
            )
        normalized["ambiguous"] = True
    return normalized


def _validate_native_metrics(raw: Any, context: str) -> dict[str, dict[str, Any]]:
    metrics = _mapping(raw, context)
    result: dict[str, dict[str, Any]] = {}
    for metric_name in sorted(metrics):
        _nonempty_string(metric_name, f"{context} metric name")
        result[metric_name] = _validate_native_metric(
            metrics[metric_name], metric_name, f"{context}.{metric_name}"
        )
    if not result:
        raise NcuCampaignError(f"{context} must retain native metrics")
    return result


def _validate_launch(
    raw: Any,
    target: Mapping[str, Any],
    metric_capabilities: Mapping[str, Mapping[str, Any]],
    context: str,
) -> dict[str, Any]:
    launch = _mapping(raw, context)
    _exact_keys(launch, _LAUNCH_KEYS, context)
    launch_index = _integer(launch.get("launch_index"), f"{context}.launch_index", minimum=0)
    kernel_name = _nonempty_string(launch.get("kernel_name"), f"{context}.kernel_name")
    if not _kernel_matches(kernel_name, str(target["kernel"]["filter"])):
        raise NcuCampaignError(
            f"{context}.kernel_name does not match target filter"
        )
    action_chunk = _integer(launch.get("action_chunk"), f"{context}.action_chunk", minimum=0)
    if action_chunk != target["action_chunk"]:
        raise NcuCampaignError(f"{context}.action_chunk does not match target")
    if launch.get("phase") != target["phase"]:
        raise NcuCampaignError(f"{context}.phase does not match target")
    shape = _mapping(launch.get("shape"), f"{context}.shape")
    if dict(shape) != dict(target["shape"]):
        raise NcuCampaignError(f"{context}.shape does not match target")
    stack = _sequence(launch.get("nvtx_stack"), f"{context}.nvtx_stack")
    if not all(isinstance(item, str) and item for item in stack):
        raise NcuCampaignError(f"{context}.nvtx_stack must contain nonempty strings")
    action_ranges = [
        int(match.group(1))
        for item in stack
        if (match := _ACTION_CHUNK.fullmatch(item)) is not None
    ]
    if action_ranges != [target["action_chunk"]]:
        raise NcuCampaignError(
            f"{context}.nvtx_stack must contain exactly the target action chunk"
        )
    if stack.count(target["phase"]) != 1:
        raise NcuCampaignError(
            f"{context}.nvtx_stack must contain exactly the target phase"
        )
    shape_prefix = f"shape.{target['shape']['phase']}["
    shape_suffix = f",kv={target['shape']['kv']}]"
    shape_ranges = [
        item for item in stack if item.startswith(shape_prefix) and item.endswith(shape_suffix)
    ]
    if len(shape_ranges) != 1:
        raise NcuCampaignError(
            f"{context}.nvtx_stack must contain exactly the target shape/KV range"
        )
    metrics = _mapping(launch.get("metrics"), f"{context}.metrics")
    if set(metrics) != set(metric_capabilities):
        raise NcuCampaignError(
            f"{context}.metrics must explicitly qualify every per-launch capability"
        )
    normalized_metrics = {
        capability_id: _validate_metric(
            metrics[capability_id],
            capability_id,
            spec,
            f"{context}.metrics.{capability_id}",
        )
        for capability_id, spec in metric_capabilities.items()
    }
    native_identity = _validate_native_identity(
        launch.get("native_identity"), f"{context}.native_identity"
    )
    native_metrics = _validate_native_metrics(
        launch.get("native_metrics"), f"{context}.native_metrics"
    )
    details_join_method = launch.get("details_join_method")
    if details_join_method not in SAFE_DETAILS_JOIN_METHODS:
        raise NcuCampaignError(
            f"{context}.details_join_method does not prove a safe native/details join"
        )
    for capability_id, spec in metric_capabilities.items():
        native_metric = native_metrics.get(str(spec["metric_name"]))
        qualification = normalized_metrics[capability_id]
        if native_metric is None:
            if qualification["status"] == "measured":
                raise NcuCampaignError(
                    f"{context}.metrics.{capability_id} is measured without its native metric"
                )
            continue
        if "value" not in native_metric:
            if qualification["status"] == "measured":
                raise NcuCampaignError(
                    f"{context}.metrics.{capability_id} is measured without a native value"
                )
            continue
        if qualification["status"] != "measured":
            raise NcuCampaignError(
                f"{context}.metrics.{capability_id} discards an available native value"
            )
        if (
            qualification["unit"] != native_metric["unit"]
            or not math.isclose(
                float(qualification["value"]),
                float(native_metric["value"]),
                rel_tol=1e-12,
                abs_tol=0.0,
            )
        ):
            raise NcuCampaignError(
                f"{context}.metrics.{capability_id} differs from native structured evidence"
            )
    return {
        "launch_index": launch_index,
        "kernel_name": kernel_name,
        "grid": _validate_dimensions(launch.get("grid"), f"{context}.grid"),
        "block": _validate_dimensions(launch.get("block"), f"{context}.block"),
        "action_chunk": action_chunk,
        "phase": target["phase"],
        "shape": dict(shape),
        "nvtx_stack": list(stack),
        "metrics": normalized_metrics,
        "native_identity": native_identity,
        "native_metrics": native_metrics,
        "details_join_method": details_join_method,
    }


def _coverage_status(statuses: Sequence[str]) -> str:
    measured = statuses.count("measured")
    if measured == len(statuses):
        return "measured"
    if measured:
        return "partial"
    if statuses and all(status == "not-requested" for status in statuses):
        return "not-requested"
    return "unavailable"


def _summarize_target_metrics(
    launches: Sequence[Mapping[str, Any]],
    capabilities: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for capability_id, spec in capabilities.items():
        records = [launch["metrics"][capability_id] for launch in launches]
        statuses = [str(record["status"]) for record in records]
        status = _coverage_status(statuses)
        summary: dict[str, Any] = {
            "status": status,
            "requirement": spec["requirement"],
            "measured_launches": statuses.count("measured"),
            "expected_launches": len(statuses),
            "semantic_role": spec["semantic_role"],
        }
        if status == "measured":
            values = [float(record["value"]) for record in records]
            summary.update(
                {
                    "metric_name": spec["metric_name"],
                    "unit": spec["unit"],
                    "minimum": min(values),
                    "median": float(statistics.median(values)),
                    "maximum": max(values),
                }
            )
        result[capability_id] = summary
    return result


def _kernel_groups(
    launches: Sequence[Mapping[str, Any]],
    metric_capabilities: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Recompute exact kernel/shape summaries from authoritative launch records."""

    grouped: dict[
        tuple[str, tuple[int, ...], tuple[int, ...]],
        list[Mapping[str, Any]],
    ] = {}
    for launch in launches:
        key = (
            str(launch["kernel_name"]),
            tuple(int(value) for value in launch["grid"]),
            tuple(int(value) for value in launch["block"]),
        )
        grouped.setdefault(key, []).append(launch)
    return [
        {
            "group_index": group_index,
            "kernel_name": key[0],
            "grid": list(key[1]),
            "block": list(key[2]),
            "launch_count": len(group_launches),
            "launch_indices": sorted(
                int(launch["launch_index"]) for launch in group_launches
            ),
            "measurement_summary": _summarize_target_metrics(
                group_launches, metric_capabilities
            ),
            "metric_family_summary": _summarize_rich_metric_families(
                group_launches
            ),
        }
        for group_index, (key, group_launches) in enumerate(
            sorted(grouped.items(), key=lambda item: item[0])
        )
    ]


def _validate_kernel_groups(
    raw: Any,
    launches: Sequence[Mapping[str, Any]],
    metric_capabilities: Mapping[str, Mapping[str, Any]],
    context: str,
) -> list[dict[str, Any]]:
    groups = _sequence(raw, context)
    if not groups:
        raise NcuCampaignError(f"{context} must contain at least one group")
    expected = _kernel_groups(launches, metric_capabilities)
    if len(groups) != len(expected):
        raise NcuCampaignError(f"{context} does not exactly match the launch groups")
    normalized: list[dict[str, Any]] = []
    for index, raw_group in enumerate(groups):
        group_context = f"{context}[{index}]"
        group = _mapping(raw_group, group_context)
        _exact_keys(
            group,
            {
                "group_index",
                "kernel_name",
                "grid",
                "block",
                "launch_count",
                "launch_indices",
                "measurement_summary",
                "metric_family_summary",
            },
            group_context,
        )
        group_index = _integer(
            group.get("group_index"), f"{group_context}.group_index", minimum=0
        )
        launch_indices = [
            _integer(value, f"{group_context}.launch_indices[{item_index}]", minimum=0)
            for item_index, value in enumerate(
                _sequence(group.get("launch_indices"), f"{group_context}.launch_indices")
            )
        ]
        launch_count = _integer(
            group.get("launch_count"), f"{group_context}.launch_count", minimum=1
        )
        if launch_count != len(launch_indices) or launch_indices != sorted(set(launch_indices)):
            raise NcuCampaignError(
                f"{group_context}.launch_count/launch_indices do not reconcile"
            )
        expected_group = expected[index]
        summaries: dict[str, Any] = {}
        for field in ("measurement_summary", "metric_family_summary"):
            summary = _mapping(group.get(field), f"{group_context}.{field}")
            if _canonical_sha256(summary) != _canonical_sha256(expected_group[field]):
                raise NcuCampaignError(
                    f"{group_context}.{field} does not exactly match its validated launches"
                )
            summaries[field] = expected_group[field]
        normalized.append(
            {
                "group_index": group_index,
                "kernel_name": _nonempty_string(
                    group.get("kernel_name"), f"{group_context}.kernel_name"
                ),
                "grid": _validate_dimensions(group.get("grid"), f"{group_context}.grid"),
                "block": _validate_dimensions(
                    group.get("block"), f"{group_context}.block"
                ),
                "launch_count": launch_count,
                "launch_indices": launch_indices,
                **summaries,
            }
        )
    if normalized != expected:
        raise NcuCampaignError(f"{context} does not exactly match the launch groups")
    return expected


def _promoted_metric_family(source_family: str) -> str | None:
    if source_family.startswith("l1"):
        return "l1"
    if source_family.startswith("l2"):
        return "l2"
    if source_family.startswith("dram"):
        return "dram"
    if source_family.startswith("shared"):
        return "shared"
    if "stall" in source_family:
        return "stalls"
    if source_family == "occupancy_resources_waves":
        return "resources"
    if source_family.startswith("scheduler"):
        return "scheduler"
    if source_family.startswith("instruction"):
        return "instruction"
    if source_family.endswith("_pipeline"):
        return "pipeline"
    return None


def _metric_descriptor(metric: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        metric[field]
        for field in (
            "semantic",
            "family",
            "kind",
            "canonical_unit",
            "aggregation",
        )
    )


def _summarize_rich_metric_families(
    launches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    expected_launches = len(launches)
    family_metrics: dict[str, set[str]] = {
        family: set() for family in _RICH_METRIC_FAMILIES
    }
    for launch in launches:
        for metric_name, metric in launch["native_metrics"].items():
            family = _promoted_metric_family(str(metric["family"]))
            if family is not None:
                family_metrics[family].add(str(metric_name))

    result: dict[str, Any] = {}
    for family in _RICH_METRIC_FAMILIES:
        metrics: dict[str, Any] = {}
        family_present: set[int] = set()
        family_numeric: set[int] = set()
        for metric_name in sorted(family_metrics[family]):
            present = [
                (index, launch["native_metrics"][metric_name])
                for index, launch in enumerate(launches)
                if metric_name in launch["native_metrics"]
            ]
            descriptors = {_metric_descriptor(metric) for _, metric in present}
            if len(descriptors) != 1:
                raise NcuCampaignError(
                    f"native metric {metric_name!r} changes descriptor across launches"
                )
            descriptor = present[0][1]
            numeric = [
                (index, float(metric["value"]), metric["unit"])
                for index, metric in present
                if "value" in metric
            ]
            present_indices = {index for index, _ in present}
            numeric_indices = {index for index, _, _ in numeric}
            family_present.update(present_indices)
            family_numeric.update(numeric_indices)
            numeric_count = len(numeric)
            status = (
                "measured"
                if numeric_count == expected_launches
                else "partial"
                if numeric_count
                else "unavailable"
            )
            metric_summary: dict[str, Any] = {
                "status": status,
                "source_family": descriptor["family"],
                "semantic": descriptor["semantic"],
                "kind": descriptor["kind"],
                "aggregation": descriptor["aggregation"],
                "present_launches": len(present_indices),
                "numeric_launches": numeric_count,
                "unavailable_launches": len(present_indices - numeric_indices),
                "missing_launches": expected_launches - len(present_indices),
            }
            if numeric:
                units = {unit for _, _, unit in numeric}
                if len(units) == 1:
                    unit = next(iter(units))
                    values = [value for _, value, _ in numeric]
                    metric_summary.update(
                        {
                            "unit": unit,
                            "minimum": min(values),
                            "median": float(statistics.median(values)),
                            "maximum": max(values),
                        }
                    )
                    aggregation = str(descriptor["aggregation"])
                    if aggregation == "sum":
                        metric_summary["sum"] = sum(values)
                    elif aggregation == "mean":
                        metric_summary["mean"] = sum(values) / len(values)
                    elif aggregation == "duration_weighted_mean":
                        weighted: list[tuple[float, float]] = []
                        for launch_index, value, _ in numeric:
                            durations = [
                                metric
                                for metric in launches[launch_index]["native_metrics"].values()
                                if metric["semantic"] == "dur_us" and "value" in metric
                            ]
                            if len(durations) != 1 or float(durations[0]["value"]) <= 0:
                                weighted = []
                                break
                            weighted.append((value, float(durations[0]["value"])))
                        if len(weighted) == numeric_count:
                            denominator = sum(weight for _, weight in weighted)
                            metric_summary["duration_weighted_mean"] = sum(
                                value * weight for value, weight in weighted
                            ) / denominator
                        else:
                            metric_summary["aggregation_unavailable_reason"] = (
                                "complete-positive-duration-weights-not-present"
                            )
                else:
                    metric_summary["unit_mismatch"] = sorted(
                        "null" if unit is None else str(unit) for unit in units
                    )
                    metric_summary["aggregation_unavailable_reason"] = (
                        "normalized-units-differ"
                    )
            else:
                metric_summary["reason_code"] = (
                    "native-export-reported-without-normalized-values"
                )
            metrics[metric_name] = metric_summary

        numeric_count = len(family_numeric)
        metric_statuses = [str(metric["status"]) for metric in metrics.values()]
        measured_metric_count = metric_statuses.count("measured")
        partial_metric_count = metric_statuses.count("partial")
        unavailable_metric_count = metric_statuses.count("unavailable")
        family_summary: dict[str, Any] = {
            "status": (
                "measured"
                if metrics and measured_metric_count == len(metrics)
                else "partial"
                if numeric_count
                else "unavailable"
            ),
            "expected_launches": expected_launches,
            "present_launches": len(family_present),
            "numeric_launches": numeric_count,
            "metric_count": len(metrics),
            "measured_metric_count": measured_metric_count,
            "partial_metric_count": partial_metric_count,
            "unavailable_metric_count": unavailable_metric_count,
            "metrics": metrics,
        }
        if not metrics:
            family_summary["reason_code"] = "not-emitted-by-native-export"
        elif not numeric_count:
            family_summary["reason_code"] = (
                "native-export-reported-without-normalized-values"
            )
        result[family] = family_summary
    return result


def _validate_evidence(
    raw: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
    contract_sha256: str,
    target: Mapping[str, Any],
) -> dict[str, Any]:
    target_id = str(target["id"])
    context = f"NCU evidence {target_id!r}"
    _exact_keys(raw, _EVIDENCE_KEYS, context)
    if raw.get("schema_version") != 1 or raw.get("record_kind") != EVIDENCE_RECORD_KIND:
        raise NcuCampaignError(f"{context} has an unsupported schema/record kind")
    if raw.get("contract_id") != contract["contract_id"]:
        raise NcuCampaignError(f"{context}.contract_id does not match")
    if raw.get("contract_sha256") != contract_sha256:
        raise NcuCampaignError(f"{context}.contract_sha256 does not match contract bytes")
    if raw.get("target_id") != target_id:
        raise NcuCampaignError(f"{context}.target_id does not match its target")
    execution_id = _identifier(raw.get("execution_id"), f"{context}.execution_id")
    identity = _validate_identity(raw.get("identity"), contract, f"{context}.identity")
    selector_validation = _validate_selector_validation(
        raw.get("selector_validation"),
        contract=contract,
        contract_sha256=contract_sha256,
        target=target,
        context=f"{context}.selector_validation",
    )
    profiled_device_identity = _validate_profiled_device_identity(
        raw.get("profiled_device_identity"),
        contract,
        f"{context}.profiled_device_identity",
    )
    if raw.get("capture_policy") != contract["capture_policy"]:
        raise NcuCampaignError(f"{context}.capture_policy does not match contract")
    if raw.get("cache_policy") != contract["cache_policy"]:
        raise NcuCampaignError(f"{context}.cache_policy does not match contract")
    raw_report = _validate_raw_report(raw.get("raw_report"), f"{context}.raw_report")
    capture_completion = _validate_capture_completion(
        raw.get("capture_completion"),
        target=target,
        contract_sha256=contract_sha256,
        raw_metadata_identity={
            "filename": "raw_report.json",
            "sha256": raw_report["native_reopen"][
                "capture_binding_manifest_sha256"
            ],
            "size_bytes": raw_report["native_reopen"][
                "capture_binding_manifest_size_bytes"
            ],
        },
        native_report_identity={
            "filename": f"ncu_unified_{target['module']}.ncu-rep",
            "sha256": raw_report["sha256"],
            "size_bytes": raw_report["size_bytes"],
        },
        context=f"{context}.capture_completion",
    )
    native_validation = _validate_native_validation(
        raw.get("native_validation"),
        int(target["expected_launches"]),
        raw_report,
        f"{context}.native_validation",
    )
    veloq = _validate_veloq(raw.get("veloq"), f"{context}.veloq")

    target_capability_specs = {
        capability_id: spec
        for capability_id, spec in contract["capabilities"].items()
        if spec["scope"] == "target"
    }
    raw_qualifications = _mapping(
        raw.get("target_capabilities"), f"{context}.target_capabilities"
    )
    if set(raw_qualifications) != set(target_capability_specs):
        raise NcuCampaignError(
            f"{context}.target_capabilities must explicitly qualify every target capability"
        )
    qualifications = {
        capability_id: _validate_qualification(
            raw_qualifications[capability_id],
            capability_id,
            spec,
            f"{context}.target_capabilities.{capability_id}",
        )
        for capability_id, spec in target_capability_specs.items()
    }

    metric_capabilities = {
        capability_id: spec
        for capability_id, spec in contract["capabilities"].items()
        if spec["scope"] == "per-launch"
    }
    raw_launches = _sequence(raw.get("launches"), f"{context}.launches")
    expected_launches = int(target["expected_launches"])
    if len(raw_launches) != expected_launches:
        raise NcuCampaignError(
            f"{context} has {len(raw_launches)} launches; expected {expected_launches}"
        )
    launches = [
        _validate_launch(
            launch,
            target,
            metric_capabilities,
            f"{context}.launches[{index}]",
        )
        for index, launch in enumerate(raw_launches)
    ]
    indices = [launch["launch_index"] for launch in launches]
    if set(indices) != set(range(expected_launches)) or len(indices) != len(set(indices)):
        raise NcuCampaignError(
            f"{context} launch_index values must be unique and cover 0..{expected_launches - 1}"
        )
    launches.sort(key=lambda launch: int(launch["launch_index"]))
    native_identities = [
        (
            launch["native_identity"]["launch_id"],
            launch["native_identity"]["process_id"],
            launch["native_identity"]["device"],
            launch["native_identity"]["context"],
            launch["native_identity"]["stream"],
            launch["kernel_name"],
            tuple(launch["grid"]),
            tuple(launch["block"]),
        )
        for launch in launches
    ]
    if len(native_identities) != len(set(native_identities)):
        raise NcuCampaignError(f"{context} repeats a native launch identity")
    observed_groups = _validate_kernel_groups(
        raw.get("observed_kernel_groups"),
        launches,
        metric_capabilities,
        f"{context}.observed_kernel_groups",
    )
    observed_join_methods = sorted(
        {str(launch["details_join_method"]) for launch in launches}
    )
    if native_validation["details_join_methods"] != observed_join_methods:
        raise NcuCampaignError(
            f"{context}.native_validation.details_join_methods does not match launches"
        )
    return {
        "id": target_id,
        "execution_id": execution_id,
        "module": target["module"],
        "action_chunk": target["action_chunk"],
        "phase": target["phase"],
        "shape": dict(target["shape"]),
        "kernel": dict(target["kernel"]),
        "observed_kernel_groups": observed_groups,
        "expected_launches": expected_launches,
        "observed_launches": len(launches),
        "identity": identity,
        "selector_validation": selector_validation,
        "profiled_device_identity": profiled_device_identity,
        "capture_completion": capture_completion,
        "raw_report": raw_report,
        "native_validation": native_validation,
        "veloq": veloq,
        "target_capabilities": qualifications,
        "launches": launches,
        "measurement_summary": _summarize_target_metrics(
            launches, metric_capabilities
        ),
        "metric_family_summary": _summarize_rich_metric_families(launches),
    }


def _campaign_capability_rollup(
    targets: Sequence[Mapping[str, Any]],
    capabilities: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for capability_id, spec in capabilities.items():
        if spec["scope"] == "per-launch":
            records = [
                launch["metrics"][capability_id]
                for target in targets
                for launch in target["launches"]
            ]
            noun = "launches"
        else:
            records = [
                target["target_capabilities"][capability_id] for target in targets
            ]
            noun = "targets"
        statuses = [str(record["status"]) for record in records]
        result[capability_id] = {
            "scope": spec["scope"],
            "requirement": spec["requirement"],
            "status": _coverage_status(statuses),
            f"measured_{noun}": statuses.count("measured"),
            f"expected_{noun}": len(statuses),
        }
    return result


def build_ncu_campaign(
    contract: Mapping[str, Any],
    evidence_records: Sequence[Mapping[str, Any]],
    *,
    contract_sha256: str,
) -> dict[str, Any]:
    """Validate evidence and return a deterministic, fully verified campaign.

    The function deliberately has no pending/partial output.  Callers may keep
    partial target artifacts, but publication receives a campaign only after the
    complete contract set validates.
    """

    _sha256(contract_sha256, "contract_sha256")
    validated_contract = _validate_contract(contract)
    targets_by_id = {
        str(target["id"]): target for target in validated_contract["targets"]
    }
    records_by_id: dict[str, Mapping[str, Any]] = {}
    duplicates: list[str] = []
    extras: list[str] = []
    for index, raw in enumerate(evidence_records):
        record = _mapping(raw, f"evidence record {index}")
        target_id = record.get("target_id")
        if not isinstance(target_id, str):
            raise NcuCampaignError(f"evidence record {index}.target_id must be a string")
        if target_id not in targets_by_id:
            extras.append(target_id)
            continue
        if target_id in records_by_id:
            duplicates.append(target_id)
            continue
        records_by_id[target_id] = record
    if extras:
        raise NcuCampaignError(f"NCU campaign has extra targets: {sorted(extras)}")
    if duplicates:
        raise NcuCampaignError(f"NCU campaign has duplicate targets: {sorted(duplicates)}")
    missing = sorted(set(targets_by_id) - set(records_by_id))
    if missing:
        raise NcuCampaignError(f"NCU campaign is missing targets: {missing}")

    normalized_targets = [
        _validate_evidence(
            records_by_id[target_id],
            contract=validated_contract,
            contract_sha256=contract_sha256,
            target=targets_by_id[target_id],
        )
        for target_id in (str(target["id"]) for target in validated_contract["targets"])
    ]
    execution_ids = [str(target["execution_id"]) for target in normalized_targets]
    if len(execution_ids) != len(set(execution_ids)):
        raise NcuCampaignError("NCU target execution_id values must be unique")
    reference_identity = normalized_targets[0]["identity"]
    for target in normalized_targets[1:]:
        if target["identity"] != reference_identity:
            raise NcuCampaignError(
                f"NCU target {target['id']!r} identity does not match the campaign"
            )
    tool_versions = {
        str(target["raw_report"]["native_reopen"]["tool_version"])
        for target in normalized_targets
    }
    if len(tool_versions) != 1:
        raise NcuCampaignError("NCU targets use different native tool versions")
    selector_inventory_sha256_values = {
        str(target["selector_validation"]["inventory_sha256"])
        for target in normalized_targets
    }
    if len(selector_inventory_sha256_values) != 1:
        raise NcuCampaignError(
            "NCU targets do not share one selector inventory identity"
        )
    selector_inventory_sha256 = next(iter(selector_inventory_sha256_values))
    selector_profile_job_ids = {
        str(target["selector_validation"]["representative_job_id"])
        for target in normalized_targets
    }
    if len(selector_profile_job_ids) != 1:
        raise NcuCampaignError(
            "NCU targets do not share one representative selector job identity"
        )

    for target in normalized_targets:
        target.pop("identity")
    return {
        "schema_version": 1,
        "record_kind": CAMPAIGN_RECORD_KIND,
        "status": "verified",
        "study_id": validated_contract["study_id"],
        "golden_config_id": validated_contract["golden_config_id"],
        "contract_id": validated_contract["contract_id"],
        "contract_sha256": contract_sha256,
        "scope": validated_contract["scope"],
        "capture_policy": validated_contract["capture_policy"],
        "cache_policy": validated_contract["cache_policy"],
        "identity": reference_identity,
        "profiler_identity": {
            "tool": NCU_TOOL,
            "tool_version": next(iter(tool_versions)),
        },
        "authority": {
            "numeric_source": NATIVE_AUTHORITY,
            "veloq_authoritative": False,
            "raw_reopen_required": True,
            "serving_latency_eligible": False,
        },
        "expected_target_ids": [
            str(target["id"]) for target in validated_contract["targets"]
        ],
        "target_count": len(normalized_targets),
        "selector_inventory_sha256": selector_inventory_sha256,
        "targets": normalized_targets,
        "capability_rollup": _campaign_capability_rollup(
            normalized_targets, validated_contract["capabilities"]
        ),
    }


def _capture_file(
    capture_dir: Path,
    name: str,
    *,
    allow_empty: bool = False,
) -> Path:
    path = capture_dir / name
    if not path.is_file() or path.is_symlink():
        raise NcuCampaignError(f"capture artifact must be a regular file: {path}")
    if not allow_empty and path.stat().st_size <= 0:
        raise NcuCampaignError(f"capture artifact is empty: {path}")
    return path


def _parse_capture_manifest(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise NcuCampaignError(f"cannot read capture manifest {path}: {error}") from error
    for line_number, line in enumerate(lines, 1):
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise NcuCampaignError(
                f"capture manifest {path}:{line_number} is not key=value"
            )
        key, value = line.split("=", 1)
        if not key or key in result:
            raise NcuCampaignError(
                f"capture manifest {path}:{line_number} has an empty/duplicate key"
            )
        result[key] = value
    return result


def _manifest_value(
    manifest: Mapping[str, str],
    key: str,
    expected: str,
) -> None:
    observed = manifest.get(key)
    if observed != expected:
        raise NcuCampaignError(
            f"capture manifest {key}={observed!r}, expected {expected!r}"
        )


def _validate_capture_manifest(
    manifest: Mapping[str, str],
    contract: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    contract_sha256: str,
) -> None:
    capture = contract["capture_policy"]
    cache = contract["cache_policy"]
    expected = {
        "provenance_schema": "dreamzero.profile-comparability.v2",
        "target_id": str(target["id"]),
        "contract_sha256": contract_sha256,
        "golden_config_id": str(contract["golden_config_id"]),
        "module": str(target["module"]),
        "capture_mode": str(capture["capture_mode"]),
        "detail_level": str(capture["ncu_set"]),
        "graph_profiling": str(capture["graph_profiling"]),
        "replay_mode": str(capture["replay_mode"]),
        "launch_skip": str(capture["launch_skip"]),
        "clock_control": str(capture["clock_control"]),
        "check_exit_code": "no",
        "ncu_wrapper_native_rc": "0",
        "world_size": str(capture["world_size"]),
        "launcher_expected_world_size": str(capture["world_size"]),
        "warmup_action_chunks": str(capture["warmup_action_chunks"]),
        "profile_action_chunks": str(capture["captured_action_chunks"]),
        "capture_action_chunk": str(target["action_chunk"]),
        "outer_nvtx_range": f"action_chunk{target['action_chunk']}",
        "expected_shape_phase": str(target["shape"]["phase"]),
        "expected_shape_kv": str(target["shape"]["kv"]),
        "kernel_filter": str(target["kernel"]["filter"]),
        "launch_count": str(target["expected_launches"]),
        "cache_control": str(capture["cache_control"]),
        "cache_experiment": str(capture["cache_experiment"]).lower(),
        "prompt_cache": "true",
        "prompt_cache_max_entries": str(cache["max_entries"]),
        "expected_prompt_cache_misses": str(cache["pre_window_misses"]),
    }
    middle = "flow_matching" if target["module"] == "denoise" else "cache_update"
    expected["nvtx_include"] = (
        f"[action_chunk{target['action_chunk']}/{middle}/{target['phase']}"
    )
    for key, value in expected.items():
        _manifest_value(manifest, key, value)
    required_class = str(contract["identity_policy"]["required_gpu_model_class"])
    _manifest_value(manifest, "gpu_model_class", required_class)
    gpu_name = _nonempty_string(
        manifest.get("profiled_gpu_name"), "capture manifest profiled_gpu_name"
    )
    if re.search(
        rf"(?<![A-Za-z0-9]){re.escape(required_class)}(?![A-Za-z0-9])",
        gpu_name,
    ) is None:
        raise NcuCampaignError(
            f"capture manifest profiled_gpu_name={gpu_name!r} is not a {required_class}"
        )
    for key in (
        "profiled_gpu_uuid_sha256",
        "profiled_host_sha256",
        "selector_inventory_sha256",
        "selector_validation_sha256",
        "rank_device_0_sha256",
        "ncu_target_process_sha256",
        "ncu_target_shutdown_sha256",
    ):
        _sha256(manifest.get(key), f"capture manifest {key}")
    _manifest_value(
        manifest,
        "target_shutdown_policy",
        "exact-pidfd-TERM",
    )


def _read_metric_inventory(
    path: Path,
    context: str,
    *,
    allow_empty: bool,
) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError) as error:
        raise NcuCampaignError(f"cannot read {context} {path}: {error}") from error
    metrics = text.splitlines()
    if not allow_empty and not metrics:
        raise NcuCampaignError(f"{context} must not be empty")
    if any(not metric or metric != metric.strip() for metric in metrics):
        raise NcuCampaignError(
            f"{context} must contain one canonical nonempty metric name per line"
        )
    if len(metrics) != len(set(metrics)):
        raise NcuCampaignError(f"{context} contains duplicate metric names")
    return metrics


def _validate_capture_capabilities(
    capabilities_path: Path,
    *,
    requested_path: Path,
    resolved_path: Path,
    unsupported_path: Path,
    manifest: Mapping[str, str],
    contract: Mapping[str, Any],
    tool_version: str,
) -> dict[str, set[str]]:
    requested = _read_metric_inventory(
        requested_path,
        "requested NCU metric inventory",
        allow_empty=False,
    )
    resolved = _read_metric_inventory(
        resolved_path,
        "resolved NCU metric inventory",
        allow_empty=False,
    )
    unsupported = _read_metric_inventory(
        unsupported_path,
        "unsupported NCU metric inventory",
        allow_empty=True,
    )
    resolved_set = set(resolved)
    unsupported_set = set(unsupported)
    if resolved_set & unsupported_set:
        raise NcuCampaignError(
            "resolved and unsupported NCU metric inventories overlap"
        )
    if resolved_set | unsupported_set != set(requested):
        raise NcuCampaignError(
            "resolved and unsupported NCU metric inventories do not partition "
            "the requested inventory"
        )
    if resolved != [metric for metric in requested if metric in resolved_set]:
        raise NcuCampaignError(
            "resolved NCU metric inventory does not preserve requested order"
        )
    if unsupported != [metric for metric in requested if metric in unsupported_set]:
        raise NcuCampaignError(
            "unsupported NCU metric inventory does not preserve requested order"
        )
    if "gpu__time_duration.sum" not in resolved_set:
        raise NcuCampaignError(
            "resolved NCU metric inventory lacks gpu__time_duration.sum"
        )
    contract_metric_names = {
        str(spec["metric_name"])
        for spec in contract["capabilities"].values()
        if spec["scope"] == "per-launch"
    }
    untracked_contract_metrics = contract_metric_names - set(requested)
    if untracked_contract_metrics:
        raise NcuCampaignError(
            "requested NCU metric inventory does not classify contract metrics: "
            + ", ".join(sorted(untracked_contract_metrics))
        )

    payload = _load_json(capabilities_path, "NCU capability record")
    _exact_keys(
        payload,
        {
            "schema_version",
            "detail_level",
            "cache_control",
            "replay_mode",
            "clock_control",
            "check_exit_code",
            "source_capture",
            "ncu_version",
            "summary_metrics",
            "advertised_sets",
            "advertised_sections",
            "native_export_options",
            "missing_metric_policy",
        },
        "NCU capability record",
    )
    if payload.get("schema_version") != 1:
        raise NcuCampaignError("NCU capability record schema_version must be 1")
    capture = contract["capture_policy"]
    expected_values = {
        "detail_level": str(capture["ncu_set"]),
        "cache_control": str(capture["cache_control"]),
        "replay_mode": str(capture["replay_mode"]),
        "clock_control": str(capture["clock_control"]),
        "check_exit_code": "no",
        "ncu_version": tool_version,
        "missing_metric_policy": "absent, never numeric zero",
    }
    for key, expected in expected_values.items():
        if payload.get(key) != expected:
            raise NcuCampaignError(
                f"NCU capability record {key}={payload.get(key)!r}, expected {expected!r}"
            )
    for key in (
        "detail_level",
        "cache_control",
        "replay_mode",
        "clock_control",
        "check_exit_code",
    ):
        manifest_key = "detail_level" if key == "detail_level" else key
        if payload.get(key) != manifest.get(manifest_key):
            raise NcuCampaignError(
                f"NCU capability record {key} does not match capture manifest"
            )

    source_capture = _mapping(
        payload.get("source_capture"), "NCU capability record.source_capture"
    )
    _exact_keys(
        source_capture,
        {"status", "reason"},
        "NCU capability record.source_capture",
    )
    if source_capture.get("status") not in {
        "not_requested",
        "unavailable",
        "partial",
        "available",
    }:
        raise NcuCampaignError("NCU capability record source status is unsupported")
    _nonempty_string(
        source_capture.get("reason"), "NCU capability record.source_capture.reason"
    )
    if source_capture.get("status") != manifest.get("source_capture_status"):
        raise NcuCampaignError(
            "NCU capability record source status does not match capture manifest"
        )

    summary = _mapping(
        payload.get("summary_metrics"), "NCU capability record.summary_metrics"
    )
    _exact_keys(
        summary,
        {"resolved", "unsupported"},
        "NCU capability record.summary_metrics",
    )
    if summary.get("resolved") != resolved or summary.get("unsupported") != unsupported:
        raise NcuCampaignError(
            "NCU capability record metric inventory does not match bound inventory files"
        )
    for key in ("advertised_sets", "advertised_sections"):
        values = _sequence(payload.get(key), f"NCU capability record.{key}")
        if not all(isinstance(value, str) and value for value in values):
            raise NcuCampaignError(
                f"NCU capability record.{key} must contain nonempty strings"
            )
    if capture["ncu_set"] in {"full", "source"} and not any(
        re.search(r"(^|\s)full(\s|$)", value)
        for value in payload["advertised_sets"]
    ):
        raise NcuCampaignError(
            "NCU capability record does not prove that the full set was advertised"
        )
    if payload.get("native_export_options") not in (
        ["--print-metric-name", "name", "--print-units", "base"],
        ["--print-metric-name", "name", "--units", "base"],
    ):
        raise NcuCampaignError(
            "NCU capability record lacks canonical native export options"
        )
    return {
        "requested": set(requested),
        "resolved": resolved_set,
        "unsupported": unsupported_set,
    }


def _parse_dimensions_text(raw: str, context: str) -> list[int]:
    match = re.fullmatch(
        r"\s*[([]?\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*"
        r"([+-]?\d+)\s*[)\]]?\s*",
        raw,
    )
    if match is None:
        raise NcuCampaignError(f"{context} is not a three-dimensional launch shape")
    return [
        _integer(int(value), f"{context}[{index}]", minimum=1)
        for index, value in enumerate(match.groups())
    ]


def _details_file(capture_dir: Path) -> Path:
    candidates = [
        path
        for name in ("details.txt", "details.txt.gz")
        if (path := capture_dir / name).is_file() and not path.is_symlink()
    ]
    if len(candidates) != 1:
        raise NcuCampaignError(
            f"capture directory must contain exactly one details.txt(.gz): {capture_dir}"
        )
    if candidates[0].stat().st_size <= 0:
        raise NcuCampaignError(f"capture details export is empty: {candidates[0]}")
    return candidates[0]


def _structured_launch_key(launch: Mapping[str, Any]) -> str:
    return json.dumps(
        [str(launch[field]) for field in _NATIVE_LAUNCH_KEY_FIELDS],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _validate_structured_launch(
    raw: Any,
    context: str,
    *,
    details_names: set[str],
) -> dict[str, Any]:
    launch = _mapping(raw, context)
    missing = sorted(_NATIVE_LAUNCH_REQUIRED_KEYS - set(launch))
    extra = sorted(
        set(launch) - _NATIVE_LAUNCH_REQUIRED_KEYS - _NATIVE_LAUNCH_OPTIONAL_KEYS
    )
    if missing or extra:
        raise NcuCampaignError(
            f"{context} fields are invalid (missing={missing}, extra={extra})"
        )
    string_fields = (
        "launch_id",
        "process_id",
        "process_name",
        "host_name",
        "device",
        "context",
        "stream",
        "kernel",
        "grid",
        "block",
        "cc",
        "range",
    )
    strings: dict[str, str] = {}
    for field in string_fields:
        value = launch.get(field)
        if not isinstance(value, str):
            raise NcuCampaignError(f"{context}.{field} must preserve a native string")
        strings[field] = value
    _nonempty_string(strings["launch_id"], f"{context}.launch_id")
    _nonempty_string(strings["kernel"], f"{context}.kernel")
    key = _nonempty_string(launch.get("key"), f"{context}.key")
    if key != _structured_launch_key(strings):
        raise NcuCampaignError(f"{context}.key does not match its native launch identity")
    grid = _parse_dimensions_text(strings["grid"], f"{context}.grid")
    block = _parse_dimensions_text(strings["block"], f"{context}.block")
    stack = _sequence(launch.get("nvtx_stack"), f"{context}.nvtx_stack")
    if not all(isinstance(item, str) and item for item in stack):
        raise NcuCampaignError(f"{context}.nvtx_stack must contain nonempty strings")
    details_join = _mapping(launch.get("details_join"), f"{context}.details_join")
    _exact_keys(details_join, {"method", "source"}, f"{context}.details_join")
    method = details_join.get("method")
    if method not in SAFE_DETAILS_JOIN_METHODS:
        raise NcuCampaignError(f"{context}.details_join.method is not a safe join")
    details_source = _nonempty_string(
        details_join.get("source"), f"{context}.details_join.source"
    )
    if PurePosixPath(details_source.replace("\\", "/")).name not in details_names:
        raise NcuCampaignError(
            f"{context}.details_join.source does not identify this capture's details export"
        )
    launch_index = _integer(
        launch.get("launch_index"), f"{context}.launch_index", minimum=0
    )
    normalized: dict[str, Any] = {
        "key": key,
        **strings,
        "grid_dimensions": grid,
        "block_dimensions": block,
        "metrics": _validate_native_metrics(
            launch.get("metrics"), f"{context}.metrics"
        ),
        "nvtx_stack": list(stack),
        "launch_index": launch_index,
        "details_join_method": method,
    }
    optional_strings = ("native_nvtx_range", "phase", "shape_phase")
    for field in optional_strings:
        if field in launch:
            normalized[field] = _nonempty_string(
                launch.get(field), f"{context}.{field}"
            )
    for field in ("action_chunk", "expected_kv"):
        if field in launch:
            normalized[field] = _integer(
                launch.get(field), f"{context}.{field}", minimum=0
            )
    return normalized


def _load_structured_launches(
    path: Path,
    *,
    raw_path: Path,
    numeric_path: Path,
    details_path: Path,
) -> tuple[list[dict[str, Any]], str]:
    payload = _load_json(path, "native structured launch export")
    _exact_keys(
        payload,
        {
            "schema_version",
            "record_kind",
            "source_csv",
            "source_artifacts",
            "source_artifacts_sha256",
            "launch_key_fields",
            "launch_count",
            "launches",
        },
        "native structured launch export",
    )
    if (
        payload.get("schema_version") != 1
        or payload.get("record_kind") != "ncu_native_per_launch_metrics"
    ):
        raise NcuCampaignError("native structured launch export has unsupported schema")
    source_csv = _nonempty_string(
        payload.get("source_csv"), "native structured launch export.source_csv"
    )
    if PurePosixPath(source_csv.replace("\\", "/")).name != numeric_path.name:
        raise NcuCampaignError(
            "native structured launch export does not identify per_launch_metrics.csv"
        )
    source_artifacts = _mapping(
        payload.get("source_artifacts"),
        "native structured launch export.source_artifacts",
    )
    _exact_keys(
        source_artifacts,
        {"raw_report", "native_csv", "details"},
        "native structured launch export.source_artifacts",
    )
    expected_sources = {
        "raw_report": _artifact_identity(raw_path),
        "native_csv": _artifact_identity(numeric_path),
        "details": _details_content_identity(details_path),
    }
    for role, expected in expected_sources.items():
        source = _mapping(
            source_artifacts.get(role),
            f"native structured launch export.source_artifacts.{role}",
        )
        _exact_keys(
            source,
            {"filename", "sha256", "size_bytes"},
            f"native structured launch export.source_artifacts.{role}",
        )
        normalized = {
            "filename": _nonempty_string(
                source.get("filename"),
                f"native structured launch export.source_artifacts.{role}.filename",
            ),
            "sha256": _sha256(
                source.get("sha256"),
                f"native structured launch export.source_artifacts.{role}.sha256",
            ),
            "size_bytes": _integer(
                source.get("size_bytes"),
                f"native structured launch export.source_artifacts.{role}.size_bytes",
                minimum=1,
            ),
        }
        if normalized != expected:
            raise NcuCampaignError(
                f"native structured launch export source {role} does not match capture artifact"
            )
    expected_sources_sha = _canonical_sha256(expected_sources)
    sources_sha = _sha256(
        payload.get("source_artifacts_sha256"),
        "native structured launch export.source_artifacts_sha256",
    )
    if sources_sha != expected_sources_sha:
        raise NcuCampaignError(
            "native structured launch export source artifact digest does not match"
        )
    if payload.get("launch_key_fields") != list(_NATIVE_LAUNCH_KEY_FIELDS):
        raise NcuCampaignError(
            "native structured launch export launch_key_fields do not match schema"
        )
    raw_launches = _sequence(
        payload.get("launches"), "native structured launch export.launches"
    )
    launch_count = _integer(
        payload.get("launch_count"),
        "native structured launch export.launch_count",
        minimum=1,
    )
    if launch_count != len(raw_launches):
        raise NcuCampaignError(
            "native structured launch export launch_count does not match launches"
        )
    details_names = {details_path.name, details_path.name.removesuffix(".gz")}
    launches = [
        _validate_structured_launch(
            raw_launch,
            f"native structured launch export.launches[{index}]",
            details_names=details_names,
        )
        for index, raw_launch in enumerate(raw_launches)
    ]
    keys = [str(launch["key"]) for launch in launches]
    if len(keys) != len(set(keys)):
        raise NcuCampaignError("native structured launch export repeats a launch key")
    indices = [int(launch["launch_index"]) for launch in launches]
    if set(indices) != set(range(launch_count)) or len(indices) != len(set(indices)):
        raise NcuCampaignError(
            "native structured launch indices must uniquely cover 0..launch_count-1"
        )
    launches.sort(key=lambda launch: int(launch["launch_index"]))
    return launches, sources_sha


def _contract_metrics_from_native(
    native_metrics: Mapping[str, Mapping[str, Any]],
    capabilities: Mapping[str, Mapping[str, Any]],
    *,
    resolved_metric_names: set[str],
    unsupported_metric_names: set[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for capability_id, spec in capabilities.items():
        metric_name = str(spec["metric_name"])
        metric = native_metrics.get(metric_name)
        if metric is None:
            if metric_name in unsupported_metric_names:
                reason_code = "unsupported-by-installed-ncu"
            elif metric_name in resolved_metric_names:
                reason_code = "supported-but-not-emitted-by-native-export"
            else:  # The validated inventory must partition every contract metric.
                raise NcuCampaignError(
                    f"contract metric {metric_name!r} has no capability classification"
                )
            result[capability_id] = {
                "status": "unavailable",
                "reason_code": reason_code,
            }
        elif "value" not in metric:
            result[capability_id] = {
                "status": "unavailable",
                "reason_code": (
                    "ambiguous-native-export-value"
                    if metric.get("ambiguous") is True
                    else "native-export-reported-unavailable"
                ),
            }
        else:
            result[capability_id] = {
                "status": "measured",
                "metric_name": spec["metric_name"],
                "unit": metric["unit"],
                "value": metric["value"],
            }
    return result


def _optional_target_capability(
    capture_dir: Path,
    capability_id: str,
    *,
    unavailable_reason: str,
    absent_status: str = "not-requested",
) -> dict[str, Any]:
    path = capture_dir / f"{capability_id}.json"
    if path.exists():
        raise NcuCampaignError(
            f"unbound optional capability artifact is not promotable: {path}; "
            "capability evidence must be derived from and bound to the validated "
            "native report/export identity"
        )
    return {"status": absent_status, "reason_code": unavailable_reason}


def _capture_veloq_status(capture_dir: Path, raw_report: Path) -> dict[str, Any]:
    path = capture_dir / "veloq_status.json"
    if not path.exists():
        return {
            "status": "not-run",
            "tool_version": None,
            "reason_code": "veloq-evidence-not-present",
        }
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise NcuCampaignError(f"invalid optional VeloQ status artifact: {path}")
    payload = _load_json(path, "VeloQ compatibility status")
    _exact_keys(
        payload,
        {"schema_version", "status", "tool_version", "reason_code"},
        str(path),
    )
    if payload.get("schema_version") != 1:
        raise NcuCampaignError(f"{path} has unsupported schema_version")
    status = _validate_veloq(
        {
            "status": payload.get("status"),
            "tool_version": payload.get("tool_version"),
            "reason_code": payload.get("reason_code"),
        },
        str(path),
    )
    summary = capture_dir / "veloq_summary.json"
    if status["status"] == "compatible":
        if status["tool_version"] is None:
            raise NcuCampaignError(
                "compatible VeloQ status requires an explicit tool version"
            )
        if not summary.is_file() or summary.is_symlink() or summary.stat().st_size <= 0:
            raise NcuCampaignError(
                "compatible VeloQ status requires a nonempty veloq_summary.json"
            )
        payload = _load_json(summary, "VeloQ NCU summary")
        if payload.get("schema") != "v1":
            raise NcuCampaignError("compatible VeloQ summary has an unsupported schema")
        source = _mapping(payload.get("source"), "VeloQ NCU summary.source")
        if source.get("kind") != "ncu" or not isinstance(source.get("version"), str):
            raise NcuCampaignError("compatible VeloQ summary has an invalid NCU source")
        if payload.get("command") != "ncu.summary" or "error" in payload:
            raise NcuCampaignError("compatible VeloQ summary is not a successful ncu.summary")
        trace = _mapping(payload.get("trace"), "VeloQ NCU summary.trace")
        if trace.get("kind") != "ncu":
            raise NcuCampaignError("compatible VeloQ summary has an invalid trace kind")
        trace_path = _nonempty_string(
            trace.get("path"), "VeloQ NCU summary.trace.path"
        )
        if Path(trace_path).name != raw_report.name:
            raise NcuCampaignError("compatible VeloQ summary refers to a different report")
        _mapping(payload.get("data"), "VeloQ NCU summary.data")
    elif summary.exists():
        raise NcuCampaignError(
            "non-compatible VeloQ status cannot retain a promoted veloq_summary.json"
        )
    return status


def _workspace_locator(raw_path: Path, raw_sha: str, workspace_root: Path) -> dict[str, str]:
    try:
        relative = raw_path.resolve().relative_to(workspace_root.resolve())
    except ValueError:
        return {"kind": "content-addressed", "value": f"sha256:{raw_sha}"}
    return {"kind": "workspace-relative", "value": relative.as_posix()}


def _capture_raw_locator(
    declared_value: Any,
    *,
    raw_path: Path,
    raw_sha: str,
    workspace_root: Path,
) -> tuple[dict[str, str], str]:
    """Normalize retrieval while preserving the exact capture-side locator."""

    declared = _validate_declared_locator(
        declared_value, raw_sha, "raw_report.json.storage_locator"
    )
    if declared.startswith("artifact-relative:"):
        value = declared.removeprefix("artifact-relative:")
        relative = PurePosixPath(value)
        if (
            not value
            or "\\" in value
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != value
            or relative.name != raw_path.name
        ):
            raise NcuCampaignError(
                "raw_report.json.storage_locator artifact-relative value does not "
                "identify the closed raw report"
            )
        return _workspace_locator(raw_path, raw_sha, workspace_root), declared
    if declared.startswith("workspace-relative:"):
        value = declared.removeprefix("workspace-relative:")
        locator = _validate_portable_locator(
            {"kind": "workspace-relative", "value": value},
            raw_sha,
            "raw_report.json.storage_locator",
        )
        observed = _workspace_locator(raw_path, raw_sha, workspace_root)
        if locator != observed:
            raise NcuCampaignError(
                "raw_report.json.storage_locator workspace-relative value does not "
                "identify the closed raw report"
            )
        return locator, declared
    content_address = declared.removeprefix("content-addressed:")
    if content_address == f"sha256:{raw_sha}":
        return {"kind": "content-addressed", "value": content_address}, declared
    return {"kind": "external", "value": declared}, declared


def _discover_workspace_root(contract_path: Path) -> Path:
    for candidate in contract_path.resolve().parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def _validate_capture_binding_record(
    raw: Any,
    expected: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    record = _mapping(raw, context)
    _exact_keys(record, set(expected), context)
    filename = _nonempty_string(record.get("filename"), f"{context}.filename")
    if PurePosixPath(filename).name != filename or "\\" in filename:
        raise NcuCampaignError(f"{context}.filename must be a basename")
    normalized: dict[str, Any] = {
        "filename": filename,
        "sha256": _sha256(record.get("sha256"), f"{context}.sha256"),
        "size_bytes": _integer(
            record.get("size_bytes"),
            f"{context}.size_bytes",
            minimum=0 if expected.get("size_bytes") == 0 else 1,
        ),
    }
    for field, expected_value in expected.items():
        if field in normalized:
            continue
        value = record.get(field)
        if field.endswith("sha256"):
            value = _sha256(value, f"{context}.{field}")
        elif field.endswith("size_bytes"):
            value = _integer(value, f"{context}.{field}", minimum=1)
        else:
            value = _nonempty_string(value, f"{context}.{field}")
        normalized[field] = value
        if value != expected_value:
            raise NcuCampaignError(f"{context}.{field} does not match capture artifact")
    if normalized != dict(expected):
        raise NcuCampaignError(f"{context} does not match capture artifact")
    return normalized


def _validate_source_export(
    raw_metadata: Mapping[str, Any],
    *,
    run_dir: Path,
    detail_level: str,
) -> tuple[str, str, int, Path | None]:
    export = _mapping(raw_metadata.get("source_export"), "raw_report.json.source_export")
    _exact_keys(
        export,
        {"status", "reason", "record_count", "artifact"},
        "raw_report.json.source_export",
    )
    status = export.get("status")
    if status not in {"available", "unavailable", "not_requested"}:
        raise NcuCampaignError("raw_report.json source_export.status is unsupported")
    reason = _nonempty_string(export.get("reason"), "raw_report.json.source_export.reason")
    count = _integer(
        export.get("record_count"),
        "raw_report.json.source_export.record_count",
        minimum=0,
    )
    artifact = export.get("artifact")
    if detail_level != "source":
        if status != "not_requested" or count != 0 or artifact is not None:
            raise NcuCampaignError(
                "non-source NCU capture cannot claim a source correlation export"
            )
        return status, reason, count, None
    if status == "not_requested" or artifact is None:
        raise NcuCampaignError(
            "source-mode NCU capture must retain and qualify its native source CSV"
        )
    identity = _mapping(artifact, "raw_report.json.source_export.artifact")
    _exact_keys(
        identity,
        {"filename", "sha256", "size_bytes"},
        "raw_report.json.source_export.artifact",
    )
    filename = _nonempty_string(
        identity.get("filename"), "raw_report.json.source_export.artifact.filename"
    )
    if PurePosixPath(filename).name != filename or "\\" in filename:
        raise NcuCampaignError("source correlation artifact filename must be a basename")
    path = _capture_file(run_dir, filename, allow_empty=True)
    if dict(identity) != _artifact_identity(path):
        raise NcuCampaignError(
            "raw_report.json source correlation identity does not match source CSV"
        )
    try:
        observed_count = len(parse_source_correlation_csv(path))
    except ValueError:
        observed_count = 0
        if status == "available":
            raise NcuCampaignError(
                "available source correlation export is empty or unparseable"
            )
    if count != observed_count:
        raise NcuCampaignError(
            "raw_report.json source correlation row count does not match source CSV"
        )
    if (status == "available") != (count > 0):
        raise NcuCampaignError(
            "source correlation is measured only with validated address-to-source/line rows"
        )
    return status, reason, count, path


def _validate_capture_artifact_binding(
    raw_metadata: Mapping[str, Any],
    *,
    raw_path: Path,
    numeric_path: Path,
    details_path: Path,
    structured_path: Path,
    aggregate_path: Path,
    capabilities_path: Path,
    requested_metrics_path: Path,
    resolved_metrics_path: Path,
    unsupported_metrics_path: Path,
    rank_device_path: Path,
    target_process_path: Path,
    target_shutdown_path: Path,
    source_export_path: Path | None,
    source_artifacts_sha256: str,
) -> None:
    binding = _mapping(
        raw_metadata.get("artifact_binding"), "raw_report.json.artifact_binding"
    )
    _exact_keys(
        binding,
        {
            "hash_algorithm",
            "raw_report",
            "authoritative_exports",
            "non_authoritative_exports",
            "capture_policy_artifacts",
            "capability_exports",
        },
        "raw_report.json.artifact_binding",
    )
    if binding.get("hash_algorithm") != "sha256":
        raise NcuCampaignError("raw_report.json artifact binding must use SHA-256")
    raw_identity = _artifact_identity(raw_path)
    numeric_identity = {
        **_artifact_identity(numeric_path),
        "authority": "native-numeric-export",
    }
    details_content = _details_content_identity(details_path)
    details_identity = {
        **_artifact_identity(details_path),
        "authority": "native-details-nvtx-export",
        "content_encoding": "gzip" if details_path.suffix == ".gz" else "identity",
        "uncompressed_filename": details_content["filename"],
        "uncompressed_sha256": details_content["sha256"],
        "uncompressed_size_bytes": details_content["size_bytes"],
    }
    structured_identity = {
        **_artifact_identity(structured_path),
        "authority": "canonical-derived-per-launch-export",
        "source_artifacts_sha256": source_artifacts_sha256,
    }
    aggregate_identity = {
        **_artifact_identity(aggregate_path),
        "authority": "non-authoritative-derived-summary",
        "source_artifacts_sha256": source_artifacts_sha256,
    }
    _validate_capture_binding_record(
        binding.get("raw_report"), raw_identity, "raw_report.json.artifact_binding.raw_report"
    )
    authoritative = _mapping(
        binding.get("authoritative_exports"),
        "raw_report.json.artifact_binding.authoritative_exports",
    )
    _exact_keys(
        authoritative,
        {"numeric_export", "details_export", "structured_launch_export"},
        "raw_report.json.artifact_binding.authoritative_exports",
    )
    for role, expected in (
        ("numeric_export", numeric_identity),
        ("details_export", details_identity),
        ("structured_launch_export", structured_identity),
    ):
        _validate_capture_binding_record(
            authoritative.get(role),
            expected,
            f"raw_report.json.artifact_binding.authoritative_exports.{role}",
        )
    non_authoritative = _mapping(
        binding.get("non_authoritative_exports"),
        "raw_report.json.artifact_binding.non_authoritative_exports",
    )
    _exact_keys(
        non_authoritative,
        {"aggregate_metrics"},
        "raw_report.json.artifact_binding.non_authoritative_exports",
    )
    _validate_capture_binding_record(
        non_authoritative.get("aggregate_metrics"),
        aggregate_identity,
        "raw_report.json.artifact_binding.non_authoritative_exports.aggregate_metrics",
    )
    capture_policy_artifacts = _mapping(
        binding.get("capture_policy_artifacts"),
        "raw_report.json.artifact_binding.capture_policy_artifacts",
    )
    policy_artifact_specs = {
        "ncu_capabilities": (
            capabilities_path,
            "capture-policy-capability-record",
        ),
        "requested_summary_metrics": (
            requested_metrics_path,
            "capture-policy-requested-metric-inventory",
        ),
        "resolved_summary_metrics": (
            resolved_metrics_path,
            "capture-policy-resolved-metric-inventory",
        ),
        "unsupported_summary_metrics": (
            unsupported_metrics_path,
            "capture-policy-unsupported-metric-inventory",
        ),
        "rank_device_identity": (
            rank_device_path,
            "capture-policy-rank-device-identity",
        ),
        "target_process_identity": (
            target_process_path,
            "capture-policy-exact-target-process-identity",
        ),
        "target_process_shutdown": (
            target_shutdown_path,
            "capture-policy-exact-target-shutdown-record",
        ),
    }
    _exact_keys(
        capture_policy_artifacts,
        set(policy_artifact_specs),
        "raw_report.json.artifact_binding.capture_policy_artifacts",
    )
    for role, (path, authority) in policy_artifact_specs.items():
        _validate_capture_binding_record(
            capture_policy_artifacts.get(role),
            {**_artifact_identity(path), "authority": authority},
            f"raw_report.json.artifact_binding.capture_policy_artifacts.{role}",
        )
    capability_exports = _mapping(
        binding.get("capability_exports"),
        "raw_report.json.artifact_binding.capability_exports",
    )
    expected_capability_roles = (
        {"source_correlation_csv"} if source_export_path is not None else set()
    )
    _exact_keys(
        capability_exports,
        expected_capability_roles,
        "raw_report.json.artifact_binding.capability_exports",
    )
    if source_export_path is not None:
        _validate_capture_binding_record(
            capability_exports.get("source_correlation_csv"),
            {
                **_artifact_identity(source_export_path),
                "authority": "native-source-correlation-export",
            },
            "raw_report.json.artifact_binding.capability_exports.source_correlation_csv",
        )

    aggregate = _load_json(aggregate_path, "native aggregate metrics export")
    if (
        aggregate.get("schema_version") != 1
        or aggregate.get("record_kind") != "ncu_native_aggregate_metrics"
        or aggregate.get("authority") != "non-authoritative-derived-summary"
    ):
        raise NcuCampaignError(
            "aggregate_metrics.json must remain an explicitly non-authoritative derived summary"
        )
    if aggregate.get("source_artifacts_sha256") != source_artifacts_sha256:
        raise NcuCampaignError(
            "aggregate_metrics.json source artifact digest does not match launches"
        )
    expected_sources = {
        "raw_report": raw_identity,
        "native_csv": _artifact_identity(numeric_path),
        "details": details_content,
    }
    if aggregate.get("source_artifacts") != expected_sources:
        raise NcuCampaignError(
            "aggregate_metrics.json source artifacts do not match capture files"
        )


def build_target_evidence_from_capture(
    contract_path: Path,
    target_id: str,
    capture_dir: Path,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Build and validate one target-evidence record from ``profile_ncu`` output."""

    contract_file = contract_path.resolve()
    contract = _validate_contract(_load_json(contract_file, "NCU target contract"))
    contract_sha = _sha256_file(contract_file)
    targets = {str(target["id"]): target for target in contract["targets"]}
    if target_id not in targets:
        raise NcuCampaignError(f"unknown NCU target_id {target_id!r}")
    target = targets[target_id]
    run_dir = capture_dir.resolve()
    if not run_dir.is_dir():
        raise NcuCampaignError(f"capture directory does not exist: {capture_dir}")

    manifest_path = _capture_file(run_dir, "capture_manifest.env")
    manifest = _parse_capture_manifest(manifest_path)
    _validate_capture_manifest(
        manifest,
        contract,
        target,
        contract_sha256=contract_sha,
    )
    selector_validation_path = _capture_file(
        run_dir, "selector_validation.json"
    )
    selector_validation = _validate_selector_validation(
        _load_json(selector_validation_path, "selector inventory validation"),
        contract=contract,
        contract_sha256=contract_sha,
        target=target,
        context="capture selector inventory validation",
    )
    if manifest.get("selector_inventory_sha256") != selector_validation[
        "inventory_sha256"
    ]:
        raise NcuCampaignError(
            "capture manifest selector inventory SHA-256 does not match validation"
        )
    if manifest.get("selector_validation_sha256") != _sha256_file(
        selector_validation_path
    ):
        raise NcuCampaignError(
            "capture manifest selector validation SHA-256 does not match the file"
        )

    identity = {
        "golden_config_id": contract["golden_config_id"],
        **{
            field: manifest.get(field)
            for field in _IDENTITY_SHA_FIELDS
        },
        "dreamzero_git_commit": (
            None
            if manifest.get("dreamzero_git_commit") in {None, "", "unavailable"}
            else manifest["dreamzero_git_commit"]
        ),
    }
    _validate_identity(identity, contract, "capture identity")
    profiled_device_identity = _validate_profiled_device_identity(
        {
            "model_class": manifest.get("gpu_model_class"),
            "gpu_name": manifest.get("profiled_gpu_name"),
            "gpu_uuid_sha256": manifest.get("profiled_gpu_uuid_sha256"),
            "host_sha256": manifest.get("profiled_host_sha256"),
        },
        contract,
        "capture profiled device identity",
    )
    rank_device_path = _capture_file(run_dir, "rank_device_0.json")
    rank_device = _validate_rank_device_identity(
        rank_device_path,
        manifest=manifest,
        profiled_device_identity=profiled_device_identity,
    )
    target_process_path = _capture_file(run_dir, "ncu_target_process.json")
    target_shutdown_path = _capture_file(run_dir, "ncu_target_shutdown.json")
    _validate_target_process_provenance(
        target_process_path,
        target_shutdown_path,
        rank_device_path=rank_device_path,
        rank_device=rank_device,
        manifest=manifest,
    )

    numeric_path = _capture_file(run_dir, "per_launch_metrics.csv")
    details_path = _details_file(run_dir)
    structured_path = _capture_file(run_dir, "launch_metrics.json")
    aggregate_path = _capture_file(run_dir, "aggregate_metrics.json")
    capabilities_path = _capture_file(run_dir, "ncu_capabilities.json")
    requested_metrics_path = _capture_file(
        run_dir, "requested_summary_metrics.txt"
    )
    resolved_metrics_path = _capture_file(run_dir, "resolved_summary_metrics.txt")
    unsupported_metrics_path = _capture_file(
        run_dir,
        "unsupported_summary_metrics.txt",
        allow_empty=True,
    )
    version_path = _capture_file(run_dir, "ncu_version.txt")
    raw_metadata_path = _capture_file(run_dir, "raw_report.json")
    raw_metadata = _load_json(raw_metadata_path, "raw report identity")
    if raw_metadata.get("schema_version") != 1:
        raise NcuCampaignError("raw_report.json has unsupported schema_version")
    filename = _nonempty_string(raw_metadata.get("filename"), "raw_report.json.filename")
    if PurePosixPath(filename).name != filename or "\\" in filename:
        raise NcuCampaignError("raw_report.json.filename must be a basename")
    raw_path = _capture_file(run_dir, filename)
    raw_sha = _sha256_file(raw_path)
    if raw_metadata.get("sha256") != raw_sha:
        raise NcuCampaignError("raw_report.json SHA-256 does not match the raw report")
    if raw_metadata.get("size_bytes") != raw_path.stat().st_size:
        raise NcuCampaignError("raw_report.json size does not match the raw report")
    reopen = _mapping(raw_metadata.get("native_reopen"), "raw_report.json.native_reopen")
    if reopen.get("status") != "verified":
        raise NcuCampaignError("raw_report.json does not prove a native reopen")
    normalized_capture = _mapping(
        raw_metadata.get("normalized_capture_configuration"),
        "raw_report.json.normalized_capture_configuration",
    )
    if dict(normalized_capture) != manifest:
        raise NcuCampaignError(
            "raw_report.json capture configuration does not match capture_manifest.env"
        )
    tool_version = version_path.read_text(encoding="utf-8", errors="strict").strip()
    _nonempty_string(tool_version, "ncu_version.txt")
    if raw_metadata.get("ncu_version") != tool_version:
        raise NcuCampaignError("raw_report.json NCU version does not match ncu_version.txt")
    completion_marker_path = _capture_file(run_dir, "capture_complete.json")
    capture_completion = _validate_capture_completion(
        {
            "artifact": _artifact_identity(completion_marker_path),
            "record": _load_json(
                completion_marker_path,
                "NCU capture completion marker",
            ),
        },
        target=target,
        contract_sha256=contract_sha,
        raw_metadata_identity=_artifact_identity(raw_metadata_path),
        native_report_identity=_artifact_identity(raw_path),
        context="capture_complete.json",
    )
    metric_inventory = _validate_capture_capabilities(
        capabilities_path,
        requested_path=requested_metrics_path,
        resolved_path=resolved_metrics_path,
        unsupported_path=unsupported_metrics_path,
        manifest=manifest,
        contract=contract,
        tool_version=tool_version,
    )
    source_status, source_reason, source_rows, source_export_path = (
        _validate_source_export(
            raw_metadata,
            run_dir=run_dir,
            detail_level=str(contract["capture_policy"]["ncu_set"]),
        )
    )

    metric_capabilities = {
        capability_id: spec
        for capability_id, spec in contract["capabilities"].items()
        if spec["scope"] == "per-launch"
    }
    artifact_paths = (
        raw_path,
        numeric_path,
        details_path,
        structured_path,
        aggregate_path,
        capabilities_path,
        requested_metrics_path,
        resolved_metrics_path,
        unsupported_metrics_path,
        raw_metadata_path,
        completion_marker_path,
        selector_validation_path,
        rank_device_path,
        target_process_path,
        target_shutdown_path,
    ) + ((source_export_path,) if source_export_path is not None else ())
    artifact_hashes_before = {
        path: (_sha256_file(path), path.stat().st_size) for path in artifact_paths
    }
    structured_launches, source_artifacts_sha = _load_structured_launches(
        structured_path,
        raw_path=raw_path,
        numeric_path=numeric_path,
        details_path=details_path,
    )
    _validate_capture_artifact_binding(
        raw_metadata,
        raw_path=raw_path,
        numeric_path=numeric_path,
        details_path=details_path,
        structured_path=structured_path,
        aggregate_path=aggregate_path,
        capabilities_path=capabilities_path,
        requested_metrics_path=requested_metrics_path,
        resolved_metrics_path=resolved_metrics_path,
        unsupported_metrics_path=unsupported_metrics_path,
        rank_device_path=rank_device_path,
        target_process_path=target_process_path,
        target_shutdown_path=target_shutdown_path,
        source_export_path=source_export_path,
        source_artifacts_sha256=source_artifacts_sha,
    )
    artifact_hashes_after = {
        path: (_sha256_file(path), path.stat().st_size) for path in artifact_paths
    }
    if artifact_hashes_after != artifact_hashes_before:
        raise NcuCampaignError(
            "native capture artifacts changed while structured evidence was consumed"
        )
    if raw_sha != artifact_hashes_after[raw_path][0]:
        raise NcuCampaignError("raw report changed while capture evidence was consumed")
    if capture_completion["artifact"] != _artifact_identity(completion_marker_path):
        raise NcuCampaignError(
            "capture completion marker changed while capture evidence was consumed"
        )

    launches = []
    for structured in structured_launches:
        for field, expected in (
            ("action_chunk", target["action_chunk"]),
            ("phase", target["phase"]),
            ("shape_phase", target["shape"]["phase"]),
            ("expected_kv", target["shape"]["kv"]),
        ):
            if field in structured and structured[field] != expected:
                raise NcuCampaignError(
                    f"native structured launch {structured['launch_index']} {field} "
                    "does not match the target"
                )
        native_identity = {
            "launch_id": structured["launch_id"],
            "process_id": structured["process_id"] or None,
            "process_name": structured["process_name"] or None,
            "host_name": structured["host_name"] or None,
            "device": structured["device"] or None,
            "context": structured["context"] or None,
            "stream": structured["stream"] or None,
            "compute_capability": structured["cc"] or None,
        }
        launches.append(
            {
                "launch_index": structured["launch_index"],
                "kernel_name": structured["kernel"],
                "grid": structured["grid_dimensions"],
                "block": structured["block_dimensions"],
                "action_chunk": target["action_chunk"],
                "phase": target["phase"],
                "shape": dict(target["shape"]),
                "nvtx_stack": structured["nvtx_stack"],
                "metrics": _contract_metrics_from_native(
                    structured["metrics"],
                    metric_capabilities,
                    resolved_metric_names=metric_inventory["resolved"],
                    unsupported_metric_names=metric_inventory["unsupported"],
                ),
                "native_identity": native_identity,
                "native_metrics": structured["metrics"],
                "details_join_method": structured["details_join_method"],
            }
        )
    observed_kernel_groups = _kernel_groups(launches, metric_capabilities)

    server = _capture_file(run_dir, "server.log").read_text(
        encoding="utf-8", errors="strict"
    )
    marker_counts = {
        "prompt_cache_enabled_markers": server.count("[prompt-cache] enabled"),
        "pre_window_misses": server.count("[prompt-cache] miss encoded"),
        "prompt_cache_disabled_markers": server.count("[prompt-cache] disabled"),
    }
    for key, observed in marker_counts.items():
        if observed != contract["cache_policy"][key]:
            raise NcuCampaignError(
                f"capture cache marker {key}={observed}, expected {contract['cache_policy'][key]}"
            )

    source_export = _mapping(raw_metadata.get("source_export"), "raw_report.json.source_export")
    source_status = source_export.get("status")
    if source_status not in {"available", "unavailable", "not_requested"}:
        raise NcuCampaignError("raw_report.json source_export.status is unsupported")
    target_capabilities: dict[str, dict[str, Any]] = {}
    for capability_id, spec in contract["capabilities"].items():
        if spec["scope"] != "target":
            continue
        # Reject ad-hoc sidecar claims before deriving any target capability
        # from the already validated native structured export.
        _optional_target_capability(
            run_dir,
            capability_id,
            unavailable_reason=f"{capability_id}-evidence-not-present",
        )
        if capability_id == "warp_stalls":
            stall_record_count = sum(
                1
                for launch in launches
                for metric in launch["native_metrics"].values()
                if _promoted_metric_family(str(metric["family"])) == "stalls"
                and "value" in metric
            )
            if stall_record_count:
                target_capabilities[capability_id] = {
                    "status": "measured",
                    "evidence_sha256": artifact_hashes_after[structured_path][0],
                    "record_count": stall_record_count,
                }
            else:
                target_capabilities[capability_id] = {
                    "status": "unavailable",
                    "reason_code": (
                        "native-export-contained-no-numeric-explicit-stall-counter"
                    ),
                }
        elif capability_id == "source_correlation":
            if source_status == "available":
                assert source_export_path is not None and source_rows > 0
                target_capabilities[capability_id] = {
                    "status": "measured",
                    "evidence_sha256": artifact_hashes_after[source_export_path][0],
                    "record_count": source_rows,
                }
            else:
                target_capabilities[capability_id] = {
                    "status": (
                        "not-requested"
                        if source_status == "not_requested"
                        else "unavailable"
                    ),
                    "reason_code": (
                        "source-detail-not-requested"
                        if source_status == "not_requested"
                        else "native-source-correlation-unavailable"
                    ),
                }
        else:
            target_capabilities[capability_id] = {
                "status": "not-requested",
                "reason_code": f"{capability_id}-evidence-not-present",
            }

    root = workspace_root or _discover_workspace_root(contract_file)
    locator, declared_locator = _capture_raw_locator(
        raw_metadata.get("storage_locator"),
        raw_path=raw_path,
        raw_sha=raw_sha,
        workspace_root=root,
    )
    payload = {
        "schema_version": 1,
        "record_kind": EVIDENCE_RECORD_KIND,
        "contract_id": contract["contract_id"],
        "contract_sha256": contract_sha,
        "target_id": target_id,
        "execution_id": f"capture-{raw_sha[:24]}",
        "selector_validation": selector_validation,
        "profiled_device_identity": profiled_device_identity,
        "observed_kernel_groups": observed_kernel_groups,
        "identity": identity,
        "capture_policy": dict(contract["capture_policy"]),
        "cache_policy": dict(contract["cache_policy"]),
        "capture_completion": capture_completion,
        "raw_report": {
            "locator": locator,
            "declared_locator": declared_locator,
            "sha256": raw_sha,
            "size_bytes": raw_path.stat().st_size,
            "native_reopen": {
                "status": "pass",
                "tool": NCU_TOOL,
                "tool_version": tool_version,
                "raw_sha256_after_reopen": raw_sha,
                "numeric_export_sha256": _sha256_file(numeric_path),
                "numeric_export_size_bytes": numeric_path.stat().st_size,
                "details_export_sha256": _sha256_file(details_path),
                "details_export_size_bytes": details_path.stat().st_size,
                "structured_launch_export_sha256": _sha256_file(structured_path),
                "structured_launch_export_size_bytes": structured_path.stat().st_size,
                "capture_binding_manifest_sha256": _sha256_file(raw_metadata_path),
                "capture_binding_manifest_size_bytes": raw_metadata_path.stat().st_size,
                "aggregate_export_sha256": _sha256_file(aggregate_path),
                "aggregate_export_size_bytes": aggregate_path.stat().st_size,
                "source_correlation_export_sha256": (
                    _sha256_file(source_export_path)
                    if source_export_path is not None
                    else None
                ),
                "source_correlation_export_size_bytes": (
                    source_export_path.stat().st_size
                    if source_export_path is not None
                    else None
                ),
                "source_correlation_rows": source_rows,
            },
        },
        "native_validation": {
            "status": "pass",
            "numeric_authority": NATIVE_AUTHORITY,
            "details_launches": len(structured_launches),
            "numeric_export_launches": len(structured_launches),
            "structured_launches": len(structured_launches),
            "details_join_methods": sorted(
                {str(launch["details_join_method"]) for launch in launches}
            ),
            "artifact_digest_binding": {
                "raw_report_sha256": raw_sha,
                "numeric_export_sha256": _sha256_file(numeric_path),
                "details_export_sha256": _sha256_file(details_path),
                "structured_launch_export_sha256": _sha256_file(structured_path),
                "capture_binding_manifest_sha256": _sha256_file(raw_metadata_path),
                "aggregate_export_sha256": _sha256_file(aggregate_path),
                "source_correlation_export_sha256": (
                    _sha256_file(source_export_path)
                    if source_export_path is not None
                    else None
                ),
            },
        },
        "veloq": _capture_veloq_status(run_dir, raw_path),
        "target_capabilities": target_capabilities,
        "launches": launches,
    }
    _validate_evidence(
        payload,
        contract=contract,
        contract_sha256=contract_sha,
        target=target,
    )
    return payload


def collect_ncu_campaign(
    contract_path: Path,
    evidence_paths: Sequence[Path],
) -> dict[str, Any]:
    """Load a contract and target files, then build the verified campaign."""

    contract_file = contract_path.resolve()
    contract = _load_json(contract_file, "NCU target contract")
    evidence = [
        _load_json(path.resolve(), f"NCU target evidence {index}")
        for index, path in enumerate(evidence_paths)
    ]
    return build_ncu_campaign(
        contract,
        evidence,
        contract_sha256=_sha256_file(contract_file),
    )


def write_campaign(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write stable, sorted campaign JSON."""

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


def _validate_selector_launch_inventory(
    inventory_path: Path,
    *,
    contract: Mapping[str, Any],
    contract_sha256: str,
    requested_target: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate exact per-launch NVTX membership for every contract target."""

    payload = _load_json(inventory_path, "exact selector launch inventory")
    context = "exact selector launch inventory"
    _exact_keys(
        payload,
        {
            "schema_version",
            "record_kind",
            "contract_id",
            "contract_sha256",
            "representative_job_id",
            "trace",
            "device_binding",
            "veloq",
            "attribution_policy",
            "targets",
        },
        context,
    )
    if (
        payload.get("schema_version") != 1
        or payload.get("record_kind") != SELECTOR_LAUNCH_INVENTORY_RECORD_KIND
    ):
        raise NcuCampaignError(f"{context} has an unsupported schema/record kind")
    if (
        payload.get("contract_id") != contract["contract_id"]
        or payload.get("contract_sha256") != contract_sha256
    ):
        raise NcuCampaignError(
            f"{context} is not bound to the current NCU target contract"
        )
    representative_job_id = _identifier(
        payload.get("representative_job_id"),
        f"{context}.representative_job_id",
    )
    if payload.get("attribution_policy") != SELECTOR_LAUNCH_ATTRIBUTION_POLICY:
        raise NcuCampaignError(f"{context}.attribution_policy is unsupported")

    trace = _mapping(payload.get("trace"), f"{context}.trace")
    _exact_keys(trace, {"logical_name", "sha256", "size_bytes"}, f"{context}.trace")
    trace_name = _nonempty_string(
        trace.get("logical_name"), f"{context}.trace.logical_name"
    )
    if (
        PurePosixPath(trace_name).name != trace_name
        or "\\" in trace_name
        or not trace_name.endswith(".nsys-rep")
    ):
        raise NcuCampaignError(
            f"{context}.trace.logical_name must be an .nsys-rep basename"
        )
    _sha256(trace.get("sha256"), f"{context}.trace.sha256")
    _integer(trace.get("size_bytes"), f"{context}.trace.size_bytes", minimum=1)

    device_binding = _mapping(
        payload.get("device_binding"), f"{context}.device_binding"
    )
    _exact_keys(
        device_binding,
        {
            "logical_name",
            "sha256",
            "size_bytes",
            "rank",
            "local_rank",
            "logical_cuda_device",
            "cuda_visible_selector",
            "pid",
            "world_size",
            "device_name",
            "gpu_uuid_sha256",
        },
        f"{context}.device_binding",
    )
    if (
        device_binding.get("logical_name") != "rank_device_0.json"
        or device_binding.get("rank") != 0
        or device_binding.get("local_rank") != 0
        or device_binding.get("logical_cuda_device") != 0
        or device_binding.get("cuda_visible_selector") != "0"
    ):
        raise NcuCampaignError(
            f"{context}.device_binding does not prove rank 0 maps to device 0"
        )
    _sha256(
        device_binding.get("sha256"),
        f"{context}.device_binding.sha256",
    )
    _integer(
        device_binding.get("size_bytes"),
        f"{context}.device_binding.size_bytes",
        minimum=1,
    )
    _integer(
        device_binding.get("pid"),
        f"{context}.device_binding.pid",
        minimum=1,
    )
    _integer(
        device_binding.get("world_size"),
        f"{context}.device_binding.world_size",
        minimum=1,
    )
    _nonempty_string(
        device_binding.get("device_name"),
        f"{context}.device_binding.device_name",
    )
    _sha256(
        device_binding.get("gpu_uuid_sha256"),
        f"{context}.device_binding.gpu_uuid_sha256",
    )

    veloq = _mapping(payload.get("veloq"), f"{context}.veloq")
    _exact_keys(
        veloq,
        {"version", "sha256", "source_kind", "source_version"},
        f"{context}.veloq",
    )
    _nonempty_string(veloq.get("version"), f"{context}.veloq.version")
    _sha256(veloq.get("sha256"), f"{context}.veloq.sha256")
    if veloq.get("source_kind") != "nsys":
        raise NcuCampaignError(f"{context}.veloq.source_kind must be 'nsys'")
    if veloq.get("source_version") != "v3":
        raise NcuCampaignError(
            f"{context}.veloq.source_version must be 'v3'"
        )

    contract_targets = {
        str(target["id"]): target for target in contract["targets"]
    }
    raw_targets = _sequence(payload.get("targets"), f"{context}.targets")
    inventory_targets: dict[str, Mapping[str, Any]] = {}
    for index, raw_target in enumerate(raw_targets):
        target_context = f"{context}.targets[{index}]"
        target_record = _mapping(raw_target, target_context)
        _exact_keys(
            target_record,
            {
                "target_id",
                "kernel_filter",
                "required_scopes",
                "scope_queries",
                "matched_launch_count",
                "per_device_counts",
                "distinct_kernel_names",
                "launch_ids_sha256",
                "launches",
            },
            target_context,
        )
        target_id = _identifier(
            target_record.get("target_id"), f"{target_context}.target_id"
        )
        if target_id in inventory_targets:
            raise NcuCampaignError(
                f"{context} duplicates target {target_id!r}"
            )
        inventory_targets[target_id] = target_record

    if set(inventory_targets) != set(contract_targets):
        raise NcuCampaignError(
            f"{context} target IDs do not exactly match the current contract"
        )

    validated_targets: dict[str, dict[str, Any]] = {}
    required_roles = ["action", "middle", "phase", "shape"]
    for target_id, target in contract_targets.items():
        target_record = inventory_targets[target_id]
        target_context = f"{context} target {target_id!r}"
        kernel_filter = str(target["kernel"]["filter"])
        if target_record.get("kernel_filter") != kernel_filter:
            raise NcuCampaignError(
                f"{target_context}.kernel_filter does not match the contract"
            )
        middle = "flow_matching" if target["module"] == "denoise" else "cache_update"
        expected_scopes = [
            {"role": "action", "nvtx_glob": f"action_chunk{target['action_chunk']}"},
            {"role": "middle", "nvtx_glob": middle},
            {"role": "phase", "nvtx_glob": str(target["phase"])},
            {
                "role": "shape",
                "nvtx_glob": (
                    f"shape.{target['shape']['phase']}*kv={target['shape']['kv']}]"
                ),
            },
        ]
        if target_record.get("required_scopes") != expected_scopes:
            raise NcuCampaignError(
                f"{target_context}.required_scopes do not match the contract"
            )

        queries = _sequence(
            target_record.get("scope_queries"),
            f"{target_context}.scope_queries",
        )
        if len(queries) != len(expected_scopes):
            raise NcuCampaignError(
                f"{target_context}.scope_queries must contain four scopes"
            )
        normalized_queries: list[dict[str, Any]] = []
        for query_index, (raw_query, expected_scope) in enumerate(
            zip(queries, expected_scopes)
        ):
            query_context = (
                f"{target_context}.scope_queries[{query_index}]"
            )
            query = _mapping(raw_query, query_context)
            _exact_keys(
                query,
                {
                    "role",
                    "nvtx_glob",
                    "count",
                    "total_matched",
                    "row_ids",
                    "row_ids_sha256",
                },
                query_context,
            )
            if (
                query.get("role") != expected_scope["role"]
                or query.get("nvtx_glob") != expected_scope["nvtx_glob"]
            ):
                raise NcuCampaignError(
                    f"{query_context} does not match required_scopes"
                )
            count = _integer(
                query.get("count"), f"{query_context}.count", minimum=0
            )
            total_matched = _integer(
                query.get("total_matched"),
                f"{query_context}.total_matched",
                minimum=0,
            )
            if count != total_matched or count >= 100000:
                raise NcuCampaignError(
                    f"{query_context} is truncated or internally inconsistent"
                )
            row_ids = [
                _nonempty_string(
                    row_id,
                    f"{query_context}.row_ids[{row_index}]",
                )
                for row_index, row_id in enumerate(
                    _sequence(
                        query.get("row_ids"),
                        f"{query_context}.row_ids",
                    )
                )
            ]
            if (
                len(row_ids) != count
                or row_ids != sorted(set(row_ids))
                or any(
                    re.fullmatch(r"kernel:[0-9]+", row_id) is None
                    for row_id in row_ids
                )
            ):
                raise NcuCampaignError(
                    f"{query_context}.row_ids do not reconcile with the query count"
                )
            expected_query_sha256 = hashlib.sha256(
                "".join(f"{row_id}\n" for row_id in row_ids).encode("utf-8")
            ).hexdigest()
            query_sha256 = _sha256(
                query.get("row_ids_sha256"),
                f"{query_context}.row_ids_sha256",
            )
            if query_sha256 != expected_query_sha256:
                raise NcuCampaignError(
                    f"{query_context}.row_ids_sha256 does not reconcile"
                )
            normalized_queries.append(
                {
                    "role": expected_scope["role"],
                    "nvtx_glob": expected_scope["nvtx_glob"],
                    "count": count,
                    "total_matched": total_matched,
                    "row_ids": row_ids,
                    "row_ids_sha256": query_sha256,
                }
            )

        launches = _sequence(
            target_record.get("launches"), f"{target_context}.launches"
        )
        normalized_launches: list[dict[str, Any]] = []
        selector = re.compile(kernel_filter.removeprefix("regex:"))
        seen_row_ids: set[str] = set()
        for launch_index, raw_launch in enumerate(launches):
            launch_context = f"{target_context}.launches[{launch_index}]"
            launch = _mapping(raw_launch, launch_context)
            _exact_keys(
                launch,
                {
                    "row_id",
                    "kernel_name",
                    "device_id",
                    "stream_id",
                    "start_ns",
                    "duration_ns",
                    "scope_roles",
                },
                launch_context,
            )
            row_id = _nonempty_string(
                launch.get("row_id"), f"{launch_context}.row_id"
            )
            if (
                re.fullmatch(r"kernel:[0-9]+", row_id) is None
                or row_id in seen_row_ids
            ):
                raise NcuCampaignError(
                    f"{launch_context}.row_id is invalid or duplicated"
                )
            seen_row_ids.add(row_id)
            kernel_name = _nonempty_string(
                launch.get("kernel_name"),
                f"{launch_context}.kernel_name",
            )
            if selector.fullmatch(kernel_name) is None:
                raise NcuCampaignError(
                    f"{launch_context}.kernel_name is outside the target selector"
                )
            device_id = _integer(
                launch.get("device_id"),
                f"{launch_context}.device_id",
                minimum=0,
            )
            if device_id != 0:
                raise NcuCampaignError(
                    f"{launch_context}.device_id must be rank-0 device 0"
                )
            normalized_launches.append(
                {
                    "row_id": row_id,
                    "kernel_name": kernel_name,
                    "device_id": device_id,
                    "stream_id": _integer(
                        launch.get("stream_id"),
                        f"{launch_context}.stream_id",
                        minimum=0,
                    ),
                    "start_ns": _integer(
                        launch.get("start_ns"),
                        f"{launch_context}.start_ns",
                        minimum=0,
                    ),
                    "duration_ns": _integer(
                        launch.get("duration_ns"),
                        f"{launch_context}.duration_ns",
                        minimum=1,
                    ),
                    "scope_roles": list(
                        _sequence(
                            launch.get("scope_roles"),
                            f"{launch_context}.scope_roles",
                        )
                    ),
                }
            )
            if normalized_launches[-1]["scope_roles"] != required_roles:
                raise NcuCampaignError(
                    f"{launch_context}.scope_roles must prove all four scopes"
                )

        expected_order = sorted(
            normalized_launches,
            key=lambda row: (
                row["device_id"],
                row["start_ns"],
                row["row_id"],
            ),
        )
        if normalized_launches != expected_order:
            raise NcuCampaignError(
                f"{target_context}.launches must use deterministic launch order"
            )
        launch_count = _integer(
            target_record.get("matched_launch_count"),
            f"{target_context}.matched_launch_count",
            minimum=1,
        )
        if (
            launch_count != len(normalized_launches)
            or launch_count < int(target["expected_launches"])
        ):
            raise NcuCampaignError(
                f"{target_context}.matched_launch_count does not prove the "
                "contract's expected launches"
            )
        per_device_counts = _mapping(
            target_record.get("per_device_counts"),
            f"{target_context}.per_device_counts",
        )
        if per_device_counts != {"0": launch_count}:
            raise NcuCampaignError(
                f"{target_context}.per_device_counts must contain only device 0"
            )
        distinct_names = sorted(
            {launch["kernel_name"] for launch in normalized_launches}
        )
        if target_record.get("distinct_kernel_names") != distinct_names:
            raise NcuCampaignError(
                f"{target_context}.distinct_kernel_names do not reconcile"
            )
        expected_launch_ids_sha256 = hashlib.sha256(
            "".join(
                f"{launch['row_id']}\n" for launch in normalized_launches
            ).encode("utf-8")
        ).hexdigest()
        if (
            _sha256(
                target_record.get("launch_ids_sha256"),
                f"{target_context}.launch_ids_sha256",
            )
            != expected_launch_ids_sha256
        ):
            raise NcuCampaignError(
                f"{target_context}.launch_ids_sha256 does not reconcile"
            )
        if any(query["count"] < launch_count for query in normalized_queries):
            raise NcuCampaignError(
                f"{target_context}.scope query counts cannot contain all exact launches"
            )
        common_query_ids = set.intersection(
            *(set(query["row_ids"]) for query in normalized_queries)
        )
        if common_query_ids != seen_row_ids:
            raise NcuCampaignError(
                f"{target_context}.launches do not exactly equal the four-scope "
                "row-ID intersection"
            )
        validated_targets[target_id] = {
            "target_id": target_id,
            "representative_job_id": representative_job_id,
            "matched_launch_count": launch_count,
            "distinct_kernel_names": distinct_names,
            "launch_ids_sha256": expected_launch_ids_sha256,
        }

    return validated_targets[str(requested_target["id"])]


def validate_target_selector_inventory(
    contract_path: Path,
    profile_dir: Path,
    target_id: str,
) -> dict[str, Any]:
    """Fail closed unless a target resolves in the current NSys profile inventory."""

    contract_file = contract_path.resolve()
    contract = _validate_contract(_load_json(contract_file, "NCU target contract"))
    contract_sha256 = _sha256_file(contract_file)
    matches = [
        target for target in contract["targets"] if str(target["id"]) == target_id
    ]
    if len(matches) != 1:
        raise NcuCampaignError(
            f"selector validation target {target_id!r} is missing or duplicated"
        )
    target = matches[0]

    directory = profile_dir.resolve()
    if not directory.is_dir() or directory.is_symlink():
        raise NcuCampaignError(
            f"selector profile must be a directory and not a symlink: {directory}"
        )
    inventory_file = directory / "nvtx_kern_sum.csv"
    range_file = directory / "nvtx_sum.csv"
    launch_inventory_file = directory / SELECTOR_LAUNCH_INVENTORY_FILENAME
    if not inventory_file.is_file() or inventory_file.is_symlink():
        raise NcuCampaignError(
            f"selector inventory must be a regular non-symlink file: {inventory_file}"
        )
    if not range_file.is_file() or range_file.is_symlink():
        raise NcuCampaignError(
            f"NVTX range inventory must be a regular non-symlink file: {range_file}"
        )
    if (
        not launch_inventory_file.is_file()
        or launch_inventory_file.is_symlink()
    ):
        raise NcuCampaignError(
            "exact selector launch inventory must be a regular non-symlink "
            f"file: {launch_inventory_file}"
        )
    exact_launch_inventory = _validate_selector_launch_inventory(
        launch_inventory_file,
        contract=contract,
        contract_sha256=contract_sha256,
        requested_target=target,
    )
    try:
        lines = inventory_file.read_text(
            encoding="utf-8", errors="strict"
        ).splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise NcuCampaignError(
            f"cannot read selector inventory {inventory_file}: {error}"
        ) from error
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if line.startswith("NVTX Range,") and "Kernel Name" in line
        ),
        None,
    )
    if header_index is None:
        raise NcuCampaignError(
            "selector inventory lacks an NVTX Range/Kernel Name CSV header"
        )
    try:
        rows = list(csv.DictReader(io.StringIO("\n".join(lines[header_index:]) + "\n")))
    except csv.Error as error:
        raise NcuCampaignError(f"selector inventory CSV is invalid: {error}") from error
    required_columns = {"NVTX Range", "Kern Inst", "Kernel Name"}
    if not rows or not required_columns.issubset(rows[0]):
        raise NcuCampaignError(
            f"selector inventory lacks required columns {sorted(required_columns)}"
        )

    selector = re.compile(str(target["kernel"]["filter"]).removeprefix("regex:"))
    expected_range = f"action_chunk{target['action_chunk']}"
    required_kernel_ranges = {
        "action chunk": re.compile(re.escape(expected_range)),
        "phase": re.compile(re.escape(str(target["phase"]))),
        "shape": re.compile(
            rf"shape\.{re.escape(str(target['shape']['phase']))}"
            rf"\[.*?,kv={int(target['shape']['kv'])}\]"
        ),
    }
    matched_by_range: dict[str, dict[str, list[int]]] = {
        label: {} for label in required_kernel_ranges
    }
    for row_index, row in enumerate(rows, header_index + 2):
        range_name = str(row.get("NVTX Range") or "").lstrip(":")
        kernel_name = str(row.get("Kernel Name") or "")
        if selector.fullmatch(kernel_name) is None:
            continue
        matched_labels = [
            label
            for label, pattern in required_kernel_ranges.items()
            if pattern.fullmatch(range_name) is not None
        ]
        if not matched_labels:
            continue
        raw_instances = str(row.get("Kern Inst") or "").replace(",", "")
        try:
            instances = int(raw_instances)
        except ValueError as error:
            raise NcuCampaignError(
                f"selector inventory row {row_index} has invalid Kern Inst "
                f"{row.get('Kern Inst')!r}"
            ) from error
        if instances <= 0:
            raise NcuCampaignError(
                f"selector inventory row {row_index} has nonpositive Kern Inst"
            )
        for label in matched_labels:
            matched_by_range[label].setdefault(kernel_name, []).append(instances)

    missing_ranges = [
        label for label, matches_by_name in matched_by_range.items() if not matches_by_name
    ]
    if missing_ranges:
        raise NcuCampaignError(
            f"target {target_id!r} selector matched no kernels in required "
            f"NVTX ranges: {', '.join(missing_ranges)}"
        )
    matched_names = set.intersection(
        *(set(matches_by_name) for matches_by_name in matched_by_range.values())
    )
    if not matched_names:
        raise NcuCampaignError(
            f"target {target_id!r} selector matched no common kernel name across "
            "its action-chunk, phase, and shape NVTX ranges"
        )
    exact_matched_names = set(exact_launch_inventory["distinct_kernel_names"])
    if not exact_matched_names.issubset(matched_names):
        raise NcuCampaignError(
            f"target {target_id!r} exact launch names do not reconcile with "
            "the aggregate NSys selector inventories"
        )

    try:
        range_lines = range_file.read_text(
            encoding="utf-8", errors="strict"
        ).splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise NcuCampaignError(
            f"cannot read NVTX range inventory {range_file}: {error}"
        ) from error
    range_header_index = next(
        (
            index
            for index, line in enumerate(range_lines)
            if line.startswith("Time (%),") and line.endswith(",Range")
        ),
        None,
    )
    if range_header_index is None:
        raise NcuCampaignError("NVTX range inventory lacks its CSV header")
    try:
        range_rows = list(
            csv.DictReader(
                io.StringIO("\n".join(range_lines[range_header_index:]) + "\n")
            )
        )
    except csv.Error as error:
        raise NcuCampaignError(f"NVTX range inventory CSV is invalid: {error}") from error
    if not range_rows or not {"Range", "Instances"}.issubset(range_rows[0]):
        raise NcuCampaignError(
            "NVTX range inventory lacks required Range/Instances columns"
        )

    def range_instances(pattern: re.Pattern[str], label: str) -> int:
        counts: list[int] = []
        for row_index, row in enumerate(range_rows, range_header_index + 2):
            name = str(row.get("Range") or "").lstrip(":")
            if pattern.fullmatch(name) is None:
                continue
            raw_instances = str(row.get("Instances") or "").replace(",", "")
            try:
                count = int(raw_instances)
            except ValueError as error:
                raise NcuCampaignError(
                    f"NVTX range row {row_index} has invalid Instances "
                    f"{row.get('Instances')!r}"
                ) from error
            if count <= 0:
                raise NcuCampaignError(
                    f"NVTX range row {row_index} has nonpositive Instances"
                )
            counts.append(count)
        if not counts:
            raise NcuCampaignError(
                f"current NSys profile lacks the target {label} range"
            )
        return sum(counts)

    action_chunk_instances = range_instances(
        re.compile(re.escape(expected_range)),
        f"action chunk {target['action_chunk']}",
    )
    phase_range_instances = range_instances(
        re.compile(re.escape(str(target["phase"]))),
        f"phase {target['phase']}",
    )
    shape_range_instances = range_instances(
        re.compile(
            rf"shape\.{re.escape(str(target['shape']['phase']))}"
            rf"\[.*?,kv={int(target['shape']['kv'])}\]"
        ),
        f"shape {target['shape']['phase']}/KV={target['shape']['kv']}",
    )
    inventory_sha256 = hashlib.sha256(
        (
            f"nvtx_kern_sum.csv={_sha256_file(inventory_file)}\n"
            f"nvtx_sum.csv={_sha256_file(range_file)}\n"
            f"{SELECTOR_LAUNCH_INVENTORY_FILENAME}="
            f"{_sha256_file(launch_inventory_file)}\n"
        ).encode("utf-8")
    ).hexdigest()
    record = {
        "schema_version": 1,
        "record_kind": SELECTOR_INVENTORY_RECORD_KIND,
        "contract_id": contract["contract_id"],
        "contract_sha256": contract_sha256,
        "inventory_sha256": inventory_sha256,
        "representative_job_id": exact_launch_inventory[
            "representative_job_id"
        ],
        "target_id": target["id"],
        "action_chunk": target["action_chunk"],
        "kernel_filter": target["kernel"]["filter"],
        "matched_distinct_kernel_names": sorted(exact_matched_names),
        "matched_distinct_name_count": len(exact_matched_names),
        "maximum_kernel_instances": exact_launch_inventory[
            "matched_launch_count"
        ],
        "action_chunk_instances": action_chunk_instances,
        "phase_range_instances": phase_range_instances,
        "shape_range_instances": shape_range_instances,
    }
    return _validate_selector_validation(
        record,
        contract=contract,
        contract_sha256=contract_sha256,
        target=target,
        context=f"selector inventory validation for {target_id!r}",
    )


def _retrieval_raw_report(
    evidence_path: Path,
    *,
    contract_path: Path,
) -> tuple[str, dict[str, Any]]:
    """Fully validate target evidence and return its raw-report identity."""

    evidence_file = evidence_path.resolve()
    evidence = _load_json(evidence_file, "NCU target evidence for retrieval")
    _exact_keys(evidence, _EVIDENCE_KEYS, "NCU target evidence for retrieval")
    if (
        evidence.get("schema_version") != 1
        or evidence.get("record_kind") != EVIDENCE_RECORD_KIND
    ):
        raise NcuCampaignError(
            "raw retrieval requires a schema-v1 NCU target-evidence record"
        )
    target_id = _identifier(evidence.get("target_id"), "retrieval target_id")
    _validate_raw_report(
        evidence.get("raw_report"), "retrieval target evidence.raw_report"
    )

    contract_file = contract_path.resolve()
    contract_sha = _sha256_file(contract_file)
    contract = _validate_contract(_load_json(contract_file, "NCU target contract"))
    targets = {str(target["id"]): target for target in contract["targets"]}
    if target_id not in targets:
        raise NcuCampaignError(
            f"retrieval target_id {target_id!r} is absent from the contract"
        )
    normalized = _validate_evidence(
        evidence,
        contract=contract,
        contract_sha256=contract_sha,
        target=targets[target_id],
    )
    return target_id, dict(normalized["raw_report"])


def _workspace_raw_source(
    workspace_root: Path,
    locator: Mapping[str, Any],
) -> Path:
    kind = locator.get("kind")
    if kind != "workspace-relative":
        raise NcuCampaignError(
            "raw-report retrieval supports only workspace-relative locators"
        )

    try:
        root = workspace_root.resolve(strict=True)
    except OSError as error:
        raise NcuCampaignError(
            f"cannot resolve workspace root {workspace_root}: {error}"
        ) from error
    if not root.is_dir():
        raise NcuCampaignError(f"workspace root is not a directory: {workspace_root}")

    # The locator was schema-validated before this function. Rebuild from
    # PurePosixPath parts so host-specific path parsing cannot reinterpret it.
    relative = PurePosixPath(str(locator["value"]))
    candidate = root.joinpath(*relative.parts)
    try:
        source = candidate.resolve(strict=True)
    except OSError as error:
        raise NcuCampaignError(
            f"cannot resolve workspace-relative raw report {relative.as_posix()!r}: {error}"
        ) from error
    try:
        source.relative_to(root)
    except ValueError as error:
        raise NcuCampaignError(
            f"workspace-relative raw-report locator escapes workspace root: "
            f"{relative.as_posix()!r}"
        ) from error
    if candidate.is_symlink() or not source.is_file():
        raise NcuCampaignError(
            f"workspace-relative raw report must be a regular non-symlink file: {candidate}"
        )
    return source


def _raw_report_resolver(
    path: Path,
    locator: Mapping[str, Any],
) -> dict[str, Any]:
    """Load an explicit, argv-only external raw-report resolver."""

    if not path.is_file() or path.is_symlink():
        raise NcuCampaignError(
            f"raw-report resolver config must be a regular non-symlink file: {path}"
        )
    payload = _load_json(path, "raw-report resolver config")
    _exact_keys(
        payload,
        {
            "schema_version",
            "record_kind",
            "resolver_id",
            "locator_kind",
            "locator_prefix",
            "command",
            "timeout_seconds",
        },
        "raw-report resolver config",
    )
    if (
        payload.get("schema_version") != 1
        or payload.get("record_kind") != RAW_REPORT_RESOLVER_RECORD_KIND
    ):
        raise NcuCampaignError("raw-report resolver config has an unsupported schema")
    resolver_id = _identifier(
        payload.get("resolver_id"), "raw-report resolver config.resolver_id"
    )
    locator_kind = payload.get("locator_kind")
    if locator_kind not in {"external", "content-addressed"}:
        raise NcuCampaignError(
            "raw-report resolver config.locator_kind must be external or content-addressed"
        )
    if locator.get("kind") != locator_kind:
        raise NcuCampaignError(
            "raw-report resolver config.locator_kind does not match evidence locator"
        )
    prefix = _nonempty_string(
        payload.get("locator_prefix"), "raw-report resolver config.locator_prefix"
    )
    if "\0" in prefix or "\n" in prefix or "\r" in prefix:
        raise NcuCampaignError(
            "raw-report resolver config.locator_prefix contains a forbidden control character"
        )
    locator_value = _nonempty_string(
        locator.get("value"), "raw-report resolver locator value"
    )
    if not locator_value.startswith(prefix):
        raise NcuCampaignError(
            "raw-report resolver config.locator_prefix does not authorize this locator"
        )
    raw_command = _sequence(
        payload.get("command"), "raw-report resolver config.command"
    )
    if len(raw_command) < 3 or len(raw_command) > 64:
        raise NcuCampaignError(
            "raw-report resolver config.command must contain 3..64 argv entries"
        )
    command: list[str] = []
    for index, argument in enumerate(raw_command):
        if not isinstance(argument, str) or not argument:
            raise NcuCampaignError(
                f"raw-report resolver config.command[{index}] must be a nonempty string"
            )
        if "\0" in argument or "\n" in argument or "\r" in argument:
            raise NcuCampaignError(
                f"raw-report resolver config.command[{index}] contains a forbidden control character"
            )
        command.append(argument)
    if command.count("{locator}") != 1 or command.count("{destination}") != 1:
        raise NcuCampaignError(
            "raw-report resolver command must contain exactly one separate {locator} "
            "and {destination} argument"
        )
    if any(
        ("{" in argument or "}" in argument)
        and argument not in {"{locator}", "{destination}"}
        for argument in command
    ):
        raise NcuCampaignError(
            "raw-report resolver command contains an unsupported placeholder"
        )
    executable = Path(command[0])
    if not executable.is_absolute():
        raise NcuCampaignError(
            "raw-report resolver command executable must be an explicit absolute path"
        )
    try:
        resolved_executable = executable.resolve(strict=True)
    except OSError as error:
        raise NcuCampaignError(
            f"cannot resolve raw-report resolver executable {executable}: {error}"
        ) from error
    if not resolved_executable.is_file() or not os.access(resolved_executable, os.X_OK):
        raise NcuCampaignError(
            f"raw-report resolver executable is not an executable file: {executable}"
        )
    command[0] = str(resolved_executable)
    timeout_seconds = _integer(
        payload.get("timeout_seconds"),
        "raw-report resolver config.timeout_seconds",
        minimum=1,
    )
    if timeout_seconds > 86_400:
        raise NcuCampaignError(
            "raw-report resolver config.timeout_seconds cannot exceed 86400"
        )
    return {
        "resolver_id": resolver_id,
        "config_sha256": _sha256_file(path),
        "command": command,
        "timeout_seconds": timeout_seconds,
    }


def _run_raw_report_resolver(
    resolver: Mapping[str, Any],
    *,
    locator: Mapping[str, Any],
    destination: Path,
) -> None:
    command = [
        str(locator["value"])
        if argument == "{locator}"
        else str(destination)
        if argument == "{destination}"
        else str(argument)
        for argument in resolver["command"]
    ]
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=int(resolver["timeout_seconds"]),
        )
    except subprocess.TimeoutExpired as error:
        raise NcuCampaignError(
            "raw-report resolver timed out before producing a verified report"
        ) from error
    except OSError as error:
        raise NcuCampaignError(f"raw-report resolver could not be executed: {error}") from error
    if completed.returncode != 0:
        diagnostic = completed.stderr.strip() or completed.stdout.strip()
        if len(diagnostic) > 1000:
            diagnostic = diagnostic[:1000] + "..."
        suffix = f": {diagnostic}" if diagnostic else ""
        raise NcuCampaignError(
            f"raw-report resolver exited with status {completed.returncode}{suffix}"
        )
    if destination.is_symlink() or not destination.is_file():
        raise NcuCampaignError(
            "raw-report resolver did not produce a regular non-symlink destination file"
        )


def _explicit_destination(path: Path) -> Path:
    if path.name in {"", ".", ".."}:
        raise NcuCampaignError("raw-report destination must name a file")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        parent = path.parent.resolve(strict=True)
    except OSError as error:
        raise NcuCampaignError(
            f"cannot prepare raw-report destination parent {path.parent}: {error}"
        ) from error
    if not parent.is_dir():
        raise NcuCampaignError(
            f"raw-report destination parent is not a directory: {path.parent}"
        )
    return parent / path.name


def retrieve_raw_report(
    evidence_path: Path,
    workspace_root: Path | None,
    destination: Path,
    *,
    contract_path: Path,
    overwrite: bool = False,
    resolver_config: Path | None = None,
) -> dict[str, Any]:
    """Explicitly retrieve and verify one selected ``.ncu-rep``.

    Retrieval is deliberately separate from contract/evidence/campaign
    validation. Local sources are verified before copying. External and
    content-addressed locators require an explicit argv-only resolver config.
    Every temporary copy is size/hash verified before installation and the
    installed destination is verified again. The default installation uses an
    atomic no-replace hard link.
    """

    target_id, raw_report = _retrieval_raw_report(
        evidence_path, contract_path=contract_path
    )
    locator = _mapping(raw_report["locator"], "retrieval raw-report locator")
    kind = locator.get("kind")
    source: Path | None = None
    resolver: dict[str, Any] | None = None
    if kind == "workspace-relative":
        if workspace_root is None:
            raise NcuCampaignError(
                "workspace-relative raw-report retrieval requires --workspace-root"
            )
        if resolver_config is not None:
            raise NcuCampaignError(
                "--resolver-config is only valid for external or content-addressed locators"
            )
        source = _workspace_raw_source(workspace_root, locator)
    elif kind in {"external", "content-addressed"}:
        if resolver_config is None:
            raise NcuCampaignError(
                f"{kind} raw-report locators require an explicit resolver; none is configured"
            )
        resolver = _raw_report_resolver(resolver_config, locator)
    else:  # The evidence validator should make this unreachable.
        raise NcuCampaignError(f"unsupported raw-report locator kind {kind!r}")
    expected_size = _integer(
        raw_report.get("size_bytes"), "retrieval raw-report size_bytes", minimum=1
    )
    expected_sha = _sha256(
        raw_report.get("sha256"), "retrieval raw-report sha256"
    )

    if source is not None:
        source_size = source.stat().st_size
        if source_size != expected_size:
            raise NcuCampaignError(
                f"raw report size mismatch before retrieval: expected {expected_size}, "
                f"observed {source_size}"
            )
        source_sha = _sha256_file(source)
        if source_sha != expected_sha:
            raise NcuCampaignError(
                f"raw report SHA-256 mismatch before retrieval: expected {expected_sha}, "
                f"observed {source_sha}"
            )

    output = _explicit_destination(destination)
    existed = os.path.lexists(output)
    if existed and not overwrite:
        raise NcuCampaignError(
            f"raw-report destination already exists; pass --overwrite to replace it: {output}"
        )
    if existed and output.is_dir():
        raise NcuCampaignError(f"raw-report destination is a directory: {output}")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.retrieve-", dir=output.parent
    )
    temporary = Path(temporary_name)
    installed = False
    installed_identity: tuple[int, int] | None = None
    try:
        if source is not None:
            destination_stream = os.fdopen(descriptor, "wb")
            descriptor = -1
            with destination_stream:
                with source.open("rb") as source_stream:
                    for chunk in iter(lambda: source_stream.read(1024 * 1024), b""):
                        destination_stream.write(chunk)
                    destination_stream.flush()
                    os.fsync(destination_stream.fileno())
        else:
            os.close(descriptor)
            descriptor = -1
            temporary.unlink()
            assert resolver is not None
            _run_raw_report_resolver(
                resolver,
                locator=locator,
                destination=temporary,
            )

        if temporary.is_symlink() or not temporary.is_file():
            raise NcuCampaignError(
                "raw-report retrieval did not produce a regular non-symlink temporary file"
            )
        copied_size = temporary.stat().st_size
        copied_sha = _sha256_file(temporary)
        if copied_size != expected_size:
            raise NcuCampaignError(
                f"retrieved raw report size mismatch: expected {expected_size}, "
                f"observed {copied_size}"
            )
        if copied_sha != expected_sha:
            raise NcuCampaignError(
                f"retrieved raw report SHA-256 mismatch: expected {expected_sha}, "
                f"observed {copied_sha}"
            )

        temporary_stat = temporary.stat()
        installed_identity = (temporary_stat.st_dev, temporary_stat.st_ino)
        if overwrite:
            os.replace(temporary, output)
        else:
            try:
                os.link(temporary, output)
            except FileExistsError as error:
                raise NcuCampaignError(
                    f"raw-report destination already exists; pass --overwrite to replace it: {output}"
                ) from error
            temporary.unlink()
        installed = True

        installed_size = output.stat().st_size
        installed_sha = _sha256_file(output)
        if installed_size != expected_size or installed_sha != expected_sha:
            raise NcuCampaignError(
                "retrieved raw report failed post-install size/SHA-256 verification"
            )
        result = {
            "target_id": target_id,
            "source_locator": dict(locator),
            "declared_locator": raw_report.get("declared_locator"),
            "destination": str(output),
            "size_bytes": installed_size,
            "sha256": installed_sha,
            "overwrote_existing": existed,
        }
        if resolver is not None:
            result["resolver"] = {
                "resolver_id": resolver["resolver_id"],
                "config_sha256": resolver["config_sha256"],
            }
        return result
    except Exception:
        if installed and installed_identity is not None:
            try:
                output_stat = output.stat()
                if (output_stat.st_dev, output_stat.st_ino) == installed_identity:
                    output.unlink()
            except OSError:
                pass
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evidence", type=Path, nargs="+")
    source.add_argument("--capture-dir", type=Path)
    source.add_argument("--retrieve-evidence", type=Path)
    source.add_argument("--selector-profile-dir", type=Path)
    parser.add_argument("--target-id")
    parser.add_argument("--workspace-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--resolver-config", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.retrieve_evidence is not None:
            if args.destination is None:
                parser.error("--retrieve-evidence requires --destination")
            if args.output is not None or args.target_id is not None:
                parser.error(
                    "--output/--target-id cannot be combined with --retrieve-evidence"
                )
            result = retrieve_raw_report(
                args.retrieve_evidence,
                args.workspace_root,
                args.destination,
                contract_path=args.contract,
                overwrite=args.overwrite,
                resolver_config=args.resolver_config,
            )
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        elif args.selector_profile_dir is not None:
            if args.output is None or not args.target_id:
                parser.error(
                    "--selector-profile-dir requires --target-id and --output"
                )
            if (
                args.workspace_root is not None
                or args.destination is not None
                or args.overwrite
                or args.resolver_config is not None
            ):
                parser.error(
                    "--workspace-root/--destination/--overwrite/--resolver-config "
                    "cannot be combined with --selector-profile-dir"
                )
            payload = validate_target_selector_inventory(
                args.contract,
                args.selector_profile_dir,
                args.target_id,
            )
            write_campaign(args.output, payload)
        elif args.capture_dir is not None:
            if args.output is None:
                parser.error("--capture-dir requires --output")
            if args.destination is not None or args.overwrite or args.resolver_config is not None:
                parser.error(
                    "--destination/--overwrite/--resolver-config require --retrieve-evidence"
                )
            if not args.target_id:
                parser.error("--capture-dir requires --target-id")
            payload = build_target_evidence_from_capture(
                args.contract,
                args.target_id,
                args.capture_dir,
                workspace_root=args.workspace_root,
            )
            write_campaign(args.output, payload)
        else:
            if args.output is None:
                parser.error("--evidence requires --output")
            if args.target_id or args.workspace_root:
                parser.error("--target-id/--workspace-root require --capture-dir")
            if args.destination is not None or args.overwrite or args.resolver_config is not None:
                parser.error(
                    "--destination/--overwrite/--resolver-config require --retrieve-evidence"
                )
            payload = collect_ncu_campaign(args.contract, args.evidence)
            write_campaign(args.output, payload)
    except NcuCampaignError as error:
        parser.exit(2, f"FATAL: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
