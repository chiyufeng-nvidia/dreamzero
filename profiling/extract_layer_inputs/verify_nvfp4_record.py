"""Fail-closed verification for an NVFP4 operand record.

Run on any host with NumPy and Torch:
    python verify_nvfp4_record.py --record-dir $OUT --out-json verification.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import sys
from pathlib import Path
from typing import Callable

import numpy as np


DEFAULT_MAX_SELFTEST_RELRMSE = 0.05
_MODULE_ID = re.compile(r"^block(?P<block>\d{2})\.(?P<module>.+)$")
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")


def _module_filename(module_id: str) -> str:
    match = _MODULE_ID.fullmatch(module_id)
    if match is None:
        raise ValueError(f"invalid module id: {module_id!r}")
    module = match.group("module")
    if module in {".", ".."} or _SAFE_COMPONENT.fullmatch(module) is None:
        raise ValueError(f"invalid module id: {module_id!r}")
    return (
        f"block{match.group('block')}_"
        f"{module.replace('.', '-')}.npz"
    )


def _safe_component(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"invalid {label}: {value!r}")
    component = value
    if (
        not component
        or component in {".", ".."}
        or _SAFE_COMPONENT.fullmatch(component) is None
    ):
        raise ValueError(f"invalid {label}: {component!r}")
    return component


def _default_decoder(codes, block_scales, tensor_scale, shape):
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import nvfp4_codec as codec

    return codec.decode(codes, block_scales, tensor_scale, shape)


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _inspect_operand(
    path: Path,
    prefix: str,
    decoder: Callable | None = None,
    *,
    expect_output: bool = False,
    summarize_codes: bool = True,
) -> dict:
    if prefix not in {"in", "w"}:
        raise ValueError(f"unsupported operand prefix: {prefix!r}")
    required = {
        f"{prefix}_codes_packed",
        f"{prefix}_bscales_e4m3",
        f"{prefix}_tensor_scale",
        f"{prefix}_tensor_amax",
        f"{prefix}_shape",
    }
    if prefix == "in":
        required.add("calibrated_amax")
        if expect_output:
            required.add("out_fp16")
    with np.load(path, allow_pickle=False) as archive:
        names = list(archive.files)
        if len(names) != len(set(names)):
            raise ValueError("archive contains duplicate array names")
        missing = sorted(required - set(names))
        if missing:
            raise ValueError(f"missing arrays {missing}")
        unexpected = sorted(set(names) - required)
        if unexpected:
            raise ValueError(f"unexpected arrays {unexpected}")
        codes = archive[f"{prefix}_codes_packed"]
        block_scales = archive[f"{prefix}_bscales_e4m3"]
        tensor_scale_array = archive[f"{prefix}_tensor_scale"]
        tensor_amax_array = archive[f"{prefix}_tensor_amax"]
        shape_array = archive[f"{prefix}_shape"]
        calibrated_amax = archive["calibrated_amax"] if prefix == "in" else None
        output = archive["out_fp16"] if expect_output else None

    if shape_array.dtype != np.int64 or shape_array.ndim != 1:
        raise ValueError(
            f"shape contract mismatch: dtype={shape_array.dtype}, ndim={shape_array.ndim}"
        )
    shape = tuple(int(value) for value in shape_array)
    if not shape or any(dimension <= 0 for dimension in shape):
        raise ValueError(f"invalid recorded shape {shape}")
    elements = math.prod(shape)
    if elements % 16:
        raise ValueError(f"recorded element count {elements} is not block-16 aligned")
    if codes.dtype != np.uint8 or codes.shape != (elements // 2,):
        raise ValueError(
            f"packed-code contract mismatch: dtype={codes.dtype}, shape={codes.shape}, "
            f"expected uint8/({elements // 2},)"
        )
    if block_scales.dtype != np.float16 or block_scales.shape != (elements // 16,):
        raise ValueError(
            f"block-scale contract mismatch: dtype={block_scales.dtype}, "
            f"shape={block_scales.shape}, expected float16/({elements // 16},)"
        )
    if not np.isfinite(block_scales).all() or np.any(block_scales < 0):
        raise ValueError("block scales contain negative or NaN/Inf values")
    if tensor_scale_array.dtype != np.float32 or tensor_scale_array.shape != ():
        raise ValueError(
            "tensor scale must be a scalar float32, got "
            f"dtype={tensor_scale_array.dtype}, shape={tensor_scale_array.shape}"
        )
    if tensor_amax_array.dtype != np.float32 or tensor_amax_array.shape != ():
        raise ValueError(
            "tensor amax must be a scalar float32, got "
            f"dtype={tensor_amax_array.dtype}, shape={tensor_amax_array.shape}"
        )
    tensor_scale = float(tensor_scale_array)
    tensor_amax = float(tensor_amax_array)
    if not math.isfinite(tensor_scale) or tensor_scale <= 0:
        raise ValueError(f"tensor scale must be finite and positive, got {tensor_scale}")
    if not math.isfinite(tensor_amax) or tensor_amax < 0:
        raise ValueError(f"tensor amax must be finite and nonnegative, got {tensor_amax}")
    if prefix == "in" and (
        calibrated_amax.dtype != np.bool_ or calibrated_amax.shape != ()
    ):
        raise ValueError(
            "calibrated_amax must be a scalar bool, got "
            f"dtype={calibrated_amax.dtype}, shape={calibrated_amax.shape}"
        )
    if output is not None:
        if output.dtype != np.float16 or output.size == 0:
            raise ValueError(
                f"out_fp16 must be a nonempty float16 array, got "
                f"dtype={output.dtype}, shape={output.shape}"
            )
        if not np.isfinite(output).all():
            raise ValueError("out_fp16 contains NaN/Inf")

    # Every decoded value is one finite E2M1 code magnitude (at most 6), one
    # nonnegative E4M3 block scale, and the positive tensor scale.  Proving the
    # worst-case product finite in float32 is equivalent to proving that every
    # element decoded by the codec is finite, without expanding tens of GiB of
    # packed operands on the controller host.
    max_block_scale = np.float32(block_scales.max(initial=np.float16(0)))
    with np.errstate(over="ignore", invalid="ignore"):
        dequant_abs_bound = np.float32(
            np.float32(6.0) * max_block_scale * np.float32(tensor_scale)
        )
    if not np.isfinite(dequant_abs_bound):
        raise ValueError("float32 dequantization absolute bound is NaN/Inf")
    summary = {
        "path": str(path),
        "shape": list(shape),
        "dequant_abs_bound": float(dequant_abs_bound),
    }
    if summarize_codes:
        histogram = np.bincount(codes & np.uint8(0xF), minlength=16)
        histogram += np.bincount(codes >> np.uint8(4), minlength=16)
        summary["zero_code_fraction"] = float(
            (histogram[0] + histogram[8]) / histogram.sum()
        )
    if decoder is not None:
        decoded = _as_numpy(decoder(codes, block_scales, tensor_scale, shape))
        if decoded.shape != shape:
            raise ValueError(f"decoded shape {decoded.shape} != recorded shape {shape}")
        if not np.isfinite(decoded).all():
            raise ValueError("decoded operand contains NaN/Inf")
        summary["absmax"] = float(np.abs(decoded).max(initial=0.0))
    return summary


def _reject_duplicate_object_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _is_regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.stat(follow_symlinks=False).st_mode)
    except (FileNotFoundError, OSError):
        return False


def _is_regular_beneath(path: Path, root: Path) -> bool:
    if not _is_regular_file(path):
        return False
    parent = path.parent
    while parent != root:
        if parent == parent.parent or parent.is_symlink() or not parent.is_dir():
            return False
        parent = parent.parent
    return True


def _load_json(path: Path, label: str, failures: list[str]):
    if not _is_regular_file(path):
        failures.append(f"missing {label}: {path}")
        return None
    try:
        return json.loads(
            path.read_text(), object_pairs_hook=_reject_duplicate_object_keys
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        failures.append(f"cannot read {label} {path}: {exc}")
        return None


def _validate_expected_count(value: int | None, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _apply_count_gate(
    *,
    actual: int,
    expected: int | None,
    label: str,
    metric: str,
    metrics: dict,
    failures: list[str],
) -> None:
    if expected is None:
        return
    metrics[f"required_{metric}"] = expected
    if actual != expected:
        failures.append(f"{label} count mismatch: observed {actual}, expected {expected}")


def verify_record(
    record_dir: str | os.PathLike,
    *,
    max_selftest_relrmse: float = DEFAULT_MAX_SELFTEST_RELRMSE,
    decoder: Callable | None = None,
    expected_sample_invocations: int | None = None,
    expected_cfg_contexts: int | None = None,
    expected_modules: int | None = None,
    expected_activation_records: int | None = None,
    expected_weight_records: int | None = None,
    expected_seed: int | None = None,
    expected_record_format_version: int | None = None,
) -> dict:
    """Return a structured PASS/FAIL result without throwing on bad records."""

    if not math.isfinite(max_selftest_relrmse) or max_selftest_relrmse < 0:
        raise ValueError("max_selftest_relrmse must be finite and nonnegative")
    expected_sample_invocations = _validate_expected_count(
        expected_sample_invocations, "expected_sample_invocations"
    )
    expected_cfg_contexts = _validate_expected_count(
        expected_cfg_contexts, "expected_cfg_contexts"
    )
    expected_modules = _validate_expected_count(expected_modules, "expected_modules")
    expected_activation_records = _validate_expected_count(
        expected_activation_records, "expected_activation_records"
    )
    expected_weight_records = _validate_expected_count(
        expected_weight_records, "expected_weight_records"
    )
    expected_record_format_version = _validate_expected_count(
        expected_record_format_version, "expected_record_format_version"
    )
    if expected_seed is not None and (
        isinstance(expected_seed, bool)
        or not isinstance(expected_seed, int)
        or not 0 <= expected_seed < 2**32
    ):
        raise ValueError("expected_seed must be an integer in [0, 2**32)")

    root = Path(record_dir).resolve()
    failures: list[str] = []
    warnings: list[str] = []
    metrics: dict = {}
    result = {
        "schema_version": 1,
        "record_dir": str(root),
        "verdict": "FAIL",
        "failures": failures,
        "warnings": warnings,
        "metrics": metrics,
        "spotchecks": [],
    }
    if not root.is_dir():
        failures.append(f"record directory does not exist: {root}")
        return result

    manifest = _load_json(root / "manifest.json", "manifest", failures)
    selftests = _load_json(root / "codec_selftest.json", "codec self-test", failures)
    if not isinstance(manifest, dict):
        if manifest is not None:
            failures.append("manifest must be a JSON object")
        return result
    if not isinstance(selftests, list):
        if selftests is not None:
            failures.append("codec self-test must be a JSON list")
        return result

    samples = manifest.get("samples")
    modules = manifest.get("modules")
    out_blocks = manifest.get("out_blocks_fp16")
    random_seed = manifest.get("random_seed")
    action_head_seed = manifest.get("action_head_seed")
    if not isinstance(samples, list) or not samples:
        failures.append("manifest.samples must be a nonempty list")
        samples = []
    if not isinstance(modules, dict) or not modules:
        failures.append("manifest.modules must be a nonempty object")
        modules = {}
    if not isinstance(out_blocks, list) or any(
        isinstance(block, bool) or not isinstance(block, int) or block < 0
        for block in out_blocks
    ):
        failures.append("manifest.out_blocks_fp16 must be a list")
        out_blocks = []
    elif len(out_blocks) != len(set(out_blocks)):
        failures.append("manifest.out_blocks_fp16 contains duplicates")
    out_block_set = set(out_blocks)
    for key, value in (
        ("random_seed", random_seed),
        ("action_head_seed", action_head_seed),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
            failures.append(f"manifest.{key} must be an integer in [0, 2**32)")
    if isinstance(random_seed, int) and isinstance(action_head_seed, int):
        if random_seed != action_head_seed:
            failures.append(
                f"manifest seed mismatch: random_seed={random_seed}, "
                f"action_head_seed={action_head_seed}"
            )
    if expected_seed is not None:
        metrics["required_seed"] = expected_seed
        if random_seed != expected_seed or action_head_seed != expected_seed:
            failures.append(
                f"record seed mismatch: random_seed={random_seed!r}, "
                f"action_head_seed={action_head_seed!r}, expected={expected_seed}"
            )

    metrics["sample_invocations"] = len(samples)
    metrics["modules"] = len(modules)
    metrics["selftests"] = len(selftests)
    _apply_count_gate(
        actual=len(samples),
        expected=expected_sample_invocations,
        label="sample invocation",
        metric="sample_invocations",
        metrics=metrics,
        failures=failures,
    )
    _apply_count_gate(
        actual=len(modules),
        expected=expected_modules,
        label="module",
        metric="modules",
        metrics=metrics,
        failures=failures,
    )
    if len(selftests) != len(modules):
        failures.append(
            f"self-test/module count mismatch: {len(selftests)} != {len(modules)}"
        )

    finite_values = []
    nonfinite_selftests = []
    excessive_selftests = []
    selftest_modules = set()
    sample_tags = {
        sample.get("tag")
        for sample in samples
        if isinstance(sample, dict) and isinstance(sample.get("tag"), str)
    }
    for index, selftest in enumerate(selftests):
        if not isinstance(selftest, dict):
            failures.append(f"self-test entry {index} must be an object")
            continue
        try:
            value = float(selftest["rel_rmse"])
        except (KeyError, TypeError, ValueError):
            nonfinite_selftests.append(index)
            continue
        if not math.isfinite(value):
            nonfinite_selftests.append(index)
        else:
            finite_values.append(value)
            if value > max_selftest_relrmse:
                excessive_selftests.append((index, value))
        try:
            module_id = (
                f"block{int(selftest['block']):02d}.{selftest['module']}"
            )
            selftest_modules.add(module_id)
        except (KeyError, TypeError, ValueError):
            failures.append(f"self-test entry {index} lacks a valid module identity")
        if selftest.get("sample") not in sample_tags:
            failures.append(
                f"self-test entry {index} references unknown sample "
                f"{selftest.get('sample')!r}"
            )

    metrics["finite_selftests"] = len(finite_values)
    metrics["nonfinite_selftests"] = len(nonfinite_selftests)
    metrics["max_selftest_relrmse"] = max(finite_values, default=None)
    metrics["selftest_relrmse_limit"] = max_selftest_relrmse
    if nonfinite_selftests:
        failures.append(
            f"{len(nonfinite_selftests)} codec self-tests contain missing/NaN/Inf relRMSE"
        )
    if excessive_selftests:
        worst = max(value for _, value in excessive_selftests)
        failures.append(
            f"{len(excessive_selftests)} codec self-tests exceed relRMSE "
            f"{max_selftest_relrmse:g} (worst={worst:g})"
        )
    if selftest_modules != set(modules):
        missing = sorted(set(modules) - selftest_modules)
        extra = sorted(selftest_modules - set(modules))
        failures.append(
            "self-test module identities do not match manifest.modules: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    module_filenames = {}
    for module_id in modules:
        try:
            module_filenames[module_id] = _module_filename(module_id)
        except ValueError as exc:
            failures.append(str(exc))
    filename_modules: dict[str, list[str]] = {}
    for module_id, filename in module_filenames.items():
        filename_modules.setdefault(filename, []).append(module_id)
    filename_collisions = {
        filename: identities
        for filename, identities in filename_modules.items()
        if len(identities) > 1
    }
    metrics["colliding_module_filenames"] = len(filename_collisions)
    if filename_collisions:
        preview = {
            filename: identities
            for filename, identities in list(sorted(filename_collisions.items()))[:5]
        }
        failures.append(f"module identities collide on operand filenames: {preview}")

    format_version = manifest.get("record_format_version", 1)
    if (
        isinstance(format_version, bool)
        or not isinstance(format_version, int)
        or format_version < 1
    ):
        failures.append(f"invalid record_format_version: {format_version!r}")
        format_version = 1
    metrics["record_format_version"] = format_version
    _apply_count_gate(
        actual=format_version,
        expected=expected_record_format_version,
        label="record format version",
        metric="record_format_version",
        metrics=metrics,
        failures=failures,
    )

    expected_sample_files: dict[Path, bool] = {}
    branch_locations: list[tuple[dict, str | None, Path]] = []
    seen_tags = set()
    cfg_context_count = 0
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            failures.append(f"manifest sample {index} must be an object")
            continue
        try:
            tag = _safe_component(sample.get("tag"), "sample tag")
        except ValueError as exc:
            failures.append(str(exc))
            continue
        if tag in seen_tags:
            failures.append(f"duplicate sample tag: {tag}")
            continue
        seen_tags.add(tag)
        branches = sample.get("cfg_branches")
        if branches is None and format_version == 1:
            branch_locations.append((sample, None, root / "samples" / tag))
            cfg_context_count += 1
        elif not isinstance(branches, list) or not branches:
            failures.append(f"sample {tag} must declare nonempty cfg_branches")
            continue
        else:
            clean_branches = []
            for branch in branches:
                try:
                    clean_branches.append(_safe_component(branch, "CFG branch"))
                except ValueError as exc:
                    failures.append(str(exc))
            if len(clean_branches) != len(set(clean_branches)):
                failures.append(f"sample {tag} has duplicate CFG branches")
                continue
            for branch in clean_branches:
                branch_locations.append(
                    (sample, branch, root / "samples" / tag / f"cfg_{branch}")
                )
            cfg_context_count += len(clean_branches)

    metrics["cfg_contexts"] = cfg_context_count
    _apply_count_gate(
        actual=cfg_context_count,
        expected=expected_cfg_contexts,
        label="CFG context",
        metric="cfg_contexts",
        metrics=metrics,
        failures=failures,
    )
    if format_version >= 2:
        valid_sample_branches = {
            (sample.get("tag"), branch)
            for sample, branch, _directory in branch_locations
        }
        for index, selftest in enumerate(selftests):
            if isinstance(selftest, dict) and (
                selftest.get("sample"), selftest.get("cfg_branch")
            ) not in valid_sample_branches:
                failures.append(
                    f"self-test entry {index} references unknown CFG branch "
                    f"{selftest.get('cfg_branch')!r}"
                )

    module_output_contract: dict[str, bool] = {}
    for module_id in module_filenames:
        match = _MODULE_ID.fullmatch(module_id)
        if match is not None:
            module_output_contract[module_id] = int(match.group("block")) in out_block_set
    for _sample, _branch, directory in branch_locations:
        for module_id, filename in module_filenames.items():
            path = directory / filename
            if path in expected_sample_files:
                failures.append(
                    f"multiple manifest records collide on {path.relative_to(root)}"
                )
            expected_sample_files[path] = module_output_contract.get(module_id, False)
    expected_weight_files = {
        root / "weights" / filename for filename in module_filenames.values()
    }

    activation_records = len(expected_sample_files)
    weight_records = len(expected_weight_files)
    metrics["activation_records"] = activation_records
    metrics["weight_records"] = weight_records
    metrics["expected_sample_files"] = activation_records
    metrics["expected_weight_files"] = weight_records
    _apply_count_gate(
        actual=activation_records,
        expected=expected_activation_records,
        label="activation record",
        metric="activation_records",
        metrics=metrics,
        failures=failures,
    )
    _apply_count_gate(
        actual=weight_records,
        expected=expected_weight_records,
        label="weight record",
        metric="weight_records",
        metrics=metrics,
        failures=failures,
    )

    declared_counts = {
        "sample_invocation_count": len(samples),
        "cfg_context_count": cfg_context_count,
        "module_count": len(modules),
        "activation_record_count": activation_records,
        "weight_record_count": weight_records,
    }
    for key, actual in declared_counts.items():
        declared = manifest.get(key)
        if declared is None:
            if format_version >= 2:
                failures.append(f"manifest.{key} is required for record format v2+")
            continue
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
            failures.append(f"manifest.{key} must be a nonnegative integer")
        elif declared != actual:
            failures.append(
                f"manifest.{key}={declared} but the record enumerates {actual}"
            )

    expected_operand_files = set(expected_sample_files) | expected_weight_files
    actual_operand_files: set[Path] = set()
    for directory in (root / "samples", root / "weights"):
        if not directory.exists() and not directory.is_symlink():
            continue
        if directory.is_symlink():
            actual_operand_files.add(directory)
            continue
        for path in directory.rglob("*"):
            if path.is_symlink() or not path.is_dir():
                actual_operand_files.add(path)
    unexpected_operand_files = sorted(
        str(path.relative_to(root))
        for path in actual_operand_files - expected_operand_files
    )
    metrics["unexpected_operand_files"] = len(unexpected_operand_files)
    if unexpected_operand_files:
        failures.append(
            f"found {len(unexpected_operand_files)} unexpected operand files: "
            f"{unexpected_operand_files[:5]}"
        )

    def classify_expected(paths):
        missing = []
        nonregular = []
        for path in paths:
            if _is_regular_beneath(path, root):
                continue
            relative = str(path.relative_to(root))
            if path.exists() or path.is_symlink():
                nonregular.append(relative)
            else:
                missing.append(relative)
        return sorted(missing), sorted(nonregular)

    missing_sample_files, nonregular_sample_files = classify_expected(
        expected_sample_files
    )
    missing_weight_files, nonregular_weight_files = classify_expected(
        expected_weight_files
    )
    metrics["missing_sample_files"] = len(missing_sample_files)
    metrics["missing_weight_files"] = len(missing_weight_files)
    metrics["nonregular_sample_files"] = len(nonregular_sample_files)
    metrics["nonregular_weight_files"] = len(nonregular_weight_files)
    for label, paths in (
        ("sample operand", missing_sample_files),
        ("weight operand", missing_weight_files),
        ("nonregular sample operand", nonregular_sample_files),
        ("nonregular weight operand", nonregular_weight_files),
    ):
        if paths:
            failures.append(f"found {len(paths)} missing/invalid {label} files: {paths[:5]}")

    inode_owners: dict[tuple[int, int], Path] = {}
    aliases: list[tuple[str, str]] = []
    for path in sorted(expected_operand_files):
        if not _is_regular_beneath(path, root):
            continue
        info = path.stat(follow_symlinks=False)
        identity = (info.st_dev, info.st_ino)
        previous = inode_owners.get(identity)
        if info.st_ino and previous is not None:
            aliases.append(
                (str(previous.relative_to(root)), str(path.relative_to(root)))
            )
        else:
            inode_owners[identity] = path
    metrics["aliased_operand_files"] = len(aliases)
    if aliases:
        failures.append(
            f"found {len(aliases)} hard-linked operand path aliases: {aliases[:5]}"
        )

    def validate_all(paths, *, prefix, metric, output_contract=None):
        valid = 0
        errors = []
        for path in sorted(paths):
            if not _is_regular_beneath(path, root):
                continue
            try:
                _inspect_operand(
                    path,
                    prefix,
                    expect_output=(output_contract or {}).get(path, False),
                    summarize_codes=False,
                )
            except Exception as exc:
                errors.append(f"{path.relative_to(root)}: {type(exc).__name__}: {exc}")
            else:
                valid += 1
        metrics[f"finite_bound_validated_{metric}_files"] = valid
        metrics[f"invalid_{metric}_files"] = len(errors)
        if errors:
            failures.append(
                f"{len(errors)} {metric} files failed structural/finite-bound "
                f"validation: {errors[:5]}"
            )

    validate_all(
        expected_sample_files,
        prefix="in",
        metric="sample",
        output_contract=expected_sample_files,
    )
    validate_all(expected_weight_files, prefix="w", metric="weight")

    # Retain one true decode per operand family in addition to the all-record
    # structural and float32 finite-bound proof above.
    if branch_locations and module_filenames:
        spot_module = (
            "block20.ffn.0" if "block20.ffn.0" in module_filenames
            else sorted(module_filenames)[0]
        )
        filename = module_filenames[spot_module]
        activation_path = branch_locations[0][2] / filename
        weight_path = root / "weights" / filename
        decode = decoder or _default_decoder
        for path, prefix, expect_output in (
            (
                activation_path,
                "in",
                module_output_contract.get(spot_module, False),
            ),
            (weight_path, "w", False),
        ):
            if not _is_regular_beneath(path, root):
                continue
            try:
                result["spotchecks"].append(
                    _inspect_operand(
                        path,
                        prefix,
                        decode,
                        expect_output=expect_output,
                    )
                )
            except Exception as exc:
                failures.append(
                    f"decode spot-check failed for {path.relative_to(root)}: {exc}"
                )
    metrics["actual_decode_spotchecks"] = len(result["spotchecks"])

    if not failures:
        result["verdict"] = "PASS"
    return result


def _positive_cli_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-dir", required=True)
    parser.add_argument(
        "--max-selftest-relrmse",
        type=float,
        default=DEFAULT_MAX_SELFTEST_RELRMSE,
    )
    parser.add_argument("--expected-sample-invocations", type=_positive_cli_integer)
    parser.add_argument("--expected-cfg-contexts", type=_positive_cli_integer)
    parser.add_argument("--expected-modules", type=_positive_cli_integer)
    parser.add_argument("--expected-activation-records", type=_positive_cli_integer)
    parser.add_argument("--expected-weight-records", type=_positive_cli_integer)
    parser.add_argument("--expected-seed", type=int)
    parser.add_argument("--expected-record-format-version", type=_positive_cli_integer)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    try:
        result = verify_record(
            args.record_dir,
            max_selftest_relrmse=args.max_selftest_relrmse,
            expected_sample_invocations=args.expected_sample_invocations,
            expected_cfg_contexts=args.expected_cfg_contexts,
            expected_modules=args.expected_modules,
            expected_activation_records=args.expected_activation_records,
            expected_weight_records=args.expected_weight_records,
            expected_seed=args.expected_seed,
            expected_record_format_version=args.expected_record_format_version,
        )
    except Exception as exc:
        result = {
            "schema_version": 1,
            "record_dir": str(Path(args.record_dir).resolve()),
            "verdict": "FAIL",
            "failures": [f"verifier error: {type(exc).__name__}: {exc}"],
            "warnings": [],
            "metrics": {},
            "spotchecks": [],
        }

    metrics = result["metrics"]
    if metrics:
        print(
            "[verify] "
            f"selftests={metrics.get('selftests', 0)} "
            f"finite={metrics.get('finite_selftests', 0)} "
            f"nonfinite={metrics.get('nonfinite_selftests', 0)} "
            f"modules={metrics.get('modules', 0)} "
            f"cfg_contexts={metrics.get('cfg_contexts', 0)} "
            f"validated_records="
            f"{metrics.get('finite_bound_validated_sample_files', 0)}+"
            f"{metrics.get('finite_bound_validated_weight_files', 0)}"
        )
    for spotcheck in result["spotchecks"]:
        print(
            f"[verify] decode {spotcheck['path']}: "
            f"shape={tuple(spotcheck['shape'])} absmax={spotcheck['absmax']:.4f}"
        )
    for failure in result["failures"]:
        print(f"[verify] FAIL: {failure}", file=sys.stderr)
    print(f"[verify] verdict={result['verdict']}")

    if args.out_json:
        output_path = Path(args.out_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"[verify] wrote {output_path}")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
