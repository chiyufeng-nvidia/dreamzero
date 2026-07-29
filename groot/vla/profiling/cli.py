"""Command-line entry point for DreamZero profiling and evidence tools."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

from . import profiling_root, repository_root
from .artifact_digest import ArtifactDigestError, build_digest_document


_SCRIPT_ENTRIES = {
    "semantic": "kv_refill_nvfp4/semantic_probe.py",
    "build-engine": "kv_refill_nvfp4/build_engine_unified.py",
    "golden": "kv_refill_nvfp4/golden_unified.py",
    "serving-sim": "kv_refill_nvfp4/serving_sim.py",
    "serve": "kv_refill_nvfp4/serve_launcher_unified.py",
    "analyze-nsys": "kv_refill_nvfp4/profiling/analyze_nsys_unified.py",
    "analyze-ncu": "kv_refill_nvfp4/profiling/analyze_ncu_unified.py",
    "report-metrics": "kv_refill_nvfp4/profiling/report_metrics.py",
    "extract-traces": "extract_layer_inputs/extract_dit_traces.py",
    "extract-nvfp4": "extract_layer_inputs/extract_nvfp4_samples.py",
    "verify-nvfp4": "extract_layer_inputs/verify_nvfp4_record.py",
}

_SLURM_ENTRIES = {
    "semantic": "kv_refill_nvfp4/slurm/probe_semantic.sbatch",
    "build-engine": "kv_refill_nvfp4/slurm/export_build_unified.sbatch",
    "golden": "kv_refill_nvfp4/slurm/golden_unified.sbatch",
    "serving-sim": "kv_refill_nvfp4/slurm/serving_sim.sbatch",
    "prompt-cache-ab": "kv_refill_nvfp4/slurm/prompt_cache_serving_sim.sbatch",
    "serve": "kv_refill_nvfp4/slurm/serve_unified.sbatch",
    "profile-nsys": "kv_refill_nvfp4/slurm/profile_nsys_unified.sbatch",
    "profile-ncu": "kv_refill_nvfp4/slurm/profile_ncu_unified.sbatch",
    "extract-traces": "extract_layer_inputs/slurm/extract_traces.sbatch",
    "extract-nvfp4": "extract_layer_inputs/slurm/extract_nvfp4.sbatch",
}


def resolve_entry(kind: str, *, slurm: bool = False) -> Path:
    table = _SLURM_ENTRIES if slurm else _SCRIPT_ENTRIES
    try:
        path = profiling_root() / table[kind]
    except KeyError as error:
        raise ValueError(f"unknown {'Slurm ' if slurm else ''}entry kind: {kind}") from error
    if not path.is_file():
        raise ValueError(f"profiling entry script is missing: {path}")
    return path


def _run_script(kind: str, arguments: list[str]) -> int:
    path = resolve_entry(kind)
    previous = sys.argv
    inserted = str(path.parent)
    try:
        sys.path.insert(0, inserted)
        sys.argv = [str(path), *arguments]
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exit_status:
        if exit_status.code is None:
            return 0
        if isinstance(exit_status.code, int):
            return exit_status.code
        print(exit_status.code, file=sys.stderr)
        return 1
    finally:
        sys.argv = previous
        if sys.path and sys.path[0] == inserted:
            del sys.path[0]
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("root", help="print the DreamZero repository root")
    entry = subparsers.add_parser("entry", help="print a tracked profiling entry path")
    entry.add_argument("kind", choices=sorted(set(_SCRIPT_ENTRIES) | set(_SLURM_ENTRIES)))
    entry.add_argument("--slurm", action="store_true")

    run = subparsers.add_parser("run", help="run a tracked Python profiling entry")
    run.add_argument("kind", choices=sorted(_SCRIPT_ENTRIES))
    run.add_argument("arguments", nargs=argparse.REMAINDER)

    digest = subparsers.add_parser(
        "artifact-digest", help="write a portable profiling-input digest"
    )
    digest.add_argument("--workspace", type=Path, required=True)
    digest.add_argument("--artifact-id", required=True)
    digest.add_argument("--path", type=Path, required=True)
    digest.add_argument("--exclude", action="append", default=[])
    digest.add_argument("--expected-sha256")
    digest.add_argument("--output", type=Path, required=True)

    ncu_selector = subparsers.add_parser(
        "validate-ncu-selector", help="validate an NSys selector inventory"
    )
    ncu_selector.add_argument("--contract", type=Path, required=True)
    ncu_selector.add_argument("--selector-profile-dir", type=Path, required=True)
    ncu_selector.add_argument("--target-id", required=True)
    ncu_selector.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "root":
            print(repository_root())
        elif args.command == "entry":
            print(resolve_entry(args.kind, slurm=args.slurm))
        elif args.command == "run":
            return _run_script(args.kind, args.arguments)
        elif args.command == "artifact-digest":
            document = build_digest_document(
                workspace=args.workspace,
                artifact_id=args.artifact_id,
                path=args.path,
                exclude=tuple(args.exclude),
            )
            if args.expected_sha256 and document.result.sha256 != args.expected_sha256:
                raise ArtifactDigestError(
                    f"{args.artifact_id} digest mismatch: expected "
                    f"{args.expected_sha256}, got {document.result.sha256}"
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(document.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(document.result.sha256)
        else:
            from .ncu_campaign import validate_target_selector_inventory, write_campaign

            payload = validate_target_selector_inventory(
                args.contract,
                args.selector_profile_dir,
                args.target_id,
            )
            write_campaign(args.output, payload)
    except (ArtifactDigestError, OSError, ValueError) as error:
        parser.exit(2, f"FATAL: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
