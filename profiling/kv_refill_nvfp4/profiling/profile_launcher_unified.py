#!/usr/bin/env python
"""torchrun entrypoint: unified-engine serve + profiling annotations.

Order matters (LESSONS.md: method-replacing patches orphan annotations):
  1. import serve_launcher_unified  -> applies the unified-engine patches
     (post_initialize engine load, _run_diffusion_steps replacement), env-gated
     on DZ_UNIFIED_ENGINE exactly as in the serving campaigns.
  2. dz_profile_hooks_unified.install() -> wraps the (already-patched) methods
     with record_function + NVTX ranges.
  3. runpy the stock serve. The serve's own _DZProfiler (PROFILE=nsys,
     PROFILE_WARMUP/PROFILE_ACTIVE) owns the cudaProfilerStart/Stop window and
     the outer ranges.  Profiling jobs may label them action_chunk{i} by setting
     PROFILE_RANGE_PREFIX/PROFILE_INDEX_OFFSET so the separate initialization
     inference is not confused with an action chunk.

Usage (identical CLI to the serve):
  torchrun --standalone --nproc_per_node=N profile_launcher_unified.py \
      --port P --enable-dit-cache --model-path CKPT
"""
import os
import json
import subprocess
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)  # kv_refill_nvfp4
sys.path.insert(0, _HERE)
sys.path.insert(0, _PKG)

import profile_graceful_shutdown as graceful_shutdown  # noqa: E402


_EXPECTED_WORLD_SIZE_ENV = "PROFILE_EXPECTED_WORLD_SIZE"
_ALLOWED_EXPECTED_WORLD_SIZES = frozenset({1, 2})


def _graceful_shutdown_requested() -> bool:
    """Enable the SIGUSR1 protocol only for an explicit NSys launch."""

    if graceful_shutdown.INTENT_PATH_ENV not in os.environ:
        return False
    if os.environ.get("PROFILE") != "nsys":
        raise RuntimeError(
            f"{graceful_shutdown.INTENT_PATH_ENV} requires PROFILE=nsys"
        )
    return True


def _expected_profile_world_size() -> int:
    """Return the explicit profiling rank contract.

    The deployment-faithful default remains two ranks.  A profiling harness may
    opt into the one-rank diagnostic contract only by setting the environment
    variable to the exact string ``"1"``.  Reject every other spelling/value so
    a stale or malformed environment cannot silently change rank semantics.
    """

    raw = os.environ.get(_EXPECTED_WORLD_SIZE_ENV)
    if raw is None:
        return 2
    if raw not in {"1", "2"}:
        raise RuntimeError(
            f"{_EXPECTED_WORLD_SIZE_ENV} must be exactly '1' or '2' "
            f"(got {raw!r})"
        )
    expected = int(raw)
    if expected not in _ALLOWED_EXPECTED_WORLD_SIZES:  # defensive invariant
        raise RuntimeError(f"unsupported profiling world size: {expected}")
    return expected


def _record_rank_device_identity() -> dict[str, object]:
    """Pin this worker and persist the physical GPU identity it actually uses.

    ``torchrun`` supplies one ``LOCAL_RANK`` per worker, but merely setting
    ``CUDA_VISIBLE_DEVICES`` does not prove that every worker selected the
    intended distinct device.  Set the rank-local device before the stock
    server starts, then bind the logical CUDA ordinal to the physical UUID
    reported by ``nvidia-smi``.  The batch wrapper reconciles all expected rank
    records before accepting the capture.
    """

    import torch

    expected_world_size = _expected_profile_world_size()
    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("torchrun rank identity is missing or invalid") from exc
    expected_ranks = range(expected_world_size)
    if (
        world_size != expected_world_size
        or rank not in expected_ranks
        or local_rank not in expected_ranks
        or rank != local_rank
    ):
        raise RuntimeError(
            "DreamZero profiling rank contract mismatch: "
            f"expected_world_size={expected_world_size}, "
            f"rank={rank}, local_rank={local_rank}, world_size={world_size}; "
            "this single-node launcher requires rank == local_rank in "
            f"0..{expected_world_size - 1}"
        )

    visible = [
        token.strip()
        for token in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if token.strip()
    ]
    if len(visible) != expected_world_size or len(set(visible)) != expected_world_size:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must identify exactly "
            f"{expected_world_size} distinct physical GPU selector"
            f"{'s' if expected_world_size != 1 else ''} (got {visible!r})"
        )
    physical_selector = visible[local_rank]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the profiling worker")
    visible_device_count = int(torch.cuda.device_count())
    if visible_device_count != expected_world_size:
        raise RuntimeError(
            "CUDA runtime visible-device count does not match the profiling "
            f"contract (expected {expected_world_size}, got {visible_device_count})"
        )
    torch.cuda.set_device(local_rank)
    logical_device = int(torch.cuda.current_device())
    if logical_device != local_rank:
        raise RuntimeError(
            f"rank {rank} selected logical CUDA device {logical_device}, "
            f"expected local rank {local_rank}"
        )
    torch_name = str(torch.cuda.get_device_name(logical_device))

    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            physical_selector,
            "--query-gpu=uuid,name",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if completed.returncode != 0 or len(rows) != 1 or "," not in rows[0]:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"cannot resolve rank {rank} physical GPU {physical_selector!r}: {detail}"
        )
    gpu_uuid, nvidia_name = (part.strip() for part in rows[0].split(",", 1))
    if not gpu_uuid.startswith("GPU-") or not nvidia_name:
        raise RuntimeError(
            f"rank {rank} received an invalid nvidia-smi identity row: {rows[0]!r}"
        )
    if torch_name != nvidia_name:
        raise RuntimeError(
            f"rank {rank} CUDA/nvidia-smi device-name mismatch: "
            f"torch={torch_name!r}, nvidia-smi={nvidia_name!r}"
        )

    record: dict[str, object] = {
        "schema_version": 1,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "expected_world_size": expected_world_size,
        "pid": os.getpid(),
        "logical_cuda_device": logical_device,
        "cuda_visible_selector": physical_selector,
        "gpu_uuid": gpu_uuid,
        "device_name": nvidia_name,
    }
    profile_dir = os.environ.get("PROFILE_DIR")
    if not profile_dir:
        raise RuntimeError("PROFILE_DIR is required for rank/device provenance")
    destination = os.path.join(profile_dir, f"rank_device_{rank}.json")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(destination, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record


def _local_profile_window_done() -> bool:
    """Read only this worker's profiler completion bit at signal time."""

    from groot.vla.model.n1_5 import sim_policy

    return getattr(sim_policy, "_DZPROF").done is True


def _main(*, graceful_exit_enabled: bool) -> int:
    # These imports intentionally occur only after __main__ blocks SIGUSR1.
    # PyTorch/Gloo worker threads therefore inherit the blocked mask, allowing
    # the dedicated sigwait watcher to exit even when the main thread is inside
    # a long-running distributed C call.
    import runpy

    import serve_launcher_unified  # noqa: F401  (applies unified patches)
    from common import DZ_ROOT

    import dz_profile_hooks_unified

    dz_profile_hooks_unified.install()

    _DEVICE_IDENTITY = _record_rank_device_identity()
    _PROFILE_DIR = os.environ.get("PROFILE_DIR")
    if not _PROFILE_DIR:
        raise RuntimeError("PROFILE_DIR is required for graceful shutdown")
    _RANK_DEVICE_PATH = os.path.join(
        _PROFILE_DIR,
        f"rank_device_{_DEVICE_IDENTITY['rank']}.json",
    )
    if graceful_exit_enabled:
        graceful_shutdown.install_sigusr1_shutdown_watcher(
            rank_device_identity=_DEVICE_IDENTITY,
            rank_device_path=Path(_RANK_DEVICE_PATH),
            profiler_done=_local_profile_window_done,
        )
    print(
        f"[profile-process] rank={os.environ.get('RANK', '?')} "
        f"pid={os.getpid()} local_rank={os.environ.get('LOCAL_RANK', '?')} "
        f"gpu_uuid={_DEVICE_IDENTITY['gpu_uuid']} "
        f"device_name={_DEVICE_IDENTITY['device_name']}",
        flush=True,
    )
    _TARGET = os.path.join(DZ_ROOT, "socket_test_optimized_AR.py")
    sys.argv[0] = _TARGET
    runpy.run_path(_TARGET, run_name="__main__")
    return 0


if __name__ == "__main__":
    _GRACEFUL_EXIT_ENABLED = _graceful_shutdown_requested()
    if _GRACEFUL_EXIT_ENABLED:
        graceful_shutdown.block_sigusr1_for_sigwait()
    raise SystemExit(_main(graceful_exit_enabled=_GRACEFUL_EXIT_ENABLED))
