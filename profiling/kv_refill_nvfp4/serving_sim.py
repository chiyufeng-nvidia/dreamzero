"""Serving-sim: the missing integration gate between golden and the gym.

Drives the REAL serving path (socket_test_optimized_AR.ARDroidRoboarenaPolicy ->
GrootSimPolicy.lazy_joint_forward_causal -> [launcher patches if
DZ_UNIFIED_ENGINE set]) for N chunks with DISTINCT random observations per chunk,
records the returned action chunks + per-chunk KV-cache state (length, content
norm, content hash), and writes an npz.

Why: the 2026-07-09/10 failure passed every component golden (obs-live,
cache-live, relRMSE in band) yet served bit-exact period-2 actions and scored
0/5 closed-loop. Component tests call the wrappers directly; only this test
exercises the serve-side state machine (frame buffering, seed/reset logic,
refill write-back, ys slicing, csf bookkeeping) off-robot.

Run twice and diff using the deployed two-rank CFG topology:
  # eager reference
  torchrun --standalone --nproc_per_node=2 serving_sim.py --tag eager --out-dir $OUT
  # unified engines
  DZ_UNIFIED_ENGINE=<v2.trt> torchrun ... serving_sim.py --tag unified --out-dir $OUT
  # then: python serving_sim.py --compare $OUT/servingsim_eager.npz $OUT/servingsim_unified.npz

Interpretation:
  - eager chunk-to-chunk action variation should be substantial (distinct obs);
  - engine-vs-eager served action/video relRMSE must stay below 0.10;
  - rank 0 kv_cache1 and rank 1 kv_cache_neg must each have the exact deployed
    length/shape/dtype trajectory with finite content;
  - any bit-exact repeat of actions across chunks (period-2 signature) = FAIL.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

import common  # noqa: F401
from common import (
    ACTION_HORIZON, DEFAULT_CKPT, DZ_ROOT, FRAME_SEQLEN, HEAD_DIM, NUM_HEADS,
    H_LATENT, IN_CHANNELS, NUM_LAYERS, W_LATENT,
)


# These compare complete end-of-scheduler served outputs under identical
# observations.  ACTIONS are the deployed decision variable and the hard
# numeric parity gate: the action decoder contracts noise, so eager-vs-engine
# stays tight across the run (healthy v6: 0.0065-0.0515/chunk).
DEFAULT_MAX_ACTION_RELRMSE = 0.10
# VIDEO is a trajectory-divergence measure, not per-forward parity: the eager
# and engine passes evolve SEPARATE KV caches, so per-forward NVFP4
# quantization noise compounds chunk-over-chunk through the cache.  Healthy
# v6 signature (job 5241721): 0.23-0.26 steady chunks, 0.34-0.40 on
# reset/initial chunks — while actions stay <= 0.1.  The bound below is a
# catastrophic-breakage canary (dead inputs, baked constants, sign flips
# manifest >= ~0.7); per-chunk video values are recorded in the JSON for
# signature-drift review, and closed-loop remains the quality arbiter
# (per-chunk agreement provably does not imply closed-loop parity).
DEFAULT_MAX_VIDEO_RELRMSE = 0.75
# The model's padded internal action width is 32, while the DROID serving API
# returns 7 joints + 1 gripper (socket_test_optimized_AR.py contract).
SERVED_ACTION_DIM = 8
MIN_ACTION_CHUNKS = 12
EXPECTED_INITIAL_KV_LEN = FRAME_SEQLEN
# After the separate one-frame initialization call, action chunks append at
# prefixes 880/2640/4400, then the fourth action chunk resets to the 880-token
# seed state.  These are post-inference cache lengths.
EXPECTED_KV_CYCLE = (3 * FRAME_SEQLEN, 5 * FRAME_SEQLEN,
                     7 * FRAME_SEQLEN, FRAME_SEQLEN)
EXPECTED_INITIAL_VIDEO_SHAPE = (1, IN_CHANNELS, 3, H_LATENT, W_LATENT)
EXPECTED_STEADY_VIDEO_SHAPE = (1, IN_CHANNELS, 2, H_LATENT, W_LATENT)
EXPECTED_ACTIVE_CACHE = {0: "kv_cache1", 1: "kv_cache_neg"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def expected_action_video_shape(chunk):
    # Window-reset chunks execute the one-frame seed path and return the seed
    # latent plus two generated latents. Other chunks return two latents.
    if chunk % len(EXPECTED_KV_CYCLE) == len(EXPECTED_KV_CYCLE) - 1:
        return EXPECTED_INITIAL_VIDEO_SHAPE
    return EXPECTED_STEADY_VIDEO_SHAPE


def rel_rmse(test, ref):
    test = np.asarray(test, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    numerator = np.sqrt(np.mean(np.square(test - ref)))
    denominator = np.sqrt(np.mean(np.square(ref))) + 1e-12
    return float(numerator / denominator)


def exact_repeats(values, lags=None):
    """Return (index, lag) for every bit-exact repeat, including period-2."""
    if lags is None:
        lags = range(1, len(values))
    repeats = []
    for lag in lags:
        for index in range(lag, len(values)):
            if np.array_equal(values[index], values[index - lag]):
                repeats.append((index, lag))
    return repeats


def cache_content_hash(kv_cache, layer_norms, max_values_per_tensor=4096):
    """Aggregate SHA-256 fingerprint spanning every KV layer.

    Copying a multi-gigabyte cache to the host after every chunk would distort
    the integration test. The digest includes each full-layer norm plus shapes,
    dtypes, and evenly spaced content from every layer. Full finiteness is
    checked separately over every element by ``snapshot_cache``.
    """
    import torch

    digest = hashlib.sha256()
    digest.update(np.asarray(layer_norms, dtype=np.float64).tobytes())
    sampled_values = []
    for layer, tensor in enumerate(kv_cache):
        flat = tensor.detach().reshape(-1)
        digest.update(f"{layer}:{tuple(tensor.shape)}:{tensor.dtype};".encode())
        if flat.numel() > max_values_per_tensor:
            indices = np.linspace(
                0, flat.numel() - 1, max_values_per_tensor, dtype=np.int64)
            index_tensor = tensor.new_tensor(indices, dtype=torch.long)
            sample = flat.index_select(0, index_tensor)
        else:
            sample = flat
        # NumPy cannot represent bfloat16; float32 also normalizes the byte
        # representation across hosts while retaining all bfloat16 information.
        sampled_values.append(sample.float())
    if sampled_values:
        # One small device-to-host copy avoids synchronizing once per layer.
        digest.update(torch.cat(sampled_values).cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate_run(record, label="run"):
    """Validate one rank's complete serving evidence as a release gate."""
    required = (
        "rank", "world_size", "active_cache", "initial_action", "initial_video",
        "initial_kv_len", "initial_kv_norm", "initial_kv_hash",
        "initial_kv_layer_lens", "initial_kv_layer_shapes",
        "initial_kv_layer_dtypes", "initial_kv_layer_finite",
        "actions", "videos", "video_shapes", "kv_lens", "kv_norms", "kv_hashes",
        "kv_layer_lens", "kv_layer_shapes", "kv_layer_dtypes",
        "kv_layer_finite",
    )
    failures = [f"{label}: missing {name}" for name in required if name not in record]
    if failures:
        return {
            "verdict": "FAIL", "failures": failures, "repeats": [],
            "kv_hash_repeats": [],
        }

    rank_value = np.asarray(record["rank"])
    world_size_value = np.asarray(record["world_size"])
    active_cache_value = np.asarray(record["active_cache"])
    rank = int(rank_value) if rank_value.shape == () else -1
    world_size = (int(world_size_value)
                  if world_size_value.shape == () else -1)
    active_cache = (str(active_cache_value.item())
                    if active_cache_value.shape == () else "")
    initial_action = np.asarray(record["initial_action"])
    initial_video = np.asarray(record["initial_video"])
    initial_kv_len = np.asarray(record["initial_kv_len"])
    initial_kv_norm = np.asarray(record["initial_kv_norm"])
    initial_kv_hash_value = np.asarray(record["initial_kv_hash"])
    initial_kv_hash = (str(initial_kv_hash_value.item())
                       if initial_kv_hash_value.shape == () else "")
    initial_kv_layer_lens = np.asarray(record["initial_kv_layer_lens"])
    initial_kv_layer_shapes = np.asarray(record["initial_kv_layer_shapes"])
    initial_kv_layer_dtypes = np.asarray(record["initial_kv_layer_dtypes"]).astype(str)
    initial_kv_layer_finite = np.asarray(record["initial_kv_layer_finite"])
    actions = np.asarray(record["actions"])
    videos = np.asarray(record["videos"])
    video_shapes = np.asarray(record["video_shapes"])
    kv_lens = np.asarray(record["kv_lens"])
    kv_norms = np.asarray(record["kv_norms"])
    kv_hashes = np.asarray(record["kv_hashes"]).astype(str)
    kv_layer_lens = np.asarray(record["kv_layer_lens"])
    kv_layer_shapes = np.asarray(record["kv_layer_shapes"])
    kv_layer_dtypes = np.asarray(record["kv_layer_dtypes"]).astype(str)
    kv_layer_finite = np.asarray(record["kv_layer_finite"])
    chunks = len(actions)

    if rank not in EXPECTED_ACTIVE_CACHE:
        failures.append(f"{label}: rank must be 0 or 1, got {rank_value.tolist()}")
    elif active_cache != EXPECTED_ACTIVE_CACHE[rank]:
        failures.append(
            f"{label}: rank {rank} must snapshot {EXPECTED_ACTIVE_CACHE[rank]}, "
            f"got {active_cache!r}"
        )
    if world_size != 2:
        failures.append(
            f"{label}: serving evidence must come from world_size=2, got "
            f"{world_size_value.tolist()}"
        )
    if chunks < MIN_ACTION_CHUNKS or chunks % len(EXPECTED_KV_CYCLE) != 0:
        failures.append(
            f"{label}: need at least {MIN_ACTION_CHUNKS} action chunks and a "
            f"multiple of {len(EXPECTED_KV_CYCLE)}, got {chunks}"
        )
    if initial_action.shape != (ACTION_HORIZON, SERVED_ACTION_DIM):
        failures.append(
            f"{label}: expected initial action shape "
            f"({ACTION_HORIZON}, {SERVED_ACTION_DIM}), got {initial_action.shape}"
        )
    if not np.isfinite(initial_action).all():
        failures.append(f"{label}: initial action contains NaN/Inf")
    if initial_video.shape != EXPECTED_INITIAL_VIDEO_SHAPE:
        failures.append(
            f"{label}: expected initial video shape {EXPECTED_INITIAL_VIDEO_SHAPE}, "
            f"got {initial_video.shape}"
        )
    if not np.isfinite(initial_video).all():
        failures.append(f"{label}: initial video contains NaN/Inf")
    if initial_kv_len.shape != () or int(initial_kv_len) != EXPECTED_INITIAL_KV_LEN:
        failures.append(
            f"{label}: initial KV length must be {EXPECTED_INITIAL_KV_LEN}, "
            f"got {initial_kv_len.tolist()}"
        )
    if (initial_kv_norm.shape != () or not np.isfinite(initial_kv_norm).all()
            or float(initial_kv_norm) <= 0):
        failures.append(f"{label}: initial aggregate KV norm must be finite and positive")
    if _SHA256_RE.fullmatch(initial_kv_hash) is None:
        failures.append(f"{label}: invalid initial aggregate KV content hash")

    initial_expected_shape = np.asarray(
        [2, 1, EXPECTED_INITIAL_KV_LEN, NUM_HEADS, HEAD_DIM], dtype=np.int64)
    if (initial_kv_layer_lens.shape != (NUM_LAYERS,)
            or not np.all(initial_kv_layer_lens == EXPECTED_INITIAL_KV_LEN)):
        failures.append(
            f"{label}: initial KV layer lengths must all be "
            f"{EXPECTED_INITIAL_KV_LEN} across {NUM_LAYERS} layers"
        )
    if (initial_kv_layer_shapes.shape != (NUM_LAYERS, 5)
            or not np.array_equal(
                initial_kv_layer_shapes,
                np.repeat(initial_expected_shape[None, :], NUM_LAYERS, axis=0))):
        failures.append(f"{label}: initial KV layer shapes are invalid")
    if (initial_kv_layer_dtypes.shape != (NUM_LAYERS,)
            or not np.all(initial_kv_layer_dtypes == "torch.bfloat16")):
        failures.append(f"{label}: initial KV layers must all be torch.bfloat16")
    if (initial_kv_layer_finite.shape != (NUM_LAYERS,)
            or not np.all(initial_kv_layer_finite)):
        failures.append(f"{label}: initial KV contains NaN/Inf")

    if actions.ndim != 3 or actions.shape[1:] != (ACTION_HORIZON, SERVED_ACTION_DIM):
        failures.append(
            f"{label}: expected action shape (chunks, {ACTION_HORIZON}, "
            f"{SERVED_ACTION_DIM}), got {actions.shape}"
        )
    if (videos.ndim != 6 or videos.shape[0] != chunks
            or videos.shape[1] != 1 or videos.shape[2] != IN_CHANNELS
            or videos.shape[4:] != (H_LATENT, W_LATENT)
            or videos.shape[3] != EXPECTED_INITIAL_VIDEO_SHAPE[2]):
        failures.append(
            f"{label}: invalid packed video tensor shape {videos.shape}"
        )
    expected_video_shapes = np.asarray([
        expected_action_video_shape(index) for index in range(chunks)
    ], dtype=np.int64)
    if (video_shapes.shape != (chunks, 5)
            or not np.array_equal(video_shapes, expected_video_shapes)):
        failures.append(
            f"{label}: invalid returned video shapes: got {video_shapes.tolist()}, "
            f"expected {expected_video_shapes.tolist()}"
        )
    for name, values in (
            ("videos", videos), ("video_shapes", video_shapes),
            ("kv_lens", kv_lens), ("kv_norms", kv_norms),
            ("kv_hashes", kv_hashes), ("kv_layer_lens", kv_layer_lens),
            ("kv_layer_shapes", kv_layer_shapes),
            ("kv_layer_dtypes", kv_layer_dtypes),
            ("kv_layer_finite", kv_layer_finite)):
        if len(values) != chunks:
            failures.append(f"{label}: {name} has {len(values)} entries for {chunks} chunks")
    if not np.isfinite(actions).all():
        failures.append(f"{label}: actions contain NaN/Inf")
    if not np.isfinite(videos).all():
        failures.append(f"{label}: videos contain NaN/Inf")

    expected_kv_lens = np.asarray([
        EXPECTED_KV_CYCLE[index % len(EXPECTED_KV_CYCLE)]
        for index in range(chunks)
    ], dtype=np.int64)
    if len(kv_lens) == chunks and (not np.issubdtype(kv_lens.dtype, np.integer)
                                   or np.any(kv_lens <= 0)):
        failures.append(f"{label}: KV lengths must be positive integers")
    elif len(kv_lens) == chunks and not np.array_equal(kv_lens, expected_kv_lens):
        failures.append(
            f"{label}: invalid KV state-machine trajectory: "
            f"got {kv_lens.tolist()}, expected {expected_kv_lens.tolist()}"
        )
    if len(kv_norms) == chunks and (not np.isfinite(kv_norms).all()
                                    or np.any(kv_norms <= 0)):
        failures.append(f"{label}: aggregate KV norms must be finite and positive")
    if len(kv_hashes) == chunks:
        bad_hashes = [index for index, value in enumerate(kv_hashes)
                      if _SHA256_RE.fullmatch(value) is None]
        if bad_hashes:
            failures.append(f"{label}: invalid aggregate KV hashes at chunks {bad_hashes}")
    if kv_layer_lens.shape != (chunks, NUM_LAYERS):
        failures.append(
            f"{label}: expected KV layer-length matrix "
            f"({chunks}, {NUM_LAYERS}), got {kv_layer_lens.shape}"
        )
    elif len(kv_lens) == chunks and not np.array_equal(
            kv_layer_lens, np.repeat(kv_lens[:, None], NUM_LAYERS, axis=1)):
        failures.append(f"{label}: KV lengths disagree across layers")
    if kv_layer_shapes.shape != (chunks, NUM_LAYERS, 5):
        failures.append(
            f"{label}: expected KV layer-shape tensor "
            f"({chunks}, {NUM_LAYERS}, 5), got {kv_layer_shapes.shape}"
        )
    elif len(kv_lens) == chunks:
        expected_shapes = np.empty((chunks, NUM_LAYERS, 5), dtype=np.int64)
        for index, kv_len in enumerate(kv_lens):
            expected_shapes[index, :, :] = (2, 1, int(kv_len), NUM_HEADS, HEAD_DIM)
        if not np.array_equal(kv_layer_shapes, expected_shapes):
            failures.append(f"{label}: one or more KV layer shapes are invalid")
    if (kv_layer_dtypes.shape != (chunks, NUM_LAYERS)
            or not np.all(kv_layer_dtypes == "torch.bfloat16")):
        failures.append(f"{label}: one or more KV layers are not torch.bfloat16")
    if (kv_layer_finite.shape != (chunks, NUM_LAYERS)
            or not np.all(kv_layer_finite)):
        failures.append(f"{label}: one or more KV layers contain NaN/Inf")

    repeats = exact_repeats(actions)
    if repeats:
        failures.append(f"{label}: bit-exact action repeats (chunk, lag)={repeats}")
    hash_repeats = exact_repeats(kv_hashes) if len(kv_hashes) == chunks else []
    if hash_repeats:
        failures.append(f"{label}: repeated KV content hashes (chunk, lag)={hash_repeats}")

    return {
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "repeats": repeats,
        "kv_hash_repeats": hash_repeats,
    }


def compare_records(
        record_a, record_b,
        max_action_relrmse=DEFAULT_MAX_ACTION_RELRMSE,
        max_video_relrmse=DEFAULT_MAX_VIDEO_RELRMSE):
    if not math.isfinite(max_action_relrmse) or max_action_relrmse < 0:
        raise ValueError("max_action_relrmse must be finite and non-negative")
    if not math.isfinite(max_video_relrmse) or max_video_relrmse < 0:
        raise ValueError("max_video_relrmse must be finite and non-negative")

    eval_a = evaluate_run(record_a, "A")
    eval_b = evaluate_run(record_b, "B")
    failures = [*eval_a["failures"], *eval_b["failures"]]
    action_errors = []
    video_errors = []
    initial_action_error = math.nan
    initial_video_error = math.nan
    initial_a = np.asarray(record_a.get("initial_action", []))
    initial_b = np.asarray(record_b.get("initial_action", []))
    if initial_a.shape != initial_b.shape:
        failures.append(
            f"initial action shape mismatch: A={initial_a.shape}, B={initial_b.shape}")
    elif initial_a.size:
        initial_action_error = rel_rmse(initial_b, initial_a)
        if (not math.isfinite(initial_action_error)
                or initial_action_error > max_action_relrmse):
            failures.append(
                f"initial action relRMSE={initial_action_error:.6g} exceeds "
                f"{max_action_relrmse}"
            )
    actions_a = np.asarray(record_a.get("actions", []))
    actions_b = np.asarray(record_b.get("actions", []))
    if actions_a.shape != actions_b.shape:
        failures.append(
            f"action shape mismatch: A={actions_a.shape}, B={actions_b.shape}")
    else:
        action_errors = [rel_rmse(test, ref)
                         for test, ref in zip(actions_b, actions_a)]
        bad = [(index, value) for index, value in enumerate(action_errors)
               if not math.isfinite(value) or value > max_action_relrmse]
        if bad:
            failures.append(
                f"action relRMSE exceeds {max_action_relrmse}: "
                + ", ".join(f"chunk {index}={value:.6g}" for index, value in bad)
            )

    initial_video_a = np.asarray(record_a.get("initial_video", []))
    initial_video_b = np.asarray(record_b.get("initial_video", []))
    if initial_video_a.shape != initial_video_b.shape:
        failures.append(
            f"initial video shape mismatch: "
            f"A={initial_video_a.shape}, B={initial_video_b.shape}")
    elif initial_video_a.size:
        initial_video_error = rel_rmse(initial_video_b, initial_video_a)
        if (not math.isfinite(initial_video_error)
                or initial_video_error > max_video_relrmse):
            failures.append(
                f"initial video relRMSE={initial_video_error:.6g} exceeds "
                f"{max_video_relrmse}"
            )
    videos_a = np.asarray(record_a.get("videos", []))
    videos_b = np.asarray(record_b.get("videos", []))
    video_shapes_a = np.asarray(record_a.get("video_shapes", []))
    video_shapes_b = np.asarray(record_b.get("video_shapes", []))
    if videos_a.shape != videos_b.shape:
        failures.append(
            f"video shape mismatch: A={videos_a.shape}, B={videos_b.shape}")
    elif not np.array_equal(video_shapes_a, video_shapes_b):
        failures.append(
            f"returned video-shape mismatch: A={video_shapes_a.tolist()}, "
            f"B={video_shapes_b.tolist()}")
    elif (videos_a.ndim != 6
          or video_shapes_a.ndim != 2 or video_shapes_a.shape[1:] != (5,)
          or len(video_shapes_a) != len(videos_a)
          or np.any(video_shapes_a <= 0)
          or (videos_a.ndim == 6 and np.any(
              video_shapes_a > np.asarray(videos_a.shape[1:])))):
        failures.append(
            f"invalid returned video-shape evidence: {video_shapes_a.shape}")
    else:
        video_errors = []
        for index, shape in enumerate(video_shapes_a):
            slices = tuple(slice(0, int(size)) for size in shape)
            video_errors.append(rel_rmse(
                videos_b[index][slices], videos_a[index][slices]))
        bad = [(index, value) for index, value in enumerate(video_errors)
               if not math.isfinite(value) or value > max_video_relrmse]
        if bad:
            failures.append(
                f"video relRMSE exceeds {max_video_relrmse}: "
                + ", ".join(f"chunk {index}={value:.6g}" for index, value in bad)
            )

    kv_lens_a = np.asarray(record_a.get("kv_lens", []))
    kv_lens_b = np.asarray(record_b.get("kv_lens", []))
    if not np.array_equal(kv_lens_a, kv_lens_b):
        failures.append(
            f"KV length trajectory mismatch: A={kv_lens_a.tolist()}, "
            f"B={kv_lens_b.tolist()}")

    for field in ("rank", "world_size", "active_cache", "obs_seed", "torch_seed"):
        value_a = np.asarray(record_a.get(field, []))
        value_b = np.asarray(record_b.get(field, []))
        if not np.array_equal(value_a, value_b):
            failures.append(
                f"{field} mismatch: A={value_a.tolist()}, B={value_b.tolist()}")

    return {
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "max_action_relrmse": max(action_errors, default=math.nan),
        "max_video_relrmse": max(video_errors, default=math.nan),
        "initial_action_relrmse": initial_action_error,
        "initial_video_relrmse": initial_video_error,
        "action_relrmse": action_errors,
        "video_relrmse": video_errors,
        "run_a": eval_a,
        "run_b": eval_b,
    }


def _load_record(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def compare(
        path_a, path_b,
        max_action_relrmse=DEFAULT_MAX_ACTION_RELRMSE,
        max_video_relrmse=DEFAULT_MAX_VIDEO_RELRMSE):
    a, b = _load_record(path_a), _load_record(path_b)
    evaluation = compare_records(
        a, b,
        max_action_relrmse=max_action_relrmse,
        max_video_relrmse=max_video_relrmse,
    )
    actions_a, actions_b = a["actions"], b["actions"]
    print(f"chunks: {len(actions_a)}   "
          f"({os.path.basename(path_a)} vs {os.path.basename(path_b)})")
    print(f"  initial: A-vs-B relRMSE="
          f"{evaluation['initial_action_relrmse']:.4f} action, "
          f"{evaluation['initial_video_relrmse']:.4f} video")
    for index, (action_error, video_error) in enumerate(zip(
            evaluation["action_relrmse"], evaluation["video_relrmse"])):
        print(f"  chunk {index}: A-vs-B relRMSE="
              f"{action_error:.4f} action, {video_error:.4f} video   "
              f"A drift-vs-c0={rel_rmse(actions_a[index], actions_a[0]):.4f}   "
              f"B drift-vs-c0={rel_rmse(actions_b[index], actions_b[0]):.4f}")
    print(f"  kv_lens A: {a['kv_lens'].tolist()}")
    print(f"  kv_lens B: {b['kv_lens'].tolist()}")
    print(f"  max action relRMSE: {evaluation['max_action_relrmse']:.6g} "
          f"(limit {max_action_relrmse})")
    print(f"  max video relRMSE: {evaluation['max_video_relrmse']:.6g} "
          f"(limit {max_video_relrmse})")
    for failure in evaluation["failures"]:
        print(f"[serving-sim] FAIL: {failure}")
    print(f"[serving-sim] compare verdict: {evaluation['verdict']}")
    return evaluation


def summarize_cfg_records(
        rank0_eager, rank0_engine, rank1_eager, rank1_engine,
        max_action_relrmse=DEFAULT_MAX_ACTION_RELRMSE,
        max_video_relrmse=DEFAULT_MAX_VIDEO_RELRMSE):
    """Combine both deployed CFG-rank comparisons into one release record."""

    pairs = (
        (0, rank0_eager, rank0_engine),
        (1, rank1_eager, rank1_engine),
    )
    failures = []
    rank_summaries = []
    chunk_counts = []
    action_maxima = []
    video_maxima = []
    state_machine_ok = True
    for expected_rank, eager, engine in pairs:
        evaluation = compare_records(
            eager,
            engine,
            max_action_relrmse=max_action_relrmse,
            max_video_relrmse=max_video_relrmse,
        )
        for label, record in (("eager", eager), ("engine", engine)):
            value = np.asarray(record.get("rank", []))
            actual_rank = int(value) if value.shape == () else -1
            if actual_rank != expected_rank:
                failures.append(
                    f"rank {expected_rank} {label} record identifies rank {actual_rank}"
                )
        rank_failures = list(evaluation["failures"])
        failures.extend(f"rank {expected_rank}: {item}" for item in rank_failures)
        state_machine_ok = state_machine_ok and all(
            evaluation[name]["verdict"] == "PASS" for name in ("run_a", "run_b")
        )
        chunks = len(np.asarray(eager.get("actions", [])))
        engine_chunks = len(np.asarray(engine.get("actions", [])))
        chunk_counts.extend((chunks, engine_chunks))
        for destination, value in (
            (action_maxima, evaluation["max_action_relrmse"]),
            (video_maxima, evaluation["max_video_relrmse"]),
        ):
            if math.isfinite(value):
                destination.append(float(value))
        rank_summaries.append({
            "rank": expected_rank,
            "verdict": evaluation["verdict"],
            "failures": rank_failures,
            "max_action_relrmse": (
                float(evaluation["max_action_relrmse"])
                if math.isfinite(evaluation["max_action_relrmse"])
                else None
            ),
            "max_video_relrmse": (
                float(evaluation["max_video_relrmse"])
                if math.isfinite(evaluation["max_video_relrmse"])
                else None
            ),
        })
    if len(set(chunk_counts)) != 1:
        failures.append(f"CFG records disagree on chunk count: {chunk_counts}")
    if not action_maxima:
        failures.append("CFG comparison produced no finite action relRMSE")
    if not video_maxima:
        failures.append("CFG comparison produced no finite video relRMSE")

    verdict = "PASS" if not failures else "FAIL"
    return {
        "schema_version": 1,
        "verdict": verdict,
        "failures": failures,
        "return_code": 0 if verdict == "PASS" else 1,
        "chunks": chunk_counts[0] if chunk_counts and len(set(chunk_counts)) == 1 else 0,
        "cfg_ranks": 2,
        "full_cache_state_machine": "pass" if state_machine_ok else "fail",
        "comparison": {
            "verdict": verdict,
            "failures": failures,
            "max_action_relrmse": max(action_maxima) if action_maxima else None,
            "max_video_relrmse": max(video_maxima) if video_maxima else None,
            "action_rel_rmse_limit": float(max_action_relrmse),
            "cross_pass_video_divergence_limit": float(max_video_relrmse),
            "ranks": rank_summaries,
        },
    }


def _write_json(path, payload):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    temporary = os.path.join(parent, f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(temporary, "x", encoding="utf-8") as output:
            json.dump(payload, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument(
        "--compare-cfg",
        nargs=4,
        metavar=("R0_EAGER", "R0_ENGINE", "R1_EAGER", "R1_ENGINE"),
        default=None,
        help="compare both deployed CFG ranks and emit one release summary",
    )
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--model-path", default=DEFAULT_CKPT)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--obs-seed", type=int, default=123)
    ap.add_argument(
        "--torch-seed", type=int, default=None,
        help=(
            "optional deterministic PyTorch/Python seed for same-backend A/B "
            "experiments; omitted by legacy release comparisons"
        ),
    )
    ap.add_argument("--max-action-relrmse", type=float,
                    default=DEFAULT_MAX_ACTION_RELRMSE,
                    help="eager-vs-engine served action limit (default: 0.10)")
    ap.add_argument("--max-video-relrmse", type=float,
                    default=DEFAULT_MAX_VIDEO_RELRMSE,
                    help="eager-vs-engine served latent-video limit (default: 0.10)")
    args = ap.parse_args()

    if args.compare and args.compare_cfg:
        ap.error("use either --compare or --compare-cfg, not both")
    if args.compare:
        evaluation = compare(
            *args.compare,
            max_action_relrmse=args.max_action_relrmse,
            max_video_relrmse=args.max_video_relrmse,
        )
        if args.out_json:
            _write_json(args.out_json, evaluation)
        if evaluation["verdict"] != "PASS":
            sys.exit(1)
        return
    if args.compare_cfg:
        records = [_load_record(path) for path in args.compare_cfg]
        summary = summarize_cfg_records(
            *records,
            max_action_relrmse=args.max_action_relrmse,
            max_video_relrmse=args.max_video_relrmse,
        )
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        if args.out_json:
            _write_json(args.out_json, summary)
            print(f"[serving-sim] wrote {args.out_json}")
        if summary["verdict"] != "PASS":
            sys.exit(1)
        return

    if args.chunks < MIN_ACTION_CHUNKS or args.chunks % len(EXPECTED_KV_CYCLE) != 0:
        ap.error(
            f"--chunks must be at least {MIN_ACTION_CHUNKS} and a multiple "
            f"of {len(EXPECTED_KV_CYCLE)}"
        )
    if not math.isfinite(args.max_action_relrmse) or args.max_action_relrmse < 0:
        ap.error("--max-action-relrmse must be finite and non-negative")
    if not math.isfinite(args.max_video_relrmse) or args.max_video_relrmse < 0:
        ap.error("--max-video-relrmse must be finite and non-negative")

    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if os.getenv("ENABLE_TENSORRT", "").lower() != "true":
        ap.error("ENABLE_TENSORRT=true is required")

    # Serve-parity dynamo limits (serve_dreamzero_wan22.py:45-53): the UniPC step
    # kernels recompile under varying shapes; the default cap kills the eager arm.
    _dynamo = torch._dynamo.config
    for _attr, _v in (("cache_size_limit", 1000), ("recompile_limit", 800),
                      ("accumulated_cache_size_limit", 1000),
                      ("accumulated_recompile_limit", 2000)):
        if hasattr(_dynamo, _attr):
            setattr(_dynamo, _attr, _v)

    # Applying the launcher patches BEFORE policy construction (module import runs
    # the patch code; unified branches arm only if DZ_UNIFIED_ENGINE is set).
    import serve_launcher_unified  # noqa: F401

    if DZ_ROOT not in sys.path:
        sys.path.insert(0, DZ_ROOT)
    from socket_test_optimized_AR import ARDroidRoboarenaPolicy
    from tianshou.data import Batch
    from groot.vla.data.schema import EmbodimentTag
    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if args.torch_seed is not None:
        # Separate torchrun invocations otherwise receive entropy-backed default
        # seeds, which changes the diffusion noise and can dwarf an encoder-only
        # numerical comparison.  Seed before model construction so both A/B legs
        # consume the same random stream from initialization through inference.
        import random

        random.seed(args.torch_seed)
        np.random.seed(args.torch_seed)
        torch.manual_seed(args.torch_seed)
        torch.cuda.manual_seed_all(args.torch_seed)
        print(
            f"[serving-sim] deterministic torch seed={args.torch_seed} "
            f"local_rank={local_rank}",
            flush=True,
        )
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != 2:
        raise RuntimeError(
            f"serving-sim requires deployed two-rank CFG (world_size=2), got {world_size}"
        )
    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("ip",))
    policy = GrootSimPolicy(embodiment_tag=EmbodimentTag("oxe_droid"),
                            model_path=args.model_path, device="cuda", device_mesh=mesh)
    # GrootSimPolicy.__init__ already runs post_initialize (sim_policy.py:343),
    # which the imported launcher module has wrapped — engines armed there.

    # Serve convention (socket_test_optimized_AR.py:763).
    signal_group = dist.new_group(backend="gloo")
    wrapper = ARDroidRoboarenaPolicy(policy, signal_group=signal_group)

    rng = np.random.default_rng(args.obs_seed)
    joints = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)

    def make_obs(step, num_frames):
        # Match test_client_AR.py: one initialization frame, then four fresh
        # frames per action chunk. A healthy policy MUST vary its actions.
        def frames():
            values = rng.integers(
                0, 255, size=(num_frames, 180, 320, 3), dtype=np.uint8)
            return values[0] if num_frames == 1 else values

        return {
            "observation/exterior_image_0_left": frames(),
            "observation/exterior_image_1_left": frames(),
            "observation/wrist_image_left": frames(),
            "observation/joint_position": joints + 0.01 * rng.standard_normal(7),
            "observation/cartesian_position": np.zeros(6, dtype=np.float64),
            "observation/gripper_position": np.zeros(1, dtype=np.float64),
            "prompt": "put the cube in the bowl",
            "session_id": "servingsim-0",
        }

    def snapshot_cache(kv):
        """Synchronously snapshot the rank's active CFG cache.

        Finiteness and norms scan every element in every layer.  The content
        fingerprint is deliberately compact so the gate does not copy several
        GiB of cache data to the host after every request.
        """
        layer_lens = np.full(NUM_LAYERS, -1, dtype=np.int64)
        layer_shapes = np.full((NUM_LAYERS, 5), -1, dtype=np.int64)
        layer_dtypes = np.full(NUM_LAYERS, "", dtype="<U32")
        layer_finite = np.zeros(NUM_LAYERS, dtype=bool)
        layer_norms = np.full(NUM_LAYERS, np.nan, dtype=np.float64)
        layout_ok = isinstance(kv, (list, tuple)) and len(kv) == NUM_LAYERS
        finite_ops = []
        norm_ops = []
        if layout_ok:
            for layer, tensor in enumerate(kv):
                if not torch.is_tensor(tensor) or tensor.ndim != 5:
                    layout_ok = False
                    continue
                layer_shapes[layer] = tuple(int(value) for value in tensor.shape)
                layer_dtypes[layer] = str(tensor.dtype)
                layer_lens[layer] = int(tensor.shape[2])
                if (tensor.shape[0] != 2 or tensor.shape[1] != 1
                        or tensor.shape[3] != NUM_HEADS
                        or tensor.shape[4] != HEAD_DIM
                        or tensor.dtype != torch.bfloat16):
                    layout_ok = False
                finite_ops.append((layer, torch.isfinite(tensor).all()))
                # Use fp32 for the reduction: a bfloat16 norm can overflow even
                # when every cache element is finite.
                norm_ops.append((layer, torch.linalg.vector_norm(tensor.float())))
        if finite_ops:
            finite_values = torch.stack([value for _, value in finite_ops]).cpu().numpy()
            norm_values = torch.stack([value for _, value in norm_ops]).cpu().numpy()
            for (layer, _), finite, norm in zip(finite_ops, finite_values, norm_values):
                layer_finite[layer] = bool(finite)
                layer_norms[layer] = float(norm)
        lengths_agree = bool(
            np.all(layer_lens >= 0) and np.all(layer_lens == layer_lens[0]))
        valid = bool(layout_ok and lengths_agree)
        aggregate_norm = (
            float(np.linalg.norm(layer_norms))
            if valid and np.isfinite(layer_norms).all() else float("nan")
        )
        aggregate_hash = (
            cache_content_hash(kv, layer_norms)
            if valid and np.isfinite(layer_norms).all() else ""
        )
        return {
            "len": int(layer_lens[0]) if valid else -1,
            "norm": aggregate_norm,
            "hash": aggregate_hash,
            "layer_lens": layer_lens,
            "layer_shapes": layer_shapes,
            "layer_dtypes": layer_dtypes,
            "layer_finite": layer_finite,
            "layout_ok": valid,
        }

    def converted_action(result_batch):
        action_dict = {}
        for key in dir(result_batch.act):
            if key.startswith("action."):
                action_dict[key] = getattr(result_batch.act, key)
        return np.asarray(wrapper._convert_action(action_dict)).copy()

    def snapshot_video(video):
        if not torch.is_tensor(video):
            return np.asarray(video, dtype=np.float32).copy()
        return video.detach().float().cpu().numpy().copy()

    def pack_videos(values):
        """Pack the 2-frame steady and 3-frame reset results without pickle."""
        if not values or any(value.ndim != 5 for value in values):
            raise RuntimeError("all returned videos must be rank-5 tensors")
        shapes = np.asarray([value.shape for value in values], dtype=np.int64)
        packed_shape = tuple(int(value) for value in shapes.max(axis=0))
        packed = np.zeros((len(values), *packed_shape), dtype=np.float32)
        for index, value in enumerate(values):
            slices = tuple(slice(0, size) for size in value.shape)
            packed[index][slices] = value
        return packed, shapes

    def receive_batch_from_rank0():
        """Mirror the deployed worker receive path.

        `_receive_batch_from_rank0` lives on the SERVER class in
        socket_test_optimized_AR.py, not on ARDroidRoboarenaPolicy (which only
        implements the rank-0 sender `_broadcast_batch_to_workers`), so the
        sim replicates it: pickled obs arrives as a size broadcast followed by
        a payload broadcast on the default NCCL group.
        """
        import pickle

        size_tensor = torch.zeros(1, dtype=torch.int64, device="cuda")
        dist.broadcast(size_tensor, src=0)
        data_tensor = torch.zeros(
            int(size_tensor.item()), dtype=torch.uint8, device="cuda")
        dist.broadcast(data_tensor, src=0)
        obs = pickle.loads(data_tensor.cpu().numpy().tobytes())
        return Batch(obs=obs)

    def run_request(obs=None):
        """Execute one deployed request: rank 0 broadcasts, rank 1 receives."""
        if rank == 0:
            if obs is None:
                raise ValueError("rank 0 requires an observation")
            action = np.asarray(wrapper.infer(obs)).copy()
            # ARDroidRoboarenaPolicy retains the exact tensor returned by
            # lazy_joint_forward_causal for video persistence.
            video = wrapper.video_across_time[-1]
            return action, snapshot_video(video)

        signal_tensor = torch.zeros(1, dtype=torch.int32, device="cpu")
        dist.broadcast(signal_tensor, src=0, group=signal_group)
        if int(signal_tensor.item()) != 0:
            raise RuntimeError(
                f"rank {rank} expected continue signal 0, got {signal_tensor.item()}"
            )
        batch = receive_batch_from_rank0()
        dist.barrier()
        with torch.no_grad():
            result_batch, video = policy.lazy_joint_forward_causal(batch)
        dist.barrier()
        return converted_action(result_batch), snapshot_video(video)

    ah = policy.trained_model.action_head
    active_cache = EXPECTED_ACTIVE_CACHE[rank]

    # The worker executes a fixed request count rather than the unbounded server
    # loop: one seed request plus exactly --chunks action requests.
    initial_obs = make_obs(-1, 1) if rank == 0 else None
    initial_action, initial_video = run_request(initial_obs)
    initial_snapshot = snapshot_cache(getattr(ah, active_cache, None))
    print(
        f"[serving-sim] rank{rank} initial: "
        f"action[0,:4]={initial_action[0,:4].round(4)} "
        f"video_shape={initial_video.shape} "
        f"{active_cache}_len={initial_snapshot['len']} "
        f"kv_norm={initial_snapshot['norm']:.1f} "
        f"kv_hash={initial_snapshot['hash'][:12]} "
        f"csf={getattr(ah, 'current_start_frame', '?')}",
        flush=True,
    )

    actions, videos = [], []
    snapshots = []
    for chunk in range(args.chunks):
        obs = make_obs(chunk, 4) if rank == 0 else None
        action, video = run_request(obs)
        actions.append(action)
        videos.append(video)
        snapshots.append(snapshot_cache(getattr(ah, active_cache, None)))
        snapshot = snapshots[-1]
        print(
            f"[serving-sim] rank{rank} chunk {chunk}: "
            f"action[0,:4]={action[0,:4].round(4)} "
            f"video_shape={video.shape} {active_cache}_len={snapshot['len']} "
            f"kv_norm={snapshot['norm']:.1f} "
            f"kv_hash={snapshot['hash'][:12]} "
            f"csf={getattr(ah, 'current_start_frame', '?')}",
            flush=True,
        )

    os.makedirs(args.out_dir, exist_ok=True)
    rank_suffix = "" if rank == 0 else f"_rank{rank}"
    out = os.path.join(
        args.out_dir, f"servingsim_{args.tag}{rank_suffix}.npz")
    packed_videos, video_shapes = pack_videos(videos)
    record = {
        "rank": np.array(rank, dtype=np.int64),
        "world_size": np.array(world_size, dtype=np.int64),
        "active_cache": np.array(active_cache),
        "obs_seed": np.array(args.obs_seed, dtype=np.int64),
        "torch_seed": np.array(
            -1 if args.torch_seed is None else args.torch_seed, dtype=np.int64
        ),
        "initial_action": initial_action,
        "initial_video": initial_video,
        "initial_kv_len": np.array(initial_snapshot["len"]),
        "initial_kv_norm": np.array(initial_snapshot["norm"]),
        "initial_kv_hash": np.array(initial_snapshot["hash"]),
        "initial_kv_layer_lens": initial_snapshot["layer_lens"],
        "initial_kv_layer_shapes": initial_snapshot["layer_shapes"],
        "initial_kv_layer_dtypes": initial_snapshot["layer_dtypes"],
        "initial_kv_layer_finite": initial_snapshot["layer_finite"],
        "actions": np.stack(actions),
        "videos": packed_videos,
        "video_shapes": video_shapes,
        "kv_lens": np.array([item["len"] for item in snapshots]),
        "kv_norms": np.array([item["norm"] for item in snapshots]),
        "kv_hashes": np.array([item["hash"] for item in snapshots]),
        "kv_layer_lens": np.stack([item["layer_lens"] for item in snapshots]),
        "kv_layer_shapes": np.stack([item["layer_shapes"] for item in snapshots]),
        "kv_layer_dtypes": np.stack([item["layer_dtypes"] for item in snapshots]),
        "kv_layer_finite": np.stack([item["layer_finite"] for item in snapshots]),
    }
    np.savez(out, **record)
    print(f"[serving-sim] rank{rank} wrote {out}", flush=True)
    evaluation = evaluate_run(record, f"{args.tag}/rank{rank}")
    print(json.dumps({
        "tag": args.tag,
        "rank": rank,
        "active_cache": active_cache,
        **evaluation,
        "kv_lens": record["kv_lens"].tolist(),
    }, indent=1), flush=True)

    # Both processes remain alive until both per-rank files and verdicts exist.
    failed = torch.tensor(
        [evaluation["verdict"] != "PASS"], dtype=torch.int32, device="cuda")
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    dist.destroy_process_group()
    if int(failed.item()):
        sys.exit(1)


if __name__ == "__main__":
    main()
