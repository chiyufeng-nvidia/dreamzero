"""Fixed-observation action probe for A/B-ing DreamZero server configs.

Sends the SAME observation for N chunks on one session and records the returned
action chunks. Run once against each server config (two-engine vs paper); the
inputs are bit-identical, so systematic differences in the action stream isolate
the refill path. Diffusion sampling noise still varies per request, so compare
distributions and drift, not bit-exactness.

Usage (on gym, sim-evals root):
  ./.venv/bin/python probe_actions.py --port 18000 --chunks 12 --tag twoengine \
      --frame-src runs_baseline/scene1_20260707_130149/episode_0.mp4
"""

import json
import uuid
from pathlib import Path

import cv2
import numpy as np
import tyro

from openpi_client import image_tools
from policy_client import WebsocketClientPolicy

# Franka home-ish pose (DROID-plausible), fixed across configs
JOINT_POS = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)


def main(port: int = 18000, chunks: int = 12, tag: str = "probe",
         frame_src: str = "runs_baseline/scene1_20260707_130149/episode_0.mp4",
         frame_idx: int = 0, out_dir: str = "probe_out"):
    cap = cv2.VideoCapture(frame_src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, fr = cap.read()
    cap.release()
    assert ok, f"cannot read frame {frame_idx} from {frame_src}"
    fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    # video layout: [right | wrist | left], 224 px panels
    right, wrist, left = fr[:, 0:224], fr[:, 224:448], fr[:, 448:672]

    obs = {
        "observation/exterior_image_0_left": image_tools.resize_with_pad(right, 180, 320),
        "observation/exterior_image_1_left": image_tools.resize_with_pad(left, 180, 320),
        "observation/wrist_image_left": image_tools.resize_with_pad(wrist, 180, 320),
        "observation/joint_position": JOINT_POS,
        "observation/cartesian_position": np.zeros((6,), dtype=np.float64),
        "observation/gripper_position": np.zeros((1,), dtype=np.float64),
        "prompt": "put the cube in the bowl",
        "session_id": str(uuid.uuid4()),
    }

    client = WebsocketClientPolicy("localhost", port)
    print(f"[probe] tag={tag} metadata={client.get_server_metadata()}", flush=True)

    all_actions = []
    for c in range(chunks):
        result = client.infer(obs)
        actions = np.asarray(result["actions"] if isinstance(result, dict) else result)
        all_actions.append(actions)
        a = actions
        print(f"[chunk {c:02d}] shape={a.shape} nan={int(np.isnan(a).sum())} "
              f"min={a.min():+.3f} max={a.max():+.3f} mean={a.mean():+.3f} std={a.std():.3f} "
              f"|joints-home|={np.abs(a[:, :7] - JOINT_POS).mean():.3f}", flush=True)

    stack = np.stack(all_actions)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / f"actions_{tag}.npz", actions=stack, joint_home=JOINT_POS)

    drift = [float(np.sqrt(((stack[i] - stack[0]) ** 2).mean())) for i in range(len(stack))]
    summary = {
        "tag": tag, "chunks": chunks, "shape": list(stack.shape),
        "nan_total": int(np.isnan(stack).sum()),
        "global": {"min": float(stack.min()), "max": float(stack.max()),
                   "mean": float(stack.mean()), "std": float(stack.std())},
        "rms_drift_vs_chunk0": [round(d, 4) for d in drift],
        "per_chunk_std": [round(float(s.std()), 4) for s in stack],
    }
    with open(od / f"summary_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[probe-summary]", json.dumps(summary["global"]), flush=True)
    print("[probe-drift]", summary["rms_drift_vs_chunk0"], flush=True)


if __name__ == "__main__":
    tyro.cli(main)
