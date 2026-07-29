"""Batch DROID sim-eval with success detection — success-rate baseline runner.

Extends tools/dreamzero/eval_utils/run_sim_eval.py (same client, same env) with:
  - per-episode SUCCESS detection: object-in-container containment test computed
    from sim state every step (no reliance on env terminations, which only have
    time_out), latched after `sustain_steps` consecutive contained steps;
  - crash-safe per-episode results.json + per-episode mp4s;
  - a final "SCENE_SUMMARY" line for log scraping.

Containment predicate (per step):
  xy-distance(object, target-center) < xy_frac * min(target_bbox_x, target_bbox_y)/2
  AND object_z < target_bbox_top + z_margin (re-centered on the target's live pose).
Target/object are picked from the scene's rigid bodies by per-scene regex, so the
dynamically-discovered USD names (_24_bowl, rubiks_cube, ...) don't need hardcoding.

Run (on gym, from the sim-evals root, policy server already reachable):
  ./.venv/bin/python run_sim_eval_batch.py --episodes 10 --scene 1 --host localhost --port 18000
"""

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

import tyro
import argparse
import gymnasium as gym
import torch
import mediapy
import numpy as np
from tqdm import tqdm

from openpi_client import image_tools
from sim_evals.inference.abstract_client import InferenceClient
from policy_client import WebsocketClientPolicy

# per-scene (object, target) regexes over scene rigid-body names
SCENE_RULES = {
    1: (r"cube", r"bowl"),
    2: (r"can", r"mug|cup"),
    3: (r"banana", r"bin|trash|klt"),
}
SCENE_PROMPTS = {
    1: "put the cube in the bowl",
    2: "pick up the can and put it in the mug",
    3: "put the banana in the bin",
}


class DreamZeroJointPosClient(InferenceClient):
    def __init__(self, remote_host="localhost", remote_port=6000, open_loop_horizon=8):
        self.client = WebsocketClientPolicy(remote_host, remote_port)
        self.open_loop_horizon = open_loop_horizon
        self.actions_from_chunk_completed = 0
        self.pred_action_chunk = None
        self.session_id = str(uuid.uuid4())

    def reset(self):
        self.actions_from_chunk_completed = 0
        self.pred_action_chunk = None
        self.session_id = str(uuid.uuid4())

    def infer(self, obs, instruction):
        curr_obs = self._extract_observation(obs)
        if (
            self.actions_from_chunk_completed == 0
            or self.actions_from_chunk_completed >= self.open_loop_horizon
        ):
            self.actions_from_chunk_completed = 0
            request_data = {
                "observation/exterior_image_0_left": image_tools.resize_with_pad(curr_obs["right_image"], 180, 320),
                "observation/exterior_image_1_left": image_tools.resize_with_pad(curr_obs["left_image"], 180, 320),
                "observation/wrist_image_left": image_tools.resize_with_pad(curr_obs["wrist_image"], 180, 320),
                "observation/joint_position": curr_obs["joint_position"].astype(np.float64),
                "observation/cartesian_position": np.zeros((6,), dtype=np.float64),
                "observation/gripper_position": curr_obs["gripper_position"].astype(np.float64),
                "prompt": instruction,
                "session_id": self.session_id,
            }
            result = self.client.infer(request_data)
            actions = result["actions"] if isinstance(result, dict) else result
            assert len(actions.shape) == 2 and actions.shape[-1] == 8
            self.pred_action_chunk = actions

        action = self.pred_action_chunk[self.actions_from_chunk_completed]
        self.actions_from_chunk_completed += 1
        if action[-1].item() > 0.5:
            action = np.concatenate([action[:-1], np.ones((1,))])
        else:
            action = np.concatenate([action[:-1], np.zeros((1,))])

        img1 = image_tools.resize_with_pad(curr_obs["right_image"], 224, 224)
        img2 = image_tools.resize_with_pad(curr_obs["wrist_image"], 224, 224)
        img3 = image_tools.resize_with_pad(curr_obs["left_image"], 224, 224)
        return {"action": action, "viz": np.concatenate([img1, img2, img3], axis=1)}

    def _extract_observation(self, obs_dict):
        right_image = obs_dict["policy"]["external_cam"][0].clone().detach().cpu().numpy()
        left_image = obs_dict["policy"]["external_cam_2"][0].clone().detach().cpu().numpy()
        wrist_image = obs_dict["policy"]["wrist_cam"][0].clone().detach().cpu().numpy()
        robot_state = obs_dict["policy"]
        return {
            "right_image": right_image,
            "left_image": left_image,
            "wrist_image": wrist_image,
            "joint_position": robot_state["arm_joint_pos"].clone().detach().cpu().numpy(),
            "gripper_position": robot_state["gripper_pos"].clone().detach().cpu().numpy(),
        }


class SuccessChecker:
    def __init__(self, env, scene, xy_frac=0.7, z_margin=0.03, sustain_steps=15):
        obj_re, tgt_re = SCENE_RULES[scene]
        scn = env.unwrapped.scene
        names = list(scn.rigid_objects.keys())

        def pick(pattern, role):
            hits = [n for n in names if re.search(pattern, n, re.I)]
            if not hits:
                raise RuntimeError(
                    f"[success-checker] no rigid body matching {pattern!r} for {role} "
                    f"in scene {scene}; available: {names}")
            return hits[0]

        self.obj_name = pick(obj_re, "object")
        self.tgt_name = pick(tgt_re, "target")
        self.obj = scn.rigid_objects[self.obj_name]
        self.tgt = scn.rigid_objects[self.tgt_name]
        self.sustain_steps = sustain_steps
        self.z_margin = z_margin

        # target dims from USD world AABB (best-effort; fallback = nominal dims per scene)
        FALLBACK_DIMS = {1: (0.16, 0.16, 0.07), 2: (0.09, 0.09, 0.10), 3: (0.25, 0.25, 0.15)}
        tgt_root = self.tgt.data.root_pos_w[0].cpu().numpy()
        try:
            from pxr import Usd, UsdGeom
            try:
                import isaacsim.core.utils.stage as stage_utils
                stage = stage_utils.get_current_stage()
            except ImportError:
                import omni.usd
                stage = omni.usd.get_context().get_stage()
            prim_path = self.tgt.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
            prim = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                raise RuntimeError(f"invalid prim at {prim_path}")
            cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
            rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if rng.IsEmpty():
                raise RuntimeError(f"empty bbox for {prim_path}")
            lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
            self.tgt_dims = hi - lo  # (dx, dy, dz)
            z_top = float(hi[2] - tgt_root[2])
            print(f"[success-checker] bbox from USD: {prim_path}", flush=True)
        except Exception as e:  # bbox unavailable under Fabric/instancing — use nominal dims
            self.tgt_dims = np.array(FALLBACK_DIMS[scene])
            z_top = float(self.tgt_dims[2])  # root assumed at/near base
            print(f"[success-checker] USD bbox failed ({type(e).__name__}: {e}); "
                  f"using nominal dims {self.tgt_dims.tolist()}", flush=True)
        self.r_xy = xy_frac * float(min(self.tgt_dims[0], self.tgt_dims[1])) / 2.0
        self.z_top_off = z_top + z_margin
        print(f"[success-checker] scene obj={self.obj_name} tgt={self.tgt_name} "
              f"dims={np.round(self.tgt_dims,3).tolist()} r_xy={self.r_xy:.3f} z_top_off={self.z_top_off:.3f}",
              flush=True)
        self.reset()

    def reset(self):
        self.consec = 0
        self.success = False
        self.first_success_step = None
        self.min_xy = float("inf")

    def step(self, step_idx):
        op = self.obj.data.root_pos_w[0].cpu().numpy()
        tp = self.tgt.data.root_pos_w[0].cpu().numpy()
        xy = float(np.linalg.norm(op[:2] - tp[:2]))
        self.min_xy = min(self.min_xy, xy)
        contained = xy < self.r_xy and op[2] < tp[2] + self.z_top_off
        self.consec = self.consec + 1 if contained else 0
        if self.consec >= self.sustain_steps and not self.success:
            self.success = True
            self.first_success_step = step_idx
        return contained


def _episode_seed(base: int, scene: int, ep: int) -> int:
    return base + 1000 * scene + ep


def _run_scene(scene: int, episodes: int, client, out_root: str, parse_env_cfg, device,
               seed: int = 42):
    """Build the env for one scene, run all episodes, close the env."""
    instruction = SCENE_PROMPTS[scene]
    env_cfg = parse_env_cfg("DROID", device=device, num_envs=1, use_fabric=True)
    env_cfg.seed = seed
    env_cfg.set_scene(scene)
    env = gym.make("DROID", cfg=env_cfg)

    obs, _ = env.reset()
    obs, _ = env.reset()  # second render cycle for correctly loaded materials
    checker = SuccessChecker(env, scene)
    client.reset()

    out_dir = Path(out_root) / f"scene{scene}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"scene": scene, "instruction": instruction, "seed": seed, "episodes": []}

    max_steps = env.env.max_episode_length
    with torch.no_grad():
        for ep in range(episodes):
            # Deterministic per-episode seeding of every host-side RNG. Initial
            # state is identical across episodes by construction (reset_scene_to_
            # default, no randomization); this pins the rest so paired runs across
            # server configs share all seed-controllable state. (RTX render
            # sampling noise is renderer-internal and not seed-controllable.)
            ep_seed = _episode_seed(seed, scene, ep)
            torch.manual_seed(ep_seed)
            np.random.seed(ep_seed % (2**32 - 1))
            video, steps_run = [], 0
            checker.reset()
            for step_idx in tqdm(range(max_steps), desc=f"Scene {scene} ep {ep+1}/{episodes}"):
                ret = client.infer(obs, instruction)
                video.append(ret["viz"])
                obs, _, term, trunc, _ = env.step(torch.tensor(ret["action"])[None])
                checker.step(step_idx)
                steps_run = step_idx + 1
                if term or trunc:
                    break
            client.reset()
            rec = {"episode": ep, "seed": ep_seed, "success": checker.success,
                   "first_success_step": checker.first_success_step,
                   "steps": steps_run, "min_xy_dist": round(checker.min_xy, 4)}
            results["episodes"].append(rec)
            print(f"[episode-result] {json.dumps(rec)}", flush=True)
            mediapy.write_video(out_dir / f"episode_{ep}.mp4", video, fps=15)
            with open(out_dir / "results.json", "w") as f:
                json.dump(results, f, indent=2)

    n_ok = sum(r["success"] for r in results["episodes"])
    print(f"SCENE_SUMMARY scene={scene} success={n_ok}/{len(results['episodes'])}", flush=True)
    env.close()
    return n_ok, len(results["episodes"])


def main(episodes: int = 10, scenes: str = "1", headless: bool = True,
         host: str = "localhost", port: int = 6000, out_root: str = "runs_baseline",
         seed: int = 42):
    """Run `episodes` rollouts for each scene in `scenes` (comma-separated), one Isaac boot."""
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args_cli, _ = parser.parse_known_args()
    args_cli.enable_cameras = True
    args_cli.headless = headless
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import sim_evals.environments  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    scene_list = [int(s) for s in str(scenes).split(",")]
    client = DreamZeroJointPosClient(remote_host=host, remote_port=port)

    totals = []
    for scene in scene_list:
        try:
            totals.append((scene, *_run_scene(scene, episodes, client, out_root,
                                              parse_env_cfg, args_cli.device, seed=seed)))
        except Exception:
            import traceback
            traceback.print_exc()
            print(f"SCENE_FAILED scene={scene}", flush=True)
            break  # env state is suspect after a failure — don't trust later scenes

    print("CAMPAIGN_SUMMARY " + " ".join(f"scene{s}={k}/{n}" for s, k, n in totals), flush=True)
    simulation_app.close()


if __name__ == "__main__":
    tyro.cli(main)
