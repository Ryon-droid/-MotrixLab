"""Run the official play CLI with read-only A/B recording for week 6.

The group is inferred from PlatformTaskCfg.max_speed (0.5 -> A, 0.25 -> B), so
the command line is identical for both runs. Physics, policy outputs, rewards
and task parameters are untouched; only a display camera and logging are added.
"""

import dataclasses
import hashlib
import json
import os
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
OUTPUT = Path(os.environ.get("WEEK6_OUTPUT_DIR", ROOT)).resolve()


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    raise TypeError(type(value).__name__)


def main():
    from motrix_env_motrixsim.renderer import MotrixSimRenderer
    from motrix_envs.locomotion.quadruped.walk_np import QuadrupedWalkTask
    from motrix_rl_rslrl.torch.wrap_np import RslrlNpEnvWrap
    from PIL import Image

    policy_path = Path(
        next(x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("policy="))
    ).resolve()
    checkpoint_hash = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    keys = [
        "actions",
        "base_pos",
        "upvector",
        "local_linvel",
        "gyro",
        "joint_pos",
        "commands",
        "distance",
        "stand_steps",
        "success",
        "feet_world",
        "contacts",
        "terminated",
    ]
    rows = {key: [] for key in keys}
    meta = {
        "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv[1:],
        "checkpoint": str(policy_path),
        "checkpoint_sha256": checkpoint_hash,
    }
    original_init = QuadrupedWalkTask.__init__
    original_apply = QuadrupedWalkTask.apply_action
    original_transition = QuadrupedWalkTask.compute_transition
    original_reset = RslrlNpEnvWrap.reset
    original_close = RslrlNpEnvWrap.close
    original_capture = MotrixSimRenderer.capture
    current_env = []

    def init(env, *args, **kwargs):
        original_init(env, *args, **kwargs)
        if not current_env:
            current_env.append(env)
        max_speed = env.cfg.platform_task.max_speed
        group = {0.5: "A", 0.25: "B"}[max_speed]
        out = OUTPUT / "evidence" / f"replay_{group}"
        out.mkdir(parents=True, exist_ok=True)
        task = env.cfg.platform_task
        meta.update(
            group=group,
            max_speed=max_speed,
            position_gain=task.position_gain,
            stop_radius=task.stop_radius,
            target_xy=list(task.target_xy),
            num_envs=env.num_envs,
            control_dt=env.cfg.ctrl_dt,
            actor_observations=env.policy_observation_space.shape[0],
            critic_observations=env.value_observation_space.shape[0],
            action_dimensions=env.action_space.shape[0],
            output=str(out),
            cfg=dataclasses.asdict(env.cfg),
            camera={
                "follow": "base_pos",
                "distance": float(os.environ.get("WEEK6_CAM_DISTANCE", "4.5")),
                "elevation": float(os.environ.get("WEEK6_CAM_ELEVATION", "-12")),
                "azimuth": float(os.environ.get("WEEK6_CAM_AZIMUTH", "90")),
            },
        )
        print(
            f"[EVIDENCE] group={group} max_speed={max_speed} position_gain={task.position_gain} "
            f"stop_radius={task.stop_radius} pid={os.getpid()}",
            flush=True,
        )
        print(f"[EVIDENCE] checkpoint={policy_path}\n[EVIDENCE] sha256={checkpoint_hash}", flush=True)
        print(
            f"[EVIDENCE] actor_obs={env.policy_observation_space.shape[0]} "
            f"critic_obs={env.value_observation_space.shape[0]} actions={env.action_space.shape[0]} "
            f"ctrl_dt={env.cfg.ctrl_dt}",
            flush=True,
        )

    def reset(wrapper):
        result = original_reset(wrapper)
        env = wrapper._env
        meta["initial_base_pos"] = env.sim_data["base_pos"].copy().tolist()
        meta["initial_joint_pos"] = env.get_dof_pos().copy().tolist()
        return result

    def capture(renderer):
        env = current_env[0]
        pos = env.sim_data["base_pos"][0].copy()
        if os.environ.get("WEEK6_CAM_FIXED") == "1":
            pos = np.array(
                [
                    float(os.environ.get("WEEK6_CAM_X", "-1.5")),
                    float(os.environ.get("WEEK6_CAM_Y", "0.0")),
                    float(os.environ.get("WEEK6_CAM_Z", "0.4")),
                ],
                dtype=np.float32,
            )
        pos[2] = max(pos[2], 0.3)
        camera = meta["camera"]
        renderer._render.system_camera.set_view(
            pos.tolist(), camera["distance"], camera["elevation"], camera["azimuth"]
        )
        frame = original_capture(renderer)
        step = len(rows["base_pos"])
        if step in {1, 50, 150, 300, 500, 750, 1000}:
            Image.fromarray(frame).save(Path(meta["output"]) / f"step_{step:04d}_raw.png")
        return frame

    def apply(env, actions, state):
        current_env[:] = [env]
        result = original_apply(env, actions, state)
        rows["actions"].append(np.asarray(actions).copy())
        return result

    def transition(env, state):
        current_env[:] = [env]
        result = original_transition(env, state)
        feet = np.stack(
            [env._goal_reads.view(name)[0].copy() for name in ("FL_world", "FR_world", "RL_world", "RR_world")]
        )
        for key, value in {
            "base_pos": env.sim_data["base_pos"],
            "upvector": env.get_gravity(),
            "local_linvel": env.get_local_linvel(),
            "gyro": env.get_gyro(),
            "joint_pos": env.get_dof_pos(),
            "commands": env._commands,
            "distance": env.distance_to_target,
            "stand_steps": env._stand_steps,
            "success": env.success,
            "feet_world": feet[None],
            "contacts": env._read_feet_contact(),
            "terminated": result.terminated,
        }.items():
            rows[key].append(np.array(value, copy=True))
        return result

    def close(wrapper):
        original_close(wrapper)
        if not current_env or wrapper._env is not current_env[0]:
            return
        out = Path(meta["output"])
        arrays = {key: np.asarray(value) for key, value in rows.items()}
        np.savez_compressed(out / "trajectory.npz", **arrays)
        pos = arrays["base_pos"][:, 0]
        up = arrays["upvector"][:, 0]
        tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))
        distance = arrays["distance"][:, 0]
        meta.update(
            steps=len(pos),
            simulated_seconds=len(pos) * meta["control_dt"],
            terminated_count=int(arrays["terminated"].sum()),
            initial_xy=pos[0, :2].tolist(),
            final_xy=pos[-1, :2].tolist(),
            max_forward_progress=float(pos[:, 0].max() - pos[0, 0]),
            final_distance=float(distance[-1]),
            min_distance=float(distance.min()),
            reached_stop_zone=bool((distance <= meta["stop_radius"]).any()),
            max_stand_steps=int(arrays["stand_steps"].max()),
            success_steps=int(arrays["success"].sum()),
            reached_platform=bool((pos[:, 2] >= 0.70).any()),
            mean_forward_velocity=float(arrays["local_linvel"][:, 0, 0].mean()),
            max_tilt_degrees=float(tilt.max()),
            mean_tilt_degrees=float(tilt.mean()),
            mean_abs_vy=float(np.abs(arrays["commands"][:, 0, 1]).mean()),
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
        (out / "manifest.json").write_text(json.dumps(meta, default=serializable, ensure_ascii=False, indent=2))
        (OUTPUT / "videos").mkdir(parents=True, exist_ok=True)
        video = policy_path.parent.parent / "play_video.mp4"
        if video.exists():
            import shutil

            shutil.copy2(video, OUTPUT / "videos" / f"go1_{meta['group']}.mp4")
        print(
            "[EVIDENCE] "
            + json.dumps(
                {
                    key: meta[key]
                    for key in [
                        "group",
                        "max_speed",
                        "steps",
                        "reached_platform",
                        "reached_stop_zone",
                        "final_distance",
                        "min_distance",
                        "max_stand_steps",
                        "success_steps",
                        "max_tilt_degrees",
                    ]
                }
            ),
            flush=True,
        )

    QuadrupedWalkTask.__init__ = init
    QuadrupedWalkTask.apply_action = apply
    QuadrupedWalkTask.compute_transition = transition
    RslrlNpEnvWrap.reset = reset
    RslrlNpEnvWrap.close = close
    MotrixSimRenderer.capture = capture
    sys.argv[0] = str(SOURCE / "scripts/play.py")
    runpy.run_path(str(SOURCE / "scripts/play.py"), run_name="__main__")


if __name__ == "__main__":
    main()
