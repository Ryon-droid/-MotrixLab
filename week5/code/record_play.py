"""Run the unmodified official play CLI, with read-only experiment recording.

Run from week5/source with the same arguments as scripts/play.py. The group
is inferred from the Go1 configuration, so the A and B commands are identical.
No policy outputs, simulator state, rewards, or task parameters are changed.
"""

import dataclasses
import hashlib
import json
import os
import runpy
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
OUTPUT = Path(os.environ.get("WEEK5_OUTPUT_DIR", ROOT)).resolve()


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
    rows = {
        key: []
        for key in [
            "actions",
            "executed_actions",
            "targets",
            "base_pos",
            "upvector",
            "local_linvel",
            "gyro",
            "joint_pos",
            "feet_pos",
            "commands",
            "terminated",
        ]
    }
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
        current_env.append(env)
        scale = env.cfg.control_config.action_scale
        group = {0.1: "A", 0.05: "B"}[scale]
        out = OUTPUT / "evidence" / f"replay_{group}"
        out.mkdir(parents=True, exist_ok=False)
        meta.update(
            group=group,
            action_scale=scale,
            num_envs=env.num_envs,
            control_dt=env.cfg.ctrl_dt,
            default_angles=env.default_angles.tolist(),
            actor_observations=env.policy_observation_space.shape[0],
            critic_observations=env.value_observation_space.shape[0],
            action_dimensions=env.action_space.shape[0],
            output=str(out),
            cfg=dataclasses.asdict(env.cfg),
            camera={
                "follow": "base_pos",
                "distance": 2.2,
                "elevation": -20.0,
                "azimuth": 130.0,
            },
        )
        cfg_path = SOURCE / "motrix_envs/src/motrix_envs/locomotion/quadruped/go1.py"
        shutil.copy2(cfg_path, out / "go1_config_used.py")
        print(
            f"[EVIDENCE] group={group} action_scale={scale} pid={os.getpid()}",
            flush=True,
        )
        print(
            f"[EVIDENCE] checkpoint={policy_path}\n[EVIDENCE] sha256={checkpoint_hash}",
            flush=True,
        )
        print(
            f"[EVIDENCE] actor_obs=49 critic_obs=52 actions=12 ctrl_dt={env.cfg.ctrl_dt}",
            flush=True,
        )
        print(
            f"[EVIDENCE] commands.lower={env.cfg.commands.velocity.lower} commands.upper={env.cfg.commands.velocity.upper}",
            flush=True,
        )

    def reset(wrapper):
        result = original_reset(wrapper)
        env = wrapper._env
        meta["initial_base_pos"] = env.sim_data["base_pos"].copy().tolist()
        meta["initial_joint_pos"] = env.get_dof_pos().copy().tolist()
        return result

    def capture(renderer):
        # Only the display camera follows the robot; physics and observations
        # remain those of the official task. Identical camera in both groups.
        env = current_env[0]
        pos = env.sim_data["base_pos"][0].copy()
        pos[2] = 0.2
        renderer._render.system_camera.set_view(pos.tolist(), 2.2, -20.0, 130.0)
        frame = original_capture(renderer)
        step = len(rows["base_pos"])
        if step in {1, 50, 150, 300, 500}:
            Image.fromarray(frame).save(
                Path(meta["output"]) / f"step_{step:04d}_raw.png"
            )
        return frame

    def apply(env, actions, state):
        result = original_apply(env, actions, state)
        # Read the target that the original env actually wrote to the engine.
        target = env._ctrl_writes.buffer("ctrl").copy()
        rows["actions"].append(np.asarray(actions).copy())
        rows["targets"].append(target)
        rows["executed_actions"].append(
            (target - env.default_angles) / env.cfg.control_config.action_scale
        )
        return result

    def transition(env, state):
        result = original_transition(env, state)
        # Observe the physical state BEFORE the base class auto-resets failures.
        for key, value in {
            "base_pos": env.sim_data["base_pos"],
            "upvector": env.get_gravity(),
            "local_linvel": env.get_local_linvel(),
            "gyro": env.get_gyro(),
            "joint_pos": env.get_dof_pos(),
            "feet_pos": env.feet_pos,
            "commands": env._commands,
            "terminated": result.terminated,
        }.items():
            rows[key].append(value.copy())
        return result

    def close(wrapper):
        original_close(wrapper)
        out = Path(meta["output"])
        arrays = {key: np.asarray(value) for key, value in rows.items()}
        np.savez_compressed(out / "trajectory.npz", **arrays)
        pos = arrays["base_pos"][:, 0]
        up = arrays["upvector"][:, 0]
        tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))
        meta.update(
            steps=len(pos),
            simulated_seconds=len(pos) * meta["control_dt"],
            terminated_count=int(arrays["terminated"].sum()),
            final_minus_initial_xy=(
                pos[-1, :2] - np.asarray(meta["initial_base_pos"])[0, :2]
            ).tolist(),
            mean_forward_velocity=float(arrays["local_linvel"][:, 0, 0].mean()),
            max_tilt_degrees=float(tilt.max()),
            mean_tilt_degrees=float(tilt.mean()),
            min_base_height=float(pos[:, 2].min()),
            max_foot_sensor_z=float(arrays["feet_pos"][..., 2].max()),
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
        (out / "manifest.json").write_text(
            json.dumps(meta, default=serializable, ensure_ascii=False, indent=2)
        )
        (OUTPUT / "videos").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            policy_path.parent.parent / "play_video.mp4",
            OUTPUT / "videos" / f"go1_{meta['group']}.mp4",
        )
        print(
            "[EVIDENCE] "
            + json.dumps(
                {
                    key: meta[key]
                    for key in [
                        "group",
                        "steps",
                        "simulated_seconds",
                        "terminated_count",
                        "final_minus_initial_xy",
                        "mean_forward_velocity",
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
