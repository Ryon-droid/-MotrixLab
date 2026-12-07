"""Replay a trained policy with raw state logging and optional native MP4 capture."""
import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
import shutil

import numpy as np
import torch
import task
from train import ArenaTrainer
from motrix_rl.skrl.torch import wrap_env
from motrix_rl.skrl.torch.train.ppo import _get_cfg
from motrix_rl import registry


class Recorder:
    def __init__(self, env, output):
        from motrixsim.render import RenderApp, RenderSettings
        self.env = env
        env.model.cameras[0].set_render_target("image", 1280, 960)
        self.render = RenderApp(headless=True, fps=50)
        self.render.launch(env.model, batch=1, render_settings=RenderSettings.performance())
        self.camera = self.render.get_camera(0)
        for _ in range(30):
            self.render.sync(data=env.state.data)
            time.sleep(.03)
        self.process = subprocess.Popen([
            shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1280x960", "-r", "25", "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", str(output / "replay.mp4"),
        ], stdin=subprocess.PIPE)
        self.frames = 0
        self.output = output

    def capture(self):
        capture = self.camera.capture()
        self.render.sync(data=self.env.state.data)
        deadline = time.monotonic() + 10
        image = None
        while image is None and time.monotonic() < deadline:
            self.render.sync(data=None)
            image = capture.take_image()
            if image is None:
                time.sleep(.003)
        if image is None:
            raise RuntimeError("Native renderer capture timed out")
        pixels = np.ascontiguousarray(image.pixels[:, :, :3])
        assert pixels.shape == (960, 1280, 3), pixels.shape
        self.process.stdin.write(pixels.tobytes())
        if self.frames in (0, 125, 250, 500, 750):
            from PIL import Image
            Image.fromarray(pixels).save(self.output / f"frame_{self.frames:05d}.png")
        self.frames += 1

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("FFmpeg failed")


def main():
    global task
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mode", choices=("direct", "score"), default="score")
    p.add_argument("--seconds", type=float, default=45.)
    p.add_argument("--speed", type=float, default=.6)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--video", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spawn-x", type=float, default=0.)
    p.add_argument("--spawn-y", type=float, default=-2.5)
    p.add_argument("--yaw-offset-deg", type=float, default=0.)
    p.add_argument("--minimum-seconds", type=float, default=0.)
    p.add_argument("--gait", action="store_true", help="Evaluate the separate 50-observation hybrid gait candidate")
    p.add_argument("--terrain-aware", action="store_true", help="Disclosed geometric height-map feedforward in the gait candidate only")
    p.add_argument("--legacy-pitch-feedback", action="store_true", help="Reproduce the early gait candidate's discarded feedback sign")
    args = p.parse_args()
    if args.gait:
        import gait_task as task
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoint = args.checkpoint.resolve()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    task.register_training()
    cfg = task.ArenaCfg(training=False, max_episode_seconds=args.seconds + 1, max_speed=args.speed,
                        replay_x=args.spawn_x, replay_y=args.spawn_y, replay_yaw_offset=np.deg2rad(args.yaw_offset_deg),
                        model_file=str(task.XML / "scene_week8_replay.xml"))
    env = task.ArenaEnv(cfg, 1)
    if args.terrain_aware:
        if not args.gait:raise ValueError('--terrain-aware requires --gait')
        env.cfg.terrain_aware=True
    if args.legacy_pitch_feedback:
        if not args.gait:raise ValueError('--legacy-pitch-feedback requires --gait')
        env.cfg.pitch_feedback_sign=1.
    route = np.array([[0., 0.], [0., 4.3], [0., 7.75]] if args.mode == "score" else [[0., 7.75]], dtype=np.float32)
    env.waypoints = route
    wrapper = wrap_env(env, False)
    trainer = ArenaTrainer(task.TASK, "np")
    rlcfg = registry.default_rl_cfg(task.TASK, "skrl", backend="torch")
    models = trainer._make_model(wrapper, rlcfg)
    agent = trainer._make_agent(models, wrapper, _get_cfg(rlcfg, wrapper))
    agent.load(str(args.checkpoint))
    agent.set_running_mode("eval")
    obs, _ = wrapper.reset()
    # Preserve terminal states and end the recording on failure; no replay resets.
    env._reset_done_envs = lambda: None
    recorder = Recorder(env, args.output) if args.video else None
    rows = {k: [] for k in ("time", "qpos", "qvel", "link_poses", "pose", "feet", "foot_velocity", "contacts", "actions", "applied_actions", "actuator_torques", "commands", "target_index", "terminated", "on_platform", "base_contact", "linear_velocity", "angular_velocity", "strict_standing")}
    events = []
    index = 0
    platform_steps = 0
    success = False
    failure = False
    strict_steps = 0
    strict_max_steps = 0
    strict_confirmed_time = None
    foot_links = [env.model.get_link(f"{n}_foot") for n in ("FR", "FL", "RR", "RL")]

    def log(t, action, terminated=False):
        pose = env.pose(env.state.data)[0]
        feet = np.array([f.get_position(env.state.data)[0] for f in foot_links])
        foot_velocity = np.array([f.get_linear_velocity(env.state.data)[0] for f in foot_links])
        base_contact, contacts = env.contacts(env.state.data)
        q = pose[3:7]
        upright = 1 - 2 * (q[0] ** 2 + q[1] ** 2)
        inside = ((np.abs(feet[:, 0]) < 4.8) & (feet[:, 1] > 6.82962847) & (feet[:, 1] < 8.82962847)).all()
        platform = bool(inside and 1.45 < pose[2] < 1.9 and upright > .8 and contacts.sum() >= 2 and not base_contact[0])
        linear_velocity = env.model.get_sensor_value("base_linvel", env.state.data)[0].copy()
        angular_velocity = env.model.get_sensor_value("base_gyro", env.state.data)[0].copy()
        standing = bool(platform and contacts.sum() >= 3 and np.linalg.norm(linear_velocity) <= .1 and np.linalg.norm(angular_velocity) <= .2)
        values = dict(time=t, qpos=env.state.data.dof_pos[0].copy(), qvel=env.state.data.dof_vel[0].copy(),
                      link_poses=env.model.get_link_poses(env.state.data)[0].copy(), pose=pose.copy(), feet=feet,
                      contacts=contacts[0].copy(), actions=action.copy(),
                      applied_actions=getattr(env,'applied_residual',env.state.info['actions'])[0].copy(),
                      actuator_torques=env.state.data.actuator_ctrls[0].copy(),foot_velocity=foot_velocity,
                      commands=env.commands(env.state.data, env.state.info)[0],
                      target_index=index, terminated=terminated, on_platform=platform,
                      base_contact=bool(base_contact[0]), linear_velocity=linear_velocity,
                      angular_velocity=angular_velocity, strict_standing=standing)
        for k, v in values.items():
            rows[k].append(v)
        return pose, contacts, upright, platform

    log(0., np.zeros(12))
    if recorder:
        recorder.capture()
    with torch.no_grad():
        for step in range(int(args.seconds / cfg.ctrl_dt)):
            outputs = agent.act(obs, timestep=0, timesteps=0)
            action = outputs[-1].get("mean_actions", outputs[0])
            obs, _, terminated, truncated, _ = wrapper.step(action)
            t = (step + 1) * cfg.ctrl_dt
            pose, contacts, upright, platform = log(t, action.cpu().numpy()[0], bool(terminated.item()))
            if recorder and (step + 1) % round(.04 / cfg.ctrl_dt) == 0:
                recorder.capture()
            if terminated.item() or truncated.item():
                failure = bool(terminated.item())
                events.append({"time": t, "event": "fallen_or_out_of_bounds" if failure else "time_limit", "position": pose[:3].tolist()})
                break
            # A marked region is recorded once, after real entry and foot contact.
            if index < len(route) - 1 and np.linalg.norm(pose[:2] - route[index]) < .35 and contacts.sum() >= 1 and upright > .8:
                events.append({"time": t, "event": "scoring_region_entered", "region": "central_smile" if index == 0 else "central_GO", "position": pose[:3].tolist(), "confirmed_contacts": int(contacts.sum()), "formal_competition_score": None})
                index += 1
                env.state.info["target"][:] = route[index]
                env.state.obs = env.observation(env.state.data, env.state.info)
                obs = torch.as_tensor(env.state.obs, device=wrapper.device, dtype=torch.float32)
            platform_steps = platform_steps + 1 if platform else 0
            strict_steps = strict_steps + 1 if rows["strict_standing"][-1] and not terminated.item() else 0
            strict_max_steps = max(strict_max_steps, strict_steps)
            if strict_steps >= round(3. / cfg.ctrl_dt) and strict_confirmed_time is None:
                strict_confirmed_time = t
                events.append({"time": t, "event": "strict_standing_confirmed", "consecutive_seconds": 3.})
            if platform_steps >= round(1. / cfg.ctrl_dt) and not success:
                success = True
                events.append({"time": t, "event": "platform_arrival_confirmed", "position": pose[:3].tolist(), "consecutive_support_seconds": 1.})
            if success and t >= args.minimum_seconds:
                break
            if step % 250 == 0:
                print(json.dumps({"t": t, "position": pose[:3].tolist(), "target": index, "contacts": int(contacts.sum()), "on_platform": platform}), flush=True)
    if recorder:
        recorder.close()
    np.savez_compressed(args.output / "trajectory.npz", **{k: np.asarray(v) for k, v in rows.items()})
    summary = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "mode": args.mode, "cfg": dataclasses.asdict(cfg), "route": route.tolist(),
        "seed": args.seed,
        "controller": "diagonal trot reference + bounded residual PPO" if args.gait else "original navigation PPO",
        "motrixsim": importlib.metadata.version("motrixsim"), "torch": torch.__version__,
        "initial_position": rows["pose"][0][:3].tolist(), "final_position": rows["pose"][-1][:3].tolist(),
        "simulated_seconds": rows["time"][-1], "platform_reached": success, "failure": failure,
        "scoring_regions_entered": sum(e["event"] == "scoring_region_entered" for e in events),
        "events": events, "video_frames": recorder.frames if recorder else 0,
        "strict_standing": {"reached_3s": strict_confirmed_time is not None, "confirmed_time": strict_confirmed_time,
                            "longest_seconds": strict_max_steps * cfg.ctrl_dt,
                            "criteria": {"minimum_contacts": 3, "max_linear_speed_mps": .1, "max_angular_speed_radps": .2, "hold_seconds": 3.}},
        "note": "Entry records are for the homework simplification, not formal competition scores. Replay has no resets or pose corrections.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    # The old renderer may crash during interpreter shutdown; all files have been closed.
    if recorder:
        os._exit(0)


if __name__ == "__main__":
    main()
