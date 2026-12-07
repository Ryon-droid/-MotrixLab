"""Week 8 task on the unchanged official VBot and obstacle course assets.

The policy controls joint position offsets through a torque-limited PD controller.
Navigation only supplies velocity commands; no forces or poses move the robot.
"""
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
import json
import os

import gymnasium as gym
import numpy as np
from PIL import Image

from motrix_envs import registry
from motrix_envs.base import EnvCfg
from motrix_envs.math.quaternion import Quaternion
from motrix_envs.np.env import NpEnv

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/vbot_official/vbot/xmls"
TASK = "vbot-week8-arena"


@registry.envcfg(TASK)
@dataclass
class ArenaCfg(EnvCfg):
    model_file: str = str(XML / "scene_week8.xml")
    sim_dt: float = 0.01
    ctrl_dt: float = 0.02
    max_episode_seconds: float = 25.0
    render_spacing: float = 12.0
    training: bool = True
    max_speed: float = 0.6
    action_scale: float = 0.5
    kp: float = 40.0
    kd: float = 1.5
    solver_iterations: int = 20
    solver_tolerance: float = 1e-5
    replay_x: float = 0.
    replay_y: float = -2.5
    replay_yaw_offset: float = 0.


@registry.env(TASK, "np")
class ArenaEnv(NpEnv):
    def __init__(self, cfg, num_envs=1):
        if cfg.training and os.environ.get("WEEK8_TRAINING_LOD") == "1":
            cfg = replace(cfg, model_file=str(XML / "scene_week8_train.xml"))
        super().__init__(cfg, num_envs)
        self.model.options.max_iterations = cfg.solver_iterations
        self.model.options.solver_tolerance = cfg.solver_tolerance
        self._body = self.model.get_body("base")
        self.default_angles = np.array([0., .8, -1.6] * 4, dtype=np.float32)
        self.limits = np.array([17., 17., 34.] * 4, dtype=np.float32)
        self._action_space = gym.spaces.Box(-1., 1., (12,), dtype=np.float32)
        self._observation_space = gym.spaces.Box(-np.inf, np.inf, (48,), dtype=np.float32)
        self.initial_qpos = self.model.compute_init_dof_pos()
        # VBot XML: target marker 0:3, robot free base 3:10,
        # twelve actuated robot joints 10:22, two visual arrows 22:36.
        assert self.model.num_dof_pos == 36
        assert self.model.num_actuators == 12
        self.initial_qpos[10:22] = self.default_angles
        ground = [self.model.get_geom_index(n) for n in json.loads((ROOT / "evidence/collision_names.json").read_text())]
        assert ground, "Official terrain collision geometry is required"
        base = [self.model.get_geom_index(n) for n in ("collision_middle_box", "collision_head_box")]
        feet = [self.model.get_geom_index(n) for n in ("FR", "FL", "RR", "RL")]
        self.base_pairs = np.array([(b, g) for b in base for g in ground], dtype=np.uint32)
        self.foot_pairs = np.array([(f, g) for f in feet for g in ground], dtype=np.uint32)
        self.ground_count = len(ground)
        self.heightmap = self.model.get_hfield(0).height_matrix.copy()
        self.total_steps = int(os.environ.get("WEEK8_CURRICULUM_START", 0)) if cfg.training else 0
        self.waypoints = np.array([[0., 7.75]], dtype=np.float32)

    @property
    def action_space(self):
        return self._action_space

    @property
    def observation_space(self):
        return self._observation_space

    def terrain_height(self, x, y):
        # The analytic ramp and platform are exactly the official collision boxes.
        ramp = .405565977 + .25 / np.cos(np.pi / 12) + np.tan(np.pi / 12) * (y - 4.47951889)
        h = np.where(y >= 6.82962847, 1.29409516, np.where(y >= 2., ramp, 0.))
        ix = np.clip((x / 10. + .5) * (self.heightmap.shape[1] - 1), 0, self.heightmap.shape[1] - 1).astype(int)
        iy = np.clip((.5 + y / 3.) * (self.heightmap.shape[0] - 1), 0, self.heightmap.shape[0] - 1).astype(int)
        h = np.where(np.abs(y) <= 1.5, self.heightmap[iy, ix], h)
        return h

    def pose(self, data):
        return self._body.get_pose(data)

    def contacts(self, data):
        query = self.model.get_contact_query(data)
        base = query.is_colliding(self.base_pairs).reshape(-1, len(self.base_pairs)).any(axis=1)
        feet = query.is_colliding(self.foot_pairs).reshape(-1, 4, self.ground_count).any(axis=2)
        return base, feet

    def commands(self, data, info):
        pose = self.pose(data)
        q = pose[:, 3:7]
        yaw = np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
                         1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        delta = info["target"] - pose[:, :2]
        distance = np.linalg.norm(delta, axis=1)
        speed = np.minimum(self.cfg.max_speed, .8 * distance)
        heading = np.arctan2(delta[:, 1], delta[:, 0])
        error = (heading - yaw + np.pi) % (2 * np.pi) - np.pi
        # Slow before large turns and at the platform.
        speed *= np.maximum(0., np.cos(error))
        cmd = np.stack([speed, np.zeros_like(speed), np.clip(1.5 * error, -1., 1.)], axis=1)
        cmd[distance < .2] = 0.
        return cmd.astype(np.float32)

    def observation(self, data, info):
        q = self.pose(data)[:, 3:7]
        vel_world = self.model.get_sensor_value("base_linvel", data)
        local_vel = Quaternion.rotate_inverse(q, vel_world)
        gyro = self.model.get_sensor_value("base_gyro", data)
        gravity = Quaternion.rotate_inverse(q, np.tile([0., 0., -1.], (data.shape[0], 1)))
        cmd = self.commands(data, info)
        return np.concatenate([
            local_vel * 2., gyro * .25, gravity,
            self._body.get_joint_dof_pos(data) - self.default_angles,
            self._body.get_joint_dof_vel(data) * .05,
            info["actions"], cmd * np.array([2., 2., .25]),
        ], axis=1).astype(np.float32)

    def reset(self, data, done=None):
        n = data.shape[0]
        if self.cfg.training:
            # Reset curriculum is training-only; replay always starts at START.
            frac = float(np.clip(self.total_steps / 10000., 0., 1.))
            y = np.random.uniform(-2.5, -2.5 + 9.7 * frac, n)
            # Keep the first quarter of environments practicing the actual start.
            y[np.random.random(n) < .25] = -2.5
            x = np.random.uniform(-.4, .4, n)
            yaw = np.pi / 2 + np.random.uniform(-.12, .12, n)
        else:
            x, y = np.full(n, self.cfg.replay_x), np.full(n, self.cfg.replay_y)
            yaw = np.full(n, np.pi / 2 + self.cfg.replay_yaw_offset)
        qpos = np.tile(self.initial_qpos, (n, 1))
        qpos[:, 3:6] = np.stack([x, y, self.terrain_height(x, y) + .32], axis=1)
        qpos[:, 6:10] = np.stack([np.zeros(n), np.zeros(n), np.sin(yaw / 2), np.cos(yaw / 2)], axis=1)
        qpos[:, 10:22] = self.default_angles
        # Move visual arrows away; they have no collision geometry.
        qpos[:, 22:25] = [0., 0., -10.]
        qpos[:, 29:32] = [0., 0., -10.]
        data.reset(self.model)
        data.set_dof_pos(qpos, self.model)
        data.set_dof_vel(np.zeros((n, self.model.num_dof_vel), dtype=np.float32))
        self.model.forward_kinematic(data)
        target = np.tile(self.waypoints[0], (n, 1))
        info = {
            "actions": np.zeros((n, 12), dtype=np.float32),
            "previous_actions": np.zeros((n, 12), dtype=np.float32),
            "previous_joint_vel": np.zeros((n, 12), dtype=np.float32),
            "target": target,
            "air_time": np.zeros((n, 4), dtype=np.float32),
            "last_contacts": np.zeros((n, 4), dtype=bool),
        }
        return self.observation(data, info), info

    def apply_action(self, actions, state):
        info = state.info
        info["previous_actions"] = info["actions"].copy()
        info["previous_joint_vel"] = self._body.get_joint_dof_vel(state.data).copy()
        info["actions"] = np.clip(actions, -3., 3.).astype(np.float32)
        self.total_steps += 1
        return state

    def physics_step(self):
        data = self.state.data
        target = self.default_angles + self.cfg.action_scale * self.state.info["actions"]
        # Recompute PD torques at each physics substep, not only the control step.
        for _ in range(self.cfg.sim_substeps):
            tau = self.cfg.kp * (target - self._body.get_joint_dof_pos(data)) - self.cfg.kd * self._body.get_joint_dof_vel(data)
            data.actuator_ctrls = np.clip(tau, -self.limits, self.limits)
            self.model.step(data)

    def update_state(self, state):
        data, info = state.data, state.info
        pose = self.pose(data)
        q = pose[:, 3:7]
        vel = Quaternion.rotate_inverse(q, self.model.get_sensor_value("base_linvel", data))
        gyro = self.model.get_sensor_value("base_gyro", data)
        gravity = Quaternion.rotate_inverse(q, np.tile([0., 0., -1.], (self.num_envs, 1)))
        cmd = self.commands(data, info)
        base_contact, feet = self.contacts(data)
        height = pose[:, 2] - self.terrain_height(pose[:, 0], pose[:, 1])
        fallen = base_contact | (gravity[:, 2] > -.5) | (pose[:, 2] < -.1)
        bounds = (np.abs(pose[:, 0]) > 4.7) | (pose[:, 1] < -3.35) | (pose[:, 1] > 8.65)
        state.terminated = fallen | bounds
        info["air_time"] += self.cfg.ctrl_dt
        first_contact = feet & ~info["last_contacts"]
        air_reward = ((info["air_time"] - .25) * first_contact).sum(axis=1)
        info["air_time"] *= ~feet
        info["last_contacts"] = feet
        joint_vel = self._body.get_joint_dof_vel(data)
        terms = {
            "velocity_tracking": 2. * np.exp(-np.square(vel[:, :2] - cmd[:, :2]).sum(axis=1) / .25),
            "forward_progress": 2. * np.clip(vel[:, 0] / self.cfg.max_speed, -.5, 1.) * (cmd[:, 0] > .1),
            "yaw_tracking": .5 * np.exp(-np.square(gyro[:, 2] - cmd[:, 2]) / .25),
            "alive": np.full(self.num_envs, .15),
            "orientation": -.5 * np.square(gravity[:, :2]).sum(axis=1),
            "height": -3. * np.square(height - .29),
            "vertical_velocity": -.3 * np.square(vel[:, 2]),
            "angular_velocity": -.02 * np.square(gyro[:, :2]).sum(axis=1),
            "joint_velocity": -1e-4 * np.square(joint_vel).sum(axis=1),
            "action_rate": -.02 * np.square(info["actions"] - info["previous_actions"]).sum(axis=1),
            "hip_deviation": -.05 * np.square(self._body.get_joint_dof_pos(data)[:, ::3]).sum(axis=1),
            "air_time": .5 * air_reward * (cmd[:, 0] > .1),
        }
        state.reward = (sum(terms.values()) * self.cfg.ctrl_dt - state.terminated * 1.).astype(np.float32)
        info["Reward"] = {k: (v * self.cfg.ctrl_dt).astype(np.float32) for k, v in terms.items()}
        info["metrics"] = {"forward_velocity": vel[:, 0], "height": height, "base_contact": base_contact.astype(float)}
        state.obs = self.observation(data, info)
        return state


def register_training():
    from motrix_rl.registry import rlcfg
    from motrix_rl.skrl.cfg import PPOCfg

    @rlcfg(TASK, backend="torch")
    @dataclass
    class ArenaPPO(PPOCfg):
        seed: int = 42
        num_envs: int = 512
        play_num_envs: int = 1
        max_env_steps: int = 512 * 24000
        check_point_interval: int = 2400
        rollouts: int = 24
        learning_epochs: int = 5
        mini_batches: int = 4
        learning_rate: float = 3e-4
        learning_rate_scheduler_kl_threshold: float = .01
        policy_hidden_layer_sizes: tuple = (256, 128, 64)
        value_hidden_layer_sizes: tuple = (256, 128, 64)
        share_policy_value_features: bool = False
        entropy_loss_scale: float = .005
