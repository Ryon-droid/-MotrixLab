"""Optional course-checkpoint interface, for transparent warm-start experiments.

Architecture/force observations match the course's team 46 reference. Any model
loaded from assets/champion_reference is reference initialization, not our result.
"""
from dataclasses import dataclass
import gymnasium as gym
import numpy as np
from motrix_envs import registry
from motrix_envs.math.quaternion import Quaternion
import task as base

ROOT, XML = base.ROOT, base.XML
TASK = "vbot-week8-course-finetune"


@registry.envcfg(TASK)
@dataclass
class ArenaCfg(base.ArenaCfg):
    ctrl_dt: float = .01
    sim_dt: float = .01
    action_scale: float = .2
    kp: float = 80.
    kd: float = 6.
    solver_iterations: int = 100
    solver_tolerance: float = 1e-6


@registry.env(TASK, "np")
class ArenaEnv(base.ArenaEnv):
    def __init__(self, cfg, num_envs=1):
        super().__init__(cfg, num_envs)
        self.default_angles = np.array([0., .9, -1.8] * 4, dtype=np.float32)
        self.initial_qpos[10:22] = self.default_angles
        self._observation_space = gym.spaces.Box(-np.inf, np.inf, (60,), dtype=np.float32)

    def observation(self, data, info):
        ordinary = super().observation(data, info)
        quat = self.pose(data)[:, 3:7]
        forces = []
        for foot in ("FR", "FL", "RR", "RL"):
            force = np.asarray(self.model.get_sensor_value(foot + "_foot_contact", data), dtype=np.float32).reshape(data.shape[0], -1)
            if force.shape[1] == 1:
                force = np.concatenate([np.zeros((data.shape[0], 2), dtype=np.float32), force], axis=1)
            forces.append(Quaternion.rotate_inverse(quat, force[:, :3]))
        return np.concatenate([ordinary, *forces], axis=1).astype(np.float32)


def register_training():
    from motrix_rl.registry import rlcfg
    from motrix_rl.skrl.cfg import PPOCfg

    @rlcfg(TASK, backend="torch")
    @dataclass
    class CompatiblePPO(PPOCfg):
        seed: int = 42
        num_envs: int = 128
        play_num_envs: int = 1
        max_env_steps: int = 128 * 2400
        check_point_interval: int = 240
        rollouts: int = 24
        learning_epochs: int = 5
        mini_batches: int = 4
        learning_rate: float = 1e-5
        learning_rate_scheduler_kl_threshold: float = .005
        policy_hidden_layer_sizes: tuple = (512, 256, 128)
        value_hidden_layer_sizes: tuple = (512, 256, 128)
        share_policy_value_features: bool = False
        entropy_loss_scale: float = .001
