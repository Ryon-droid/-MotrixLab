# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Go1 ramp-and-platform task: walk from flat ground onto a 0.5 m platform and stand.

The task keeps the official quadruped walking interface (49 policy / 52 value
observations, 12 position targets) and replaces the joystick command source with
a rule controller that points the robot at a fixed world target on the platform.
No reward term is added; the command shrinking to zero inside ``stop_radius``
teaches deceleration and standing through the unmodified velocity-tracking
rewards.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from motrix_robots.unitree import UnitreeGo1Robot

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    BodyCfg,
    HFieldTerrainCfg,
    MjcfFileCfg,
    ProceduralHFieldAssetCfg,
    PyramidSlopeTerrainGeneratorCfg,
)
from motrix_env_core.sim import SitePositionQuery, SiteQuaternionQuery
from motrix_envs.config.scene import StandardSceneAssetsCfg, StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.cfg import (
    Commands,
    ControlConfig,
    QuadrupedSceneCfg,
    QuadrupedWalkEnvCfg,
    RewardConfig,
    RewardScales,
    VelocityCommandCfg,
)
from motrix_envs.locomotion.quadruped.walk_np import _FOOTPRINT, QuadrupedWalkTask

# The height field is 12 m x 12 m with a 0.1 rise per metre pyramid.  Its flat
# central pad is 2 m wide at exactly 0.5 m, so the platform height in the
# assignment and the terrain are the same number.
_FIELD_SIZE = (12.0, 12.0)
_PLATFORM_WIDTH = 2.0
_PLATFORM_HEIGHT = 0.5
_SLOPE = _PLATFORM_HEIGHT / (_FIELD_SIZE[0] / 2.0 - _PLATFORM_WIDTH / 2.0)
_VISUAL_XML = Path(__file__).parent / "xmls" / "ramp_platform_visual.xml"


@configclass
class PlatformTaskCfg:
    """Parameters of the goal controller and the standing criterion."""

    # Fixed goal on the platform; world frame, metres.
    target_xy: tuple[float, float] = (0.2, 0.0)
    platform_height: float = _PLATFORM_HEIGHT
    platform_half_width: float = _PLATFORM_WIDTH / 2.0
    # Rule-controller parameters under test in part 3 of the assignment.
    max_speed: float = 0.5
    position_gain: float = 0.8
    stop_radius: float = 0.25
    heading_gain: float = 1.2
    max_yaw_rate: float = 0.4
    # 3 s at ctrl_dt = 0.02 s is 150 consecutive control steps.
    stand_seconds: float = 3.0
    base_height_target: float = 0.275
    stand_height_tolerance: float = 0.10
    stand_speed_tolerance: float = 0.20
    # upvector z of cos(25 deg).
    stand_up_z_min: float = 0.90
    stand_contacts_min: int = 3
    # Contact sensors can drop one sample while a foot is still loaded; require
    # three contacts in at least four of the last five control steps.
    contact_window: int = 5
    contact_window_min_steps: int = 4
    stand_foot_z_tolerance: float = 0.10


@configclass
class SlopePlatformSceneAssetsCfg(StandardSceneAssetsCfg):
    """Standard materials plus the ramp/platform height field."""

    terrain: ProceduralHFieldAssetCfg = ProceduralHFieldAssetCfg(
        generator=PyramidSlopeTerrainGeneratorCfg(
            seed=0,
            height_scale=_PLATFORM_HEIGHT,
            slope=_SLOPE,
            platform_width=_PLATFORM_WIDTH,
        ),
        size=_FIELD_SIZE,
        shape=(257, 257),
    )


@configclass
class SlopePlatformObjsCfg(StandardSceneObjsCfg):
    """Standard floor/robot plus a collision-free visual ramp and platform.

    MotrixSim 0.4.0b1 builds the procedural height field for collision but does
    not draw it, so the same ramp/platform shape is attached as visual-only
    geometry (contype/conaffinity = 0). Physics, contacts and reward height
    sampling still use the height field.
    """

    terrain_visual: BodyCfg = BodyCfg(
        model=MjcfFileCfg(file=_VISUAL_XML),
        base_link_name="terrain_root",
        actuators={},
    )


@registry.envcfg("go1-slope-platform")
@configclass
class Go1SlopePlatformEnvCfg(QuadrupedWalkEnvCfg):
    """Track a platform goal with Unitree Go1 on a ramp and a 0.5 m plateau.

    zh_CN: 控制 Unitree Go1 从平地走上坡道与 0.5 m 平台，并在目标附近站稳 3 秒。
    """

    render_spacing: float = 0.0
    spawn_xy_range: float = 0.25
    initial_base_position: tuple[float, float, float] = (-4.5, 0.0, 0.30)
    max_episode_seconds: float = 30.0
    control_config: ControlConfig = ControlConfig(action_scale=0.1)
    reward_config: RewardConfig = RewardConfig(
        scales=RewardScales(
            similar_to_default=-0.03,
            swing_contact=-1.0,
            base_height=-100.0,
        ),
        # Tighten yaw tracking so the gait does not spin on the narrow pad.
        tracking_ang_vel_sigma=0.05,
        base_height_target=0.275,
    )
    # The goal controller overwrites these every step; zero keeps the unused
    # random joystick binding from injecting commands during reset.
    commands: Commands = Commands(
        velocity=VelocityCommandCfg(
            lower=np.zeros(3, dtype=np.float32),
            upper=np.zeros(3, dtype=np.float32),
            standing_threshold=0.02,
            resampling_seconds_range=None,
        )
    )
    platform_task: PlatformTaskCfg = PlatformTaskCfg()
    scene: QuadrupedSceneCfg = QuadrupedSceneCfg(
        assets=SlopePlatformSceneAssetsCfg(),
        objs=SlopePlatformObjsCfg(
            floor=HFieldTerrainCfg(
                hfield="terrain",
                material="mat_ground",
                friction=(0.6, 0.005, 0.0001),
            ),
            robot=UnitreeGo1Robot(),
        ),
    )


@registry.env("go1-slope-platform")
class Go1SlopePlatformTask(QuadrupedWalkTask):
    """Go1 walk task whose commands come from a position-to-velocity rule controller."""

    def __init__(self, cfg: Go1SlopePlatformEnvCfg, num_envs=1, backend: str | None = None):
        super().__init__(cfg, num_envs, backend=backend)
        robot = cfg.scene.objs.robot
        self._goal_reads = self.sim.compile_reads(
            {
                "imu_quat": SiteQuaternionQuery(site=robot.resolve_name("imu")),
                "FL_world": SitePositionQuery(site=robot.resolve_name("FL")),
                "FR_world": SitePositionQuery(site=robot.resolve_name("FR")),
                "RL_world": SitePositionQuery(site=robot.resolve_name("RL")),
                "RR_world": SitePositionQuery(site=robot.resolve_name("RR")),
            }
        )
        task = cfg.platform_task
        self._stand_steps = np.zeros(self._num_envs, dtype=np.int32)
        self._contact_window = np.zeros(
            (self._num_envs, self.cfg.platform_task.contact_window), dtype=np.int8
        )
        self.success = np.zeros(self._num_envs, dtype=bool)
        self.distance_to_target = np.full(self._num_envs, np.inf, dtype=np.float32)
        self._stand_threshold = int(round(task.stand_seconds / cfg.ctrl_dt))
        self._goal_target = np.asarray(task.target_xy, dtype=np.float32)

    # ---- command generation ------------------------------------------------

    def _update_commands(self) -> None:
        self._update_goal_commands()
        self._update_stand_status()

    def _update_goal_commands(self) -> None:
        task = self.cfg.platform_task
        self._goal_reads.execute()
        base = self.sim_data["base_pos"]
        quat = np.asarray(self._goal_reads.view("imu_quat"), dtype=np.float32)
        x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        delta_x = self._goal_target[0] - base[:, 0]
        delta_y = self._goal_target[1] - base[:, 1]
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        # World target offset expressed in the robot's yaw-rotated frame.
        local_x = cos_yaw * delta_x + sin_yaw * delta_y
        local_y = -sin_yaw * delta_x + cos_yaw * delta_y

        distance = np.sqrt(delta_x * delta_x + delta_y * delta_y)
        raw = task.position_gain * np.stack([local_x, local_y], axis=1)
        raw_speed = np.linalg.norm(raw, axis=1)
        limit = np.minimum(1.0, task.max_speed / np.maximum(raw_speed, 1e-6))
        velocity = raw * limit[:, None]

        heading = np.arctan2(local_y, local_x)
        yaw_rate = np.clip(task.heading_gain * heading, -task.max_yaw_rate, task.max_yaw_rate)
        inside_stop = distance <= task.stop_radius
        commands = np.stack([velocity[:, 0], velocity[:, 1], yaw_rate], axis=1).astype(np.float32)
        commands[inside_stop] = 0.0
        self._commands[:] = commands
        self.distance_to_target[:] = distance

    def _update_stand_status(self) -> None:
        task = self.cfg.platform_task
        feet = np.stack(
            [self._goal_reads.view(name) for name in ("FL_world", "FR_world", "RL_world", "RR_world")],
            axis=1,
        )
        inside_platform = (
            (np.abs(feet[:, :, 0]) <= task.platform_half_width)
            & (np.abs(feet[:, :, 1]) <= task.platform_half_width)
            & (feet[:, :, 2] >= task.platform_height - task.stand_foot_z_tolerance)
        ).all(axis=1)
        contacts_now = self._read_feet_contact().sum(axis=1).astype(np.int8)
        self._contact_window = np.roll(self._contact_window, -1, axis=1)
        self._contact_window[:, -1] = contacts_now
        foot_support = (
            (feet[:, :, 2] >= task.platform_height - 0.03)
            & (feet[:, :, 2] <= task.platform_height + 0.06)
        ).sum(axis=1) >= task.stand_contacts_min
        contacts = (
            (
                (self._contact_window >= task.stand_contacts_min).sum(axis=1)
                >= task.contact_window_min_steps
            )
            # A loaded foot can report one or two zero-force samples.  A foot
            # whose endpoint is within 3 cm of the platform surface counts as
            # support, so the 3 s clock only stops on real liftoff/instability.
            | foot_support
        )
        base = self.sim_data["base_pos"]
        expected_z = task.platform_height + task.base_height_target
        height_ok = np.abs(base[:, 2] - expected_z) <= task.stand_height_tolerance
        upright = self.get_gravity()[:, 2] >= task.stand_up_z_min
        slow = np.linalg.norm(self.get_local_linvel()[:, :2], axis=1) <= task.stand_speed_tolerance
        near = self.distance_to_target <= task.stop_radius + 0.05
        standing = inside_platform & contacts & height_ok & upright & slow & near
        self._stand_steps = np.where(standing, self._stand_steps + 1, 0).astype(np.int32)
        self.success = self._stand_steps >= self._stand_threshold

    # ---- lifecycle ---------------------------------------------------------

    def reset(self, env_ids: np.ndarray) -> None:
        # Same reset as the official walk task, except spawn noise is added to
        # the configured start point instead of replacing it (0.4.0b1 writes
        # the noisy xy directly, which would spawn every env at the origin).
        num_reset = len(env_ids)
        base_pose = np.tile(self._init_base_pose, (num_reset, 1))
        base_linear_velocity = np.zeros((num_reset, 3), dtype=np.float32)
        base_angular_velocity = np.zeros((num_reset, 3), dtype=np.float32)
        joint_position = np.tile(self._init_joint_position, (num_reset, 1))
        joint_velocity = np.zeros((num_reset, self._reset_joint_velocity.shape[1]), dtype=np.float32)
        self._randomize_dof_noise(env_ids, base_linear_velocity, base_angular_velocity, joint_position, joint_velocity)

        spawn_range = self.cfg.spawn_xy_range
        if spawn_range > 0.0:
            noise = np.random.uniform(-spawn_range, spawn_range, size=(num_reset, 2)).astype(np.float32)
            xy = self._init_base_pose[:2] + noise
            ground_height = self.sim.sample_terrain_height(
                self.cfg.ground_geom_name, env_ids, xy[:, None, :] + _FOOTPRINT[None, :, :]
            ).max(axis=1)
            base_pose[:, :2] = xy
            base_pose[:, 2] = self._init_base_pose[2] + ground_height

        self._reset_position[env_ids] = base_pose[:, :3]
        self._reset_rotation[env_ids] = base_pose[:, 3:7]
        self._reset_linear_velocity[env_ids] = base_linear_velocity
        self._reset_angular_velocity[env_ids] = base_angular_velocity
        self._reset_joint_position[env_ids] = joint_position
        self._reset_joint_velocity[env_ids] = joint_velocity
        self._reset_program.execute(env_ids)
        self._randomize_params(env_ids)

        self.sim_data.execute(np.asarray(env_ids, dtype=np.int64))
        self._update_feet_buffers(env_ids)

        self._phase[env_ids] = 0.0
        self._feet_phase[env_ids] = 0.0
        self._current_actions[env_ids] = 0.0
        self._last_actions[env_ids] = 0.0
        self._stand_steps[env_ids] = 0
        self.success[env_ids] = False
        self._update_goal_commands()


__all__ = ["Go1SlopePlatformEnvCfg", "Go1SlopePlatformTask", "PlatformTaskCfg"]
