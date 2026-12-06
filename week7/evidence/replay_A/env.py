"""Reconstructed Go1 A -> B -> C environment on official MotrixLab 0.4.0b1."""
import numpy as np
from motrix_env_core import registry
from motrix_env_core.sim import SiteQuaternionQuery
from motrix_envs.locomotion.quadruped.walk_np import QuadrupedWalkTask
from .cfg import Go1WaypointFlatEnvCfg
from .logic import advance_route, command_from_target, consecutive_stand


@registry.env('go1-waypoint-flat')
class Go1WaypointFlatTask(QuadrupedWalkTask):
    def __init__(self, cfg: Go1WaypointFlatEnvCfg, num_envs=1, backend=None):
        super().__init__(cfg, num_envs, backend=backend)
        print("[slow-radius-check]", self.cfg.task.slow_radius, flush=True)
        self._goal_reads = self.sim.compile_reads({
            'imu_quat': SiteQuaternionQuery(site=cfg.scene.objs.robot.resolve_name('imu')),
        })
        self._waypoints = np.asarray(cfg.task.waypoints, dtype=np.float32)
        self.waypoint_index = np.zeros(num_envs, dtype=np.int32)
        self.waypoints_completed = np.zeros(num_envs, dtype=np.int32)
        self.distance_to_target = np.full(num_envs, np.inf, dtype=np.float32)
        self._stand_steps = np.zeros(num_envs, dtype=np.int32)
        self.success = np.zeros(num_envs, dtype=bool)
        self._stand_threshold = int(round(cfg.task.stand_seconds / cfg.ctrl_dt))

    def _update_goal_commands(self):
        task = self.cfg.task
        self._goal_reads.execute()
        q = np.asarray(self._goal_reads.view('imu_quat'))
        x, y, z, w = q.T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        commands, distance = command_from_target(
            self.sim_data['base_pos'][:, :2], yaw, self._waypoints[self.waypoint_index],
            slow_radius=task.slow_radius, linear_kp=task.linear_kp,
            max_forward=task.max_forward, max_lateral=task.max_lateral,
            stop_radius=task.stop_radius, heading_kp=task.heading_kp,
            max_yaw_rate=task.max_yaw_rate,
        )
        self._commands[:] = commands
        self.distance_to_target[:] = distance

    def _update_commands(self):
        # Advance at most one waypoint per control step, always in route order.
        distance = np.linalg.norm(
            self._waypoints[self.waypoint_index] - self.sim_data['base_pos'][:, :2], axis=1,
        )
        self.waypoint_index[:], self.waypoints_completed[:] = advance_route(
            self.waypoint_index, self.waypoints_completed, distance, self.cfg.task.arrival_radius,
        )
        self._update_goal_commands()
        t = self.cfg.task
        stable = (
            (self.distance_to_target <= t.stop_radius)
            & (np.linalg.norm(self.get_local_linvel()[:, :2], axis=1) <= t.stand_speed)
            & (np.abs(self.get_gyro()[:, 2]) <= t.stand_yaw_rate)
            & (self.get_gravity()[:, 2] >= t.stand_up_z)
            & (np.abs(self.sim_data['base_pos'][:, 2] - t.stand_height) <= t.stand_height_tolerance)
            & (self._read_feet_contact().sum(axis=1) >= t.stand_contacts)
        )
        self._stand_steps[:], self.success[:] = consecutive_stand(
            self._stand_steps, stable, self.waypoint_index == 2, self._stand_threshold,
        )

    def compute_transition(self, state):
        state = super().compute_transition(state)
        state.terminated |= self.success
        return state

    def reset(self, env_ids):
        super().reset(env_ids)
        self.waypoint_index[env_ids] = 0
        self.waypoints_completed[env_ids] = 0
        self._stand_steps[env_ids] = 0
        self.success[env_ids] = False
        self._update_goal_commands()
