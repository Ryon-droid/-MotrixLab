"""Reconstruction: route and unspecified thresholds are our documented choices."""
from pathlib import Path
import numpy as np
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import BodyCfg, MjcfFileCfg
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.go1 import Go1WalkDirectEnvCfg
from motrix_envs.locomotion.quadruped.cfg import (
    Commands, QuadrupedSceneCfg, VelocityCommandCfg,
)


@configclass
class WaypointTaskCfg:
    slow_radius: float = 0.8
    # These coordinates and unspecified gains/thresholds are reconstructed.
    waypoints: tuple = ((2.0, 0.0), (2.0, 2.0), (0.0, 2.0))
    arrival_radius: float = 0.3
    stop_radius: float = 0.25
    linear_kp: float = 0.8
    max_forward: float = 0.6
    max_lateral: float = 0.4
    heading_kp: float = 1.2
    max_yaw_rate: float = 0.8
    stand_seconds: float = 3.0
    stand_speed: float = 0.2
    stand_yaw_rate: float = 0.3
    stand_up_z: float = 0.9
    stand_height: float = 0.275
    stand_height_tolerance: float = 0.1
    stand_contacts: int = 3


@configclass
class WaypointSceneObjsCfg(StandardSceneObjsCfg):
    route_markers: BodyCfg = BodyCfg(
        model=MjcfFileCfg(file=Path(__file__).parent / 'xmls/route_markers.xml'),
        base_link_name='route_root', actuators={},
    )


@registry.envcfg('go1-waypoint-flat')
@configclass
class Go1WaypointFlatEnvCfg(Go1WalkDirectEnvCfg):
    spawn_xy_range: float = 0.1
    initial_base_position: tuple = (0.0, 0.0, 0.30)
    max_episode_seconds: float = 30.0
    task: WaypointTaskCfg = WaypointTaskCfg()
    commands: Commands = Commands(velocity=VelocityCommandCfg(
        lower=np.zeros(3, dtype=np.float32), upper=np.zeros(3, dtype=np.float32),
        standing_threshold=0.02, resampling_seconds_range=None,
    ))
    scene: QuadrupedSceneCfg = QuadrupedSceneCfg(objs=WaypointSceneObjsCfg(
        floor=Go1WalkDirectEnvCfg().scene.objs.floor,
        robot=Go1WalkDirectEnvCfg().scene.objs.robot,
    ))
