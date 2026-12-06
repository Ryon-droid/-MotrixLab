"""Check reconstruction contracts against independently specified outcomes."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from motrix_envs.locomotion.go1_waypoint.cfg import Go1WaypointFlatEnvCfg
from motrix_envs.locomotion.go1_waypoint.env import Go1WaypointFlatTask
from motrix_envs.locomotion.go1_waypoint.logic import command_from_target, advance_route, consecutive_stand

ROOT = Path(__file__).resolve().parents[1]
checks = {}
for radius, expected in [(0.8, 0.16), (1.6, 0.08)]:
    command, _ = command_from_target([[0., 0.]], np.array([0.]), [[0.4, 0.]], slow_radius=radius)
    checks[f'fixed_input_{radius}'] = bool(np.allclose(command, [[expected, 0, 0]]))
command, _ = command_from_target([[0., 0.]], np.array([1.]), [[0.1, 0.1]])
checks['stop_all_components'] = bool(np.all(command == 0))
command, _ = command_from_target([[0., 0.]], np.array([np.pi/2]), [[0., 0.4]])
checks['world_to_body_rotation'] = bool(np.allclose(command, [[0.16, 0, 0]], atol=1e-7))
i, n = advance_route(np.array([0, 1, 2]), np.zeros(3, dtype=int), np.array([.1, .1, .1]), .3)
checks['route_order_and_final_no_overflow'] = bool(np.array_equal(i, [1, 2, 2]) and np.array_equal(n, [1, 2, 3]))
steps = np.zeros(3, dtype=int)
for _ in range(149): steps, success = consecutive_stand(steps, np.ones(3, dtype=bool), np.array([True, False, True]), 150)
checks['not_before_3_seconds'] = bool(not success.any())
steps, success = consecutive_stand(steps, np.array([True, True, False]), np.array([True, False, True]), 150)
checks['continuous_and_final_stage_required'] = bool(np.array_equal(success, [True, False, False]) and np.array_equal(steps, [150, 0, 0]))
scene = ET.parse(ROOT/'task/go1_waypoint/xmls/route_markers.xml')
geoms = scene.findall('.//geom')
checks['markers_no_collision'] = all(g.get('contype') == g.get('conaffinity') == '0' for g in geoms)
cfg = Go1WaypointFlatEnvCfg()
for name, xy in zip('ABC', cfg.task.waypoints):
    pos = np.fromstring(scene.find(f'.//geom[@name="{name}"]').get('pos'), sep=' ')
    checks[f'marker_{name}_matches_route'] = bool(np.allclose(pos[:2], xy))
e = Go1WaypointFlatTask(cfg, num_envs=4)
s = e.init_state()
checks['observation_and_actions'] = s.obs.policy.shape == (4, 49) and s.obs.value.shape == (4, 52) and e.action_space.shape == (12,)
e.waypoint_index[:] = [0, 1, 2, 1]; e._stand_steps[:] = 90
e.reset(np.array([1, 3]))
checks['partial_reset_preserves_other_stages'] = bool(np.array_equal(e.waypoint_index, [0, 0, 2, 0]) and np.array_equal(e._stand_steps, [90, 0, 90, 0]))
for _ in range(20): s = e.step(np.zeros((4, 12), dtype=np.float32))
checks['finite_simulation'] = bool(np.isfinite(s.reward).all() and np.isfinite(s.obs.policy).all())
result = {'checks': checks, 'all_pass': all(checks.values()), 'provenance': 'authorized reconstruction, not course original'}
(ROOT/'evidence/task_verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2)); assert result['all_pass']
