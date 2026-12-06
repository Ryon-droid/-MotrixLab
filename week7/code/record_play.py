"""Observe the official play CLI without changing physics, policy or navigation."""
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'source'


def serializable(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    if dataclasses.is_dataclass(value): return dataclasses.asdict(value)
    raise TypeError(type(value).__name__)


def main():
    from motrix_env_motrixsim.renderer import MotrixSimRenderer
    from motrix_envs.locomotion.go1_waypoint.env import Go1WaypointFlatTask
    from motrix_rl_rslrl.torch.wrap_np import RslrlNpEnvWrap
    policy = Path(next(x.split('=',1)[1] for x in sys.argv[1:] if x.startswith('policy='))).resolve()
    keys = ['actions','base_pos','upvector','local_linvel','gyro','commands','commands_used',
            'distance','stand_steps','success','contacts','terminated','waypoint_index','waypoints_completed']
    rows = {key: [] for key in keys}
    meta = {'pid':os.getpid(), 'started_utc':datetime.now(timezone.utc).isoformat(),
            'argv':sys.argv[1:], 'checkpoint':str(policy),
            'checkpoint_sha256':hashlib.sha256(policy.read_bytes()).hexdigest(),
            'provenance':'authorized reconstruction, not course original'}
    envs = []
    original_init = Go1WaypointFlatTask.__init__
    original_apply = Go1WaypointFlatTask.apply_action
    original_transition = Go1WaypointFlatTask.compute_transition
    original_reset = RslrlNpEnvWrap.reset
    original_close = RslrlNpEnvWrap.close
    original_capture = MotrixSimRenderer.capture

    def init(env,*args,**kwargs):
        original_init(env,*args,**kwargs)
        envs[:] = [env]
        radius = env.cfg.task.slow_radius
        group = {0.8:'A',1.6:'B'}[radius]
        out = ROOT/'evidence'/f'replay_{group}'
        out.mkdir(parents=True,exist_ok=True)
        meta.update(group=group, slow_radius=radius, num_envs=env.num_envs,
                    control_dt=env.cfg.ctrl_dt, output=str(out), cfg=dataclasses.asdict(env.cfg))
        print(f'[EVIDENCE] group={group} seed=42 num_envs={env.num_envs} slow_radius={radius} pid={os.getpid()}',flush=True)
        print(f'[EVIDENCE] checkpoint={policy}\n[EVIDENCE] sha256={meta["checkpoint_sha256"]}',flush=True)

    def reset(wrapper):
        result = original_reset(wrapper)
        meta['initial_base_pos'] = wrapper._env.sim_data['base_pos'].copy().tolist()
        meta['initial_joint_pos'] = wrapper._env.get_dof_pos().copy().tolist()
        return result

    def capture(renderer):
        # Identical fixed camera in both groups, showing all three route markers.
        renderer._render.system_camera.set_view([1.0,1.0,0.1],6.0,-45,135)
        frame = original_capture(renderer)
        step = len(rows['base_pos'])
        if step in {1,50,150,300,500,750}:
            Image.fromarray(frame).save(Path(meta['output'])/f'step_{step:04d}_raw.png')
        return frame

    def apply(env,actions,state):
        rows['actions'].append(np.asarray(actions).copy())
        rows['commands_used'].append(env._commands.copy())
        return original_apply(env,actions,state)

    def transition(env,state):
        result = original_transition(env,state)
        for key,value in {
            'base_pos':env.sim_data['base_pos'], 'upvector':env.get_gravity(),
            'local_linvel':env.get_local_linvel(), 'gyro':env.get_gyro(),
            'commands':env._commands, 'distance':env.distance_to_target,
            'stand_steps':env._stand_steps, 'success':env.success,
            'contacts':env._read_feet_contact(), 'terminated':result.terminated,
            'waypoint_index':env.waypoint_index, 'waypoints_completed':env.waypoints_completed,
        }.items(): rows[key].append(np.array(value,copy=True))
        return result

    def close(wrapper):
        original_close(wrapper)
        if not envs or wrapper._env is not envs[0]: return
        out = Path(meta['output'])
        arrays = {key:np.asarray(value) for key,value in rows.items()}
        np.savez_compressed(out/'trajectory.npz',**arrays)
        pos = arrays['base_pos'][:,0]
        meta.update(steps=len(pos),simulated_seconds=len(pos)*meta['control_dt'],
                    final_xy=pos[-1,:2].tolist(),min_distance=float(arrays['distance'].min()),
                    max_waypoints_completed=int(arrays['waypoints_completed'].max()),
                    final_waypoint_index=int(arrays['waypoint_index'][-1,0]),
                    max_stand_steps=int(arrays['stand_steps'].max()),
                    success_steps=int(arrays['success'].sum()),terminated_count=int(arrays['terminated'].sum()),
                    mean_vx=float(arrays['local_linvel'][:,0,0].mean()),
                    completed_utc=datetime.now(timezone.utc).isoformat())
        (out/'manifest.json').write_text(json.dumps(meta,default=serializable,ensure_ascii=False,indent=2))
        (ROOT/'videos').mkdir(exist_ok=True)
        video=policy.parent.parent/'play_video.mp4'
        if video.exists(): shutil.copy2(video,ROOT/'videos'/f'go1_{meta["group"]}.mp4')
        print('[EVIDENCE] '+json.dumps({k:meta[k] for k in ['group','slow_radius','steps','final_xy','max_waypoints_completed','max_stand_steps','success_steps','terminated_count']}),flush=True)

    Go1WaypointFlatTask.__init__=init
    Go1WaypointFlatTask.apply_action=apply
    Go1WaypointFlatTask.compute_transition=transition
    RslrlNpEnvWrap.reset=reset
    RslrlNpEnvWrap.close=close
    MotrixSimRenderer.capture=capture
    sys.argv[0]=str(SOURCE/'scripts/play.py')
    runpy.run_path(str(SOURCE/'scripts/play.py'),run_name='__main__')


if __name__=='__main__': main()
