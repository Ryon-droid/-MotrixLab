"""Independently recompute A/B commands and route/standing evidence from trajectories."""
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    runs=json.loads((ROOT/'evidence/ab_runs.json').read_text())
    checks={}; outcomes={}
    for group,radius in [('A',0.8),('B',1.6)]:
        m=runs[group];a=np.load(ROOT/f'evidence/replay_{group}/trajectory.npz')
        pos=a['base_pos'][:,0]; index=a['waypoint_index'][:,0]
        cfg=m['cfg']['task'];route=np.asarray(cfg['waypoints']);dt=m['control_dt']
        delta=route[index]-pos[:,:2]; distance=np.linalg.norm(delta,axis=1)
        checks[f'{group}_distance']=bool(np.allclose(distance,a['distance'][:,0],atol=1e-6))
        # Commands depend only on yaw, not pitch/roll: compare their translational norm bound.
        factor=np.clip(distance/radius,0,1)
        checks[f'{group}_command_limit']=bool((np.abs(a['commands'][:,0,0])<=cfg['max_forward']*factor+1e-6).all())
        inside=distance<=cfg['stop_radius']
        checks[f'{group}_stop_zero']=bool((a['commands'][inside]==0).all())
        stable=(inside & (index==2)
                & (np.linalg.norm(a['local_linvel'][:,0,:2],axis=1)<=cfg['stand_speed'])
                & (np.abs(a['gyro'][:,0,2])<=cfg['stand_yaw_rate'])
                & (a['upvector'][:,0,2]>=cfg['stand_up_z'])
                & (np.abs(pos[:,2]-cfg['stand_height'])<=cfg['stand_height_tolerance'])
                & (a['contacts'][:,0].sum(axis=1)>=cfg['stand_contacts']))
        counters=[];count=0
        for row,ok in enumerate(stable):
            count=count+1 if ok else 0;counters.append(count)
            if a['terminated'][row,0]:count=0
        checks[f'{group}_continuous_standing']=bool(np.array_equal(counters,a['stand_steps'][:,0]))
        checks[f'{group}_success']=bool(np.array_equal(np.asarray(counters)>=round(3/dt),a['success'][:,0]))
        checks[f'{group}_checkpoint_unchanged']=m['checkpoint_sha256']==m['checkpoint_sha256_after']==runs['checkpoint_sha256']
        checks[f'{group}_parameter_log']=f'[slow-radius-check] {radius}' in (ROOT/f'evidence/replay_{group}/terminal.log').read_text()
        checks[f'{group}_duration']=abs(m['simulated_seconds']-runs['seconds'])<=dt
        checks[f'{group}_same_seed_env']=m['num_envs']==1 and 'seed=42' in m['argv']
        completed=a['waypoints_completed'][:,0]
        arrivals={name:(float((np.flatnonzero(completed>=n)[0]+1)*dt) if (completed>=n).any() else None) for n,name in enumerate('ABC',1)}
        outcomes[group]={
            'arrivals_s':arrivals,'final_xy':pos[-1,:2].tolist(),
            'min_distance_to_A':float(np.linalg.norm(pos[:,:2]-route[0],axis=1).min()),
            'max_waypoints_completed':int(completed.max()),'max_stand_seconds':max(counters)*dt,
            'success':bool(a['success'].any()),'terminated_count':int(a['terminated'].sum()),
            'mean_vx':float(a['local_linvel'][:,0,0].mean()),
            'mean_command_vx':float(a['commands_used'][:,0,0].mean()),
        }
    ac=runs['A']['cfg'];bc=runs['B']['cfg'];ac['task']['slow_radius']=bc['task']['slow_radius']
    checks['cfg_only_slow_radius_differs']=ac==bc
    checks['same_initial_base']=runs['A']['initial_base_pos']==runs['B']['initial_base_pos']
    checks['same_initial_joints']=runs['A']['initial_joint_pos']==runs['B']['initial_joint_pos']
    checks['new_processes']=runs['A']['pid']!=runs['B']['pid']
    checks['same_checkpoint_path']=runs['A']['checkpoint']==runs['B']['checkpoint']
    checks['same_duration']=runs['A']['steps']==runs['B']['steps']
    checks['restored']=runs['module_restored']
    package=ROOT/'source/motrix_envs/src/motrix_envs/locomotion/go1_waypoint'
    checks['source_restored_to_task']=all((package/f).read_bytes()==(ROOT/'task/go1_waypoint'/f).read_bytes() for f in ['cfg.py','env.py','logic.py'])
    checks['temporary_print_removed']='[slow-radius-check]' not in (package/'env.py').read_text()
    checks['checkpoint_current']=hashlib.sha256(Path(runs['checkpoint']).read_bytes()).hexdigest()==runs['checkpoint_sha256']
    result={'checks':checks,'all_checks_pass':all(checks.values()),'outcomes':outcomes,
            'checkpoint':runs['checkpoint'],'checkpoint_sha256':runs['checkpoint_sha256']}
    (ROOT/'evidence/ab_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2));assert result['all_checks_pass']


if __name__=='__main__':main()
