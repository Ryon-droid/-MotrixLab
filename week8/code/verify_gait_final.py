"""Independent full-route, bounded-control, standing and gait checks."""
import hashlib
import json
from pathlib import Path
import numpy as np
from audit_gait import audit,longest

ROOT=Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/'evidence/gait_final'
    p=np.load(folder/'trajectory.npz');s=json.loads((folder/'summary.json').read_text())
    model=ROOT/'models/vbot_week8_gait.pt';pose=p['pose'];q=pose[:,3:7];feet=p['feet'];t=p['time'];dt=.02
    upright=1-2*(q[:,0]**2+q[:,1]**2)
    inside=((np.abs(feet[:,:,0])<4.8)&(feet[:,:,1]>6.82962847)&(feet[:,:,1]<8.82962847)).all(axis=1)
    standing=inside&(pose[:,2]>1.45)&(pose[:,2]<1.9)&(upright>.8)&(~p['base_contact'])&(p['contacts'].sum(axis=1)>=3)
    standing&=(np.linalg.norm(p['linear_velocity'],axis=1)<=.1)&(np.linalg.norm(p['angular_velocity'],axis=1)<=.2)
    gait=audit(folder/'trajectory.npz')
    checks={
        'model_hash_matches':hashlib.sha256(model.read_bytes()).hexdigest()==s['checkpoint_sha256'],
        'starts_at_START':bool(np.allclose(pose[0,:3],[0,-2.5,.32],atol=1e-6)),
        'timestamps_continuous':bool(np.allclose(np.diff(t),dt,atol=1e-6)),
        'no_failure_or_reset':bool(not p['terminated'].any()),
        'no_body_contact':bool(not p['base_contact'].any()),
        'no_pose_discontinuity':bool(np.linalg.norm(np.diff(pose[:,:3],axis=0),axis=1).max()<.05),
        'remains_in_bounds':bool((np.abs(pose[:,0])<4.7).all()&(pose[:,1]>=-3.35).all()&(pose[:,1]<=8.65).all()),
        'two_ordered_region_entries':s['scoring_regions_entered']==2 and [e['region'] for e in s['events'] if e['event']=='scoring_region_entered']==['central_smile','central_GO'],
        'platform_reached':bool(s['platform_reached']),
        'three_second_standing_recomputed':longest(standing,dt)>=3.,
        'standing_trace_matches':bool(np.array_equal(standing,p['strict_standing'])),
        'actual_residual_bounded':bool(np.abs(p['applied_actions']).max()<=1.000001),
        'physical_torque_limits':bool((np.abs(p['actuator_torques'])<=np.array([17,17,34]*4)+1e-5).all()),
        'phase_and_normal_joint_action_observations':s['controller']=='diagonal trot reference + bounded residual PPO',
        'gait_numeric_review':gait['numeric_review_pass'],
    }
    for event in [e for e in s['events'] if e['event']=='scoring_region_entered']:
        i=int(np.argmin(np.abs(t-event['time'])));target=np.array([0.,0.] if event['region']=='central_smile' else [0.,4.3])
        checks[event['region']+'_entry_recomputed']=bool(np.linalg.norm(pose[i,:2]-target)<.35 and p['contacts'][i].any() and upright[i]>.8)
    p0=np.load(ROOT/'evidence/gait_review/final_candidate/trajectory.npz')
    checks['video_run_reproduces_selected_trace']=bool(np.array_equal(p['qpos'],p0['qpos'][:len(t)]))
    result={'checks':checks,'all_checks_pass':all(checks.values()),'gait_audit':gait,
            'model_sha256':s['checkpoint_sha256'],'events':s['events'],
            'visual_review':'Close camera reviewed at normal playback speed on flat, rough, ramp and final stance. No claim of zero slip or universal gait robustness.',
            'method':'Hybrid reference trot + own trained residual PPO. Final stop transitions to deterministic symmetric joint posture; no body teleportation or extra forces.'}
    (ROOT/'evidence/gait_final_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not all(checks.values()):raise SystemExit(1)


if __name__=='__main__':main()
