"""Independently audit extended standing and foot contact within local regions."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def longest(mask, times, dt, required):
    run = best = 0
    confirmed = None
    for valid, time in zip(mask, times):
        run = run+1 if valid else 0
        best = max(best,run)
        if run >= round(required/dt) and confirmed is None:
            confirmed = float(time)
    return {"longest_seconds": best*dt, "confirmed_time": confirmed, "passed": confirmed is not None}


def main():
    path = ROOT / "evidence/optimized_baseline"
    s = json.loads((path / "summary.json").read_text())
    p = np.load(path / "trajectory.npz")
    old = np.load(ROOT / "evidence/final_replay/trajectory.npz")
    t, pose, feet = p["time"],p["pose"],p["feet"]
    dt=s["cfg"]["ctrl_dt"]
    upright = 1-2*(pose[:,3]**2+pose[:,4]**2)
    platform = ((np.abs(feet[:,:,0])<4.8)&(feet[:,:,1]>6.82962847)&(feet[:,:,1]<8.82962847)).all(axis=1)
    platform &= (pose[:,2]>1.45)&(pose[:,2]<1.9)&(upright>.8)&~p["base_contact"]&~p["terminated"]
    speed = np.linalg.norm(p["linear_velocity"],axis=1)
    angular = np.linalg.norm(p["angular_velocity"],axis=1)
    stable=platform&(p["contacts"].sum(axis=1)>=3)&(speed<=.1)&(angular<=.2)
    standing=longest(stable,t,dt,3.)
    regions=[]
    for name,xy in [("central_smile",[0.,0.]),("central_GO",[0.,4.3])]:
        base_in = np.linalg.norm(pose[:,:2]-xy,axis=1)<.35
        foot_in = np.linalg.norm(feet[:,:,:2]-xy,axis=2)<.65
        mask=base_in&(foot_in&p["contacts"]).any(axis=1)&(upright>.8)&~p["base_contact"]&~p["terminated"]
        regions.append({"region":name,"center":xy,"base_radius_m":.35,"supporting_foot_radius_m":.65,
                        "required_dwell_seconds":.1,**longest(mask,t,dt,.1)})
    checks={"checkpoint_unchanged":hashlib.sha256((ROOT/'models/vbot_week8.pt').read_bytes()).hexdigest()==s['checkpoint_sha256'],
            "original_success_trajectory_preserved":bool(np.array_equal(p['qpos'][:len(old['time'])],old['qpos'])),
            "no_failures_or_reset":bool(not p['terminated'].any()),
            "base_never_contacts_terrain":bool(not p['base_contact'].any()),
            "standing_mask_matches_logger":bool(np.array_equal(stable,p['strict_standing'])),
            "standing_3s_confirmed":standing['passed'],
            "standing_time_matches":standing['confirmed_time']==s['strict_standing']['confirmed_time'],
            "both_regions_have_persistent_local_foot_contact":all(r['passed'] for r in regions),
            "timestamps_continuous":bool(np.allclose(np.diff(t),dt,atol=1e-6)),
            "extended_to_30_seconds":bool(t[-1]>=30.)}
    result={"checks":checks,"all_checks_pass":all(checks.values()),"standing":standing,"regions":regions,
            "final_5s_max_linear_speed_mps":float(speed[t>=25].max()),
            "final_5s_max_angular_speed_radps":float(angular[t>=25].max()),
            "criteria_source":"Additional local engineering checks, not official competition boundaries or scoring rules.",
            "trajectory_sha256":hashlib.sha256((path/'trajectory.npz').read_bytes()).hexdigest()}
    (ROOT/'evidence/optimization_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not all(checks.values()):raise SystemExit(1)


if __name__=='__main__':main()
