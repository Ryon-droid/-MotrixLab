"""Verify every declared stress case against its saved trajectory and summary."""
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    checksum=hashlib.sha256((ROOT/'models/vbot_week8.pt').read_bytes()).hexdigest()
    batches=[]
    for folder in ['robustness','robustness_speed05']:
        root=ROOT/'evidence'/folder
        summary=json.loads((root/'summary.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
        checks={'all_21_cases_present':len(summary['results'])==len(protocol['cases'])==21,
                'declared_order_preserved':[r['id'] for r in summary['results']]==[c['id'] for c in protocol['cases']],
                'same_frozen_checkpoint':protocol['checkpoint_sha256']==checksum,'no_execution_errors':summary['execution_errors']==0}
        for case,result in zip(protocol['cases'],summary['results']):
            s=json.loads((root/case['id']/'summary.json').read_text());p=np.load(root/case['id']/'trajectory.npz')
            checks[case['id']+'_initial_pose']=bool(np.allclose(p['pose'][0,:2],[case['x'],case['y']],atol=1e-6))
            q=p['pose'][0,3:7];yaw=np.arctan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))
            checks[case['id']+'_initial_yaw']=bool(abs(yaw-(np.pi/2+np.deg2rad(case['yaw_deg'])))<1e-5)
            checks[case['id']+'_checkpoint']=s['checkpoint_sha256']==checksum
            checks[case['id']+'_timestamps']=bool(np.allclose(np.diff(p['time']),.02,atol=1e-6))
            checks[case['id']+'_failure_record']=bool(p['terminated'].any())==result['failure']
            steps=best=0
            for v in p['on_platform'][1:]:steps=steps+1 if v else 0;best=max(best,steps)
            checks[case['id']+'_arrival_record']=(best>=50)==result['platform_reached']
            checks[case['id']+'_result']=result['two_regions_and_platform']==(result['platform_reached'] and result['scoring_regions_entered']==2 and not result['failure'])
        checks['totals_recomputed']=sum(r['two_regions_and_platform'] for r in summary['results'])==summary['two_regions_and_platform_successes']
        batches.append({'batch':folder,'checks':checks,'all_checks_pass':all(checks.values())})
    result={'batches':batches,'all_checks_pass':all(b['all_checks_pass'] for b in batches)}
    (ROOT/'evidence/robustness_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'all_checks_pass':result['all_checks_pass'],'batches':[{'batch':b['batch'],'checks':len(b['checks']),'pass':b['all_checks_pass']} for b in batches]},indent=2))
    if not result['all_checks_pass']:raise SystemExit(1)


if __name__=='__main__':main()
