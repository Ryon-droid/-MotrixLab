"""Audit sliding, foot use, air intervals and commanded action excursions.

These local gait-quality limits are engineering review criteria, not official
course rules. Passing numeric checks never substitutes for video review.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def longest(mask,dt):
    current=best=0
    for value in mask:
        current=current+1 if value else 0;best=max(best,current)
    return best*dt


def audit(path):
    p=np.load(path);t=p['time'];dt=float(np.median(np.diff(t)))
    body_speed=np.linalg.norm(np.gradient(p['pose'][:,:2],t,axis=0),axis=1)
    moving=(t>=1)&(body_speed>.1)
    c=p['contacts'];v=np.diff(p['feet'],axis=0)/dt
    horizontal=np.linalg.norm(v[:,:,:2],axis=2)
    continuous_contact=c[1:]&c[:-1]&moving[1:,None]&moving[:-1,None]
    slides=horizontal[continuous_contact]
    names=['FR','FL','RR','RL']
    standing=(body_speed<.03)&(t>2.)
    if 'on_platform' in p:standing&=p['on_platform']
    # Allow a second for physical settling after the final stop command.
    final_stop=np.flatnonzero(standing)
    if len(final_stop):standing&=t>=t[final_stop[0]]+1.
    metrics={'moving_samples':int(moving.sum()),'moving_contact_duty':dict(zip(names,c[moving].mean(axis=0).tolist())),
             'moving_contact_slip_mean_mps':float(slides.mean()) if len(slides) else None,
             'moving_contact_slip_fraction_above_02':float((slides>.2).mean()) if len(slides) else None,
             'moving_flight_fraction':float((c[moving].sum(axis=1)==0).mean()),
             'moving_longest_flight_seconds':longest((c.sum(axis=1)==0)&moving,dt),
             'standing_samples':int(standing.sum()),
             'standing_contact_duty':dict(zip(names,c[standing].mean(axis=0).tolist())) if standing.any() else None,
             'raw_action_peak':float(np.max(np.abs(p['actions']))) if 'actions' in p else None}
    if 'foot_velocity' in p:
        physical_speed=np.linalg.norm(p['foot_velocity'][:,:,:2],axis=2)
        values=physical_speed[c&moving[:,None]]
        metrics['physical_contact_velocity_mean_mps']=float(values.mean())
        metrics['physical_contact_velocity_fraction_above_02']=float((values>.2).mean())
    if 'applied_actions' in p:
        metrics['applied_action_peak']=float(np.abs(p['applied_actions']).max())
    checks={'contact_slide_mean_below_015':bool(len(slides) and slides.mean()<.15),
            'all_feet_participate_in_standing':bool((c[standing].mean(axis=0)>=.8).all()) if standing.sum()>=50 else False,
            'no_sustained_flight':metrics['moving_longest_flight_seconds']<=.08}
    return {'trajectory':str(path),'metrics':metrics,'checks':checks,'numeric_review_pass':all(checks.values()),
            'review_status':'requires human visual review; navigation success alone is insufficient',
            'slip_estimator':'finite difference of saved world-space foot positions during consecutive contact samples'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('trajectory',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=audit(args.trajectory);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
