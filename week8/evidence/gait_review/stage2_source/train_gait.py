"""Train a separate gait candidate; never overwrite the old submission model."""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import gait_task as task
from train import ArenaTrainer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--updates',type=int,default=800)
    p.add_argument('--num-envs',type=int,default=256)
    p.add_argument('--stage',type=int,default=0)
    p.add_argument('--resume',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    os.environ['WEEK8_GAIT_STAGE']=str(args.stage)
    os.environ['WEEK8_TRAINING_LOD']='1'
    os.environ['WEEK8_CURRICULUM_START']='0'
    task.register_training()
    from motrix_envs import registry
    original=registry.make
    def make(name,*a,**kw):
        env=original(name,*a,**kw)
        if name==task.TASK:
            env.cfg.max_episode_seconds=3. if args.stage==0 else 20.
            if args.stage>0:env.total_steps=10000
            # Stage 2 uses corrected attitude feedback and broader yaw starts.
            # The optional height-map feedforward experiment was not adopted.
            print('GAIT_ENV_CFG',json.dumps(dataclasses.asdict(env.cfg)),flush=True)
        return env
    registry.make=make
    trainer=ArenaTrainer(task.TASK,'np',cfg_override=dict(num_envs=args.num_envs,max_env_steps=args.num_envs*24*args.updates,check_point_interval=1200,seed=42))
    trainer.resume_checkpoint=args.resume.resolve() if args.resume else None
    output=task.ROOT/'evidence/gait_review'
    manifest={'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'started':time.time(),
              'method':'joint-space diagonal-trot reference + bounded residual PPO, no external forces or body pose corrections',
              'old_model_unchanged':hashlib.sha256((task.ROOT/'models/vbot_week8.pt').read_bytes()).hexdigest()}
    (output/f'training_stage{args.stage}.json').write_text(json.dumps(manifest,indent=2))
    os.chdir(task.ROOT)
    trainer.train()
    manifest['completed']=time.time()
    (output/f'training_stage{args.stage}.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
