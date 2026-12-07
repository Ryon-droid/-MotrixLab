"""Train with the pinned official branch's SKRL PPO implementation."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import motrixsim
import task
from motrix_rl.skrl.torch.train.ppo import Trainer


class ArenaTrainer(Trainer):
    resume_checkpoint = None

    def _make_model(self, env, rlcfg):
        models = super()._make_model(env, rlcfg)
        # The upstream default log_std=1 means std=2.718 rad offsets.
        # Start with std=0.6 for torque-limited VBot, then let PPO learn it.
        with torch.no_grad():
            models["policy"].log_std_parameter.fill_(float(np.log(.6)))
        return models

    def _make_agent(self, models, env, ppo_cfg):
        agent = super()._make_agent(models, env, ppo_cfg)
        if self.resume_checkpoint:
            agent.load(str(self.resume_checkpoint))
        return agent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path)
    p.add_argument("--training-lod", action="store_true")
    p.add_argument("--curriculum-start", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    if hasattr(motrixsim, "init_thread_pool"):
        motrixsim.init_thread_pool(num_threads=int(os.environ.get("RAYON_NUM_THREADS", 8)))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    task.register_training()
    os.environ["WEEK8_TRAINING_LOD"] = "1" if args.training_lod else "0"
    os.environ["WEEK8_CURRICULUM_START"] = str(args.curriculum_start)
    os.chdir(task.ROOT)
    cfg = dict(num_envs=args.num_envs, max_env_steps=args.num_envs * args.updates * 24,
               check_point_interval=24 * min(100, args.updates), seed=args.seed)
    manifest = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "cfg_override": cfg, "torch": torch.__version__,
                "cuda": torch.cuda.is_available(), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "started_unix": time.time(), "initial_checkpoint": str(args.resume) if args.resume else None,
                "initial_action_std": .6,
                "algorithm": "official MotrixArena-S1 motrix_rl.skrl.torch.train.ppo.Trainer"}
    (task.ROOT / "evidence/training_config.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)
    trainer = ArenaTrainer(task.TASK, "np", cfg_override=cfg)
    trainer.resume_checkpoint = args.resume.resolve() if args.resume else None
    trainer.train()
    manifest["completed_unix"] = time.time()
    manifest["exit_status"] = "completed"
    (task.ROOT / "evidence/training_config.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
