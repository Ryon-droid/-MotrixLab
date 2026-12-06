"""New-process A/B replay, changing only the cfg slow_radius; restore in finally."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'source'
PACKAGE=SOURCE/'motrix_envs/src/motrix_envs/locomotion/go1_waypoint'


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    seconds=float(sys.argv[1]) if len(sys.argv)>1 else 15.0
    runs=sorted((ROOT/'runs/go1-waypoint-flat/rslrl/torch/ppo').glob('*/checkpoints/latest.pt'))
    policy=runs[-1].resolve()
    cfg=PACKAGE/'cfg.py'; envfile=PACKAGE/'env.py'
    cfg_text=cfg.read_text(); env_text=envfile.read_text()
    summary={'checkpoint':str(policy),'checkpoint_sha256':digest(policy),'seconds':seconds,'seed':42,'num_envs':1}
    env=os.environ.copy()
    env['PYTHONPATH']=':'.join(str(p) for p in SOURCE.glob('*/src'))
    env['OMP_NUM_THREADS']=env['MKL_NUM_THREADS']='8'
    env['PYTHONDONTWRITEBYTECODE']='1'
    try:
        envfile.write_text(env_text.replace('        super().__init__(cfg, num_envs, backend=backend)',
            '        super().__init__(cfg, num_envs, backend=backend)\n        print("[slow-radius-check]", self.cfg.task.slow_radius, flush=True)'))
        for group,radius in [('A',0.8),('B',1.6)]:
            cfg.write_text(re.sub(r'(slow_radius: float = )[0-9.]+',rf'\g<1>{radius}',cfg_text,count=1))
            # Avoid timestamp/size cache ambiguity between 0.8 and 1.6 edits.
            for p in PACKAGE.rglob('*.pyc'): p.unlink()
            out=ROOT/'evidence'/f'replay_{group}';out.mkdir(parents=True,exist_ok=True)
            for name in ['cfg.py','env.py','logic.py']:
                (out/name).write_bytes((PACKAGE/name).read_bytes())
            cmd=[str(ROOT/'.venv/bin/python'),str(ROOT/'code/record_play.py'),'env=go1-waypoint-flat',
                 f'policy={policy}','num_envs=1','seed=42','record_video=true',f'record_seconds={seconds}',
                 'record_width=960','record_height=640']
            (out/'command.json').write_text(json.dumps(cmd,indent=2))
            with (out/'terminal.log').open('w') as log:
                result=subprocess.run(cmd,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode: raise RuntimeError(f'{group} failed; see {out}/terminal.log')
            manifest=json.loads((out/'manifest.json').read_text())
            manifest['command']=' '.join(cmd);manifest['returncode']=result.returncode
            manifest['checkpoint_sha256_after']=digest(policy)
            (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
            summary[group]=manifest
    finally:
        cfg.write_text(cfg_text);envfile.write_text(env_text)
        for p in PACKAGE.rglob('*.pyc'):p.unlink()
    summary['module_restored']=cfg.read_text()==cfg_text and envfile.read_text()==env_text
    (ROOT/'evidence/ab_runs.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print('Completed A/B; parameters restored:',summary['module_restored'])


if __name__=='__main__': main()
