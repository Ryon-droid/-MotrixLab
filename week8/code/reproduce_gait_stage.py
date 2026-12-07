"""Load a preserved gait training implementation without changing current code."""
import argparse
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--historical-stage',type=int,choices=(0,1,2,3),required=True)
    args,rest=p.parse_known_args()
    folder=ROOT/'code' if args.historical_stage==3 else ROOT/'evidence/gait_review'/f'stage{args.historical_stage}_source'
    module=types.ModuleType('gait_task');module.__file__=str(ROOT/'code/gait_task.py');sys.modules['gait_task']=module
    exec(compile((folder/'gait_task.py').read_text(),str(folder/'gait_task.py'),'exec'),module.__dict__)
    sys.argv=[str(folder/'train_gait.py')]+(rest[1:] if rest[:1]==['--'] else rest)
    scope={'__name__':'__main__','__file__':str(ROOT/'code/train_gait.py')}
    exec(compile((folder/'train_gait.py').read_text(),str(folder/'train_gait.py'),'exec'),scope)


if __name__=='__main__':main()
