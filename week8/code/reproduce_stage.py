"""Run one historical training stage using its preserved implementation."""
import argparse
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    args, rest = parser.parse_known_args()
    directory = ROOT / ("evidence/training_v1" if args.stage == 1 else "evidence/training_v2" if args.stage == 2 else "code")
    module = types.ModuleType("task")
    module.__file__ = str(ROOT / "code/task.py")
    sys.modules["task"] = module
    exec(compile((directory / "task.py").read_text(), str(directory / "task.py"), "exec"), module.__dict__)
    sys.argv = [str(directory / "train.py")] + ([v for v in rest[1:]] if rest[:1] == ["--"] else rest)
    context = {"__name__": "__main__", "__file__": str(ROOT / "code/train.py")}
    exec(compile((directory / "train.py").read_text(), str(directory / "train.py"), "exec"), context)


if __name__ == "__main__":
    main()
