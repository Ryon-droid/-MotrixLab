"""Evaluate every newly saved checkpoint while training continues."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--training-pid", type=int)
    args = p.parse_args()
    run = args.run.resolve()
    seen = set()
    while True:
        candidates = sorted((run / "checkpoints").glob("agent_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
        for checkpoint in candidates:
            if checkpoint.name in seen or time.time() - checkpoint.stat().st_mtime < 3:
                continue
            seen.add(checkpoint.name)
            output = ROOT / "evidence" / ("monitor_" + run.name + "_" + checkpoint.stem)
            with output.with_suffix(".log").open("w") as log:
                result = subprocess.run([
                    sys.executable, str(ROOT / "code/evaluate.py"), "--checkpoint", str(checkpoint),
                    "--mode", "score", "--seconds", "45", "--output", str(output),
                ], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            if result.returncode:
                print("EVALUATION ERROR", checkpoint, result.returncode, flush=True)
                continue
            summary = json.loads((output / "summary.json").read_text())
            report = {k: summary[k] for k in ["checkpoint", "simulated_seconds", "final_position", "platform_reached", "failure", "scoring_regions_entered"]}
            print(json.dumps(report, ensure_ascii=False), flush=True)
            if summary["platform_reached"] and summary["scoring_regions_entered"] >= 2:
                (ROOT / "evidence/success_candidate.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
                return
        if args.training_pid:
            try:
                os.kill(args.training_pid, 0)
            except ProcessLookupError:
                return
        time.sleep(10)


if __name__ == "__main__":
    main()
