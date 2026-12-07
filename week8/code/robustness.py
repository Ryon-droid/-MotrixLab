"""Evaluate a frozen policy on predeclared starting poses; retain every result."""
import concurrent.futures
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--speed',type=float,default=.6)
    parser.add_argument('--output',type=Path,default=ROOT/'evidence/robustness')
    args=parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True)
    cases = [{"id": "nominal", "seed": 42, "x": 0., "y": -2.5, "yaw_deg": 0.}]
    for i, (x, y, yaw) in enumerate(( (x,y,yaw) for x in [-.15,.15] for y in [-2.65,-2.35] for yaw in [-8.,8.] )):
        cases.append({"id": f"corner_{i:02d}", "seed": 100+i, "x": x, "y": y, "yaw_deg": yaw})
    rng = np.random.default_rng(20261207)
    for i in range(12):
        cases.append({"id": f"random_{i:02d}", "seed": 200+i, "x": float(rng.uniform(-.15,.15)),
                      "y": float(rng.uniform(-2.65,-2.35)), "yaw_deg": float(rng.uniform(-8.,8.))})
    checkpoint = ROOT / "models/vbot_week8.pt"
    protocol = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "cases": cases, "speed_mps":args.speed, "horizon_seconds": 35., "minimum_seconds": 30.,
                "note": "Frozen deterministic mean-action policy. Seeds generate distinct declared initial poses; no action noise or model training. All cases retained, including failures."}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))

    def run(case):
        dest = output / case["id"]
        command = [sys.executable, str(ROOT / "code/evaluate.py"), "--checkpoint", str(checkpoint),
                   "--mode", "score", "--speed",str(args.speed),"--seconds", "35", "--minimum-seconds", "30", "--seed", str(case["seed"]),
                   "--spawn-x", str(case["x"]), "--spawn-y", str(case["y"]), "--yaw-offset-deg", str(case["yaw_deg"]),
                   "--output", str(dest)]
        with (output / (case["id"]+".log")).open("w") as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            result = {**case, "execution_error": process.returncode, "platform_reached": False, "two_regions_and_platform": False}
        else:
            s = json.loads((dest / "summary.json").read_text())
            result = {**case, "platform_reached": s["platform_reached"], "failure": s["failure"],
                      "scoring_regions_entered": s["scoring_regions_entered"],
                      "two_regions_and_platform": s["platform_reached"] and s["scoring_regions_entered"]==2 and not s["failure"],
                      "strict_standing_3s": s["strict_standing"]["reached_3s"],
                      "longest_strict_standing_seconds": s["strict_standing"]["longest_seconds"],
                      "final_position": s["final_position"], "simulated_seconds": s["simulated_seconds"]}
        print(json.dumps(result), flush=True)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, cases))
    n = len(results)
    successful = sum(r["two_regions_and_platform"] for r in results)
    summary = {"protocol": protocol, "trials": n, "two_regions_and_platform_successes": successful,
               "success_rate": successful/n,
               "metric_scope":"Observed pass rate in this mixed nominal/corner/random stress suite, not an estimate of all deployment conditions.",
               "strict_standing_successes": sum(r.get("strict_standing_3s",False) for r in results),
               "execution_errors": sum("execution_error" in r for r in results), "results": results}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ("results","protocol")}), flush=True)


if __name__ == "__main__":
    main()
