"""Train a fresh model and record both groups in a separate output directory."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"


def run(command, cwd, env, log_path):
    print("Running: " + " ".join(map(str, command)), flush=True)
    with log_path.open("w") as log:
        result = subprocess.run(
            command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
        log.write(f"\nPROCESS_EXIT_CODE={result.returncode}\n")
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reruns" / datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "evidence"
    evidence.mkdir()
    config = SOURCE / "motrix_envs/src/motrix_envs/locomotion/quadruped/go1.py"
    original = config.read_bytes()
    reference = (ROOT / "evidence/replay_A/go1_config_used.py").read_bytes()
    if original != reference:
        raise ValueError(
            "Restore the official action_scale=0.1 Go1 config before reproducing"
        )
    env = dict(
        os.environ,
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        WEEK5_OUTPUT_DIR=str(output),
    )
    started = time.monotonic()
    train = [
        sys.executable,
        str(SOURCE / "scripts/train.py"),
        "task=go1-walk-flat/rslrl.ppo",
        "num_envs=16",
        "algo.max_iterations=200",
        "seed=42",
        "checkpoint.interval=100",
    ]
    run(train, output, env, evidence / "train.log")
    policy = next((output / "runs").rglob("checkpoints/latest.pt"))
    play = [
        sys.executable,
        str(ROOT / "code/record_play.py"),
        "env=go1-walk-flat",
        f"policy={policy}",
        "num_envs=1",
        "seed=42",
        "record_video=true",
        "record_seconds=10",
        "record_width=960",
        "record_height=640",
    ]
    try:
        run(play, output, env, evidence / "play_A.log")
        config.write_bytes(
            original.replace(
                b"ControlConfig(action_scale=0.1)", b"ControlConfig(action_scale=0.05)"
            )
        )
        run(play, output, env, evidence / "play_B.log")
    finally:
        config.write_bytes(original)
    groups = {
        g: json.loads((evidence / f"replay_{g}/manifest.json").read_text())
        for g in "AB"
    }
    report = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "train_command": train,
        "play_command": play,
        "checkpoint": str(policy.relative_to(output)),
        "checkpoint_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
        "default_config_restored": config.read_bytes() == original,
        "groups": {
            g: {
                k: groups[g][k]
                for k in [
                    "action_scale",
                    "steps",
                    "simulated_seconds",
                    "checkpoint_sha256",
                    "mean_forward_velocity",
                    "max_tilt_degrees",
                    "terminated_count",
                ]
            }
            for g in "AB"
        },
    }
    if not report["default_config_restored"]:
        raise RuntimeError("Go1 config restoration failed")
    (output / "reproduction.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
