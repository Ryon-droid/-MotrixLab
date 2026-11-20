"""Run the week-6 A/B replay: same checkpoint, only PlatformTaskCfg.max_speed changed."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
MODULE = SOURCE / "motrix_envs/src/motrix_envs/locomotion/go1/slope_platform.py"
EVIDENCE = ROOT / "evidence"
PYTHON = ROOT / ".venv/bin/python"

SRC_DIRS = [
    "motrix_envs/src",
    "motrix_env_core/src",
    "motrix_env_motrixsim/src",
    "motrix_env_mujoco/src",
    "motrix_robots/src",
    "motrix_rl/src",
    "motrix_rl_rslrl/src",
    "motrix_rl_skrl/src",
    "motrix_rl_builtin/src",
    "motrix_deploy/src",
    "motrix_deploy_tasks/src",
]
ENV = os.environ.copy()
ENV["PYTHONPATH"] = ":".join(str(SOURCE / d) for d in SRC_DIRS)
ENV["OMP_NUM_THREADS"] = "8"
ENV["MKL_NUM_THREADS"] = "8"
ENV["WEEK6_OUTPUT_DIR"] = str(ROOT)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_max_speed(value: float) -> None:
    text = MODULE.read_text()
    pattern = r"(class PlatformTaskCfg:[\s\S]*?max_speed: float = )[0-9.]+"
    new, count = re.subn(pattern, rf"\g<1>{value}", text, count=1)
    if count != 1:
        raise RuntimeError("max_speed field not found exactly once")
    MODULE.write_text(new)


def latest_run() -> Path:
    runs = sorted(
        (SOURCE / "runs/go1-slope-platform/rslrl/torch/ppo").glob("*"),
        key=lambda p: p.stat().st_mtime,
    )
    for run in reversed(runs):
        if (run / "checkpoints/latest.pt").exists() and (run / "metadata.json").exists():
            return run
    raise FileNotFoundError("no completed run with checkpoints/latest.pt")


def run_group(group: str, policy: Path, seconds: float) -> dict:
    out = EVIDENCE / f"replay_{group}"
    if out.exists():
        shutil.rmtree(out)
    cmd = [
        str(PYTHON),
        str(ROOT / "code/record_play.py"),
        "env=go1-slope-platform",
        f"policy={policy}",
        "num_envs=1",
        "seed=42",
        "record_video=true",
        f"record_seconds={seconds}",
        "record_width=960",
        "record_height=640",
    ]
    result = subprocess.run(cmd, cwd=SOURCE, env=ENV, text=True, capture_output=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "terminal.log").write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"group {group} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["returncode"] = result.returncode
    manifest["command"] = " ".join(cmd)
    manifest["checkpoint_sha256_after"] = sha256(policy)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def calculate(position_gain=0.8, stop_radius=0.25):
    rows = []
    for distance in (2.0, 0.3):
        raw = position_gain * distance
        row = {"target_relative_xy": [distance, 0.0], "v_raw": [raw, 0.0], "groups": {}}
        for group, limit in (("A", 0.5), ("B", 0.25)):
            if distance <= stop_radius:
                command = [0.0, 0.0, 0.0]
                scale = 0.0
            else:
                scale = min(1.0, limit / max(raw, 1e-6))
                command = [raw * scale, 0.0, 0.0]
            row["groups"][group] = {
                "max_speed": limit,
                "scale": scale,
                "limited": scale < 1.0,
                "command": command,
            }
        rows.append(row)
    return {
        "position_gain": position_gain,
        "stop_radius": stop_radius,
        "yaw": 0.0,
        "rows": rows,
    }


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
    run = latest_run()
    policy = (run / "checkpoints/latest.pt").resolve()
    before = sha256(MODULE)
    initial_text = MODULE.read_text()
    EVIDENCE.mkdir(exist_ok=True)
    (EVIDENCE / "command_calc.json").write_text(
        json.dumps(calculate(), ensure_ascii=False, indent=2)
    )

    set_max_speed(0.5)
    a = run_group("A", policy, seconds)
    set_max_speed(0.25)
    b = run_group("B", policy, seconds)
    MODULE.write_text(initial_text)
    if sha256(MODULE) != before:
        raise RuntimeError("failed to restore the task module")
    if (SOURCE / "runs").exists():
        pass

    summary = {
        "run_dir": str(run),
        "policy": str(policy),
        "policy_sha256": sha256(policy),
        "module_sha256": before,
        "module_restored": True,
        "seconds": seconds,
        "calc": calculate(),
        "A": {k: a[k] for k in ("max_speed", "steps", "final_distance", "min_distance", "reached_platform", "reached_stop_zone", "max_stand_steps", "success_steps", "max_forward_progress", "mean_forward_velocity", "max_tilt_degrees", "checkpoint_sha256")},
        "B": {k: b[k] for k in ("max_speed", "steps", "final_distance", "min_distance", "reached_platform", "reached_stop_zone", "max_stand_steps", "success_steps", "max_forward_progress", "mean_forward_velocity", "max_tilt_degrees", "checkpoint_sha256")},
    }
    (EVIDENCE / "ab_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
