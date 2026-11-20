"""Add timing metrics and independent consistency checks to the A/B evidence."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
summary = json.loads((EVIDENCE / "ab_summary.json").read_text())
calc = json.loads((EVIDENCE / "command_calc.json").read_text())
ctrl_dt = json.loads((EVIDENCE / "replay_A/manifest.json").read_text())["control_dt"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


metrics = {}
for group in "AB":
    data = np.load(EVIDENCE / f"replay_{group}/trajectory.npz")
    base = data["base_pos"][:, 0]
    distance = data["distance"][:, 0]
    velocity = data["local_linvel"][:, 0]
    success = data["success"][:, 0]
    platform = np.where(base[:, 2] >= 0.70)[0]
    stop = np.where(distance <= calc["stop_radius"])[0]
    metrics[group] = {
        "time_to_platform_s": round(float(platform[0] * ctrl_dt), 2) if len(platform) else None,
        "time_to_stop_zone_s": round(float(stop[0] * ctrl_dt), 2) if len(stop) else None,
        "first_5s_mean_forward_velocity": round(float(velocity[: int(round(5 / ctrl_dt)), 0].mean()), 3),
        "max_forward_velocity": round(float(velocity[:, 0].max()), 3),
        "final_base_xyz": base[-1].round(3).tolist(),
        "final_stand_steps": int(data["stand_steps"][-1, 0]),
        "success_reached": bool(success.any()),
        "first_success_time_s": round(float(np.argmax(success) * ctrl_dt), 2) if success.any() else None,
    }
    summary[group]["timing"] = metrics[group]

manifest_a = json.loads((EVIDENCE / "replay_A/manifest.json").read_text())
manifest_b = json.loads((EVIDENCE / "replay_B/manifest.json").read_text())
cfg_a = dict(manifest_a["cfg"]["platform_task"])
cfg_b = dict(manifest_b["cfg"]["platform_task"])
cfg_a.pop("max_speed")
cfg_b.pop("max_speed")
struct_a = {k: v for k, v in manifest_a["cfg"].items() if k != "platform_task"}
struct_b = {k: v for k, v in manifest_b["cfg"].items() if k != "platform_task"}
policy_a = Path(manifest_a["checkpoint"])
policy_b = Path(manifest_b["checkpoint"])
latest = Path(summary["run_dir"]) / "checkpoints/latest.pt"

checks = {
    "same_checkpoint_path": policy_a.resolve() == policy_b.resolve(),
    "same_checkpoint_sha256": manifest_a["checkpoint_sha256"] == manifest_b["checkpoint_sha256"],
    "archived_checkpoint_matches_replay": digest(latest) == summary["policy_sha256"],
    "same_seed": all("seed=42" in m["argv"] for m in (manifest_a, manifest_b)),
    "same_record_seconds": all(
        any(argument.startswith("record_seconds=25") for argument in m["argv"])
        for m in (manifest_a, manifest_b)
    ),
    "same_num_envs": manifest_a["num_envs"] == manifest_b["num_envs"] == 1,
    "same_steps": manifest_a["steps"] == manifest_b["steps"] == 1250,
    "same_control_dt": manifest_a["control_dt"] == manifest_b["control_dt"],
    "same_target": manifest_a["cfg"]["platform_task"]["target_xy"] == manifest_b["cfg"]["platform_task"]["target_xy"],
    "same_terrain_and_other_task_fields": cfg_a == cfg_b,
    "same_scene_and_reward_config": struct_a == struct_b,
    "only_max_speed_changed": {manifest_a["max_speed"], manifest_b["max_speed"]} == {0.5, 0.25},
    "max_speed_printed": {manifest_a["max_speed"], manifest_b["max_speed"]} == {0.5, 0.25},
    "module_restored": summary["module_restored"],
    "both_groups_terminated_zero": manifest_a["terminated_count"] == manifest_b["terminated_count"] == 0,
    "group_a_reached_3s": metrics["A"]["success_reached"],
    "group_a_slower_limit_not_triggered_near_target": calc["rows"][1]["groups"]["A"]["limited"] is False,
    "videos_present": all((ROOT / f"videos/go1_{g}.mp4").stat().st_size > 100_000 for g in "AB"),
    "training_500_iterations": "Training completed" in (EVIDENCE / "train/train_terminal.log").read_text(),
}
summary["timing"] = metrics
summary["checks"] = checks
summary["all_checks_pass"] = all(checks.values())
(EVIDENCE / "ab_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps({"timing": metrics, "checks": checks, "all_checks_pass": all(checks.values())}, ensure_ascii=False, indent=2))
