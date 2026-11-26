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
recording_checks = {}
for group in "AB":
    data = np.load(EVIDENCE / f"replay_{group}/trajectory.npz")
    manifest = json.loads((EVIDENCE / f"replay_{group}/manifest.json").read_text())
    task = manifest["cfg"]["platform_task"]
    base = data["base_pos"][:, 0]
    distance = data["distance"][:, 0]
    velocity = data["local_linvel"][:, 0]
    feet = data["feet_world"][:, 0]
    inside_platform = (
        (np.abs(feet[:, :, 0]) <= task["platform_half_width"])
        & (np.abs(feet[:, :, 1]) <= task["platform_half_width"])
        & (feet[:, :, 2] >= task["platform_height"] - task["stand_foot_z_tolerance"])
    ).all(axis=1)
    standing = (
        inside_platform
        & (data["contacts"][:, 0].sum(axis=1) >= task["stand_contacts_min"])
        & (np.abs(base[:, 2] - task["platform_height"] - task["base_height_target"])
           <= task["stand_height_tolerance"])
        & (data["upvector"][:, 0, 2] >= task["stand_up_z_min"])
        & (np.linalg.norm(velocity[:, :2], axis=1) <= task["stand_speed_tolerance"])
        & (distance <= task["stop_radius"])
    )
    stand_steps = np.zeros(len(standing), dtype=np.int32)
    for i, is_standing in enumerate(standing):
        stand_steps[i] = (stand_steps[i - 1] if i else 0) + 1 if is_standing else 0
    success = stand_steps >= round(task["stand_seconds"] / ctrl_dt)
    recording_checks[f"group_{group.lower()}_standing_matches_raw_contacts"] = bool(
        np.array_equal(data["stand_steps"][:, 0], stand_steps)
        and np.array_equal(data["success"][:, 0], success)
    )
    platform = np.where(base[:, 2] >= 0.70)[0]
    stop = np.where(distance <= calc["stop_radius"])[0]
    metrics[group] = {
        "time_to_platform_s": round(float(platform[0] * ctrl_dt), 2) if len(platform) else None,
        "time_to_stop_zone_s": round(float(stop[0] * ctrl_dt), 2) if len(stop) else None,
        "first_5s_mean_forward_velocity": round(float(velocity[: int(round(5 / ctrl_dt)), 0].mean()), 3),
        "max_forward_velocity": round(float(velocity[:, 0].max()), 3),
        "final_base_xyz": base[-1].round(3).tolist(),
        "final_stand_steps": int(stand_steps[-1]),
        "max_stand_steps": int(stand_steps.max()),
        "max_stand_seconds": round(float(stand_steps.max() * ctrl_dt), 2),
        "success_reached": bool(success.any()),
        "first_success_time_s": round(float(np.argmax(success) * ctrl_dt), 2) if success.any() else None,
    }
    summary[group]["timing"] = metrics[group]
    summary[group]["max_stand_steps"] = int(stand_steps.max())
    summary[group]["success_steps"] = int(success.sum())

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
    "max_speed_printed": all(
        f"group={g} max_speed={m['max_speed']}" in (EVIDENCE / f"replay_{g}/terminal.log").read_text()
        for g, m in (("A", manifest_a), ("B", manifest_b))
    ),
    "module_restored": summary["module_restored"] and digest(
        ROOT / "source/motrix_envs/src/motrix_envs/locomotion/go1/slope_platform.py"
    ) == summary["module_sha256"],
    "separate_sequential_processes": (
        manifest_a["pid"] != manifest_b["pid"]
        and manifest_a["completed_utc"] < manifest_b["started_utc"]
    ),
    "both_groups_terminated_zero": manifest_a["terminated_count"] == manifest_b["terminated_count"] == 0,
    "group_a_slower_limit_not_triggered_near_target": calc["rows"][1]["groups"]["A"]["limited"] is False,
    "videos_present": all((ROOT / f"videos/go1_{g}.mp4").stat().st_size > 100_000 for g in "AB"),
    "training_500_iterations": all(
        s in (EVIDENCE / "train/train_terminal.log").read_text()
        for s in ("Learning iteration 499/500", "Training completed")
    ),
    **recording_checks,
}
summary["standing_criterion"] = "Every step: four feet on platform, >=3 actual contacts, inside stop_radius, height/posture/speed within configured limits; 150 consecutive steps required."
summary["outcomes"] = {g: {"reached_3s": metrics[g]["success_reached"],
                            "max_stand_seconds": metrics[g]["max_stand_seconds"]} for g in "AB"}
summary["timing"] = metrics
summary["checks"] = checks
summary["all_checks_pass"] = all(checks.values())
(EVIDENCE / "ab_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps({"timing": metrics, "checks": checks, "all_checks_pass": all(checks.values())}, ensure_ascii=False, indent=2))
