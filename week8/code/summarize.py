"""Independently recheck replay outcomes against raw physics data."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "evidence/final_replay"
    summary = json.loads((output / "summary.json").read_text())
    trajectory = np.load(output / "trajectory.npz")
    cfg = summary["cfg"]
    pose = trajectory["pose"]
    feet = trajectory["feet"]
    contacts = trajectory["contacts"]
    time = trajectory["time"]
    q = pose[:, 3:7]
    upright = 1. - 2. * (q[:, 0] ** 2 + q[:, 1] ** 2)
    inside = ((np.abs(feet[:, :, 0]) < 4.8) & (feet[:, :, 1] > 6.82962847) & (feet[:, :, 1] < 8.82962847)).all(axis=1)
    platform = inside & (pose[:, 2] > 1.45) & (pose[:, 2] < 1.9) & (upright > .8) & (contacts.sum(axis=1) >= 2)
    max_streak = 0
    streak = 0
    first_confirmation = None
    for i, valid in enumerate(platform):
        streak = streak + 1 if valid else 0
        max_streak = max(max_streak, streak)
        if streak >= round(1. / cfg["ctrl_dt"]) and first_confirmation is None:
            first_confirmation = float(time[i])
    entries = []
    for name, target in [("central_smile", [0., 0.]), ("central_GO", [0., 4.3])]:
        distance = np.linalg.norm(pose[:, :2] - target, axis=1)
        valid = (distance < .35) & (contacts.sum(axis=1) >= 1) & (upright > .8)
        if np.any(valid):
            i = int(np.flatnonzero(valid)[0])
            entries.append({"region": name, "time": float(time[i]), "distance_m": float(distance[i]),
                            "supporting_feet": int(contacts[i].sum()), "position": pose[i, :3].tolist()})
    events = [e for e in summary["events"] if e["event"] == "scoring_region_entered"]
    checkpoint = ROOT / "models/vbot_week8.pt"
    checks = {
        "checkpoint_hash_matches": hashlib.sha256(checkpoint.read_bytes()).hexdigest() == summary["checkpoint_sha256"],
        "starts_at_START": bool(np.allclose(pose[0, :3], [0., -2.5, .32], atol=1e-6)),
        "regular_control_timestamps": bool(np.allclose(np.diff(time), cfg["ctrl_dt"], atol=1e-6)),
        "no_teleport_discontinuity": bool(np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1).max() < .05),
        "no_termination_or_reset": bool(not trajectory["terminated"].any()),
        "remains_in_bounds": bool((np.abs(pose[:, 0]) < 4.7).all() and (pose[:, 1] >= -3.35).all() and (pose[:, 1] <= 8.65).all()),
        "upright_throughout": bool((upright > .5).all()),
        "two_entries_independently_confirmed": len(entries) == 2,
        "entry_timestamps_match": len(events) == len(entries) and all(abs(a["time"] - b["time"]) < 1e-6 for a, b in zip(events, entries)),
        "targets_advance_monotonically": bool((np.diff(trajectory["target_index"]) >= 0).all()),
        "all_feet_on_platform_for_one_second": max_streak >= round(1. / cfg["ctrl_dt"]),
        "platform_outcome_matches": bool(summary["platform_reached"]) == (first_confirmation is not None),
        "raw_video_present": (output / "replay.mp4").stat().st_size > 100000,
    }
    result = {"checks": checks, "all_checks_pass": all(checks.values()),
              "outcomes": {"platform_reached": first_confirmation is not None,
                           "platform_confirmation_seconds": first_confirmation,
                           "longest_platform_support_seconds": max_streak * cfg["ctrl_dt"],
                           "scoring_regions_entered": len(entries), "fallen_or_out_of_bounds": bool(trajectory["terminated"].any())},
              "entries": entries, "samples": len(time), "simulated_seconds": float(time[-1]),
              "max_per_step_displacement_m": float(np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1).max()),
              "minimum_upright_cosine": float(upright.min()),
              "scoring_note": "Homework region-entry records; not official competition points."}
    (ROOT / "evidence/replay_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
