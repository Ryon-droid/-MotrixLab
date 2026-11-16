"""Verify the saved experiment and official source against their manifests."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    run = json.loads((ROOT / "evidence/run_manifest.json").read_text())
    policy = ROOT / run["checkpoint"]
    check("final_checkpoint_hash", sha(policy) == run["checkpoint_sha256"])
    log = (ROOT / "evidence/train.log").read_text()
    check(
        "training_completed_normally",
        "Learning iteration 199/200" in log
        and "Training completed" in log
        and "PROCESS_EXIT_CODE=0" in log,
    )
    events = EventAccumulator(str(ROOT / run["run_dir"])).Reload()
    value = events.Scalars("Loss/value")
    check(
        "200_real_value_loss_points",
        len(value) == 200 and [v.step for v in value] == list(range(200)),
    )
    check("finite_losses", all(np.isfinite(v.value) for v in value))
    check("training_transition_count", "Total steps: 76800" in log)

    metas, trajectories = [], []
    for group, scale in [("A", 0.1), ("B", 0.05)]:
        out = ROOT / "evidence" / f"replay_{group}"
        m = json.loads((out / "manifest.json").read_text())
        d = np.load(out / "trajectory.npz")
        metas.append(m)
        trajectories.append(d)
        check(f"{group}_loaded_same_checkpoint", m["checkpoint_sha256"] == sha(policy))
        check(f"{group}_scale_applied", m["action_scale"] == scale)
        check(
            f"{group}_space_dimensions",
            (m["actor_observations"], m["critic_observations"], m["action_dimensions"])
            == (49, 52, 12),
        )
        check(
            f"{group}_500_steps_10_seconds",
            m["steps"] == 500
            and m["simulated_seconds"] == 10.0
            and d["actions"].shape == (500, 1, 12),
        )
        check(
            f"{group}_actual_targets",
            np.allclose(
                d["targets"],
                np.asarray(m["default_angles"], dtype=np.float32)
                + scale * d["actions"],
                atol=2e-7,
            ),
        )
        check(f"{group}_command_constant", np.allclose(d["commands"], [0.5, 0.0, 0.0]))
        check(
            f"{group}_finite_trajectory", all(np.isfinite(d[k]).all() for k in d.files)
        )
        check(
            f"{group}_normal_exit",
            "PROCESS_EXIT_CODE=0" in (ROOT / f"evidence/play_{group}.log").read_text(),
        )
        check(
            f"{group}_video_exists",
            (ROOT / f"videos/go1_{group}.mp4").stat().st_size > 100_000,
        )

    a, b = metas
    check("identical_play_arguments", a["argv"] == b["argv"])
    check(
        "independent_sequential_processes",
        a["pid"] != b["pid"] and a["completed_utc"] < b["started_utc"],
    )
    check(
        "identical_initial_position",
        a["initial_base_pos"] == b["initial_base_pos"]
        and a["initial_joint_pos"] == b["initial_joint_pos"],
    )
    check("identical_camera", a["camera"] == b["camera"])
    acfg, bcfg = a["cfg"], b["cfg"]
    acfg["control_config"]["action_scale"] = bcfg["control_config"]["action_scale"]
    check("only_action_scale_config_difference", acfg == bcfg)
    da, db = trajectories
    check(
        "identical_first_policy_action",
        np.array_equal(da["actions"][0], db["actions"][0]),
    )
    default = np.asarray(a["default_angles"])
    check(
        "first_target_offset_halved",
        np.allclose(
            db["targets"][0] - default, 0.5 * (da["targets"][0] - default), atol=2e-7
        ),
    )
    check(
        "example_calculations",
        np.isclose(0.9 + 0.1 * 0.5, 0.95) and np.isclose(0.9 + 0.05 * 0.5, 0.925),
    )
    a_source = (ROOT / "evidence/replay_A/go1_config_used.py").read_text()
    b_source = (ROOT / "evidence/replay_B/go1_config_used.py").read_text()
    check(
        "single_source_edit",
        a_source.replace(
            "ControlConfig(action_scale=0.1)", "ControlConfig(action_scale=0.05)"
        )
        == b_source,
    )
    check(
        "default_restored",
        (
            ROOT / "source/motrix_envs/src/motrix_envs/locomotion/quadruped/go1.py"
        ).read_text()
        == a_source,
    )
    source_manifest = json.loads((ROOT / "evidence/source_manifest.json").read_text())
    check(
        "official_source_files",
        all(
            sha(ROOT / "source" / p) == h for p, h in source_manifest["sha256"].items()
        ),
    )
    (ROOT / "evidence/verification.json").write_text(
        json.dumps({"passed": True, "checks": checks}, indent=2)
    )
    print(json.dumps(checks, indent=2))
    print(f"PASS: {len(checks)} checks")


if __name__ == "__main__":
    main()
