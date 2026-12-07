"""Check asset provenance, actual robot joint reset, contacts, and batched rewards."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import task


def main():
    def canonical(path):
        tree = ET.parse(path)
        for geom in tree.findall("./worldbody//geom"):
            geom.attrib.pop("name", None)
        def node(element):
            return element.tag, sorted(element.attrib.items()), [node(c) for c in element if isinstance(c.tag, str)]
        return node(tree.getroot())

    checks = {}
    checks["original_collision_physics_preserved"] = canonical(task.XML / "0126_C_section01.xml") == canonical(task.XML / "week8_collision.xml")
    checks["replay_uses_original_heightfield"] = 'file="H_section_01_0122_16.png"' in (task.XML / "week8_collision.xml").read_text()
    checks["course_assets_identical"] = not json.loads((task.ROOT / "evidence/updated_asset_comparison.json").read_text())["differences"]
    env = task.ArenaEnv(task.ArenaCfg(training=False), 4)
    state = env.init_state()
    checks["start_position"] = bool(np.allclose(env.pose(state.data)[:, :3], [0., -2.5, .32], atol=1e-6))
    checks["robot_joint_angles_initialized"] = bool(np.allclose(env._body.get_joint_dof_pos(state.data), env.default_angles, atol=1e-6))
    checks["contacts_enabled"] = not env.model.options.disable_contacts
    checks["gravity_enabled"] = not env.model.options.disable_gravity
    checks["all_terrain_geoms_in_contact_query"] = env.ground_count == 11
    rewards = []
    contacts = []
    max_torque = 0.
    for _ in range(100):
        state = env.step(np.zeros((4, 12), dtype=np.float32))
        state.validate()
        rewards.append(state.reward.copy())
        contacts.append(env.contacts(state.data)[1])
        max_torque = max(max_torque, float(np.max(np.abs(state.data.actuator_ctrls) / env.limits)))
    checks["batch_shapes_valid"] = state.obs.shape == (4, 48) and state.reward.shape == (4,)
    checks["nonzero_finite_reward"] = bool(np.isfinite(rewards).all() and np.any(np.asarray(rewards) != 0.))
    checks["real_foot_contacts_observed"] = bool(np.any(contacts))
    checks["actuator_limits_respected"] = max_torque <= 1.000001
    checks["zero_action_standing_no_fall"] = bool(not state.done.any())
    versions = {p: importlib.metadata.version(p) for p in ("motrixsim", "skrl", "torch", "gymnasium", "numpy")}
    checks["locked_versions"] = versions["motrixsim"] == "0.5.0b2" and versions["skrl"] == "1.4.3" and versions["torch"] == "2.7.0+cu128"
    result = {"checks": checks, "all_checks_pass": all(checks.values()), "versions": versions,
              "ground_geometries": env.ground_count, "max_torque_fraction": max_torque,
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (task.ROOT / "code").glob("*.py")}}
    (task.ROOT / "evidence/task_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
