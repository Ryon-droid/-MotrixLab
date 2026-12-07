"""Create a lower-resolution training heightfield; leave official replay intact."""
import json
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/vbot_official/vbot/xmls"


def main():
    original = Image.open(XML / "assets/H_section_01_0122_16.png").convert("L")
    reduced = original.resize((512, 182), Image.Resampling.BILINEAR)
    reduced.save(XML / "assets/week8_heightmap_train.png")
    collision = (XML / "week8_collision.xml").read_text().replace(
        'file="H_section_01_0122_16.png"', 'file="week8_heightmap_train.png"'
    )
    (XML / "week8_collision_train.xml").write_text(collision)
    scene = (XML / "scene_week8.xml").read_text().replace(
        'file="week8_collision.xml"', 'file="week8_collision_train.xml"'
    )
    (XML / "scene_week8_train.xml").write_text(scene)
    a = np.asarray(original, dtype=np.float32)
    b = np.asarray(reduced.resize(original.size, Image.Resampling.BILINEAR), dtype=np.float32)
    error = (a - b) / (a.max() - a.min()) * .277056
    manifest = {"original_resolution": original.size, "training_resolution": reduced.size,
                "approximation_rmse_m": float(np.sqrt(np.mean(error ** 2))),
                "max_height_error_m": float(np.max(np.abs(error))),
                "purpose": "Reduce the number of contact triangles during training. Final replay uses the unchanged 3060×1090 official heightfield.",
                "unchanged": ["robot", "ramp", "platform", "walls", "course dimensions"]}
    (ROOT / "evidence/training_terrain.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
