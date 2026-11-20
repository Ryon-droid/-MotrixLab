"""Install the week-6 Go1 ramp/platform task into the local MotrixLab 0.4.0b1 tree."""

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
TASK_DIR = ROOT / "task"

TARGET = SOURCE / "motrix_envs/src/motrix_envs/locomotion/go1/slope_platform.py"
INIT = TARGET.parent / "__init__.py"
CONFIG = SOURCE / "configs/task/go1-slope-platform/rslrl.ppo.yaml"


def main() -> None:
    shutil.copy2(TASK_DIR / "go1_slope_platform.py", TARGET)
    XML_DIR = TARGET.parent / "xmls"
    XML_DIR.mkdir(exist_ok=True)
    shutil.copy2(TASK_DIR / "xmls/ramp_platform_visual.xml", XML_DIR / "ramp_platform_visual.xml")
    text = INIT.read_text()
    if "slope_platform" not in text:
        text = text.replace(
            "from . import walk_stairs_terrain  # noqa: F401 register envs",
            "from . import slope_platform, walk_stairs_terrain  # noqa: F401 register envs",
        )
        INIT.write_text(text)
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TASK_DIR / "rslrl.ppo.yaml", CONFIG)
    print(f"installed {TARGET}")
    print(f"installed {CONFIG}")


if __name__ == "__main__":
    main()
