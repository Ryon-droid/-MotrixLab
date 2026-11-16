"""Capture real Konsole windows displaying the saved execution evidence."""

import subprocess
import tempfile
import time
from pathlib import Path

from PIL import ImageGrab

ROOT = Path(__file__).resolve().parents[1]


def capture(name, commands):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh") as script:
        script.write("#!/bin/bash\nset -e\n" + commands + "\n")
        script.flush()
        proc = subprocess.Popen(
            [
                "konsole",
                "--separate",
                "--hold",
                "--hide-menubar",
                "--hide-tabbar",
                "--notransparency",
                "--workdir",
                str(ROOT),
                "-p",
                "Font=DejaVu Sans Mono,12,-1,5,50,0,0,0,0,0",
                "-p",
                "TerminalColumns=110",
                "-p",
                "TerminalRows=44",
                "-e",
                "/bin/bash",
                script.name,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(2)
            ids = subprocess.check_output(
                ["xdotool", "search", "--pid", str(proc.pid), "--class", "konsole"],
                text=True,
            ).splitlines()
            wid = ids[-1]
            subprocess.run(
                ["wmctrl", "-ir", wid, "-b", "remove,maximized_vert,maximized_horz"],
                check=True,
            )
            subprocess.run(["wmctrl", "-ir", wid, "-e", "0,40,40,1080,950"], check=True)
            subprocess.run(["xdotool", "windowactivate", "--sync", wid], check=True)
            time.sleep(3)
            values = subprocess.check_output(
                ["xdotool", "getwindowgeometry", "--shell", wid], text=True
            )
            geom = dict(line.split("=", 1) for line in values.splitlines())
            x, y, w, h = (int(geom[k]) for k in ["X", "Y", "WIDTH", "HEIGHT"])
            height = 740 if name == "training_terminal" else 600
            ImageGrab.grab(xdisplay=":20").crop((x, y, x + w, y + min(h, height))).save(
                ROOT / "evidence" / f"{name}.png"
            )
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def main():
    run = next((ROOT / "runs").rglob("metadata.json")).parent.relative_to(ROOT)
    capture(
        "training_terminal",
        """printf '%s\\n' '$ cd week5/source' \
      '$ OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ../.venv/bin/python scripts/train.py task=go1-walk-flat/rslrl.ppo num_envs=16 algo.max_iterations=200 seed=42 checkpoint.interval=100' \
      '--- Saved stdout/stderr from this execution (last update) ---'
tail -27 evidence/train.log
""",
    )
    capture(
        "run_files_terminal",
        f"""printf '%s\\n' '$ ls -lh {run}'
ls -lh '{run}'
printf '\\n%s\\n' '$ ls -lh {run}/checkpoints'
ls -lh '{run}/checkpoints'
printf '\\n%s\\n' '$ sha256sum {run}/checkpoints/latest.pt'
sha256sum '{run}/checkpoints/latest.pt'
""",
    )
    for group in "AB":
        capture(
            f"parameters_{group}_terminal",
            f"""printf '%s\\n' 'Group {group}: actual run parameters and final summary' \
          '$ rg EVIDENCE evidence/play_{group}.log'
rg 'EVIDENCE|Loading policy|Starting evaluation|PROCESS_EXIT_CODE' evidence/play_{group}.log
printf '\\n%s\\n' '$ sha256sum {run}/checkpoints/latest.pt'
sha256sum '{run}/checkpoints/latest.pt'
""",
        )


if __name__ == "__main__":
    main()
