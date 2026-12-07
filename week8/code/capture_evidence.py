"""Capture a real terminal with training evidence and the real TensorBoard UI."""
import json
from pathlib import Path
import subprocess
import tempfile
import time
from PIL import ImageGrab
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def terminal(name="training_terminal",commands=None):
    command = commands or """#!/bin/bash
set -e
printf 'WEEK 8 | ACTUAL TRAINING AND SAVED CHECKPOINT\n\n'
cat evidence/training_terminal_excerpt.txt
printf '\nSELECTED SELF-TRAINED MODEL\n'
ls -lh models/vbot_week8.pt
sha256sum models/vbot_week8.pt
printf '\nRAW REPLAY RESULT\n'
source/.venv/bin/python -c 'import json; d=json.load(open("evidence/final_replay/summary.json")); print({k:d[k] for k in ["platform_reached","failure","scoring_regions_entered","simulated_seconds"]})'
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh") as script:
        script.write(command)
        script.flush()
        process = subprocess.Popen([
            "konsole", "--separate", "--hold", "--hide-menubar", "--hide-tabbar", "--notransparency",
            "--workdir", str(ROOT), "-p", "Font=DejaVu Sans Mono,10,-1,5,50,0,0,0,0,0",
            "-p", "TerminalColumns=150", "-p", "TerminalRows=46", "-e", "/bin/bash", script.name,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(2)
            window = subprocess.check_output(["xdotool", "search", "--pid", str(process.pid), "--class", "konsole"], text=True).splitlines()[-1]
            subprocess.run(["wmctrl", "-ir", window, "-b", "remove,maximized_vert,maximized_horz"], check=True)
            subprocess.run(["wmctrl", "-ir", window, "-e", "0,20,20,1500,950"], check=True)
            subprocess.run(["xdotool", "windowactivate", "--sync", window], check=True)
            time.sleep(2)
            values = subprocess.check_output(["xdotool", "getwindowgeometry", "--shell", window], text=True)
            geometry = dict(line.split("=", 1) for line in values.splitlines())
            x, y, w, h = (int(geometry[k]) for k in ("X", "Y", "WIDTH", "HEIGHT"))
            ImageGrab.grab(xdisplay=":20").crop((x, y, x + w, y + h)).save(ROOT / "evidence" / (name+".png"))
        finally:
            process.terminate()
            process.wait(timeout=10)


def tensorboard():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.goto("http://127.0.0.1:6010/#scalars&tagFilter=metrics%20%2F%20forward_velocity", wait_until="networkidle")
        page.wait_for_timeout(4000)
        page.screenshot(path=str(ROOT / "evidence/tensorboard_velocity.png"), full_page=True)
        browser.close()


if __name__ == "__main__":
    terminal()
    tensorboard()
