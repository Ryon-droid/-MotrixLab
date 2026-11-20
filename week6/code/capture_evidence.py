"""Capture annotated source panels and the real TensorBoard curve."""

import html
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "source/motrix_envs/src/motrix_envs/locomotion/go1/slope_platform.py"
SUMMARY = json.loads((ROOT / "evidence/ab_summary.json").read_text())


def find(lines, needle):
    return [i + 1 for i, line in enumerate(lines) if needle in line]


def source_panel(page, filename, relative, start, end, highlight, subtitle):
    lines = (ROOT / "source" / relative).read_text().splitlines()
    rows = "".join(
        f'<div class="line {"highlight" if n in highlight else ""}"><span>{n:>3}</span> {html.escape(lines[n - 1])}</div>'
        for n in range(start, end + 1)
    )
    markup = f"""<!doctype html><meta charset="utf-8"><style>
    body {{ margin:0; background:#172333; color:#e1e8f1; font:17px/1.62 "DejaVu Sans Mono",monospace; }}
    header {{ padding:18px 20px; font-size:16px; background:#24364d; overflow-wrap:anywhere; }}
    main {{ padding:18px 8px; width:max-content; min-width:100%; box-sizing:border-box; }}
    .line {{white-space:pre;padding:0 12px;}} .line span {{color:#8fa4bc;}}
    .highlight {{background:#65501b;color:#fff3bf;}}
    footer {{font-size:13px;padding:14px 20px;color:#b4c6dc;}}</style>
    <header>MotrixLab 0.4.0b1 · actual source text<br>{html.escape(relative)}<br>{html.escape(subtitle)}</header>
    <main>{rows}</main><footer>Browser screenshot of the real file; highlighted lines are the parameter and its use site.</footer>"""
    panel = ROOT / "evidence" / f"{filename}.html"
    panel.write_text(markup)
    page.goto(panel.as_uri())
    page.set_viewport_size({"width": 1480, "height": 900})
    page.screenshot(path=str(ROOT / "evidence" / f"{filename}.png"), full_page=True)


def main():
    lines = MODULE.read_text().splitlines()
    max_speed = find(lines, "max_speed: float")[:1]
    config_start = max(1, (find(lines, "class PlatformTaskCfg:")[0]) - 2)
    config_end = config_start + 42
    usage = find(lines, "task.max_speed")
    usage_start = find(lines, "def _update_goal_commands")[0] - 2
    usage_end = usage_start + 45
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1480, "height": 900})
        source_panel(
            page,
            "code_cfg",
            str(MODULE.relative_to(ROOT / "source")),
            config_start,
            config_end,
            set(max_speed),
            "PlatformTaskCfg.max_speed — the only value changed between groups A and B.",
        )
        source_panel(
            page,
            "code_env",
            str(MODULE.relative_to(ROOT / "source")),
            usage_start,
            usage_end,
            set(usage) | set(find(lines, "inside_stop")),
            "Go1SlopePlatformTask._update_goal_commands() — yaw-relative target, max_speed clamp and stop-zone zeroing.",
        )
        page.set_viewport_size({"width": 1450, "height": 900})
        page.goto("http://127.0.0.1:6008/#scalars", wait_until="networkidle")
        page.wait_for_timeout(2500)
        page.locator("input").nth(3).fill("^Loss/value$")
        page.wait_for_timeout(1500)
        page.get_by_text("Ignore outliers in chart scaling", exact=True).click()
        page.locator('input[type="number"]').fill("0")
        page.locator('input[type="number"]').press("Enter")
        page.mouse.click(397, 446)
        page.wait_for_timeout(1200)
        page.screenshot(
            path=str(ROOT / "evidence/tensorboard_value.png"),
            clip={"x": 0, "y": 0, "width": 1450, "height": 690},
        )
        browser.close()


if __name__ == "__main__":
    main()
