"""Capture source text and the actual TensorBoard UI with system Chromium."""

import html
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def source_panel(page, filename, relative, start, end, highlight):
    lines = (ROOT / "source" / relative).read_text().splitlines()
    rows = "".join(
        f'<div class="line {"highlight" if n in highlight else ""}"><span>{n:>3}</span> {html.escape(lines[n - 1])}</div>'
        for n in range(start, end + 1)
    )
    markup = f"""<!doctype html><meta charset="utf-8"><style>
    body {{ margin:0; background:#172333; color:#e1e8f1; font:18px/1.65 "DejaVu Sans Mono",monospace; }}
    header {{ padding:20px; font-size:17px; background:#24364d; overflow-wrap:anywhere; }}
    main {{ padding:20px 8px; width:max-content; min-width:100%; box-sizing:border-box; }}
    .line {{white-space:pre;padding:0 12px;}} .line span {{color:#8fa4bc;}}
    .highlight {{background:#65501b;color:#fff3bf;}}
    footer {{font-size:14px;padding:15px 20px;color:#b4c6dc;}}</style>
    <header>MotrixLab v0.4.0b1 · Actual source text<br>{html.escape(relative)}</header>
    <main>{rows}</main><footer>Browser screenshot of original file text and line numbers; highlighted lines are used in this experiment.</footer>"""
    panel = ROOT / "evidence" / f"{filename}.html"
    panel.write_text(markup)
    page.goto(panel.as_uri())
    page.set_viewport_size({"width": 1460, "height": 900})
    page.screenshot(path=str(ROOT / "evidence" / f"{filename}.png"), full_page=True)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome", args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1450, "height": 900})
        source_panel(
            page,
            "code_cfg",
            "motrix_envs/src/motrix_envs/locomotion/quadruped/go1.py",
            23,
            40,
            {34},
        )
        source_panel(
            page,
            "code_action",
            "motrix_envs/src/motrix_envs/locomotion/quadruped/walk_np.py",
            330,
            344,
            {339, 340, 341, 342, 343},
        )
        page.set_viewport_size({"width": 1450, "height": 900})
        page.goto("http://127.0.0.1:6008/#scalars", wait_until="networkidle")
        page.wait_for_timeout(2000)
        page.locator("input").nth(3).fill("^Loss/value$")
        page.wait_for_timeout(1200)
        # Disable chart outlier clipping so all recorded values are visible.
        page.get_by_text("Ignore outliers in chart scaling", exact=True).click()
        page.locator('input[type="number"]').fill("0")
        page.locator('input[type="number"]').press("Enter")
        # TensorBoard's first expand icon expands the filtered value-loss card.
        page.mouse.click(397, 446)
        page.wait_for_timeout(1000)
        page.screenshot(
            path=str(ROOT / "evidence/tensorboard_value.png"),
            clip={"x": 0, "y": 0, "width": 1450, "height": 690},
        )
        browser.close()


if __name__ == "__main__":
    main()
