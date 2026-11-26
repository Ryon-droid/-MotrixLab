"""Build the standalone HTML, Chinese PDF, and compact submission archive."""

import base64
import hashlib
import json
import mimetypes
import re
import zipfile
from pathlib import Path
from urllib.parse import unquote

import markdown
from playwright.sync_api import sync_playwright
from pypdf import PdfWriter
from pypdf.generic import NameObject, TextStringObject

ROOT = Path(__file__).resolve().parents[1]


def main():
    answer = (ROOT / "answer.md").read_text()
    body = markdown.markdown(answer, extensions=["tables", "fenced_code"])
    markup = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第六周作业：Go1 爬坡与平台停稳</title>
    <style>
    @page {size:A4;margin:15mm 13mm 17mm;}
    * {box-sizing:border-box;} body {margin:0;color:#25384a;font:10pt/1.65 "Noto Sans CJK SC",sans-serif;}
    h1 {font-size:23pt;color:#143e5a;line-height:1.4;margin:0 0 16pt;}
    h2 {font-size:16pt;color:#155c79;margin:23pt 0 11pt;break-after:avoid;}
    h2:nth-of-type(n+2) {break-before:page;}
    h3 {font-size:12pt;color:#155c79;margin:17pt 0 9pt;break-after:avoid;}
    p {margin:7pt 0;orphans:3;widows:3;} strong {color:#163d56;}
    a {color:#17688a;text-decoration:none;overflow-wrap:anywhere;}
    code {font:8pt/1.6 "DejaVu Sans Mono","Noto Sans CJK SC",monospace;overflow-wrap:anywhere;}
    pre {white-space:pre-wrap;overflow-wrap:anywhere;padding:9pt;background:#eff4f8;border-left:3pt solid #4d91ac;break-inside:avoid;}
    table {border-collapse:collapse;width:100%;table-layout:fixed;font-size:8.3pt;line-height:1.55;margin:10pt 0;}
    td,th {border:.5pt solid #c9d6df;padding:5pt;vertical-align:top;overflow-wrap:anywhere;}
    th {background:#e0edf4;text-align:left;} tr {break-inside:avoid;} thead {display:table-header-group;}
    tbody tr:nth-child(even) {background:#f3f7fa;}
    img {display:block;max-width:100%;max-height:210mm;object-fit:contain;margin:10pt auto;}
    p:has(>img) {break-inside:avoid;}
    li {margin:4pt 0;} ul {padding-left:20pt;}
    @media screen {body {max-width:1000px;margin:32px auto;padding:0 24px;}}
    </style><body>"""
        + body
        + "</body></html>"
    )
    for src in re.findall(r'<img[^>]+src="([^"]+)"', markup):
        path = ROOT / src
        data = base64.b64encode(path.read_bytes()).decode()
        markup = markup.replace(
            f'src="{src}"', f'src="data:{mimetypes.guess_type(src)[0]};base64,{data}"'
        )
    html_file = ROOT / "第六周作业.html"
    html_file.write_text(markup)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page()
        page.goto(html_file.as_uri(), wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        missing = page.locator("img").evaluate_all(
            "es=>es.filter(e=>!e.complete||!e.naturalWidth).map(e=>e.src.slice(0,80))"
        )
        if missing:
            raise RuntimeError(missing)
        page.pdf(
            path=str(ROOT / "第六周作业.pdf"),
            print_background=True,
            prefer_css_page_size=True,
            display_header_footer=True,
            header_template="<div></div>",
            footer_template='<div style="width:100%;padding:0 48px;color:#667988;font:8px Arial;display:flex;justify-content:space-between"><span>Week 6 | MotrixLab 0.4.0b1 | Ryon-droid | revised 2026-11-26</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>',
            outline=True,
        )
        browser.close()
    pdf_file = ROOT / "第六周作业.pdf"
    writer = PdfWriter(clone_from=pdf_file)
    for page in writer.pages:
        for ref in page.get("/Annots", []):
            action = ref.get_object().get("/A", {})
            uri = str(action.get("/URI", ""))
            if uri.startswith(ROOT.as_uri() + "/"):
                action[NameObject("/URI")] = TextStringObject(
                    unquote(uri[len(ROOT.as_uri()) + 1 :])
                )
    writer.add_metadata({"/Title": "第六周作业：Go1 爬坡与平台停稳", "/Author": "Ryon-droid"})
    with pdf_file.open("wb") as f:
        writer.write(f)
    images = set(re.findall(r"!\[[^\]]*\]\(([^)]+)\)", answer))
    files = [
        "第六周作业.pdf",
        "answer.md",
        "README.md",
        "requirements.txt",
        "requirements.lock.txt",
        "原始作业要求.txt",
        "task/go1_slope_platform.py",
        "task/xmls/ramp_platform_visual.xml",
        "task/rslrl.ppo.yaml",
        "code/env.sh",
        "code/install_task.py",
        "code/record_play.py",
        "code/run_ab.py",
        "code/summarize.py",
        "code/make_figures.py",
        "code/build_report.py",
        "evidence/ab_summary.json",
        "evidence/command_calc.json",
        "evidence/train/train_terminal.log",
        "evidence/replay_A/manifest.json",
        "evidence/replay_A/terminal.log",
        "evidence/replay_A/trajectory.npz",
        "evidence/replay_B/manifest.json",
        "evidence/replay_B/terminal.log",
        "evidence/replay_B/trajectory.npz",
        "videos/go1_A.mp4",
        "videos/go1_B.mp4",
        *sorted(images),
    ]
    with zipfile.ZipFile(ROOT / "第六周提交材料.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for relative in files:
            z.write(ROOT / relative, relative)
    deliverables = [
        "第六周作业.pdf",
        "第六周作业.html",
        "第六周提交材料.zip",
        "answer.md",
        "README.md",
        "requirements.txt",
        "videos/go1_A.mp4",
        "videos/go1_B.mp4",
    ]
    manifest = {
        relative: {
            "bytes": (ROOT / relative).stat().st_size,
            "sha256": hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(),
        }
        for relative in deliverables
        if (ROOT / relative).exists()
    }
    (ROOT / "evidence/deliverable_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(ROOT / "第六周作业.pdf")
    print(ROOT / "第六周提交材料.zip")


if __name__ == "__main__":
    main()
