"""Build a self-contained Chinese PDF/HTML and a verified submission ZIP."""
import base64
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import zipfile
from urllib.parse import unquote

import markdown
from playwright.sync_api import sync_playwright
from pypdf import PdfWriter
from pypdf.generic import NameObject, TextStringObject

ROOT = Path(__file__).resolve().parents[1]


def main():
    answer = (ROOT / "answer.md").read_text()
    body = markdown.markdown(answer, extensions=["tables", "fenced_code"])
    css = """
    @page {size:A4;margin:14mm 13mm 16mm;}
    * {box-sizing:border-box} body {margin:0;color:#26394a;font:9.5pt/1.6 'Noto Sans CJK SC',sans-serif;}
    h1 {font-size:23pt;line-height:1.4;color:#16445d;margin:0 0 14pt;}
    h2 {font-size:16pt;color:#175d78;margin:21pt 0 10pt;break-after:avoid;break-before:page;}
    h3 {font-size:11.5pt;color:#175d78;margin:12pt 0 6pt;break-after:avoid;}
    p {margin:6pt 0;orphans:3;widows:3} strong {color:#16445d}
    a {color:#17688a;text-decoration:none;overflow-wrap:anywhere;}
    code {font:7.4pt/1.6 'DejaVu Sans Mono','Noto Sans CJK SC',monospace;overflow-wrap:anywhere;}
    pre {white-space:pre-wrap;overflow-wrap:anywhere;background:#eff4f8;border-left:3pt solid #5494ad;padding:8pt;break-inside:avoid;}
    table {border-collapse:collapse;width:100%;table-layout:fixed;font-size:8.2pt;line-height:1.6;margin:8pt 0;break-inside:avoid;}
    td,th {border:.5pt solid #c9d6df;padding:5pt;vertical-align:top;overflow-wrap:anywhere;}
    th {background:#e0edf4;text-align:left} tr {break-inside:avoid} thead {display:table-header-group}
    tbody tr:nth-child(even) {background:#f3f7fa}
    img {display:block;max-width:100%;max-height:175mm;object-fit:contain;margin:10pt auto;}
    img[alt^="同一连续视频"] {max-height:110mm;}
    p:has(>img) {break-inside:avoid} li {margin:4pt 0} ol,ul {padding-left:18pt}
    @media screen {body {max-width:1000px;margin:32px auto;padding:0 24px}}
    """
    markup = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第八周作业：VBot 越障导航</title><style>{css}</style><body>{body}</body></html>'
    for src in re.findall(r'<img[^>]+src="([^"]+)"', markup):
        path = ROOT / src
        if not path.is_file():
            raise FileNotFoundError(path)
        data = base64.b64encode(path.read_bytes()).decode()
        markup = markup.replace(f'src="{src}"', f'src="data:{mimetypes.guess_type(src)[0]};base64,{data}"')
    html = ROOT / "第八周作业.html"
    html.write_text(markup)
    pdf = ROOT / "第八周作业.pdf"
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page()
        page.goto(html.as_uri(), wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        missing = page.locator("img").evaluate_all("es=>es.filter(e=>!e.complete||!e.naturalWidth).map(e=>e.src.slice(0,80))")
        if missing:
            raise RuntimeError(missing)
        page.pdf(path=str(pdf), print_background=True, prefer_css_page_size=True,
                 display_header_footer=True, header_template="<div></div>",
                 footer_template='<div style="width:100%;padding:0 45px;color:#667988;font:8px Arial;display:flex;justify-content:space-between"><span>Week 8 | MotrixArena S1 | VBot | 2026-12-07</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>', outline=True)
        browser.close()
    writer = PdfWriter(clone_from=pdf)
    for page in writer.pages:
        for ref in page.get("/Annots", []):
            action = ref.get_object().get("/A", {})
            uri = str(action.get("/URI", ""))
            if uri.startswith(ROOT.as_uri() + "/"):
                action[NameObject("/URI")] = TextStringObject(unquote(uri[len(ROOT.as_uri()) + 1:]))
    writer.add_metadata({"/Title": "第八周结营作业：VBot 越障导航"})
    with pdf.open("wb") as f:
        writer.write(f)

    files = {"第八周作业.pdf", "第八周作业.html", "answer.md", "README.md", "requirements.lock.txt", "requirements-tools.txt", ".gitignore", "assets/official-source.tar.gz"}
    for folder in ("code", "evidence", "videos", "models"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.name not in {"deliverable_manifest.json", "build_report.log"}:
                files.add(str(path.relative_to(ROOT)))
    selection = json.loads((ROOT / "evidence/training_selection.json").read_text())
    for stage in selection["stages"]:
        files.add(stage["checkpoint"])
        run = ROOT / stage["checkpoint"]
        for event in run.parent.parent.glob("events.out.tfevents.*"):
            files.add(str(event.relative_to(ROOT)))
    checksums = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(files)}
    archive = ROOT / "第八周提交材料.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.write(ROOT / name, name)
        z.writestr("SHA256SUMS.json", json.dumps(checksums, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(bad)
    result = {"files": len(files), "pdf_pages": len(writer.pages), "zip_integrity": "passed",
              "deliverables": {name: {"bytes": (ROOT / name).stat().st_size, "sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest()} for name in [pdf.name, html.name, archive.name, "models/vbot_week8.pt", "videos/VBot_START_得分区_2026平台.mp4", "videos/VBot_双视角_状态展示.mp4"]}}
    (ROOT / "evidence/deliverable_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
