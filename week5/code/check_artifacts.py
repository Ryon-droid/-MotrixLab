"""Check report references, video frame counts, PDF text, and submission ZIP."""

import hashlib
import json
import re
import zipfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def main():
    answer = (ROOT / "answer.md").read_text()
    refs = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", answer)
    local = [x for x in refs if not x.startswith("https://")]
    assert all((ROOT / relative).is_file() for relative in local)
    assert "［填写］" not in answer and "________________" not in answer
    pdf = PdfReader(ROOT / "第五周作业.pdf")
    assert len(pdf.pages) >= 5
    text = "\n".join(page.extract_text() for page in pdf.pages)
    for term in ["Loss/value", "latest.pt", "0.925", "0.0802", "0.2226", "34"]:
        assert term in text, term
    assert sum(len(page.images) for page in pdf.pages) >= 9
    for page in pdf.pages:
        for ref in page.get("/Annots", []):
            uri = str(ref.get_object().get("/A", {}).get("/URI", ""))
            assert not uri.startswith("file:"), uri
    video_summary = {}
    for group in "AB":
        reader = imageio.get_reader(ROOT / f"videos/go1_{group}.mp4")
        meta = reader.get_meta_data()
        frames = reader.count_frames()
        first, last = reader.get_data(0), reader.get_data(frames - 1)
        reader.close()
        assert frames == 600 and meta["fps"] == 60 and meta["duration"] == 10
        assert first.shape == last.shape == (640, 960, 3)
        assert np.mean(np.abs(first.astype(float) - last)) > 1
        video_summary[group] = {
            "frames": frames,
            "fps": meta["fps"],
            "duration": meta["duration"],
            "size": meta["size"],
        }
    with zipfile.ZipFile(ROOT / "第五周提交材料.zip") as z:
        assert z.testzip() is None
        assert all(relative in z.namelist() for relative in local)
        assert all(
            z.read(relative) == (ROOT / relative).read_bytes() for relative in local
        )
        assert "第五周作业.pdf" in z.namelist()
    manifest = json.loads((ROOT / "evidence/deliverable_manifest.json").read_text())
    for relative, entry in manifest.items():
        data = (ROOT / relative).read_bytes()
        assert (
            len(data) == entry["bytes"]
            and hashlib.sha256(data).hexdigest() == entry["sha256"]
        ), relative
    result = {
        "passed": True,
        "pdf_pages": len(pdf.pages),
        "local_references": len(local),
        "videos": video_summary,
    }
    (ROOT / "evidence/artifact_verification.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
