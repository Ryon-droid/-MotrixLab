"""Build replay timeline figures from the recorded MP4 files."""

from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
TIMES = (2, 8, 14, 20)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def frame(video, seconds):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {video} at {seconds}s")
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def timeline(group):
    images = [frame(ROOT / f"videos/go1_{group}.mp4", t) for t in TIMES]
    width, height = images[0].size
    label_h = 44
    canvas = Image.new("RGB", (width * 2 + 12, (height + label_h) * 2 + 12), "#1d3143")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT, 25)
    for i, (image, seconds) in enumerate(zip(images, TIMES)):
        x = (i % 2) * (width + 12)
        y = (i // 2) * (height + label_h + 12)
        canvas.paste(image, (x, y + label_h))
        draw.text((x + 12, y + 7), f"{group} 组 · 仿真时间 {seconds:>2d} s", fill="#f3f7fa", font=font)
    canvas.save(ROOT / f"evidence/replay_{group}_timeline.png")


def comparison():
    a = frame(ROOT / "videos/go1_A.mp4", 20)
    b = frame(ROOT / "videos/go1_B.mp4", 20)
    width, height = a.size
    canvas = Image.new("RGB", (width, height * 2 + 100), "#1d3143")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT, 26)
    draw.text((14, 10), "A 组  max_speed=0.5 · 20 s：已进入停止区", fill="#f3f7fa", font=font)
    canvas.paste(a, (0, 50))
    draw.text((14, height + 60), "B 组  max_speed=0.25 · 20 s：仍在接近停止区", fill="#f3f7fa", font=font)
    canvas.paste(b, (0, height + 50 + 50))
    canvas.save(ROOT / "evidence/replay_A_vs_B_20s.png")


if __name__ == "__main__":
    timeline("A")
    timeline("B")
    comparison()
    print("figures written")
