"""Plot measured training scalars and continuous replay state; no synthetic data."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 10})


def main():
    data = np.load(ROOT / "evidence/final_replay/trajectory.npz")
    summary = json.loads((ROOT / "evidence/final_replay/summary.json").read_text())
    t, pose = data["time"], data["pose"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    ax = axs[0]
    ax.axhspan(-1.5, 1.5, color="#ecd796", alpha=.45, label="坑洼")
    ax.axhspan(2, 6.8296, color="#edab9d", alpha=.4, label="斜坡")
    ax.axhspan(6.8296, 8.8296, color="#94d2ba", alpha=.5, label="2026 平台")
    ax.plot(pose[:, 0], pose[:, 1], color="#185a8d", lw=2)
    for label, target in [("笑脸", [0, 0]), ("GO", [0, 4.3]), ("平台", [0, 7.75])]:
        ax.scatter(*target, marker="x", color="#9b3335", s=40)
        ax.annotate(label, target, xytext=(10, 0), textcoords="offset points")
    ax.scatter(*pose[0, :2], color="#185a8d", s=25)
    ax.set(xlim=(-1.5, 1.5), ylim=(-3., 8.8), xlabel="横向 x / m", ylabel="前进 y / m", title="实测连续轨迹")
    ax.legend(loc="lower right", fontsize=8)
    axs[1].plot(t, pose[:, 2], label="机身高度", color="#185a8d")
    axs[1].plot(t, data["feet"][:, :, 2].mean(axis=1), label="四脚平均高度", color="#be7352")
    axs[1].axhline(1.29409516, color="#40816a", ls="--", label="平台表面 1.294 m")
    axs[1].set(xlabel="时间 / s", ylabel="高度 / m", title="从平地爬升至平台")
    axs[1].legend(fontsize=8)
    axs[2].step(t, data["contacts"].sum(axis=1), where="post", color="#185a8d", label="真实接触脚数")
    axs[2].fill_between(t, 0, 4, where=data["on_platform"], alpha=.25, color="#4f9478", label="四脚位于平台且姿态达标")
    axs[2].set(xlabel="时间 / s", ylabel="接触脚数", ylim=(-.1, 4.2), title="平台到达：连续支撑 1 秒")
    axs[2].legend(fontsize=8, loc="upper left")
    for ax in axs:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / "evidence/replay_measurements.png", dpi=180)
    plt.close(fig)

    selection = json.loads((ROOT / "evidence/training_selection.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    rows = []
    offset = 0
    for stage in selection["stages"]:
        path = ROOT / "runs/vbot-week8-arena" / stage["run"]
        events = EventAccumulator(str(path))
        events.Reload()
        columns = {k: events.Scalars(k) for k in ["metrics / forward_velocity (mean)", "Loss / Value loss"]}
        for k, ax in zip(columns, axs):
            values = [v for v in columns[k] if v.step <= stage["selected_batched_steps"]]
            ax.plot([(offset + v.step) / 24 for v in values], [v.value for v in values], "o-", label=stage["label"])
            rows.extend({"stage": stage["label"], "tag": k, "global_update": (offset + v.step) // 24, "value": v.value} for v in values)
        offset += stage["selected_batched_steps"]
    axs[0].set(title="训练平均前进速度", ylabel="m/s")
    axs[1].set(title="Value loss（TensorBoard 原始标量）", ylabel="loss")
    for ax in axs:
        ax.set_xlabel("选定模型链累计 PPO 更新次数")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "evidence/training_curves.png", dpi=180)
    plt.close(fig)
    (ROOT / "evidence/selected_training_scalars.json").write_text(json.dumps(rows, indent=2))

    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path, 27)
    frames = [(0, "START · 0.00 s"), (102, "中央笑脸 · 4.08 s"), (288, "中央 GO · 11.52 s"), (434, "2026 平台 · 17.36 s")]
    sheet = Image.new("RGB", (1280, 1030), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (frame, label) in enumerate(frames):
        img = Image.open(ROOT / f"evidence/final_replay/video_{frame:04d}.png").convert("RGB")
        img = img.resize((640, 480), Image.Resampling.LANCZOS)
        x, y = (i % 2) * 640, (i // 2) * 515
        sheet.paste(img, (x, y + 35))
        draw.text((x + 15, y + 2), label, font=font, fill="#183d54")
    sheet.save(ROOT / "evidence/replay_keyframes.png")


if __name__ == "__main__":
    main()
