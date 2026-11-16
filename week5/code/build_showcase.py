"""Build an offline presentation using the actual experiment artifacts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    groups = {
        g: json.loads((ROOT / f"evidence/replay_{g}/manifest.json").read_text())
        for g in "AB"
    }
    run = json.loads((ROOT / "evidence/run_manifest.json").read_text())
    cards = []
    for g in "AB":
        m = groups[g]
        cards.append(f"""<article class="card">
          <div class="card-title"><span class="badge">{g} 组</span><h2>action_scale = {m["action_scale"]}</h2></div>
          <video id="video{g}" controls playsinline preload="metadata" poster="evidence/replay_{g}/step_0300_raw.png">
            <source src="videos/go1_{g}.mp4" type="video/mp4">请下载 MP4 观看。</video>
          <div class="metrics"><div><strong>{m["mean_forward_velocity"]:.3f}<small> m/s</small></strong><span>平均身体前向速度</span></div>
          <div><strong>{m["max_tilt_degrees"]:.2f}<small>°</small></strong><span>最大身体倾斜</span></div>
          <div><strong>{m["terminated_count"]}</strong><span>摔倒终止次数</span></div></div>
          <p>{"尝试前进、交替抬腿，有侧偏及可见摇晃。" if g == "A" else "前进较少，身体摇晃较小。"}观察窗口为 10 秒。</p>
          <a href="videos/go1_{g}.mp4" download>下载 {g} 组原始视频 ↗</a></article>""")
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Go1 平地训练 · 第五周实验展示</title>
    <style>
    :root{color-scheme:light;--ink:#152e40;--muted:#587080;--line:#d4e0e7;--accent:#116879}
    *{box-sizing:border-box}body{margin:0;background:#edf3f6;color:var(--ink);font:16px/1.65 system-ui,"Noto Sans CJK SC",sans-serif}
    main{max-width:1240px;margin:auto;padding:44px 28px 60px}header{padding:12px 0 30px}
    .eyebrow{font-size:13px;letter-spacing:2px;color:var(--accent);font-weight:700}h1{font-size:clamp(30px,4vw,50px);line-height:1.2;margin:16px 0}
    h2{font-size:21px;margin:0}h3{font-size:19px;margin:0 0 14px}p{margin:12px 0;color:var(--muted)}
    .intro{max-width:850px}a{color:var(--accent);text-underline-offset:4px}.links{display:flex;gap:10px;flex-wrap:wrap;margin:23px 0}
    .links a,button{padding:10px 17px;border:1px solid var(--line);border-radius:7px;background:white;text-decoration:none;color:var(--ink);font:inherit;cursor:pointer}
    .links .primary,button.primary{color:white;background:var(--accent);border-color:var(--accent)}
    .facts{display:flex;flex-wrap:wrap;gap:12px;font-size:14px}.facts span{padding:5px 12px;border-left:3px solid #539aab;background:#e0ecef}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.card,.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;overflow:hidden}
    .card-title{display:flex;gap:12px;align-items:center;margin-bottom:16px}.badge{padding:3px 10px;background:#e0f0ee;color:#146471;border-radius:5px;white-space:nowrap}
    video{display:block;width:100%;aspect-ratio:3/2;background:#192128;border-radius:6px}.metrics{display:grid;grid-template-columns:1.3fr 1fr 1fr;gap:8px;margin-top:17px}
    .metrics strong{font-size:27px;display:block}.metrics small{font-size:14px;font-weight:400}.metrics span{font-size:12px;color:var(--muted)}
    .card p,.card>a{font-size:14px}.controls{display:flex;align-items:center;gap:10px;margin:20px 0;flex-wrap:wrap}.controls input{flex:1;min-width:160px;accent-color:var(--accent)}
    .panel{margin-top:22px}.panel img{display:block;width:100%;height:auto}.note{border-left:4px solid #5a96a6;padding:3px 18px;margin:24px 0}
    code{font:13px/1.7 ui-monospace,monospace;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#edf3f6;padding:16px;border-radius:6px}
    footer{font-size:13px;color:var(--muted);margin-top:28px}@media(max-width:760px){main{padding:24px 16px}.grid{grid-template-columns:1fr}.metrics strong{font-size:24px}.card,.panel{padding:15px}}
    </style></head><body><main><header><div class="eyebrow">MOTRIXLAB 0.4.0b1 · WEEK 05</div>
    <h1>Go1 平地训练与动作缩放实验</h1>
    <p class="intro">固定同一个 PPO 模型，将动作缩放从 0.1 改为 0.05。以下视频、曲线和数字均来自本次实际运行，支持离线观看。</p>
    <nav class="links"><a class="primary" href="第五周作业.pdf">查看完整作业 PDF</a><a href="第五周提交材料.zip" download>下载提交材料</a><a href="README.md">复现说明</a><a href="__CHECKPOINT__" download>下载最终模型</a></nav>
    <div class="facts"><span>200 次 PPO 更新</span><span>16 个训练环境</span><span>76,800 条环境转移</span><span>seed 42</span><span>每组回放 10 秒</span></div></header>
    <section aria-label="A/B 实际回放" class="grid">__CARDS__</section>
    <div class="controls"><button class="primary" id="play">两组从头同时播放</button><button id="pause">暂停两组</button><label for="seek">统一进度</label><input id="seek" aria-label="统一回放进度" type="range" min="0" max="10" value="0" step="0.02"><output id="clock">0.00 / 10.00 s</output></div>
    <aside class="note"><p>两组使用同一 checkpoint、seed、初始状态、环境数和相机设置，只有 action_scale 不同。同一实际动作下，目标角度相对默认角度的偏移减半；本次实际前向速度没有按同样比例变化。</p><p>这是有限训练后对固定策略执行参数的干预。两组观察期间都没有摔倒，但尚未充分跟踪 0.5 m/s 指令，不能据此判断 B 组重新训练后的效果。</p></aside>
    <section class="panel"><h3>真实 TensorBoard：Loss/value</h3><p>200 个有效记录点，未平滑。前期下降，后期波动回升，最后约 0.00549。</p><img src="evidence/tensorboard_value.png" alt="本次实际训练的 TensorBoard Loss/value 曲线"></section>
    <section class="panel"><h3>安装并重做完整训练与 A/B 回放</h3><p>在克隆仓库的 week5/ 下执行。输出写入独立 reruns/ 目录，原始提交材料保留。</p><pre><code>uv venv --python 3.10 .venv
.venv/bin/python code/prepare_sources.py
uv pip install --python .venv/bin/python -r requirements.lock.txt
.venv/bin/python code/reproduce.py</code></pre><p>需要可用的图形驱动；Windows 的 Python 路径及其他运行方式见 <a href="README.md">README</a>。</p></section>
    <footer>Ryon-droid · 2026-11-16 · 官方源码 c9f9c7c42f65a573aaf6e3a53cede2aac28bf3c3<br>最终模型 SHA-256：<code>__SHA__</code></footer>
    </main><script>
    const videos=[document.getElementById('videoA'),document.getElementById('videoB')];
    const seek=document.getElementById('seek'),clock=document.getElementById('clock');
    document.getElementById('play').addEventListener('click',()=>{videos.forEach(v=>{v.currentTime=0;v.play().catch(()=>{});});});
    document.getElementById('pause').addEventListener('click',()=>videos.forEach(v=>v.pause()));
    seek.addEventListener('input',()=>{videos.forEach(v=>{v.pause();v.currentTime=Number(seek.value);});clock.value=Number(seek.value).toFixed(2)+' / 10.00 s';});
    videos[0].addEventListener('timeupdate',()=>{seek.value=videos[0].currentTime;clock.value=videos[0].currentTime.toFixed(2)+' / 10.00 s';});
    </script></body></html>"""
    page = (
        page.replace("__CARDS__", "".join(cards))
        .replace("__CHECKPOINT__", run["checkpoint"])
        .replace("__SHA__", run["checkpoint_sha256"])
    )
    (ROOT / "展示.html").write_text(page)
    print(ROOT / "展示.html")


if __name__ == "__main__":
    main()
