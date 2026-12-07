# 第八周：VBot 步态修正版

原导航模型虽能到达平台，但步态异常，**不能作为完整合格提交**。当前入口已替换为独立训练的参考对角步态＋有界残差 PPO，终点使用明确的对称站立控制。方法及局限在报告中说明。

[作业 PDF](第八周作业.pdf) · [近景步态视频](videos/VBot_步态修正版_近景.mp4) · [原生连续全景](videos/VBot_步态修正版_连续原始.mp4) · [新模型](models/vbot_week8_gait.pt) · [提交包](第八周提交材料.zip) · [完整说明](answer.md)

- 6.30 s 进入笑脸，17.08 s 进入 GO，27.38 s 确认平台到达，31.92 s 确认停稳 3 秒。
- 实测支撑脚位移速度估计均值从 0.297 降到 0.089 m/s；终点四脚均持续接触。它是差分估计，不代表零滑移。
- 新模型链累计 500 次 PPO 更新、1,843,200 环境步，从随机新权重开始；未使用旧导航模型或课程预训练权重。
- 新模型仅验证标准起点和一组扰动，不沿用旧模型的成功率。旧模型、旧录像及诊断在历史材料中保留，不能混作新版结果。

## 环境与复现

官方分支 `MotrixArena-S1`，commit `51f5189aef359247e09d559967a5e96083bcb4f0`。依赖 MotrixSim 0.5.0b2、SKRL 1.4.3、Torch 2.7.0+cu128；原始资产来自官方 starter kit，与飞书更新包逐文件一致。

```bash
python3 code/prepare.py
cd source
UV_HTTP_TIMEOUT=600 uv sync --frozen --all-packages --extra skrl-torch
cd ..
uv pip install --python source/.venv/bin/python imageio-ffmpeg==0.6.0
source code/env.sh
source/.venv/bin/python code/evaluate.py --gait \
  --checkpoint models/vbot_week8_gait.pt --mode score --speed .35 \
  --seconds 45 --minimum-seconds 38 --video --output evidence/reproduced_gait
```

权重必须配合 `--gait`，它与原 48 维导航权重不兼容。相位参考和有界残差共同控制限矩关节，机身只受真实物理作用。停止分支不依赖 PPO 学出的站立姿态，详见 `code/gait_task.py`。

```bash
# 独立重算本次已保存的完整回放
source/.venv/bin/python code/verify_gait_final.py
source/.venv/bin/python code/audit_gait.py evidence/gait_final/trajectory.npz \
  --output evidence/gait_final_audit.json

# 历史训练必须加载对应实现，不能用当前实现冒充历史参数
source/.venv/bin/python code/reproduce_gait_stage.py --historical-stage 0 -- \
  --updates 100 --num-envs 256 --stage 0
# 其余阶段使用 historical-stage 1/2/3，按 evidence/gait_training_selection.json 续训

# 重新生成近景（同一真实轨迹、正常速度；原片另附）
source/.venv/bin/python code/render_gait_review.py evidence/gait_final/trajectory.npz \
  --output videos/VBot_步态修正版_近景.mp4 --seconds 38 --label 步态修正版
```

模型 SHA-256：`03ec9ed17d8b5f86b950f4512441de7897aa8b0acaf0acc58c908d2e6fdab490`。

## 材料和历史更正

`evidence/gait_final/` 为当前真实录像、轨迹与事件；`gait_final_verification.json` 为 18 项独立检查；`gait_training_selection.json` 保存本次四阶段 checkpoint 来源。当前近景检查覆盖平地、坑洼、斜坡、四脚站立，不声称完美自然步态或广泛鲁棒性。

`models/vbot_week8.pt`、旧的双视角视频、17.36 秒结果及旧 21 组扰动实验是**步态有缺陷的历史版本**，不作为当前提交。复核过程见 `evidence/gait_review/REVIEW.md`。新模型与新录像文件名均有 `gait` 或“步态修正版”，请勿混用。

紧凑 ZIP 包含当前提交所需文件和源码快照，官方大资产及虚拟环境通过准备脚本恢复。生成报告需安装 `requirements-tools.txt`，执行 `code/write_gait_report.py`、`code/gait_figures.py`、`code/build_report.py`。
