# Week 6 — Go1 爬坡与平台停稳

MotrixLab 0.4.0b1 上的 `go1-slope-platform` 任务：Go1 从平地出发，经 0.5 m 金字塔坡道走上 2 m × 2 m 平台，目标是在目标附近连续站稳 3 秒。本周作业包含训练、TensorBoard 观察，以及只改 `PlatformTaskCfg.max_speed` 的同 checkpoint A/B 回放。

完整答题内容见 [answer.md](answer.md)，成品为 `第六周作业.pdf` / `第六周作业.html` / `第六周提交材料.zip`。

## 环境

源码是 MotrixLab 0.4.0b1 的副本，位于 `source/`；虚拟环境复用第五周：

```bash
ln -s ../week5/.venv .venv      # 已创建
source code/env.sh               # 把 PYTHONPATH 指向本周 source
```

`code/env.sh` 必须加载：`.venv` 里的 editable 安装指向 week5，只靠它会把环境解析到旧源码。

## 安装本周任务

```bash
.venv/bin/python code/install_task.py
```

该脚本把 `task/go1_slope_platform.py`、`task/xmls/ramp_platform_visual.xml`、`task/rslrl.ppo.yaml` 复制到 `source/`，并在 `motrix_envs/locomotion/go1/__init__.py` 中注册模块。

MotrixSim 0.4.0b1 不渲染 procedural height field，因此任务额外挂了一份 `contype=0 conaffinity=0` 的纯视觉坡道/平台；物理与接触仍由 height field 提供。

## 训练

```bash
source code/env.sh
cd source
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ../.venv/bin/python scripts/train.py \
  task=go1-slope-platform/rslrl.ppo seed=42 checkpoint.interval=100
```

配置：`num_envs=256`、500 iterations、actor/critic 512-256-128、`desired_kl=0.01`。本次运行 22:38，结束时 `Mean episode length 1500`、`Mean reward 54.31`。

运行目录：`runs/go1-slope-platform/rslrl/torch/ppo/26-11-20_14-44-54-664891/`
（`source/runs` 是指向 `runs/` 的符号链接。）

## 查看曲线

```bash
.venv/bin/python -m tensorboard.main \
  --logdir runs/go1-slope-platform/rslrl/torch/ppo/26-11-20_14-44-54-664891 \
  --host 127.0.0.1 --port 6008
```

`Loss/value` 在第 100～160 轮出现两次尖峰后回落，500 轮内降到 5e-3 以下。

## 回放

```bash
cd source && source ../code/env.sh
../.venv/bin/python scripts/play.py env=go1-slope-platform \
  policy=$PWD/../runs/go1-slope-platform/rslrl/torch/ppo/26-11-20_14-44-54-664891/checkpoints/latest.pt \
  num_envs=1 seed=42 record_video=true record_seconds=25
```

## 站稳判定与结果说明

2026-11-26 已移除脚端高度代替接触、接触滑动窗口和停止半径额外容差。现在要求每个控制步至少三脚真实接触、四脚在平台内、机身位于 `stop_radius=0.25 m` 内，且高度、姿态、实际速度达标，连续保持 150 步才算成功。

两组均使用原训练 checkpoint 重新回放，未重新训练。原始轨迹由 `code/summarize.py` 独立重算并核对；证据一致性检查通过与任务成功分别记录在 `checks` 和 `outcomes`，不能混为一谈。作业允许如实提交未停稳结果。

## A/B 实验一键复现

```bash
.venv/bin/python code/run_ab.py 25      # A=0.5 -> B=0.25，结束后自动恢复 0.5
.venv/bin/python code/summarize.py      # 时间指标 + 一致性检查
.venv/bin/python code/make_figures.py   # 时间轴与 20 s 对比图
```

`run_ab.py` 会退出并重开 play 进程，只改 `PlatformTaskCfg.max_speed`，并把两组参数打印、轨迹（`trajectory.npz`）、截图与视频写入 `evidence/`、`videos/`。

结果摘要：

| 指标 | A（0.5） | B（0.25） |
|---|---|---|
| 上平台时间 | 10.00 s | 16.26 s |
| 进入停止区 | 11.54 s | 20.44 s |
| 首次连续站稳 3 s | 未达到 | 未达到 |
| 最长连续达标时长 | 0.74 s（37 步） | 0.38 s（19 步） |
| success 累计步数 | 0 | 0 |
| 前 5 s 平均前进速度 | 0.368 m/s | 0.200 m/s |

一致性检查全部通过，见 `evidence/ab_summary.json` 的 `checks` / `all_checks_pass`；`outcomes` 中两组 `reached_3s` 均为 `false`，如实记录未站稳。

## 目录

```
task/       任务源码、训练 yaml、纯视觉地形 xml
code/       install_task.py、record_play.py、run_ab.py、summarize.py
            make_figures.py、capture_*.py、build_report.py、env.sh
source/     MotrixLab 0.4.0b1 源码（任务已安装）
runs/       训练输出与 checkpoint
evidence/   终端截图、代码截图、TensorBoard、轨迹、时间轴图、ab_summary.json
videos/     go1_A.mp4、go1_B.mp4
```

## 生成提交物

```bash
.venv/bin/python code/build_report.py
```

生成 `第六周作业.pdf`、`第六周作业.html`、`第六周提交材料.zip` 与 `evidence/deliverable_manifest.json`。ZIP 包含视觉地形 XML、任务代码、复现脚本、原始参数/轨迹/日志、截图和两组视频；复现时需另备 MotrixLab 0.4.0b1 源码与第五周虚拟环境，训练 checkpoint 位于仓库的 `week6/runs/`，未重复打入 ZIP。
