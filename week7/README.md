# 第七周：Go1 路点导航（授权复建版）

已实际完成 200 轮 PPO 短训、TensorBoard 曲线和同模型 A/B 回放。此为用户明确同意的复建版，不是课程原包；路线与未指定阈值见 [PROVENANCE.md](task/PROVENANCE.md)。

[完整答题卡](answer.md) · [提交 PDF](第七周作业.pdf) · [提交材料 ZIP](第七周提交材料.zip)

## 环境和源码

MotrixLab 0.4.0b1、MotrixSim 0.10.1，复用第五周虚拟环境。必须加载 `code/env.sh` 使导入指向本周源码。

新机器先恢复基础源码，然后安装本任务（已有本包时安装器会拒绝覆盖，以保护改动）：

```bash
../week5/.venv/bin/python ../week5/code/prepare_sources.py --destination source
ln -s ../week5/.venv .venv
.venv/bin/python code/install_task.py task/go1_waypoint --ppo-config task/rslrl.ppo.yaml
source code/env.sh
.venv/bin/python code/verify_task.py
```

## 训练

```bash
source code/env.sh
cd source
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ../.venv/bin/python scripts/train.py \
  task=go1-waypoint-flat/rslrl.ppo num_envs=128 algo.max_iterations=200 \
  seed=42 checkpoint.interval=100
```

本次完整 run：`runs/go1-waypoint-flat/rslrl/torch/ppo/26-12-06_18-16-18-788964`。
checkpoint：`runs/go1-waypoint-flat/rslrl/torch/ppo/26-12-06_18-16-18-788964/checkpoints/latest.pt`。200 次更新、614400 环境步、退出码 0；未用前几周权重。

## TensorBoard

```bash
.venv/bin/python -m tensorboard.main --logdir runs/go1-waypoint-flat/rslrl/torch/ppo/26-12-06_18-16-18-788964 --host 127.0.0.1 --port 6009
```

选择 `Loss/value`。截图来自真实 TensorBoard 页面，原始 events 和曲线统计均已保留。

## 同策略 A/B 及证据

```bash
.venv/bin/python code/run_ab.py 15
.venv/bin/python code/summarize.py
.venv/bin/python code/make_figures.py
.venv/bin/python code/capture_evidence.py  # TensorBoard 须已启动
.venv/bin/python code/capture_terminal.py
.venv/bin/python code/write_report.py
.venv/bin/python code/build_report.py
```

`run_ab.py` 用新进程和相同模型、seed=42、num_envs=1，各录制 15 s。只改 cfg 的 slow_radius（0.8→1.6），并保留构造函数实际打印；结束自动恢复配置并删去临时打印。录制器调用官方 play CLI，仅读取轨迹并设置固定相机。

| 实测指标 | A（0.8） | B（1.6） |
| --- | --- | --- |
| 到达路点数 | 2 | 2 |
| 距 A 最近距离 | 0.150 m | 0.134 m |
| 连续站稳最长 | 0.00 s | 0.00 s |
| 完成整条路线并站稳 | False | False |

一致性检查通过与策略任务成功分别记录，详见 `evidence/ab_summary.json`。实际视频位于 `videos/go1_A.mp4` 和 `videos/go1_B.mp4`；原始轨迹为 `evidence/replay_*/trajectory.npz`。

完整提交包包含本次 run 与 checkpoint；虚拟环境及基础源码由仓库 week5 的离线快照另行恢复。旧的“理论部分”PDF 和“阶段材料”ZIP 是先前阶段档案，请提交本次 `第七周作业.pdf` 或 `第七周提交材料.zip`。
