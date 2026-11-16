# 第五周作业：Go1 平地训练

- **[提交文档：第五周作业.pdf](第五周作业.pdf)**：完整答题、截图和 A/B 分析。
- [可编辑答案](answer.md)、[浏览版 HTML](第五周作业.html)、[原始作业全文](原始作业要求.txt)。
- 真实回放：[A 组，action_scale=0.1](videos/go1_A.mp4)、[B 组，action_scale=0.05](videos/go1_B.mp4)，各 10 秒。
- [提交材料压缩包](第五周提交材料.zip)：PDF、可编辑答案、引用截图和两段视频。
- [离线展示页](展示.html)：下载仓库后用浏览器打开，可并排播放 A/B 视频、查看曲线与结果对照。

完成 10 道选择题、真实 PPO 训练、TensorBoard `Loss/value` 曲线，以及同一模型的动作缩放 A/B 回放。使用题目指定的官方 **v0.4.0b1**，提交 `c9f9c7c42f65a573aaf6e3a53cede2aac28bf3c3`，不依赖本仓库前四周目录。

| 项目 | 实际结果 |
| --- | --- |
| 训练 | 16 环境、seed 42、200 次 PPO 更新、76,800 条转移、正常退出 |
| 最终模型 | `runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/checkpoints/latest.pt` |
| A/B 控制变量 | 同一最终模型、同一回放命令、seed 42、1 环境、同初始状态、同相机，各 10 s |
| A 组 | 平均身体前向速度 0.2226 m/s，最大倾斜 13.06°，无摔倒终止 |
| B 组 | 平均身体前向速度 0.0802 m/s，最大倾斜 3.06°，无摔倒终止 |
| 核验 | 34 项通过；Go1 默认缩放已恢复为 0.1 |

固定相同实际动作时，位置目标相对默认角度的偏移减半；真实行走速度不按相同比例变化。本次属于固定策略执行参数干预，不能据此判断 B 组重新训练后的效果。

| A 组：action_scale=0.1 | B 组：action_scale=0.05 |
| --- | --- |
| ![A 组实际回放第 6 秒](evidence/replay_A/step_0300_raw.png) | ![B 组实际回放第 6 秒](evidence/replay_B/step_0300_raw.png) |
| [观看 A 组 MP4](videos/go1_A.mp4) | [观看 B 组 MP4](videos/go1_B.mp4) |

## 安装

以下安装命令在 **week5/** 执行。使用 Python 3.10、Linux/Windows；录制需要可用的 Vulkan 图形驱动，GPU 训练需要匹配的 NVIDIA 驱动。已有本机 `.venv` 可直接运行，Torch 等依赖通过 `.pth` 复用本机现有安装；新机器可独立安装：

```bash
uv venv --python 3.10 .venv
.venv/bin/python code/prepare_sources.py
uv pip install --python .venv/bin/python -r requirements.lock.txt
```

Windows 将 `.venv/bin/python` 替换为 `.venv\Scripts\python.exe`。本文中的 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` 在 PowerShell 中可先设置 `$env:OMP_NUM_THREADS="4"; $env:MKL_NUM_THREADS="4"`，随后运行 Python 命令。普通 train/play CLI 和录制入口不依赖 Linux 绝对路径；截图脚本使用本机 Konsole、X11 与 Chrome。

`vendor/MotrixLab-v0.4.0b1-go1.zip` 保存官方仓库快照及许可证，Go1 的 5 个 STL 和地面纹理已经下载并校验为真实 Git LFS 对象。解包脚本无需网络，先验证压缩包及 1,808 个文件的 SHA-256，再恢复到 `source/`；重复执行不会覆盖本地修改。源码包作为普通 Git 文件保存，克隆本作业无需 Git LFS。与本次任务无关的官方大资产仍为原始 LFS 指针，不影响 Go1 平地任务。完整文件校验值见 `evidence/source_manifest.json`，所有依赖版本已固定在 `requirements.lock.txt`。

## 一条命令重做完整实验

安装后在 **week5/** 执行：

```bash
.venv/bin/python code/reproduce.py
```

该入口在独立的 `reruns/时间戳/` 下从零训练 200 次 PPO 更新，然后固定新模型分别录制 A/B 各 10 秒。两组采用相同回放命令；仅在 A 进程结束后修改源码中的缩放系数，并在 B 结束或报错时恢复原配置。原提交的模型、轨迹与视频不会覆盖。输出目录中的 `reproduction.json`、`evidence/`、`videos/` 保存该次真实结果；也可用 `--output /absolute/path/to/new-directory` 指定不存在的新目录。

不同驱动和硬件可能造成浮点数差异；复现应核对任务、参数、步数、日志及行为趋势，不要求模型文件或视频逐字节相同。

## 直接加载已训练模型

在 **week5/source/** 执行官方 CLI：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ../.venv/bin/python scripts/play.py env=go1-walk-flat policy=../runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/checkpoints/latest.pt num_envs=1 seed=42
```

这会打开真实仿真窗口，Ctrl+C 结束。任务默认在较大区域随机初始化，必要时在查看器中调整视角。直接查看随附 MP4 可看到本次已经录制的、相机跟随机器人的完整 10 秒回放。

## 重做训练

在 **week5/source/** 执行本次精确命令：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ../.venv/bin/python scripts/train.py task=go1-walk-flat/rslrl.ppo num_envs=16 algo.max_iterations=200 seed=42 checkpoint.interval=100
```

新训练会生成自己的时间戳目录。默认写入 `source/runs/`；本次训练完成后已原样归档到 `week5/runs/`。训练使用官方 RSLRL PPO 配置和网络，200 次更新各采集 24 个批量步。`latest.pt` 是最后一次更新后的模型，不按回放表现挑选模型。

## 本次 A/B 的精确回放命令

两组均在 **week5/source/** 执行以下完全相同的命令。A 结束后才将 `motrix_envs/src/motrix_envs/locomotion/quadruped/go1.py` 第 34 行的 `ControlConfig(action_scale=0.1)` 改为 `ControlConfig(action_scale=0.05)`，B 结束后恢复为 0.1。

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ../.venv/bin/python ../code/record_play.py env=go1-walk-flat policy=../runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/checkpoints/latest.pt num_envs=1 seed=42 record_video=true record_seconds=10 record_width=960 record_height=640
```

独立记录入口调用原版 `scripts/play.py`；仿真、策略输出、奖励与步进逻辑沿用官方实现，仅增加参数/轨迹记录及显示相机跟随。原始帧、配置副本、PID、起止时间、实际控制目标和模型哈希分别保存在 `evidence/replay_A/` 和 `evidence/replay_B/`，可证明两个进程先后独立执行。

入口拒绝覆盖已存在的回放证据目录。如需重新录制，应先将 `evidence/replay_A/`、`evidence/replay_B/`、`videos/` 和两份 play 日志移到备份位置，再创建空的 `videos/`；或者在独立副本中运行。直接查看已有结果无需重新录制。

## TensorBoard、验证和生成报告

TensorBoard 在 **week5/source/** 启动：

```bash
OMP_NUM_THREADS=2 ../.venv/bin/python -m tensorboard.main --logdir ../runs --host 127.0.0.1 --port 6008
```

打开 `http://127.0.0.1:6008/#scalars`，筛选 `Loss/value`。截图使用平滑 0；事件文件原始数据另存为 `evidence/scalars.csv`，未重画或替换成其他运行的曲线。

以下在 **week5/** 执行：

```bash
.venv/bin/python code/verify.py
.venv/bin/python code/capture_evidence.py
.venv/bin/python code/capture_terminal.py
.venv/bin/python code/build_report.py
.venv/bin/python code/check_artifacts.py
```

`verify.py` 使用相对路径验证证据；manifest 中记录的绝对路径是本机实验发生时的位置，搬移整个目录后不影响模型哈希核验。`capture_evidence.py` 需要先启动上述 TensorBoard 和系统 Chrome `/usr/bin/google-chrome`；`capture_terminal.py` 捕获真实 Konsole 窗口中显示的保存日志与实际文件清单。PDF/HTML 均由 `answer.md` 生成，HTML 将图片嵌入以便单文件浏览；视频单独提供。

## 文件说明

- `answer.md`：按原答题卡填写的完整答案。
- `code/`：独立记录、截图、核验与报告生成脚本。
- `vendor/`：可校验的官方 v0.4.0b1 源码及 Go1 资产包；解包生成的 `source/` 含 Apache-2.0 许可证与第三方声明。
- `runs/`：最终模型、定期模型、任务配置和原始 TensorBoard 事件。
- `evidence/`：原作业存档、实际训练/回放日志、代码/终端/曲线截图、A/B 轨迹、源文件与资产清单、核验结果。
- `videos/`：本次模型的真实 A/B 回放，均为 500 个控制步、600 帧、10 秒。

提交时优先使用 PDF；如需按课程要求填写新的飞书文档，可复制 `answer.md` 的内容，并按对应位置插入 `evidence/` 中图片及两段视频。
