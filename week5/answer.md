# 第五周作业：Go1 平地训练

提交人：Ryon-droid　｜　实操日期：2026-11-16（Asia/Shanghai）

依据：[第五周作业原文](https://ucnj8k63v5wn.feishu.cn/wiki/Xl7KwFQs8ipLHVk5tYPcLdf4nwb)。使用官方 **MotrixLab 0.4.0b1**，提交 `c9f9c7c42f65a573aaf6e3a53cede2aac28bf3c3`；Python 3.10.19、MotrixSim 0.10.1、RSLRL 4.0.1、Torch 2.7.0+cu128。PPO 网络使用 NVIDIA RTX 5090，物理环境使用 MotrixSim NumPy 后端。

本次完成真实 PPO 训练、查看 TensorBoard、加载自己训练的最终 checkpoint，以及固定同一 checkpoint 的动作缩放 A/B 回放。提交目录同时提供原始日志、模型、两段 10 秒 MP4、状态轨迹和核验脚本。

## 一、选择题（40 分）

| 题号 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 答案 | **B** | **C** | **A** | **D** | **B** | **A** | **C** | **D** | **A** | **B** |

| 题号 | 简要依据 |
| --- | --- |
| 1 | 在平地上跟踪给定速度指令并稳定行走。 |
| 2 | 身体前向速度 0.5 m/s，侧向速度 0 m/s，偏航角速度 0 rad/s。 |
| 3 | 4 条腿各 3 个受控关节，合计 12 维动作。 |
| 4 | 目标角度 = 0.9 + 0.1 × 0.5 = **0.95 rad**。 |
| 5 | Actor 为 **49 维**：角速度 3 + 重力方向 3 + 关节角偏差 12 + 关节速度 12 + 上次动作 12 + 速度指令 3 + 四足相位 4；Critic 另加线速度 3 维，为 52 维。 |
| 6 | Actor 由观测生成动作；Critic 估计未来折扣回报，辅助优势估计和策略更新。 |
| 7 | 只追求速度可能出现摇晃、激烈动作或摔倒，需要同时约束稳定性与动作平滑。 |
| 8 | 用当前策略采集经历，随后使用这些经历更新 Actor 与 Critic，循环进行。 |
| 9 | 同时运行 16 个环境收集数据；不表示关节数或回合时长。 |
| 10 | `scripts/play.py` 加载已保存策略，回放并观察机器人行为。 |

## 二、基础实操：Go1 平地训练闭环（30 分）

### （a）小规模训练与模型文件（10 分）

**实际训练命令**（在本作业的 `week5/source/`，即随附官方仓库根目录执行）：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ../.venv/bin/python scripts/train.py task=go1-walk-flat/rslrl.ppo num_envs=16 algo.max_iterations=200 seed=42 checkpoint.interval=100
```

除命令中明确指定的运行规模、seed、保存间隔外，使用官方任务配置；未修改环境、奖励函数或网络结构。每次更新采集 24 个批量步，因此本次共 **200 次 PPO 更新、4,800 个批量步、76,800 条环境转移**。更新编号为 0～199；最后显示 `Learning iteration 199/200`，随后出现 `Training completed`，退出码为 0。

下图为真实 Konsole 窗口显示本次保存的 stdout/stderr 尾部，包含 PPO 更新、结束消息和退出码；完整日志为 `evidence/train.log`。

![PPO 最后一次更新与正常结束](evidence/training_terminal.png)

**本次运行名称：**`26-11-16_12-43-04-002480`（2026-11-16 12:43，Asia/Shanghai）。训练结果最初生成在 `source/runs/`，完成后原样归档至 `week5/runs/`。以下均为归档后、本次回放实际使用的路径。

**运行目录（相对 week5/）：**

```text
runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/
```

**最终 checkpoint 完整路径：**

```text
/home/ubuntu/Desktop/-MotrixLab/week5/runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/checkpoints/latest.pt
```

目录包含 `task_config.yaml`、`metadata.json`、TensorBoard 事件文件、定期模型和 `checkpoints/latest.pt`；最终模型约 4.62 MB，SHA-256 为：

```text
50f6bc3250cad95307d6c8f25bc416d133716ce80f82d76d5da5e869eb2a591c
```

![运行目录、latest.pt 和模型校验值](evidence/run_files_terminal.png)

### （b）TensorBoard 曲线（10 分）

**实际启动命令**（`week5/source/`）：

```bash
OMP_NUM_THREADS=2 ../.venv/bin/python -m tensorboard.main --logdir ../runs --host 127.0.0.1 --port 6008
```

打开 `http://127.0.0.1:6008/#scalars`，选择上述运行，筛选 **`Loss/value`**。下图来自真实 TensorBoard 页面，平滑设为 0，关闭离群值过滤；横轴为 PPO 更新编号。

![本次运行的 Loss/value 曲线](evidence/tensorboard_value.png)

**一句话观察：**`Loss/value` 在前期下降至约 0.001，后期伴随波动回升，最后约为 0.00549，不能把这条曲线描述为持续下降或已经收敛。

该指标表示价值估计相关损失，不等于行走速度或策略总回报。原始事件中有 200 个有效点，首点 0.003664，最小值 0.000952，最大值 0.009123；`Train/mean_reward` 是已完成回合的平均累计回报，本次从约 −4.87 变化到约 1.00。原始标量已导出至 `evidence/scalars.csv`。

### （c）策略回放与行为观察（10 分）

**实际执行的回放命令**（`week5/source/`，下文 A/B 两组完全相同）：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ../.venv/bin/python ../code/record_play.py env=go1-walk-flat policy=../runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/checkpoints/latest.pt num_envs=1 seed=42 record_video=true record_seconds=10 record_width=960 record_height=640
```

`record_play.py` 调用随附官方 `scripts/play.py`，增加参数打印和轨迹记录；策略推理、物理步进与任务行为均调用官方实现。两组均采用策略分布均值动作；显示相机跟随机器人，距离 2.2 m、俯仰 −20°、方位 130°，只改变画面视角。

实际 checkpoint 为（a）中的完整路径，使用最后一次更新保存的 `latest.pt`，未挑选其他 checkpoint。录制 A 组时 `action_scale=0.1`；以下画面来自该次录制第 300 个控制步（6.0 s），同时作为第三部分 A 组画面证据。

![A 组：加载自己训练的最终模型回放，6.0 s](evidence/replay_A/step_0300_raw.png)

视频：[A 组完整 10 秒回放](videos/go1_A.mp4)，随作业目录提供。

**观察到的两个现象：**机器人交替抬腿并尝试向前移动，但存在侧向偏移，10 秒内世界坐标位移约为 `(2.110, −0.766) m`；身体有可见摇晃，最大倾斜角约 13.06°，这段回放没有触发摔倒终止。平均身体前向速度约 0.223 m/s，低于 0.5 m/s 的指令，尚不能称为充分训练的速度跟踪策略。

## 三、参数拓展：动作缩放 A/B 实验（30 分）

### （a）找到参数并提出预测（6 分）

**Go1 配置位置：**`motrix_envs/src/motrix_envs/locomotion/quadruped/go1.py`，类 `Go1WalkDirectEnvCfg`，第 34 行：

```python
control_config: ControlConfig = ControlConfig(action_scale=0.1)
```

这是 `go1-walk-flat` 的实际配置。通用 `ControlConfig` 类的默认值及旧的 `locomotion/go1/` 目录均不作为本次参数定位依据。

![Go1 平地任务的实际缩放设置，黄色行](evidence/code_cfg.png)

**环境读取位置：**`motrix_envs/src/motrix_envs/locomotion/quadruped/walk_np.py`，类 `QuadrupedWalkTask` 的 `apply_action()`，第 340～343 行：

```python
targets = exec_actions * self.cfg.control_config.action_scale + self.default_angles
ctrl = self._ctrl_writes.buffer("ctrl")
ctrl[:] = targets.astype(np.float32, copy=False)
self._ctrl_writes.execute()
```

![环境读取缩放系数并将位置目标写入引擎，黄色行](evidence/code_action.png)

**改动前的一句话预测：**在默认角度和实际执行动作 `exec_action` 相同的条件下，`action_scale` 从 0.1 改为 0.05，会使关节位置目标相对默认角度的偏移减半。

### （b）定量计算（6 分）

相同输入：默认角度 `q_default = 0.9 rad`，实际执行动作 `exec_action = 0.5`。公式为 `q_target = q_default + action_scale × exec_action`。

| 组别 | action_scale | 关节位置目标（rad） | 相对默认角度的偏移（rad） |
| --- | --- | --- | --- |
| A 组 | 0.1 | **0.95** | **+0.05** |
| B 组 | 0.05 | **0.925** | **+0.025** |

A 组：`0.9 + 0.1 × 0.5 = 0.95`，偏移为 `0.95 − 0.9 = 0.05`；B 组：`0.9 + 0.05 × 0.5 = 0.925`，偏移为 `0.925 − 0.9 = 0.025`。因此 **B 的偏移是 A 的 1/2**，并非把整个目标角度 0.95 rad 减半。

### （c）A/B 回放记录（12 分）

**执行顺序：**A 组以 0.1 启动新的回放进程，正常结束后，只将上述 Go1 配置行中的 `0.1` 改为 `0.05`；随后以完全相同命令启动 B 组新进程。B 组结束后恢复为 `0.1`。两组均从头开始，没有在同一运行中的环境里接着比较，没有重新训练策略。

**A 组 checkpoint 完整路径：**

```text
/home/ubuntu/Desktop/-MotrixLab/week5/runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/checkpoints/latest.pt
```

**B 组 checkpoint 完整路径：**

```text
/home/ubuntu/Desktop/-MotrixLab/week5/runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/checkpoints/latest.pt
```

两组模型 SHA-256 均与第二部分一致。以下表中“相同命令”即第二部分（c）的完整实际命令。

| 对照内容 | A 组 | B 组 |
| --- | --- | --- |
| 实际 action_scale | **0.1** | **0.05** |
| checkpoint | 上方 A 完整路径，`latest.pt` | 上方 B 完整路径，与 A 为同一文件 |
| 回放命令、seed、环境数 | 相同命令，`seed=42`、`num_envs=1` | 相同命令，`seed=42`、`num_envs=1` |
| 观察时长 | 10.0 s / 500 控制步 | 10.0 s / 500 控制步 |
| 初始身体位置（m） | `(−0.916668, −3.872270, 0.300000)` | 同 A |
| 速度指令 | `[0.5, 0.0, 0.0]` | `[0.5, 0.0, 0.0]` |
| 参数生效日志 | 下方图 A；`evidence/play_A.log` | 下方图 B；`evidence/play_B.log` |
| 回放画面 | 引用第二部分（c）A 图；`videos/go1_A.mp4` | 下方 B 图；`videos/go1_B.mp4` |
| 实际现象 1：前进 | 抬腿并尝试向前走，平均身体前向速度 **0.2226 m/s**，出现侧偏 | 尝试前进，但移动较少，平均身体前向速度 **0.0802 m/s** |
| 实际现象 2：稳定 | 有可见摇晃，最大倾斜 **13.06°**；观察期间无摔倒终止 | 摇晃较小，最大倾斜 **3.06°**；观察期间无摔倒终止 |

**A 组参数生效输出：**日志打印环境实例实际读取的 `action_scale=0.1`、模型路径、SHA-256、观测和动作维数、速度指令；下图为真实终端显示保存日志。

![A 组参数、加载记录和结果](evidence/parameters_A_terminal.png)

**B 组参数生效输出：**环境实际读取 `action_scale=0.05`，模型路径和哈希与 A 相同。

![B 组参数、加载记录和结果](evidence/parameters_B_terminal.png)

**B 组回放画面：**与 A 图同为第 300 控制步（6.0 s）。两图均为实际引擎录制帧，未修改机器人姿态。

![B 组：同一最终模型，action_scale 为 0.05，6.0 s](evidence/replay_B/step_0300_raw.png)

视频：[B 组完整 10 秒回放](videos/go1_B.mp4)，随作业目录提供。两组视频均为 960×640、60 fps，真实仿真时长各 10 秒；控制周期为 0.02 s。

**直接作用的实测核验：**两组第一步的策略动作完全相同；以第 2 个受控关节为例，默认角度 0.9 rad，实际动作约 −0.28255。A 目标约 0.871745 rad，偏移 −0.028255 rad；B 目标约 0.885873 rad，偏移 −0.0141275 rad，实际写入引擎的偏移也为一半。后续物理状态和观测开始分化，不能再假设两组每一步策略输出相同。

**恢复与清理：**已把 Go1 的缩放恢复为 0.1，并与官方原文件逐字核对。参数打印、相机跟随和轨迹记录集中在独立的 `code/record_play.py`，没有往官方任务源码加入临时打印；正式证据日志保留。核验还确认两组环境配置只有缩放系数一处差异、回放参数一致、进程先后独立、初始位置一致。

### （d）解释结果（6 分）

同一实际动作下的目标偏移减半与预测一致，第一步的实测目标也验证了这一点；本次 B 组前进更慢、身体摇晃较小，但这些行为变化并非精确减半。实际运动还取决于关节控制、接触、动力学和后续观测反馈，所以位置目标偏移的比例不能直接当作实际关节运动或行走速度的比例。这里只对固定策略的执行参数进行了干预，且每组只有一个种子、10 秒观察，不能据此认定 B 组重新训练后的效果更好。

## 附：复现与证据索引

在 `week5/` 执行 `.venv/bin/python code/verify.py`，本次 **34 项核验通过**；结果见 `evidence/verification.json`。核验包括 200 个真实 `Loss/value` 点、训练正常结束、最终模型哈希、A/B 相同回放参数、配置唯一差异、逐步实际控制目标、同初始状态和默认参数恢复，以及 1,808 个官方快照文件的校验。

| 材料 | 位置 |
| --- | --- |
| 安装、普通回放、重做训练和重做 A/B 的说明 | `README.md` |
| 原始作业全文与原网页存档 | `原始作业要求.txt`、`evidence/assignment_original.html` |
| 官方版本与全部源文件 SHA-256 | `evidence/source_manifest.json` |
| 本次命令、包版本和最终模型哈希 | `evidence/run_manifest.json` |
| 完整训练日志、标量原始值 | `evidence/train.log`、`evidence/scalars.csv` |
| 最终模型、定期模型、事件文件与配置 | `runs/go1-walk-flat/rslrl/torch/ppo/26-11-16_12-43-04-002480/` |
| A/B 实际日志 | `evidence/play_A.log`、`evidence/play_B.log` |
| 两次实际配置、逐步轨迹、原始录制帧 | `evidence/replay_A/`、`evidence/replay_B/` |
| 两段 10 秒回放视频 | `videos/go1_A.mp4`、`videos/go1_B.mp4` |

任务与训练源码保持官方版本，以 `vendor/MotrixLab-v0.4.0b1-go1.zip` 保存，执行 `code/prepare_sources.py` 校验并恢复 `source/`。依赖版本固定在 `requirements.lock.txt`；新机器的安装步骤和独立重做完整训练、A/B 回放的 `code/reproduce.py` 入口见 README，无需依赖本仓库前四周目录。所有结论仅适用于本次有限训练和回放记录。
