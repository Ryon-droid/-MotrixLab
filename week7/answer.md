# 第七周作业：Go1 的路点导航训练

**本次实操为用户同意的复建版，不是课程原始任务包。** 2026-12-06 实际完成随机初始化 PPO 训练、TensorBoard 观察和同一 checkpoint 的 A/B 回放；所有截图、视频、轨迹来自本机运行。课程包仍未取得，不能保证自选路线和未指定细节与课堂原版一致。

## 一、路点导航基础知识（40 分）

| 题号 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 答案 | B | D | A | C | B | A | D | C | A | D |

任务要求依次经过 A、B、C，最后在 C 附近连续站稳 3 秒。导航规则生成速度指令，Actor 生成 12 个关节动作；中间路点到达后推进下一目标，失稳则连续计时清零，停止区内三个速度指令分量全部归零。路线标记只辅助显示，不碰撞；已结束回合完成路点数对应 `waypoints_completed/Episode`。Python 路点坐标变化时也应同步修改 XML 标记和连线。

## 二、基础实操：训练与回放（复建版）

### （a）小规模训练与模型保存

在 `week7` 目录执行，实际命令如下：

```bash
source code/env.sh
cd source
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ../.venv/bin/python scripts/train.py \
  task=go1-waypoint-flat/rslrl.ppo num_envs=128 \
  algo.max_iterations=200 seed=42 checkpoint.interval=100
```

使用 MotrixLab 0.4.0b1、MotrixSim 0.10.1、RSL-RL 4.0.1，RTX 5090。128 个并行环境，每轮每环境收集 24 步，共 200 次 PPO 更新、614400 个环境步；进程退出码 0。策略从随机权重训练，没有使用前几周模型。

运行目录（相对 week7）：`runs/go1-waypoint-flat/rslrl/torch/ppo/26-12-06_18-16-18-788964`。

实际 checkpoint（相对 week7）：`runs/go1-waypoint-flat/rslrl/torch/ppo/26-12-06_18-16-18-788964/checkpoints/latest.pt`。

checkpoint SHA-256：`14c40c2ed53adad0e1bfbba70fcb7dec233f673f43376b85a16ba81e12243570`。

保留完整运行目录，包括 `task_config.yaml` 配置、`metadata.json`、TensorBoard events、算法状态和 `checkpoints/latest.pt`；提交压缩包包含该目录。

![实际训练日志终端截图](evidence/training_terminal.png)

图中终端展示本次训练保存的原始输出末尾；[完整训练日志](evidence/train/train_terminal.log)与[实际训练命令](evidence/train/command.txt)可核对。

![实际运行目录与 checkpoints/latest.pt](evidence/run_files_terminal.png)

### （b）TensorBoard 曲线观察

在 `week7` 目录实际执行：

```bash
.venv/bin/python -m tensorboard.main \
  --logdir runs/go1-waypoint-flat/rslrl/torch/ppo/26-12-06_18-16-18-788964 \
  --host 127.0.0.1 --port 6009
```

选择运行记录 `26-12-06_18-16-18-788964`，指标为 **Loss/value**，共 200 个实际记录点。

![实际 TensorBoard 的 Loss/value 曲线](evidence/tensorboard_value.png)

曲线从 0.00566 开始，期间最高 0.00928，最后为 0.00749；前 20 轮均值 0.00334，后 20 轮均值 0.00503。损失有波动，这次短训不足以据此证明路点任务已学会；本次 wrapper 没有导出 `waypoints_completed/Episode`，因此选择实际存在的损失曲线。

### （c）策略回放与行为观察

在 `week7` 目录加载本周源码后，从 `source` 实际执行；A/B 使用完全相同命令：

```bash
source code/env.sh
cd source
../.venv/bin/python ../code/record_play.py env=go1-waypoint-flat \
  policy=/home/ubuntu/Desktop/-MotrixLab/week7/runs/go1-waypoint-flat/rslrl/torch/ppo/26-12-06_18-16-18-788964/checkpoints/latest.pt \
  num_envs=1 seed=42 record_video=true record_seconds=15.0 \
  record_width=960 record_height=640
```

`record_play.py` 调用官方 `scripts/play.py` 加载该 checkpoint，并增加只读轨迹记录和固定相机。官方录制模式为无窗口渲染，以下为引擎直接输出的真实帧，提供完整视频作为回放证据。

![A 组实际回放 15 秒帧](evidence/replay_A/step_0750_raw.png)

[A 组 15 秒实际回放视频](videos/go1_A.mp4)。到达路点：A（5.12 s）、B（10.62 s）；末位置 (0.59, 1.98) m，距 A 最近 0.15 m。连续站稳最长 0.00 s，成功：否。 未到达的后续路点：C；不推测其后表现。原始位置、指令和身体速度保存在 `evidence/replay_A/trajectory.npz`。

## 三、参数拓展：减速半径 A/B 实验

### （a）参数定位与改前预测

实际包路径：`source/motrix_envs/src/motrix_envs/locomotion/go1_waypoint/`。以下代码截图由真实文件文本生成，清楚标注复建版来源和文件名。

`cfg.py`：`WaypointTaskCfg.slow_radius`，A 为 0.8 m。

![cfg 实际字段](evidence/code_cfg.png)

`env.py`：`Go1WaypointFlatTask._update_goal_commands()` 读取 `self.cfg.task`，显式传入 `slow_radius=task.slow_radius`。

![env 显式传参](evidence/code_env.png)

`logic.py`：`command_from_target()` 计算 `clip(distance / slow_radius, 0, 1)`，用于缩放平移指令。

![logic 实际使用](evidence/code_logic.png)

改前预测（已于回放前写入 `evidence/prediction.md`）：增大减速半径会更早衰减平移指令；相同距离处 B 的接近系数不大于 A，预计接近目标更慢。真实运动仍取决于策略跟踪能力，若短训未靠近路点，差异可能不明显。

### （b）固定输入计算

机器人在 (0,0)，yaw=0，目标为 (0.4,0)，所以 `body_x=distance=0.4 m`；0.4 > stop_radius=0.25，尚不触发停止。基础指令 `clip(0.8×0.4, −0.6, 0.6)×1=0.32 m/s`。

| 项目 | A：slow_radius=0.8 m | B：slow_radius=1.6 m |
| --- | --- | --- |
| 接近系数与过程 | clip(0.4/0.8,0,1)=0.5 | clip(0.4/1.6,0,1)=0.25 |
| 前进指令与过程 | 0.32×0.5=**0.16 m/s** | 0.32×0.25=**0.08 m/s** |

这两个数值已用实际 `command_from_target()` 核对通过。

### （c）同一策略 A/B 回放

实际执行 `.venv/bin/python code/run_ab.py 15`。脚本按题面在 `env.py` 的 `super().__init__` 后临时添加 `print("[slow-radius-check]", self.cfg.task.slow_radius)`，先运行 0.8，再只将 cfg 字段改为 1.6，从新进程启动相同回放命令。结束后恢复 cfg=0.8，并删除临时打印。

| 项目 | A 组 | B 组 |
| --- | --- | --- |
| 同一 checkpoint | 上述 `26-12-06_18-16-18-788964/checkpoints/latest.pt` | 与 A 完全相同，SHA-256 一致 |
| seed／环境数／模拟时长 | 42／1／15 s（750 控制步） | 42／1／15 s（750 控制步） |
| 环境实际打印 slow_radius | 0.8 | 1.6 |
| 进程 PID | 6128 | 6977 |
| 到达路点数 | 2 | 2 |
| 实际行为 | 到达路点：A（5.12 s）、B（10.62 s）；末位置 (0.59, 1.98) m，距 A 最近 0.15 m。连续站稳最长 0.00 s，成功：否。 | 到达路点：A（5.24 s）、B（10.82 s）；末位置 (0.67, 2.02) m，距 A 最近 0.13 m。连续站稳最长 0.00 s，成功：否。 |

两组完整配置（除 slow_radius）、初始机身位置与关节位置、checkpoint 哈希、时长均通过一致性校验；A/B 使用同一固定相机。原始日志、参数文件快照、轨迹和视频均保留。

![A 组 cfg 实际快照](evidence/cfg_A.png)

![B 组 cfg 实际快照](evidence/cfg_B.png)

![A 组实际参数日志](evidence/parameters_A_terminal.png)

A 组画面及视频复用第二部分。

![B 组实际参数日志](evidence/parameters_B_terminal.png)

![B 组实际回放 15 秒帧](evidence/replay_B/step_0750_raw.png)

[B 组 15 秒实际回放视频](videos/go1_B.mp4)。未到达的路点：C。

![实际轨迹、输入指令与物理速度对比](evidence/ab_trajectory.png)

### （d）结果解释

A、B 距 A 的最近距离分别为 0.150、0.134 m；平均前进速度指令分别为 0.466、0.356 m/s，测得平均身体前进速度为 0.357、0.354 m/s。这些是不同实际轨迹上的统计，不能直接当作同位置指令的比较；同位置的直接参数效果由上面固定输入计算确定。

B 到达 A、B 的时间分别为 5.24、10.82 s，晚于 A 组的 5.12、10.62 s；这次回放有轻微延迟，方向上符合“接近更慢”的预测，但实际速度差异远小于固定输入中指令减半的幅度。两组在 15 s 内均未到 C、未最终站稳，不能声称完成整条路线。

前进指令减小不代表实际速度必然按同比例减小：Actor、关节控制、接触动力学和瞬态跟踪误差共同决定物理速度。仅修改 logic 函数的默认值不会改变正常环境调用：env 显式传入 cfg 的 `task.slow_radius`，显式参数优先于默认参数。

实验后已恢复 `slow_radius=0.8` 并删除临时打印；安装目录与 `task/go1_waypoint/` 的 cfg、env、logic 字节一致。`evidence/ab_summary.json` 的 `28` 项一致性检查全部通过，这表示证据一致，不代表策略已成功完成任务。

## 复建版说明与复现

课程作业正文没有任务包附件；用户同意按题目复建。自选路线为 A=(2,0)、B=(2,2)、C=(0,2)，中间到达半径 0.30 m；其余题面未给定的增益和站稳阈值详见 [来源与参数说明](task/PROVENANCE.md)。课程原版要求的“使用课程提供的任务代码”尚无法核对，是否接受本复建版应由授课方确认。

新环境使用官方 v0.4.0b1 源码、Go1 资产及锁定依赖，安装本包并执行 README 命令。提交包包含完整本次 run、checkpoint、全部实操证据、任务实现和复现脚本；不包含虚拟环境和基础框架源码，后者可从当前仓库 week5 的校验快照恢复。
