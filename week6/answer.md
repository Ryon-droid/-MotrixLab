# 第五期课后作业 · 第六周：Go1 爬坡与平台停稳

> 环境：MotrixLab 0.4.0b1 · RSLRL PPO · 任务 `go1-slope-platform` · 仓库 `Ryon-droid/-MotrixLab`
> 训练日期：2026-11-20 · 修正后回放：2026-11-26 · 训练 seed=42 · 回放 seed=42、num_envs=1

## 一、选择题（10 题，每题 4 分，共 40 分）

| 题号 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 答案 | B | C | A | D | B | C | A | D | B | C |

简要依据：

1. **B** 任务定义是“从平地出发，经坡道走上平台，到达目标附近并连续站稳 3 秒”，不是跳跃、碰坡即成功或冲出场地。
2. **C** 环境名由 `@registry.envcfg("go1-slope-platform")` / `@registry.env("go1-slope-platform")` 注册。
3. **A** 目标差转到随 yaw 旋转的水平坐标后，`local_x/local_y` 才是机器人前后、左右方向上的偏差。
4. **D** 规则控制器只生成期望速度指令，行走策略再据此输出 12 个关节位置目标。
5. **B** 进入 `stop_radius` 后 `commands[inside_stop] = 0.0`，把前后、横移、转弯指令全部清零。
6. **C** 成功还要求脚端在平台内、至少三脚接触、姿态/高度/实际速度达标，并连续保持 3 秒。
7. **A** 中间失稳会把计时清零，只有最后一次连续站稳的 1 秒被保留。
8. **D** `3.0 / 0.02 = 150` 个控制步。
9. **B** `0.5 + 0.275 = 0.775 m`。
10. **C** 四只脚都要满足平台位置条件，且至少三只脚有支撑/接触。

## 二、基础实操：跑通 Go1 坡道平台任务（30 分）

### （a）训练与模型保存（10 分）

实际训练命令（在 `week6/source` 下执行，`PYTHONPATH` 由 `week6/code/env.sh` 指到本周源码）：

```bash
cd week6 && source code/env.sh && cd source
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ../.venv/bin/python scripts/train.py \
  task=go1-slope-platform/rslrl.ppo seed=42 checkpoint.interval=100
```

训练配置要点：`num_envs=256`、`max_iterations=500`、actor/critic 512-256-128、`desired_kl=0.01`。
终端最后打印 `Training completed`，最后一轮 `Mean episode length: 1500.00`、`Mean reward: 54.31`、单轮耗时 2.95 s，总耗时 22:38。平均 episode 长度达到上限不等于所有环境均未提前终止，也不能单独证明站稳成功。

![训练终端与 PPO 更新输出](evidence/training_terminal.png)

本次运行目录：

```
week6/runs/go1-slope-platform/rslrl/torch/ppo/26-11-20_14-44-54-664891
```

checkpoint 列表与哈希见下图，回放使用其中的 `checkpoints/latest.pt`：

```
.../26-11-20_14-44-54-664891/checkpoints/latest.pt
sha256=2a2e38179ae9eacdaff42bae839678affd332971fe7657ea71cbc1c49d9dec88
```

![运行目录与 checkpoint](evidence/run_files_terminal.png)

### （b）查看一条训练曲线（10 分）

TensorBoard 启动命令：

```bash
cd week6
.venv/bin/python -m tensorboard.main \
  --logdir runs/go1-slope-platform/rslrl/torch/ppo/26-11-20_14-44-54-664891 \
  --host 127.0.0.1 --port 6008
```

下图是本次运行 `Loss/value` 曲线的真实页面（已关闭平滑）：

![Loss/value 曲线](evidence/tensorboard_value.png)

**曲线名称与观察**：`Loss/value`（价值函数损失）。第 100～160 轮出现两次尖峰（约 0.048 与 0.033），随后回落，训练后期降到 5e-3 以下；这说明价值损失回落，但仅凭这条曲线和 episode 长度不能判断策略已收敛或已完成停稳任务。

### （c）加载模型回放并观察行为（10 分）

实际采证回放命令（包装调用官方 `scripts/play.py`，以下为 A 组一次回放）：

```bash
cd week6/source && source ../code/env.sh
../.venv/bin/python ../code/record_play.py \
  env=go1-slope-platform \
  policy=/home/ubuntu/Desktop/-MotrixLab/week6/runs/go1-slope-platform/rslrl/torch/ppo/26-11-20_14-44-54-664891/checkpoints/latest.pt \
  num_envs=1 seed=42 record_video=true record_seconds=25
```

> 说明：`record_play.py` 调用官方 `scripts/play.py`，记录相机、轨迹 npz、截图、视频和参数，不修改策略、奖励或物理。2026-11-26 修正任务的站稳判定后，两组使用原 checkpoint 重新回放，未重新训练；判定要求每个控制步至少三脚真实接触、四脚处于平台、机身处于停止半径内，且高度、姿态和实际速度达标，连续保持 150 步。两组使用完全相同的修正判定。

回放画面时间轴（2 s / 8 s / 14 s / 20 s）：

![A 组回放时间轴](evidence/replay_A_timeline.png)

行为描述：回放开始后机器人朝坡道前进，约 10 s 机身高度达到 0.70 m 以上，约 11.5 s 进入 `stop_radius` 后速度指令清零并减速；25 s 结束时仍在平台附近（末态 base z≈0.76 m），但按每步真实接触和停止半径严格判定，最长连续达标仅 37 步（0.74 s），本次未完成连续站稳 3 秒。

## 三、参数拓展：最大速度改小以后，机器人会怎样？（30 分）

### （a）找到参数与使用位置，先做预测（6 分）

- 配置位置：`PlatformTaskCfg.max_speed`（默认 0.5），属于 `Go1SlopePlatformEnvCfg.platform_task`。
- 使用位置：`Go1SlopePlatformTask._update_goal_commands()`，读取 `task.max_speed` 后按 `limit = min(1, max_speed / ||v_raw||)` 对平移指令限速。

![配置中的 max_speed](evidence/code_cfg.png)

![环境中的使用位置](evidence/code_env.png)

**预测**：把 `max_speed` 从 0.5 改为 0.25 后，只有“离目标足够远、`||v_raw||` 超过上限”时，期望速度指令才会从 0.5 m/s 降到 0.25 m/s；靠近目标（`||v_raw||` 已小于上限）时指令不变。机器人实际速度取决于策略跟踪能力、坡面摩擦与步态，不一定会按相同比例减半。

### （b）用两个固定输入，算清楚参数的作用（6 分）

给定 `position_gain = 0.8`、`stop_radius = 0.25 m`、`yaw = 0`，则 `v_raw = 0.8 × [dx, dy]`，`yaw_rate = 0`。

| 目标相对位置（m） | 原始平移速度 v_raw（m/s） | A 组（max_speed=0.5）最终指令 [vx, vy, yaw_rate] | B 组（max_speed=0.25）最终指令 [vx, vy, yaw_rate] |
|---|---|---|---|
| [2.0, 0.0] | [1.6, 0.0]，‖v_raw‖=1.6 | 缩放 0.5/1.6=0.3125 → **[0.5, 0.0, 0.0]** | 缩放 0.25/1.6=0.15625 → **[0.25, 0.0, 0.0]** |
| [0.3, 0.0] | [0.24, 0.0]，‖v_raw‖=0.24 | 0.24<0.5，不限速 → **[0.24, 0.0, 0.0]** | 0.24<0.25，不限速 → **[0.24, 0.0, 0.0]** |

两种输入中，只有 `[2.0, 0.0]` 触发了最大速度限制；`[0.3, 0.0]` 已接近停止区，两组指令完全相同。作为对照，A 组在距离小于 `0.5/0.8=0.625 m`、B 组在距离小于 `0.25/0.8=0.3125 m` 时都不再限速。

### （c）同一模型做 A/B 回放，确认参数真的生效（12 分）

两组使用同一个 checkpoint、`seed=42`、`num_envs=1`、25 s（1250 个控制步），先退出 A 组进程，再只改 `max_speed` 并重新启动 B 组进程；B 组结束后恢复配置，并校验任务模块 sha256 与本次实验开始前一致。

| 对比项 | A 组 | B 组 |
|---|---|---|
| checkpoint 完整路径 | `/home/ubuntu/Desktop/-MotrixLab/week6/runs/go1-slope-platform/rslrl/torch/ppo/26-11-20_14-44-54-664891/checkpoints/latest.pt` | 与 A 完全相同（sha256 均为 `2a2e3817…d9dec88`） |
| max_speed 配置值（m/s） | 0.5 | 0.25 |
| 终端实际打印值 | `group=A max_speed=0.5 position_gain=0.8 stop_radius=0.25` | `group=B max_speed=0.25 position_gain=0.8 stop_radius=0.25` |
| seed、num_envs、观察时长 | 42 / 1 / 25 s（1250 步） | 42 / 1 / 25 s（1250 步） |
| 其他参数、地形、目标是否一致 | 一致，目标 `[0.2, 0.0]`，坡道与平台、奖励与其他任务参数均未改 | 一致，唯一差异是 `max_speed` |
| 回放截图或视频 | `videos/go1_A.mp4`，见下方时间轴 | `videos/go1_B.mp4`，见下方时间轴 |
| 实际运动现象 | 约 10.0 s 到达平台高度，11.5 s 进入停止区并减速；最长连续达标 0.74 s，未站稳 3 s | 约 16.3 s 到达平台高度，20.4 s 进入停止区；最长连续达标 0.38 s，未站稳 3 s |

终端参数打印：

![A 组终端参数](evidence/parameters_A_terminal.png)

![B 组终端参数](evidence/parameters_B_terminal.png)

回放时间轴：

![B 组回放时间轴](evidence/replay_B_timeline.png)

同一时刻 20 s 的画面对比：

![A/B 20 秒画面对比](evidence/replay_A_vs_B_20s.png)

完整对照数据（由 `evidence/ab_summary.json` 生成）：

| 指标 | A 组（0.5） | B 组（0.25） |
|---|---|---|
| 到达平台高度（z≥0.70 m）时间 | 10.00 s | 16.26 s |
| 进入停止区时间 | 11.54 s | 20.44 s |
| 首次连续站稳 3 s | 未达到 | 未达到 |
| `success` 累计步数 | 0 | 0 |
| 最长连续达标步数 / 时长 | 37 / 0.74 s | 19 / 0.38 s |
| 前 5 s 平均前进速度 | 0.368 m/s | 0.200 m/s |
| 末态机身高度 | 0.760 m | 0.760 m |
| 终止次数 | 0 | 0 |

所有一致性检查（同 checkpoint 路径与哈希、同 seed/num_envs/步数、仅 `max_speed` 不同、场景与奖励配置相同、独立进程顺序运行、参数已恢复、视频存在）均通过。另由 `code/summarize.py` 使用原始接触和位置逐步重算站稳计时，确认与回放记录一致；`all_checks_pass` 只表示证据与设置检查通过，任务是否站稳见 `outcomes`。原始轨迹、参数清单和检查结果均已收入提交包。

### （d）解释结果并恢复参数（6 分）

1. **现象差别**：A 约 10 s 到达平台高度、11.5 s 进入停止区，B 分别约 16.3 s、20.4 s，说明降低速度上限后接近目标更慢。两组都能进入停止区并减速，但按严格判定最长连续达标分别只有 0.74 s 和 0.38 s，25 s 内均未完成连续站稳 3 s，不能仅凭平台上的静态画面宣布成功。
2. **上限何时生效**：限速只作用在原始指令长度大于各组 `max_speed` 时：A 在距离大于 0.625 m 时限速，B 在大于 0.3125 m 时限速。因此在 0.3125～0.625 m 之间只有 B 限速，两组指令仍不同；对于相同的相对位置与朝向，在距离不超过 0.3125 m 时两组才都不限速（进入 0.25 m 停止区后均清零）。
3. **指令与实际速度的区别**：`max_speed` 限制的是期望速度，不是真实速度。策略只能近似跟踪指令，坡面阻力、步态周期、身体姿态与落脚都会带来误差，因此前 5 s 实测平均速度为 0.368 vs 0.200 m/s（约 1.84 倍），而不是严格的 2 倍。
4. **参数已恢复**：实验结束后 `PlatformTaskCfg.max_speed` 已改回 `0.5`，任务模块 sha256 与实验前一致（`module_restored: true`），仓库中的任务保持 A 组配置。

## 附：地形渲染说明

MotrixSim 0.4.0b1 会为 procedural height field 生成碰撞，但不会把它绘制出来。本任务额外挂载了一份 **仅视觉** 的 MJCF（`task/xmls/ramp_platform_visual.xml`，`contype=0 conaffinity=0`），用坡度约 0.1 的斜面和 2 m × 2 m、高 0.5 m 的平台辅助显示；物理、接触、地形高度采样和奖励仍全部来自原 height field。停稳结论依据原始接触与状态数据，不依据视觉表面或静态截图；两组使用同一视觉与物理地形。
