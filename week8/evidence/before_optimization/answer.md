# 第八周结营作业：VBot 越障导航

**完成结果：自行训练的 VBot 从 START 出发，经中央笑脸与中央 GO 得分区域，爬坡到达 2026 平台。连续回放全程 17.36 秒，未触发摔倒或越界判定。**

本次同时覆盖两份作业的共同要求和第八周“至少两个有效得分点”的附加要求。提交物为本说明、自己训练的模型、真实训练截图、连续 MP4 视频、关键代码与原始轨迹。得分部分采用作业允许的“进入记录与视频时间点”，不将进入次数写成正式比赛积分。

| 提交项 | 文件 |
| --- | --- |
| 自训练模型 | [models/vbot_week8.pt](models/vbot_week8.pt) |
| 连续运行视频，两部分共用 | [videos/VBot_START_得分区_2026平台.mp4](videos/VBot_START_得分区_2026平台.mp4) |
| 训练与模型保存截图 | [evidence/training_terminal.png](evidence/training_terminal.png) |
| 实际训练、回放命令 | [evidence/commands.txt](evidence/commands.txt) |
| 得分区进入及平台到达记录 | [evidence/final_replay/summary.json](evidence/final_replay/summary.json) |
| 原始物理轨迹与独立核验 | [trajectory.npz](evidence/final_replay/trajectory.npz)、[replay_verification.json](evidence/replay_verification.json) |

## 一、到达 2026 平台

### 我的训练命令

在 `week8/` 目录加载环境后，使用官方分支的 SKRL PPO 训练器。实际分三阶段训练，后两阶段均只续训本次自己保存的模型。

```bash
source code/env.sh

# 第一阶段：从随机权重开始，选取第 100 次更新的 checkpoint
source/.venv/bin/python -u code/train.py \
  --num-envs 256 --updates 1200 --seed 42

# 第二阶段：扩大训练地形覆盖，选取本阶段第 200 次更新
source/.venv/bin/python -u code/train.py \
  --num-envs 256 --updates 1200 --seed 42 \
  --resume runs/vbot-week8-arena/26-12-07_11-12-41-309857_PPO/checkpoints/agent_2400.pt \
  --training-lod --curriculum-start 2400

# 第三阶段：增加前进奖励、先集中练习 START，再扩大范围
source/.venv/bin/python -u code/train.py \
  --num-envs 256 --updates 1400 --seed 42 \
  --resume runs/vbot-week8-arena/26-12-07_11-16-56-818642_PPO/checkpoints/agent_4800.pt \
  --training-lod --curriculum-start -4800
```

`--updates` 是各次运行的上限，实际在保存 checkpoint 后停止并调整。提交的模型对应 **100 + 200 + 200 = 500 次 PPO 更新、3,072,000 环境步**；不是完成了命令中全部预算。每次 rollout 为 24 控制步，256 个并行环境，actor/critic 隐藏层为 256–128–64，学习率初值为 3e-4。

### 训练截图与自己训练的 checkpoint

![真实终端：实际命令、模型链、训练日志及最终回放结果](evidence/training_terminal.png)

最终 checkpoint：`runs/vbot-week8-arena/26-12-07_11-22-40-926193_PPO/checkpoints/agent_4800.pt`，提交副本为 `models/vbot_week8.pt`。模型 SHA-256：

```text
a7a9b256cb1e8e029601b70840c7939371d2e1808d185af7cc4bbbb998a071e2
```

### 我的回放命令

```bash
source code/env.sh
source/.venv/bin/python -u code/evaluate.py \
  --checkpoint models/vbot_week8.pt \
  --mode score --seconds 35 --video \
  --output evidence/final_replay
```

录像运行使用上述模型的同字节原始 checkpoint 路径；`models/vbot_week8.pt` 是便于提交的副本，哈希一致。录像为 1280 × 960、25 fps、435 帧，时长 17.40 秒；控制步轨迹时长为 17.36 秒，包含初始画面，所以文件时长略长。整段未剪辑、未加速、未重置，画面由 MotrixSim 原生相机直接捕获。

### 结果与一项调整（3 句话）

机器人从 START 出发，经过坑洼与斜坡，最终到达 2026 平台，四脚位于平台内并连续支撑 1 秒，全程没有触发摔倒或越界判定。初期策略能站稳但不愿前进，单看训练奖励会误以为任务已经学会。增加朝目标前进的奖励，并先集中练习 START 区域后，策略完成了连续导航与爬坡。

## 二、路点得分后到达平台

### 实际进入的得分区与时间点

路线：**START `(0, −2.5)` → 中央笑脸 `(0, 0)` → 中央 GO `(0, 4.3)` → 2026 平台 `(0, 7.75)`**，坐标单位为米。区域选择与课程亚军参考资料中标注的中央笑脸、中央斜坡红包位置相符；本次模型由自己训练。

| 视频/仿真时间 | 进入或到达记录 | 机身实测位置 `(x, y, z)` / m | 当步接触脚数 |
| --- | --- | --- | --- |
| 0.00 s | START 出发 | `(0.000, −2.500, 0.320)` | 初始下落接触前 |
| 4.08 s | 中央笑脸区有效进入 | `(−0.091, −0.336, 0.310)` | 1 |
| 11.54 s | 中央 GO 区有效进入 | `(0.060, 3.955, 0.790)` | 2 |
| 17.36 s | 2026 平台到达确认 | `(0.110, 7.546, 1.579)` | 3 |

GO 事件发生在两个视频帧之间，可从 11.52～11.56 秒观察进入。下图是连续视频的原始帧摘取，文字只标注时间，不替代连续视频。

![同一连续视频：起点、笑脸、GO、平台](evidence/replay_keyframes.png)

### 有效进入判定与目标切换说明（3 句话）

本次在中央笑脸和中央 GO 区记录有效进入：机身到当前路点的平面距离小于 0.35 m，至少一脚与官方地形真实接触，且机身姿态保持直立，才登记一次。确认进入后将目标索引加一，保留当前机器人状态，继续向后续目标行走，不重置环境。平台到达另行要求四脚坐标都在平台范围内、高度与姿态达标、至少两脚真实接触，并连续满足 1 秒。

以上是作业简化要求下的**区域进入记录**，未调用比赛服务器，未声称正式比赛积分或排行榜成绩。

## 三、环境、实现与实践问题

### 官方来源和依赖

主项目来自 `https://github.com/Motphys/MotrixLab` 的 **MotrixArena-S1** 分支，固定 commit 为 `51f5189aef359247e09d559967a5e96083bcb4f0`。依赖版本来自该分支 `uv.lock`：Python 3.10、MotrixSim 0.5.0b2、SKRL 1.4.3、PyTorch 2.7.0+cu128，训练设备为 NVIDIA RTX 5090。

比赛资产来自官方 `starter_kit.zip`。飞书登录后额外下载了更新包 `vbot_0218.zip`；逐文件核对，885 个资源文件与 starter kit 内置版本一致，没有遗漏更新。使用正确的越障第一阶段场景 `scene_section011.xml`，场景包含 START、笑脸坑洼、GO 斜坡、2026 平台。

### 关键代码与配置

| 文件 | 作用 |
| --- | --- |
| `code/task.py` | 48 维观测、关节偏移动作、PD 力矩控制、奖励、训练课程与真实接触判定 |
| `code/train.py` | 调用官方 PPO，保存本次训练模型、日志与配置 |
| `code/evaluate.py` | 不重置的连续回放、原生视频、区域进入记录与原始轨迹 |
| `code/prepare.py` | 恢复固定版本源码与官方资产，并给无名地形几何体添加名称 |
| `code/summarize.py` | 独立从轨迹重算区域进入、平台到达、连续性与边界检查 |

物理与控制参数：`sim_dt=0.01 s`、`ctrl_dt=0.02 s`、`action_scale=0.5`、`kp=40`、`kd=1.5`；每个物理子步重新计算 PD 力矩，髋/大腿限幅 ±17 N·m，小腿限幅 ±34 N·m。求解器为 20 次迭代、容差 1e-5；训练和最终回放使用相同设置。

### 遇到的问题及解决方式

1. **官方示例奖励返回零值。** 补充速度跟踪、朝向跟踪、前进、姿态、动作变化等奖励与惩罚，修正初始关节索引，确保初始化的是机器人实际关节。
2. **原地站立的局部最优。** 增加 `forward_progress`，并将训练出生范围先限制在 START，再逐步扩展；原始回放显示策略从停留起点变为成功到达平台。
3. **高度图接触计算慢。** 第二、三阶段训练将 3060 × 1090 高度图重采样为 512 × 182，重建后的高度 RMSE 约 1.61 mm，最大误差约 23.58 mm；最终回放恢复官方原始分辨率。坡道、平台、围墙、机器人尺寸与碰撞形状保持官方资源，不移动机器人来完成导航。
4. **无名地形难以完整查询接触。** 只给 10 个原先无名的地形几何体补充名称，连同已有高度图共查询 11 个地形几何体；核验确认几何参数、碰撞属性和原始高度图均保留。

### 训练观察

![来自真实 TensorBoard 的速度曲线截图](evidence/tensorboard_velocity.png)

![由所选 checkpoint 前的真实 TensorBoard 标量绘制，阶段之间各自续训](evidence/training_curves.png)

改进后的阶段，平均前进速度由约 0.186 m/s 升至 0.404 m/s。曲线仅用于观察学习过程，任务完成结论以原始赛道的连续视频、接触和位置轨迹为准。

## 四、最终结果与可复现证据

![869 个连续控制状态样本：路径、高度、真实脚接触与平台确认](evidence/replay_measurements.png)

独立核验结果：提交模型哈希匹配；从 START 出发；869 个样本的时间间隔均为 0.02 秒；最大单步位置变化约 0.01975 m；无终止、无回放重置、未越界；两个得分区进入时间与事件日志一致；四脚位于平台且连续支撑 1 秒。机身直立余弦最小值约 0.897，未发生侧翻。

| 核验对象 | 结果及证据 |
| --- | --- |
| 官方资产和依赖、实际关节初始化、真实接触和限矩 | `evidence/task_verification.json`，14 项检查通过 |
| 连续回放与区域、平台到达 | `evidence/replay_verification.json`，13 项检查通过 |
| 模型训练来源 | `evidence/training_selection.json`，三个本次自训练 checkpoint 串联 |
| 原始训练材料 | `runs/` 的 TensorBoard events、checkpoints，`evidence/training_*.log` |
| 最终视频和原始物理状态 | `videos/` 与 `evidence/final_replay/trajectory.npz` |

可复现操作详见 `README.md`。提交包包含固定版本源码快照、任务代码、历史阶段代码、所选模型及其训练链、日志、截图、视频与核验文件；大体积官方地形资源通过 `code/prepare.py` 从官方地址下载。本次已完成第一阶段与两处区域进入，第二阶段额外奖励任务不在本次结果内。
