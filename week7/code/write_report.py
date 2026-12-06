"""Fill the answer card with measured values from this run and the A/B logs."""
import json
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    ab=json.loads((ROOT/'evidence/ab_runs.json').read_text())
    summary=json.loads((ROOT/'evidence/ab_summary.json').read_text())
    checkpoint=Path(ab['checkpoint']);run=checkpoint.parent.parent
    relative=str(run.relative_to(ROOT));ckpt=str(checkpoint.relative_to(ROOT))
    ea=EventAccumulator(str(run));ea.Reload();values=ea.Scalars('Loss/value')
    v=np.array([x.value for x in values])
    curve={'tag':'Loss/value','count':len(v),'first':float(v[0]),'last':float(v[-1]),'min':float(v.min()),'max':float(v.max()),
           'first_20_mean':float(v[:20].mean()),'last_20_mean':float(v[-20:].mean()),'steps':[x.step for x in values]}
    (ROOT/'evidence/train/curve_stats.json').write_text(json.dumps(curve,indent=2))
    a=summary['outcomes']['A'];b=summary['outcomes']['B']
    def obs(g):
        x=summary['outcomes'][g]
        arr=x['arrivals_s']
        reached='、'.join(f'{name}（{sec:.2f} s）' for name,sec in arr.items() if sec is not None) or '无'
        return f"到达路点：{reached}；末位置 ({x['final_xy'][0]:.2f}, {x['final_xy'][1]:.2f}) m，距 A 最近 {x['min_distance_to_A']:.2f} m。连续站稳最长 {x['max_stand_seconds']:.2f} s，成功：{'是' if x['success'] else '否'}。"
    def missing(g):return '、'.join(name for name in 'ABC' if summary['outcomes'][g]['arrivals_s'][name] is None) or '无'
    text=f'''# 第七周作业：Go1 的路点导航训练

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
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ../.venv/bin/python scripts/train.py \\
  task=go1-waypoint-flat/rslrl.ppo num_envs=128 \\
  algo.max_iterations=200 seed=42 checkpoint.interval=100
```

使用 MotrixLab 0.4.0b1、MotrixSim 0.10.1、RSL-RL 4.0.1，RTX 5090。128 个并行环境，每轮每环境收集 24 步，共 200 次 PPO 更新、614400 个环境步；进程退出码 0。策略从随机权重训练，没有使用前几周模型。

运行目录（相对 week7）：`{relative}`。

实际 checkpoint（相对 week7）：`{ckpt}`。

checkpoint SHA-256：`{ab['checkpoint_sha256']}`。

保留完整运行目录，包括 `task_config.yaml` 配置、`metadata.json`、TensorBoard events、算法状态和 `checkpoints/latest.pt`；提交压缩包包含该目录。

![实际训练日志终端截图](evidence/training_terminal.png)

图中终端展示本次训练保存的原始输出末尾；[完整训练日志](evidence/train/train_terminal.log)与[实际训练命令](evidence/train/command.txt)可核对。

![实际运行目录与 checkpoints/latest.pt](evidence/run_files_terminal.png)

### （b）TensorBoard 曲线观察

在 `week7` 目录实际执行：

```bash
.venv/bin/python -m tensorboard.main \\
  --logdir {relative} \\
  --host 127.0.0.1 --port 6009
```

选择运行记录 `{run.name}`，指标为 **Loss/value**，共 {len(v)} 个实际记录点。

![实际 TensorBoard 的 Loss/value 曲线](evidence/tensorboard_value.png)

曲线从 {v[0]:.5f} 开始，期间最高 {v.max():.5f}，最后为 {v[-1]:.5f}；前 20 轮均值 {v[:20].mean():.5f}，后 20 轮均值 {v[-20:].mean():.5f}。损失有波动，这次短训不足以据此证明路点任务已学会；本次 wrapper 没有导出 `waypoints_completed/Episode`，因此选择实际存在的损失曲线。

### （c）策略回放与行为观察

在 `week7` 目录加载本周源码后，从 `source` 实际执行；A/B 使用完全相同命令：

```bash
source code/env.sh
cd source
../.venv/bin/python ../code/record_play.py env=go1-waypoint-flat \\
  policy={checkpoint} \\
  num_envs=1 seed=42 record_video=true record_seconds=15.0 \\
  record_width=960 record_height=640
```

`record_play.py` 调用官方 `scripts/play.py` 加载该 checkpoint，并增加只读轨迹记录和固定相机。官方录制模式为无窗口渲染，以下为引擎直接输出的真实帧，提供完整视频作为回放证据。

![A 组实际回放 15 秒帧](evidence/replay_A/step_0750_raw.png)

[A 组 15 秒实际回放视频](videos/go1_A.mp4)。{obs('A')} 未到达的后续路点：{missing('A')}；不推测其后表现。原始位置、指令和身体速度保存在 `evidence/replay_A/trajectory.npz`。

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
| 同一 checkpoint | 上述 `{run.name}/checkpoints/latest.pt` | 与 A 完全相同，SHA-256 一致 |
| seed／环境数／模拟时长 | 42／1／15 s（750 控制步） | 42／1／15 s（750 控制步） |
| 环境实际打印 slow_radius | 0.8 | 1.6 |
| 进程 PID | {ab['A']['pid']} | {ab['B']['pid']} |
| 到达路点数 | {a['max_waypoints_completed']} | {b['max_waypoints_completed']} |
| 实际行为 | {obs('A')} | {obs('B')} |

两组完整配置（除 slow_radius）、初始机身位置与关节位置、checkpoint 哈希、时长均通过一致性校验；A/B 使用同一固定相机。原始日志、参数文件快照、轨迹和视频均保留。

![A 组 cfg 实际快照](evidence/cfg_A.png)

![B 组 cfg 实际快照](evidence/cfg_B.png)

![A 组实际参数日志](evidence/parameters_A_terminal.png)

A 组画面及视频复用第二部分。

![B 组实际参数日志](evidence/parameters_B_terminal.png)

![B 组实际回放 15 秒帧](evidence/replay_B/step_0750_raw.png)

[B 组 15 秒实际回放视频](videos/go1_B.mp4)。未到达的路点：{missing('B')}。

![实际轨迹、输入指令与物理速度对比](evidence/ab_trajectory.png)

### （d）结果解释

A、B 距 A 的最近距离分别为 {a['min_distance_to_A']:.3f}、{b['min_distance_to_A']:.3f} m；平均前进速度指令分别为 {a['mean_command_vx']:.3f}、{b['mean_command_vx']:.3f} m/s，测得平均身体前进速度为 {a['mean_vx']:.3f}、{b['mean_vx']:.3f} m/s。这些是不同实际轨迹上的统计，不能直接当作同位置指令的比较；同位置的直接参数效果由上面固定输入计算确定。

B 到达 A、B 的时间分别为 {b["arrivals_s"]["A"]:.2f}、{b["arrivals_s"]["B"]:.2f} s，晚于 A 组的 {a["arrivals_s"]["A"]:.2f}、{a["arrivals_s"]["B"]:.2f} s；这次回放有轻微延迟，方向上符合“接近更慢”的预测，但实际速度差异远小于固定输入中指令减半的幅度。两组在 15 s 内均未到 C、未最终站稳，不能声称完成整条路线。

前进指令减小不代表实际速度必然按同比例减小：Actor、关节控制、接触动力学和瞬态跟踪误差共同决定物理速度。仅修改 logic 函数的默认值不会改变正常环境调用：env 显式传入 cfg 的 `task.slow_radius`，显式参数优先于默认参数。

实验后已恢复 `slow_radius=0.8` 并删除临时打印；安装目录与 `task/go1_waypoint/` 的 cfg、env、logic 字节一致。`evidence/ab_summary.json` 的 `{len(summary['checks'])}` 项一致性检查全部通过，这表示证据一致，不代表策略已成功完成任务。

## 复建版说明与复现

课程作业正文没有任务包附件；用户同意按题目复建。自选路线为 A=(2,0)、B=(2,2)、C=(0,2)，中间到达半径 0.30 m；其余题面未给定的增益和站稳阈值详见 [来源与参数说明](task/PROVENANCE.md)。课程原版要求的“使用课程提供的任务代码”尚无法核对，是否接受本复建版应由授课方确认。

新环境使用官方 v0.4.0b1 源码、Go1 资产及锁定依赖，安装本包并执行 README 命令。提交包包含完整本次 run、checkpoint、全部实操证据、任务实现和复现脚本；不包含虚拟环境和基础框架源码，后者可从当前仓库 week5 的校验快照恢复。
'''
    (ROOT/'answer.md').write_text(text)
    readme=f'''# 第七周：Go1 路点导航（授权复建版）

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
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ../.venv/bin/python scripts/train.py \\
  task=go1-waypoint-flat/rslrl.ppo num_envs=128 algo.max_iterations=200 \\
  seed=42 checkpoint.interval=100
```

本次完整 run：`{relative}`。
checkpoint：`{ckpt}`。200 次更新、614400 环境步、退出码 0；未用前几周权重。

## TensorBoard

```bash
.venv/bin/python -m tensorboard.main --logdir {relative} --host 127.0.0.1 --port 6009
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
| 到达路点数 | {a['max_waypoints_completed']} | {b['max_waypoints_completed']} |
| 距 A 最近距离 | {a['min_distance_to_A']:.3f} m | {b['min_distance_to_A']:.3f} m |
| 连续站稳最长 | {a['max_stand_seconds']:.2f} s | {b['max_stand_seconds']:.2f} s |
| 完成整条路线并站稳 | {a['success']} | {b['success']} |

一致性检查通过与策略任务成功分别记录，详见 `evidence/ab_summary.json`。实际视频位于 `videos/go1_A.mp4` 和 `videos/go1_B.mp4`；原始轨迹为 `evidence/replay_*/trajectory.npz`。

完整提交包包含本次 run 与 checkpoint；虚拟环境及基础源码由仓库 week5 的离线快照另行恢复。旧的“理论部分”PDF 和“阶段材料”ZIP 是先前阶段档案，请提交本次 `第七周作业.pdf` 或 `第七周提交材料.zip`。
'''
    (ROOT/'README.md').write_text(readme)
    print('Report text written:',ROOT/'answer.md')


if __name__=='__main__':main()
