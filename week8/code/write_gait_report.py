"""Write the submission around the corrected model and measured evidence."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    s=json.loads((ROOT/'evidence/gait_final/summary.json').read_text())
    v=json.loads((ROOT/'evidence/gait_final_verification.json').read_text())
    training=json.loads((ROOT/'evidence/gait_training_selection.json').read_text())
    new=v['gait_audit']['metrics'];old=json.loads((ROOT/'evidence/gait_review/old_physical_audit.json').read_text())['metrics']
    table='\n'.join(f"| {e['time']:.2f} s | {dict(scoring_region_entered='区域进入',platform_arrival_confirmed='平台到达确认',strict_standing_confirmed='连续停稳 3 秒')[e['event']]} | {e.get('region','2026 平台')} |" for e in s['events'])
    stages='\n'.join(f"| {r['stage']} | {r['num_envs']} | {r['updates']} | `{r['run']}/agent_{r['batched_steps']}.pt` |" for r in training['stages'])
    answer=f'''# 第八周结营作业：VBot 步态修正版

**本版替换原先“到达但步态异常”的提交入口。** 原策略存在支撑脚滑动、关节动作幅度过大、终点左后脚长期不接触。之前只凭到达平台与机身未倒下判为完成，遗漏了题目中的“正常行走”，这是验收错误；原结果不再作为正常行走的证明。

现在使用独立重新训练的**参考对角步态＋有界残差 PPO**：在官方原始地形上连续通过笑脸区、GO 区并到达 2026 平台，正常速度近景展示抬脚与支撑；终点四脚站立。该方法是混合控制，不称为 PPO 从零自发学出的纯端到端步态。

| 本次应提交的材料 | 文件 |
| --- | --- |
| 正常速度完整近景，优先查看步态 | [VBot_步态修正版_近景.mp4](videos/VBot_步态修正版_近景.mp4) |
| 直接从仿真录制的连续全景原片 | [VBot_步态修正版_连续原始.mp4](videos/VBot_步态修正版_连续原始.mp4) |
| 新模型，须配合参考步态控制代码 | [models/vbot_week8_gait.pt](models/vbot_week8_gait.pt) |
| 实际训练与保存证据 | [gait_training_terminal.png](evidence/gait_training_terminal.png) |
| 全部连续物理状态与事件 | [trajectory.npz](evidence/gait_final/trajectory.npz)、[summary.json](evidence/gait_final/summary.json) |

## 一、自训练与控制方法

主项目仍来自官方 `Motphys/MotrixLab` 的 `MotrixArena-S1` 分支，commit `51f5189aef359247e09d559967a5e96083bcb4f0`。Python 3.10、MotrixSim 0.5.0b2、SKRL 1.4.3、PyTorch 2.7.0+cu128。机器人和最终回放的地形、坡道、平台、摩擦和限矩均来自官方资源；没有为过关移动机身、增加外力或修改地形。

参考控制器使用 0.5 秒周期、0.6 支撑占空比的对角步态，FR/RL 与 FL/RR 交替，以逆运动学产生关节参考。PPO 接收原 48 维状态和 sin/cos 相位，共 50 维观测，输出 12 维关节残差；执行残差严格裁剪到 `[-1, 1]`，残差缩放为 0.18 rad。PD 参数 `kp=80`、`kd=3`，物理步长 0.005 s、控制步长 0.02 s，执行器保持髋/大腿 ±17 N·m、小腿 ±34 N·m。

到达目标 0.30 m 内后，导航命令置零，控制器关闭运动残差并过渡到对称站立参考。终点四脚站立由这个明确的姿态控制分支实现，不能冒充 PPO 自己学会的站立技能。参考生成、PPO 和姿态控制都只通过关节力矩作用于真实物理模型。

### 实际训练命令和模型链

新策略从随机权重开始，未加载原先有问题的导航模型，也未加载课程现成权重。实际阶段命令如下，后续阶段只续训本次自己保存的模型：

```bash
source code/env.sh
source/.venv/bin/python code/train_gait.py --updates 800 --num-envs 256 --stage 0
source/.venv/bin/python code/train_gait.py --updates 600 --num-envs 128 --stage 1 \\
  --resume runs/vbot-week8-gait/26-12-07_12-19-41-528295_PPO/checkpoints/agent_2400.pt
source/.venv/bin/python code/train_gait.py --updates 400 --num-envs 128 --stage 2 \\
  --resume runs/vbot-week8-gait/26-12-07_12-24-59-753316_PPO/checkpoints/agent_6000.pt
source/.venv/bin/python code/train_gait.py --updates 50 --num-envs 128 --stage 3 \\
  --resume runs/vbot-week8-gait/26-12-07_12-39-01-869817_PPO/checkpoints/agent_2400.pt
```

前三次运行在保存 checkpoint 后停止、检查和修正；命令上限未全部耗尽。最终 50 次更新正常完成退出。选定模型链如下：

| 阶段 | 并行环境 | 选中更新次数 | run / checkpoint |
| --- | --- | --- | --- |
{stages}

累计 **{training['total_selected_updates']} 次 PPO 更新、{training['total_selected_environment_steps']:,} 环境步**。历史实现与最终实现有变化，各阶段源码快照、运行日志和 checkpoint 哈希随包保留；从头复现历史阶段须使用 `reproduce_gait_stage.py` 加载对应快照，不能拿当前代码假装此前每阶段都相同。

![真实终端中的训练命令、模型链、最终完成日志与新模型哈希](evidence/gait_training_terminal.png)

新模型 SHA-256：`{s['checkpoint_sha256']}`。

## 二、连续回放与两处区域进入

```bash
source code/env.sh
source/.venv/bin/python code/evaluate.py --gait \\
  --checkpoint models/vbot_week8_gait.pt --mode score --speed .35 \\
  --seconds 45 --minimum-seconds 38 --video --output evidence/gait_final
```

路线仍为 START `(0, -2.5)` → 中央笑脸 `(0, 0)` → 中央 GO `(0, 4.3)` → 2026 平台 `(0, 7.75)`，单位为米。回放从 START 初始化一次，之后无重置、无位置修正。初始到达区域仍使用距离 <0.35 m、真实脚接触和直立姿态判定，登记后切换下一目标；这是课程作业的区域进入记录，不是赛事正式积分。

| 时间 | 事件 | 区域/位置 |
| --- | --- | --- |
{table}

全景原片 1280×960、25 fps，38 秒控制轨迹加初始帧；近景 960×800、25 fps，与同一条真实轨迹对应，按原时间顺序重渲染，未加速或剪去困难路段。近景明确标注重渲染方式，原生全景原片单独附上。

结果说明（3 句话）：机器人使用新控制器连续经过两个区域并爬上 2026 平台，没有触发摔倒、机身接触或越界判定。原方案虽然能到达，但存在明显步态缺陷，本次补充了动作幅度、防滑、交替支撑、坡面姿态和终点站立约束。参考步态和重新训练的残差策略共同改善了行走，终点通过独立四脚支撑检查。

## 三、步态改善与独立验收

![同一正常速度近景中的平地、坑洼、斜坡和终点四脚站立](evidence/gait_review/final_gait_keyframes.png)

下表使用同一脚位置差分估算方法：机身实际平面位移速度 >0.1 m/s 时，统计连续两个控制步都接触的脚在世界坐标系中的水平位移速度。它衡量支撑脚滑动趋势，不等同于瞬时接触点滑移，也不能替代视觉检查。

| 指标 | 原导航模型 | 步态修正版 |
| --- | --- | --- |
| 连续支撑脚水平位移速度均值 | {old['moving_contact_slip_mean_mps']:.3f} m/s | {new['moving_contact_slip_mean_mps']:.3f} m/s |
| 超过 0.2 m/s 的样本比例 | {old['moving_contact_slip_fraction_above_02']*100:.1f}% | {new['moving_contact_slip_fraction_above_02']*100:.1f}% |
| 实际执行动作残差峰值 | {old['applied_action_peak']:.1f} | {new['applied_action_peak']:.1f} |
| 终点左后脚接触 | 长期为 0 | 四脚均持续参与支撑 |

![完整回放的四脚接触时序、速度和坡面姿态](evidence/gait_review/final_gait_measurements.png)

当前局部数值复核要求支撑脚位移速度均值 <0.15 m/s、无超过 0.08 秒的持续腾空、终点稳定阶段每脚接触占比 ≥80%。新版通过，旧版未通过；这些是本地补充标准，不是课程公布的官方步态评分规则。全程仍有落脚冲击与一定滑移，不声称完美步态。

独立从原始物理状态重算的 **{len(v['checks'])} 项检查通过**：新模型哈希、START 起点、连续时间、无重置/机身接触/越界、两处进入、平台到达、连续停稳 3 秒、实际残差限幅、真实执行器限矩，以及录像进程复现同一组广义坐标。完整记录为 `evidence/gait_final_verification.json`。

同模型另做了一次起点 `x=-0.10 m`、朝向偏转 `-5°` 的独立扰动回放，也完成了两个区域、平台到达和停稳。此次只验证标准起点与这一组扰动，不把旧模型的 21 组成功率移用到新模型；更广的鲁棒性仍需另测。

## 四、问题修正与提交范围

1. 原验收遗漏正常步态，错误地把“导航完成”当成全部完成。原视频和模型保留为有缺陷的历史结果，已从当前提交入口撤下。
2. 原动作执行范围放宽到 ±3，新的有效残差严格限制到 ±1，并缩小关节偏移。奖励增加交替接触、防滑、姿态和参考跟踪，使用正常速度视频复核各段。
3. 首批新候选仍出现转向停滞和坡面前腿支撑不足，已保留失败回放并修正转向振荡器、姿态反馈及训练目标。另试过的高度图前馈未采用，当前配置 `terrain_aware=false`。
4. 当前采用明确的混合控制；终点对称站立分支、50 维相位观测和残差动作都属于模型使用方法，必须和权重一起提交。训练粗高度图用于加速，最终回放用官方原分辨率高度图，几何和碰撞参数未篡改。

提交包包含当前报告、两种新版录像、新模型、四阶段所选模型链、历史源码快照、真实日志和原始轨迹。前期大量失败候选留在仓库诊断目录，不重复放入紧凑提交包。第二阶段额外奖励任务未做；正式赛事计分服务未调用。
'''
    (ROOT/'answer.md').write_text(answer)
    readme=f'''# 第八周：VBot 步态修正版

原导航模型虽能到达平台，但步态异常，**不能作为完整合格提交**。当前入口已替换为独立训练的参考对角步态＋有界残差 PPO，终点使用明确的对称站立控制。方法及局限在报告中说明。

[作业 PDF](第八周作业.pdf) · [近景步态视频](videos/VBot_步态修正版_近景.mp4) · [原生连续全景](videos/VBot_步态修正版_连续原始.mp4) · [新模型](models/vbot_week8_gait.pt) · [提交包](第八周提交材料.zip) · [完整说明](answer.md)

- 6.30 s 进入笑脸，17.08 s 进入 GO，27.38 s 确认平台到达，31.92 s 确认停稳 3 秒。
- 实测支撑脚位移速度估计均值从 {old['moving_contact_slip_mean_mps']:.3f} 降到 {new['moving_contact_slip_mean_mps']:.3f} m/s；终点四脚均持续接触。它是差分估计，不代表零滑移。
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
source/.venv/bin/python code/evaluate.py --gait \\
  --checkpoint models/vbot_week8_gait.pt --mode score --speed .35 \\
  --seconds 45 --minimum-seconds 38 --video --output evidence/reproduced_gait
```

权重必须配合 `--gait`，它与原 48 维导航权重不兼容。相位参考和有界残差共同控制限矩关节，机身只受真实物理作用。停止分支不依赖 PPO 学出的站立姿态，详见 `code/gait_task.py`。

```bash
# 独立重算本次已保存的完整回放
source/.venv/bin/python code/verify_gait_final.py
source/.venv/bin/python code/audit_gait.py evidence/gait_final/trajectory.npz \\
  --output evidence/gait_final_audit.json

# 历史训练必须加载对应实现，不能用当前实现冒充历史参数
source/.venv/bin/python code/reproduce_gait_stage.py --historical-stage 0 -- \\
  --updates 100 --num-envs 256 --stage 0
# 其余阶段使用 historical-stage 1/2/3，按 evidence/gait_training_selection.json 续训

# 重新生成近景（同一真实轨迹、正常速度；原片另附）
source/.venv/bin/python code/render_gait_review.py evidence/gait_final/trajectory.npz \\
  --output videos/VBot_步态修正版_近景.mp4 --seconds 38 --label 步态修正版
```

模型 SHA-256：`{s['checkpoint_sha256']}`。

## 材料和历史更正

`evidence/gait_final/` 为当前真实录像、轨迹与事件；`gait_final_verification.json` 为 {len(v['checks'])} 项独立检查；`gait_training_selection.json` 保存本次四阶段 checkpoint 来源。当前近景检查覆盖平地、坑洼、斜坡、四脚站立，不声称完美自然步态或广泛鲁棒性。

`models/vbot_week8.pt`、旧的双视角视频、17.36 秒结果及旧 21 组扰动实验是**步态有缺陷的历史版本**，不作为当前提交。复核过程见 `evidence/gait_review/REVIEW.md`。新模型与新录像文件名均有 `gait` 或“步态修正版”，请勿混用。

紧凑 ZIP 包含当前提交所需文件和源码快照，官方大资产及虚拟环境通过准备脚本恢复。生成报告需安装 `requirements-tools.txt`，执行 `code/write_gait_report.py`、`code/gait_figures.py`、`code/build_report.py`。
'''
    (ROOT/'README.md').write_text(readme)


if __name__=='__main__':main()
