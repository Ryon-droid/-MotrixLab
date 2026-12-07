# 第八周：VBot 越障导航结营作业

**已实际完成：START → 中央笑脸 → 中央 GO → 2026 平台，17.36 秒，未摔倒或越界。** 模型从随机权重开始，选定训练链累计 500 次 PPO 更新、3,072,000 环境步。未使用课程现成权重作为提交模型。

[完整答题卡](answer.md) · [提交 PDF](第八周作业.pdf) · [提交材料 ZIP](第八周提交材料.zip) · [连续视频](videos/VBot_START_得分区_2026平台.mp4) · [自训练模型](models/vbot_week8.pt)

**优化补充：** [双视角状态视频](videos/VBot_双视角_状态展示.mp4) 展示同一实际轨迹延长到 30 秒的全景、跟随近景和测量状态；20.20 秒确认连续停稳 3 秒。原始录像保留。21 组起点位置/朝向扰动中，18 组完成两区进入和平台到达，13 组同时满足更严格停稳要求；降速至 0.5 m/s 的对照仅 14/21 完成，因此保留 0.6 m/s。

| 事件 | 视频/轨迹时间 |
| --- | --- |
| 中央笑脸区域进入 | 4.08 s |
| 中央 GO 区域进入 | 11.54 s |
| 四脚在平台内并连续支撑 1 秒 | 17.36 s |

记录为作业简化要求下的有效区域进入，不是正式比赛积分。一个连续视频同时证明两部分要求。

## 环境与官方来源

- 主仓库：`https://github.com/Motphys/MotrixLab`，分支 `MotrixArena-S1`，commit `51f5189aef359247e09d559967a5e96083bcb4f0`。
- 官方资源：`https://dist.bj.bcebos.com/motphys-arena/starter_kit.zip`。
- `navigation2/navigation/vbot_0218/navigation_vbot.zip` 为比赛机器人与场景来源；与单独飞书更新包的 885 个资源文件一致。
- 越障第一阶段场景为 `scene_section011.xml`。本地只给原先无名的地形碰撞几何体加名称，另加固定录像相机；碰撞参数不变。
- 官方锁定版本：Python 3.10、MotrixSim 0.5.0b2、SKRL 1.4.3、PyTorch 2.7.0+cu128、Gymnasium 1.1.1。

新机器解压本提交包后，在 `week8/` 目录执行：

```bash
python3 code/prepare.py
cd source
UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4 \
  uv sync --frozen --all-packages --extra skrl-torch
cd ..
uv pip install --python source/.venv/bin/python imageio-ffmpeg==0.6.0
source code/env.sh
```

本机首次从 PyPI 下载超时，后来用镜像安装**相同版本**依赖；版本清单为 `requirements.lock.txt`，安装实录为 `evidence/environment_install_mirror.log`。如需使用相同回退：

```bash
cd source
UV_HTTP_TIMEOUT=120 uv pip install --python .venv/bin/python \
  --index-strategy unsafe-best-match \
  --index https://download.pytorch.org/whl/cu128 \
  --default-index https://mirrors.aliyun.com/pypi/simple \
  -r ../requirements.lock.txt -e ./motrix_envs -e ./motrix_rl
cd ..
```

提交包不重复包含 534 MB 官方资源包、虚拟环境和课程示例权重；准备脚本按官方地址下载比赛资产，源码快照 `assets/official-source.tar.gz` 已随包提供。

## 回放与独立核验

```bash
source code/env.sh
source/.venv/bin/python code/evaluate.py \
  --checkpoint models/vbot_week8.pt --mode score --seconds 35 \
  --video --output evidence/reproduced_replay

# 核验本次已保存的原始回放
source/.venv/bin/python code/verify_task.py
source/.venv/bin/python code/summarize.py
```

原生录像使用固定相机、1280×960、25 fps，435 帧，17.40 秒；控制轨迹时长 17.36 秒。`evidence/final_replay/` 保留原视频、原始物理状态、事件与命令参数。录像程序在摔倒时结束，不用重置或位置修正拼接成功画面。

机身进入路点 0.35 m 范围、至少一脚真实接触、姿态直立后，登记一次进入并切换目标。平台到达要求四脚处于官方平台范围、机身高度和姿态达标、至少两脚接触，连续保持 1 秒。任务检查 14 项、回放检查 13 项均通过。

模型 SHA-256：`a7a9b256cb1e8e029601b70840c7939371d2e1808d185af7cc4bbbb998a071e2`。

## 自训练与历史阶段

实际命令见 `evidence/commands.txt`。训练分三阶段，选中 checkpoint 的更新数为 100、200、200；命令的 `--updates` 是预算上限，并未全部耗尽。在模型保存后人工停止训练、调整后续阶段，最终因原始赛道验证成功而停止继续训练，停止退出码为 143。

| 阶段 | 原始 run | 选中 checkpoint | 保留的实现 |
| --- | --- | --- | --- |
| 随机权重初训 | `26-12-07_11-12-41-309857_PPO` | `agent_2400.pt` | `evidence/training_v1/` |
| 扩大地形课程 | `26-12-07_11-16-56-818642_PPO` | `agent_4800.pt` | `evidence/training_v2/` |
| 增加前进奖励 | `26-12-07_11-22-40-926193_PPO` | `agent_4800.pt` | `code/` |

阶段代码有变化，历史命令须配合对应源码快照。可用以下入口加载历史版本，在新 run 中训练相同数量的更新；续训参数中的时间目录需替换为新产生的实际 run。

```bash
source code/env.sh
source/.venv/bin/python code/prepare_training_terrain.py

# 阶段 1：从头训练 100 次更新
source/.venv/bin/python code/reproduce_stage.py --stage 1 -- \
  --num-envs 256 --updates 100 --seed 42

# 阶段 2：使用本包阶段 1 的选中模型，训练 200 次更新
source/.venv/bin/python code/reproduce_stage.py --stage 2 -- \
  --num-envs 256 --updates 200 --seed 42 --training-lod --curriculum-start 2400 \
  --resume runs/vbot-week8-arena/26-12-07_11-12-41-309857_PPO/checkpoints/agent_2400.pt

# 阶段 3：使用本包阶段 2 的选中模型，训练 200 次更新
source/.venv/bin/python code/reproduce_stage.py --stage 3 -- \
  --num-envs 256 --updates 200 --seed 42 --training-lod --curriculum-start -4800 \
  --resume runs/vbot-week8-arena/26-12-07_11-16-56-818642_PPO/checkpoints/agent_4800.pt
```

第二、三阶段为提高训练速度使用 512×182 的高度图，原始分辨率为 3060×1090；最终验证和视频用原始高度图。坡道、平台、围墙和机器人几何保持不变。求解器 20 次迭代、容差 1e-5，物理步长 0.01 s、控制步长 0.02 s。训练改动、早期失败回放和来源记录均可查阅 `evidence/`。

## 重新生成提交物

```bash
uv pip install --python source/.venv/bin/python -r requirements-tools.txt
source/.venv/bin/python code/make_figures.py
source/.venv/bin/python code/build_report.py
```

`capture_evidence.py` 还需要本机桌面工具 Konsole、xdotool、wmctrl 和运行于 6010 端口的 TensorBoard。现有截图均已保留，无需为了回放重装这些工具。

## 优化验证与双视角视频

新增验证保持提交模型、官方原始地形和动力学参数一致。平均动作推理是确定性的，因此不同 seed 本身不代表不同扰动；`robustness.py` 明确设置不同的起点坐标和朝向。测试范围为原 START 中心 x/y 各 ±0.15 m、朝向 ±8°，共原起点 1 组、边界组合 8 组、预先生成的随机起点 12 组，全部结果保留。

| 速度上限 | 两区进入且到达平台、无失败 | 同时连续停稳 3 秒 |
| --- | --- | --- |
| 0.6 m/s（保留） | 18/21（85.7%） | 13/21 |
| 0.5 m/s（对照） | 14/21（66.7%） | 11/21 |

这是给定扰动集合的实测通过率，不代表所有部署条件。原速度下的 3 个失败案例全部在坑洼区域，见 `evidence/robustness/summary.json`。两批共 42 次回放的 304 项轨迹一致性检查通过；完整协议、日志、状态文件均随包提供。

更严格停稳要求四脚在平台内、至少三脚真实接触、机身高度与姿态达标、实际三维线速度 ≤0.1 m/s、角速度范数 ≤0.2 rad/s，连续 3 秒。原起点在 20.20 秒首次确认，30 秒内最长连续满足 12.80 秒。区域附加验证要求机身距原路点 <0.35 m、存在距路点 <0.65 m 的真实支撑脚、无机身接触，连续 ≥0.10 秒；笑脸和 GO 最长分别满足 0.64 和 0.96 秒。这些是本地补充检查，不是官方比赛区域边界或计分规则。

```bash
source code/env.sh
# 延长原起点的连续物理回放，保留速度、角速度和接触原始状态
source/.venv/bin/python code/evaluate.py --checkpoint models/vbot_week8.pt \
  --mode score --seconds 35 --minimum-seconds 30 --output evidence/optimized_baseline
source/.venv/bin/python code/optimization_audit.py

# 复现完整扰动测试及速度对照
source/.venv/bin/python code/robustness.py
source/.venv/bin/python code/robustness.py --speed .5 --output evidence/robustness_speed05
source/.venv/bin/python code/verify_robustness.py

# 生成同一轨迹的双视角展示，不重新进行物理仿真
python3 code/prepare.py
source/.venv/bin/python code/presentation_video.py
```

双视角展示为 1920×1080、25 fps，左侧全景、右侧原生跟随相机，两者使用相同时间点的已保存真实 link poses。相机仅增加到独立的渲染 XML，不改变机器人或地形；每帧对应的轨迹索引、哈希记录于 `evidence/presentation_manifest.json`。界面明确标注“真实轨迹逐帧重渲染”，原始直接录制的连续视频仍作为基础实操证据。优化前的说明与 PDF 保存于 `evidence/before_optimization/`。
