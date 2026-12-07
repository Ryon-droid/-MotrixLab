# 第八周：VBot 越障导航结营作业

**已实际完成：START → 中央笑脸 → 中央 GO → 2026 平台，17.36 秒，未摔倒或越界。** 模型从随机权重开始，选定训练链累计 500 次 PPO 更新、3,072,000 环境步。未使用课程现成权重作为提交模型。

[完整答题卡](answer.md) · [提交 PDF](第八周作业.pdf) · [提交材料 ZIP](第八周提交材料.zip) · [连续视频](videos/VBot_START_得分区_2026平台.mp4) · [自训练模型](models/vbot_week8.pt)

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
