# 复建版来源与范围

用户于 2026-12-06 明确接受“按题目要求制作并明确标注的复建版”。此目录不是课程原始任务包。

- 作业依据：[第七周在线作业](https://ucnj8k63v5wn.feishu.cn/wiki/UkNdw3BLhiMuF7kOQRecu8yxnkc)。2026-12-06 再次读取 417 个正文块，无附件或任务包链接；官方 main 也未发现 waypoint 任务。
- 框架及 Go1 模型：官方 MotrixLab v0.4.0b1，来自 week5/vendor 的 SHA-256 校验快照；模拟器实际版本见 requirements.lock.txt。
- 实现：沿用官方 QuadrupedWalkTask 的观测、残差关节动作、速度跟踪奖励和物理推进，补充顺序路点、减速规则、站稳判定和纯视觉路线。
- 题面明确的参数：slow_radius A=0.8 m / B=1.6 m，stop_radius=0.25 m，linear_kp=0.8，max_forward=0.6 m/s，最终点连续站稳 3 s。固定输入计算时 heading_factor=1。
- 自选路线：出生点约 (0,0)，A=(2,0)、B=(2,2)、C=(0,2)，单位 m；中间路点到达半径 0.30 m。XML 圆盘与 Python 坐标相同，均不碰撞。
- 自选其他规则：heading_factor=max(cos(heading),0)，max_lateral=0.4 m/s，heading_kp=1.2，max_yaw_rate=0.8 rad/s；站稳要求在 C 停止半径内、平面速度≤0.20 m/s、|yaw 角速度|≤0.30 rad/s、up_z≥0.90、机身高度 0.275±0.10 m、每步至少三脚真实接触；任一步不合格计时清零。达到 150 个连续控制步才成功。回合最长 30 s，倾倒或成功终止。
- 训练从随机初始化开始，本次训练 checkpoint 只用于本次 A/B；没有复用第五、六周权重或实操截图。

这些自选值和未获课程包核对的逻辑不能宣称与课堂原版完全一致；本成果演示题目所要求的实验流程。
