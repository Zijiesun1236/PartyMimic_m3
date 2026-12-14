# Mini3 Daisy Shell 起身与速度指令行走

以下命令在 PartyMimic 工程根目录执行。训练使用 mjlab 和 MuJoCo Warp，沿用 PartyMimic 的世界模型、短时展开反向传播、Critic 和自模仿更新。单卡 8 GB 建议一次跑一个训练进程。首次启动可加 `TORCH_COMPILE_DISABLE=1` 跳过 PyTorch 编译，仍会捕获 CUDA Graph。

## 准备动作

```bash
uv sync --frozen --python 3.12
.venv/bin/python tools/data/prepare_mini3.py --mini3-lab ../mini3_lab --stage-get-up
```

模型和并联踝工作空间随仓库保存，`data/` 和 `logs/` 在本机生成。准备脚本仅从 `mini3_lab` 读取数据。只加载可信来源的 pickle。

| 动作目录，位于 `data/motions/` | 来源与用途 |
| --- | --- |
| `mini3_get_up` | 直接复制 `robolab/data/motions/mini3_get_up_gmr/get_up_front.pkl`。251 帧在运行时重采样为 50 Hz 的 417 帧，首尾相隔 8.32 s |
| `mini3_get_up_staged` | 可选的 15 s 参考。保留前 417 帧，再参考 Lab 的 `mini3_get_up_lab/get_up_front.npz` 追加 122 帧回归默认站姿和 212 帧站立 |
| `mini3_walk` | `mini3_v3_gmr` 中的前进、后退、左右侧移和转向共 9 条，重采样后共 3,580 帧。脚本按 Daisy Shell 关节限位裁剪旧数据，最大修正约 0.124 rad |

单个 GMR 文件也可直接传给 `--motion_dir`。要求 `root_pos[T,3]`、`root_rot[T,4]`（XYZW）、`dof_pos[T,21]`（原始 MJCF 关节顺序、弧度）和 `fps`。已转为 Isaac Lab 顺序的文件不能混用。姿态插值后才计算并联踝电机轴角和轴速，保持四条连杆闭合。原始起身轨迹个别帧的膝部碰撞体最低点约低于地面 3.3 cm。起身复位参考 Lab 将基座抬高 2 cm，仍可能有接触穿透，未改写原始文件。

## 训练和续训

```bash
# 原始起身动作
PYTHON=.venv/bin/python bash scripts/train.sh logs/front --robot mini3 --task mimic

# 需要站立保持时，使用新目录微调
PYTHON=.venv/bin/python bash scripts/train.sh logs/front_hold --robot mini3 --task mimic \
  --motion_dir data/motions/mini3_get_up_staged --init logs/front/last.pt --std_scale 0.75

# 方案 C
PYTHON=.venv/bin/python bash scripts/train.sh logs/walk --robot mini3 --task walk \
  --walk_velocity_weight 0.6

# 继续同一任务，iterations 为目标总次数
PYTHON=.venv/bin/python bash scripts/train.sh logs/front_more --robot mini3 --task mimic \
  --resume logs/front/last.pt --iterations 20000
```

两个任务默认都用 512 个环境、32 步展开、12,000 次更新。可用 `--iterations 2000 --ckpt_every 500 --log_every 50` 做短实验。定期的 `ckpt_*.pt` 可用于评估，`last.pt` 含优化器和采样状态。续训需保持动作库、网络与任务参数一致。更换动作库用 `--init`，重新建立采样统计。两种方式均会重新填充经验缓冲区。

起身从参考状态复位，其中 25% 强制从第一帧开始。全新训练先用 800 个监督更新，让 Actor 从参考指令拟合下一帧的归一化电机目标，再解冻全部输入参与强化学习。可用 `--reference_init_steps 0` 关闭，续训和微调会自动跳过。

行走任务把每条参考的水平速度转到自身航向坐标系，取世界竖直轴角速度，在片段内用 31 帧窗口平滑，得到每帧的 `vx, vy, wz`。默认奖励混合 60% 指令跟踪与 40% 动作跟踪，保留平滑、限位和接触项。训练指令来自所采样的示范片段，覆盖范围受动作库限制。推理可独立给指令，无需参考动作。任意指令切换能力需要另外实测。

## 回放和导出

```bash
.venv/bin/python -m partymimic.evaluate --run_dir logs/front --ckpt logs/front/last.pt \
  --record logs/front/trial.npz --out logs/front/trial.json
.venv/bin/python -m partymimic.evaluate --run_dir logs/front --ckpt logs/front/last.pt \
  --dr_from self --repeats 32 --out logs/front/dr.json
.venv/bin/python -m partymimic.evaluate --run_dir logs/walk --ckpt logs/walk/last.pt \
  --command 0.3 0 0.15 --out logs/walk/trial.json
.venv/bin/python tools/export_mini3_onnx.py --ckpt logs/front/last.pt --out logs/front/actor.onnx
.venv/bin/python -m unittest discover -s tests -v
```

评估可加 `--device cpu`。默认关闭域随机化、延时和观测噪声，从各片段首帧回放。

- 起身参考末帧基座约 0.461 m，直立余弦约 1。通用的 `n_failed` 只统计提前终止。单独评估 `get_up_front` 时，另用末帧高度误差 ≤ 5 cm、直立余弦 ≥ 0.95 且完整播放作为站立诊断。查看达标比例 `standing_at_end_rate` 和末段连续达标时长均值 `ending_stand_s`，提前终止按 0 s 计算。这两个指标不改变训练奖励。可用 15 s 版本进一步检查保持能力。
- 行走指定 `--command` 时从静止站姿独立运行 5 s，输出实际平均速度和三轴平均绝对误差，单位为 m/s、m/s、rad/s。未指定指令时按各示范回放。

## 真实电机、时序与 Actor 约定

[配置](../src/partymimic/mini3/config.py) 继承顺序为 `TrackingEnvCfg → Mini3EnvCfg → Mini3MimicCfg / Mini3WalkCfg`。[模型与辨识记录](../assets/mini3/README.md) 列出了 mjlab_pace 三组数值。10D 使用 fixed armature，全部电机不带台架 bias。25 个铰链中只有 21 个受驱动，踝 pitch/roll 由闭环传动被动产生。每侧两个原始电机轴接受 PD 目标，按 RZ 的 512 扇区工作空间限制目标。

- 物理与 PD 步长 0.002 s，每 10 步更新一次策略。与 RZ 的步长一致。锁定的 MuJoCo 3.11 使用 `implicitfast`，RZ 的 MuJoCo 4 配置使用 `discrete`。
- 电机指令每个环境、每次控制更新随机延时 0、1 或 2 个物理步，复位后的首个指令立即生效。IMU 每回合延时 8–26 ms，仿真按 500 Hz 插值，世界模型展开用 50 Hz 状态近似。
- 每个环境初始化时，21 个驱动轴的 `armature`、黏性阻尼 `damping` 和干摩擦 `frictionloss` 分别独立乘以 0.8–1.2（±20%），被动踝关节不重复计入电机损耗。脚底接触摩擦系数另取 0.8–1.2。电机参数如需严格 ±15%，追加 `--dr_armature 0.85,1.15 --dr_damping 0.85,1.15 --dr_frictionloss 0.85,1.15`。

| Actor | 单帧输入顺序 | 历史排列 | 输入 → 输出 |
| --- | --- | --- | --- |
| mimic | 参考关节角及角速度 42，机身角速度 3，投影重力 3，电机相对角 21，电机角速度 × 0.1 共 21，上次动作 21 | 每个观测项分别拼接 5 帧 | 555 → 21 |
| walk | 机身角速度 3，投影重力 3，速度指令 3，电机相对角 21，电机角速度 21，上次动作 21 | 逐帧拼接 10 帧 | 720 → 21 |

两个 MLP 均为 512/256/128、ELU。历史从旧到新，复位时重复首帧。遵循 mini3_lab 的槽位顺序，四个踝反馈和动作槽分别换成原始 `motor_l/r`，mimic 参考保留解剖关节角与速度。旧串联踝控制器需要更新映射。ONNX 导出的是原始 Actor，控制侧对 walk 输入输出限幅 ±100，保存归一化动作用于下帧，按 `默认轴角 + 0.25 × 动作` 计算目标，再做踝电机对的工作空间投影。关节名、排列、默认值和投影参数见 ONNX 元数据。
