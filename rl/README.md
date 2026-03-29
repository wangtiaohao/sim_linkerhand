# FR3 + Linkerhand 强化学习（Gymnasium）

## 环境 `Fr3ReachBottle-v0`

- **仿真**：[`../scene.xml`](../scene.xml)（MuJoCo），瓶身固定，瓶盖可动。
- **动作**：7 维连续，对应 FR3 七个关节的 position 目标；**手部 16 个执行器**固定为 `fr3_linkerhand.xml` 中 keyframe **`home`** 的手部 `ctrl`。
- **目标位置**：`cap` 刚体世界坐标 + `target_offset_world`；默认 **`(0,0,0.08)`** 表示沿世界 **+Z** 比瓶盖参考点高 **8 cm**（手掌「盖在」瓶口正上方略高处，俯视拧盖）。
- **朝向（“水平/俯视”可切换）**：
  - 取手掌根部刚体 **`base_link`** 的旋转矩阵 \(R\)，将 **`ee_axis_local`**（默认手掌局部 \((0,0,-1)\)）变到世界系：`d_curr = normalize(R @ ee_axis_local)`。
  - 与 **`desired_axis_world`**（默认世界 \((0,0,-1)\)，从上指向瓶盖）对齐；朝向误差标量 `ori_err = 1 - dot(d_curr, d_des)`（越小越好）。
  - **侧向水平接近**：可把 `desired_axis_world` 设为例如 `(1,0,0)` 或 `(-1,0,0)`，并相应调整 `ee_axis_local` 以匹配手掌法向定义。

## 依赖

```bash
cd /path/to/sim_linkerhand
pip install -r fr3_linkerhand_robot/rl/requirements-rl.txt
```

其中已包含 **`tensorboard`**（用于 SB3 写入 `tb_logs/`）。若未安装，训练脚本会自动关闭 TensorBoard 日志并提示 `pip install tensorboard`。

需能从仓库根目录 **`import fr3_linkerhand_robot`**（本目录为包根上一级）。

## 训练

```bash
cd /path/to/sim_linkerhand
pip install -r fr3_linkerhand_robot/rl/requirements-rl.txt
PYTHONPATH=. python fr3_linkerhand_robot/rl/train_ppo.py --timesteps 200000 --n-envs 4 --save fr3_reach_ppo
```

TensorBoard 日志目录：`fr3_linkerhand_robot/rl/tb_logs/`；检查点：`fr3_linkerhand_robot/rl/checkpoints/`。

查看训练曲线：

```bash
tensorboard --logdir fr3_linkerhand_robot/rl/tb_logs
```

关注 **`rollout/ep_rew_mean`**（回报应随训练逐步上升）以及 **`rollout/success_rate`**（近期回合成功到达目标+朝向的比例，0–1）。

评估已保存策略（打印 **cap 世界坐标**、目标点、成功率）：

```bash
cd /path/to/sim_linkerhand
PYTHONPATH=. python fr3_linkerhand_robot/rl/eval_reach.py fr3_linkerhand_robot/fr3_reach_ppo.zip --episodes 50
```

### 带 MuJoCo 窗口的训练（可视化）

加 **`--render`** 会打开 **passive viewer**，并在训练过程中持续刷新（需本机有图形界面 / 正确配置 `DISPLAY`）。

- 会**自动把 `n_envs` 设为 1**（并行多个环境无法共用一个窗口）。
- 每步刷新 GUI 会**明显拖慢**训练；可用 **`--render-every 5`** 等降低刷新频率（画面略卡顿但更快）。
- 追求速度时：**不要加 `--render`**，用 TensorBoard 看回报；需要「边看边训」再用 `--render`。

示例：

```bash
PYTHONPATH=. python fr3_linkerhand_robot/rl/train_ppo.py --render --render-every 2 --timesteps 50000 --n-envs 1
```

## 调瓶子位姿

修改 [`../scene.xml`](../scene.xml) 中 `<body name="bottle" pos="...">`；环境在运行时从 **`cap` 体**读取世界坐标，**无需**在代码里硬编码瓶口位置。

## 环境参数（`gym.make` 传入）

例如：

```python
import gymnasium as gym
import fr3_linkerhand_robot.rl.envs.reach_bottle  # register

env = gym.make(
    "Fr3ReachBottle-v0",
    desired_axis_world=(0.0, 0.0, -1.0),
    ee_axis_local=(0.0, 0.0, -1.0),
    target_offset_world=(0.0, 0.0, 0.08),
    arm_qpos_noise_std=0.05,
    w_pos=1.0,
    w_ori=0.5,
    w_vel=0.01,
)
```

- **`arm_qpos_noise_std`**：reset 时在 7 个臂关节 `qpos` 上加高斯噪声（手部仍固定 home），便于探索。
- **`w_shaping` / `shaping_sigma`**：稠密奖励 `w_shaping*exp(-dist/sigma)`，远处也能积累正回报，利于 PPO（`train_ppo` 默认 `--w-shaping 0.25`）。

### 评估成功率长期为 0？

常见原因：总步数太少（如仅 5e4）、初始噪声过大、仅惩罚无足够塑形。可 **`train_ppo.py --timesteps 500000`**（或更大）、**`--arm-noise 0.02`**，并确认已使用距离塑形后 **重新训练**；旧 `zip` 若在未塑形时训练，仍可选用同一评估脚本看「失败分解」定位是距离还是朝向问题。

---

## 拧瓶盖 `Fr3TwistCap-v0`（参考仓库内 `twisting-lids`）

Isaac 项目 `twisting-lids/isaacgymenvs/tasks/rewarder/twist.py` 的思路已缩写到 **MuJoCo 单手、瓶身固定**：

| twisting-lids（双手 Isaac） | 本仓库 `TwistCapEnv` |
|----------------------------|----------------------|
| 瓶盖 DOF 增量 × `rotation_reward_scale` | `cap_twist` 角增量（clamp）× `rotation_reward_scale`；默认 **只奖正方向** |
| 指尖到盖的逆距离 × `finger_distance_reward_scale` | 五指 `site_*_distal` 到 `cap` 原点，同型 `0.1/(2d+0.03)` 裁剪求和 |
| 动作 L2 惩罚 | 23 维全执行器惩罚 |
| 失败：物体掉落 | 无掉落；**成功** = 累计有效扭角 ≥ `success_accum_angle`（默认 ~0.75 rad） |

**训练**（建议 `5e5`～`2e6` 步）：

```bash
PYTHONPATH=. python fr3_linkerhand_robot/rl/train_twist_ppo.py --timesteps 800000 --n-envs 4 --save fr3_twist_ppo
tensorboard --logdir fr3_linkerhand_robot/rl/tb_logs_twist
```

**评估**：`PYTHONPATH=. python fr3_linkerhand_robot/rl/eval_twist.py fr3_linkerhand_robot/fr3_twist_ppo.zip`

拧不动时：略增 `rotation_reward_scale`、调高接触 `friction`，或加 `--both-twist-directions` 试双向奖励再改回单向。**预定位策略 7 维与拧盖 23 维观测不同，不能**直接 `load` 接着训同一网络。
