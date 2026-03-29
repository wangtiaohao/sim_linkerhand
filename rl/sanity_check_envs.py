#!/usr/bin/env python3
"""
训前自检：确认 scene.xml 可读、奖励/观测为有限值、目标定义与瓶盖关节符合预期。

建议长训前执行：
  PYTHONPATH=<sim_linkerhand> python fr3_linkerhand_robot/rl/sanity_check_envs.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

import fr3_linkerhand_robot.rl.envs.reach_bottle  # noqa: F401
import fr3_linkerhand_robot.rl.envs.twist_cap  # noqa: F401
import gymnasium as gym
import mujoco
import torch


def _finite(x: np.ndarray | float) -> bool:
    a = np.asarray(x, dtype=np.float64)
    return bool(np.isfinite(a).all())


def check_reach(target_z: float = 0.08) -> None:
    print("=== Fr3ReachBottle-v0 ===")
    env = gym.make(
        "Fr3ReachBottle-v0",
        target_offset_world=(0.0, 0.0, target_z),
    )
    u = env.unwrapped
    obs, _ = env.reset(seed=0)
    assert _finite(obs), "Reach: obs 含 NaN/Inf"

    bid = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_BODY, "cap")
    cap = u.data.xpos[bid].copy()
    tp = u._target_pos()
    ee = u.data.xpos[u._body_ee].copy()
    dist0 = float(np.linalg.norm(ee - tp))
    print(f"  cap xpos (world): [{cap[0]:.4f}, {cap[1]:.4f}, {cap[2]:.4f}]")
    print(f"  target_pos:       [{tp[0]:.4f}, {tp[1]:.4f}, {tp[2]:.4f}]  (cap + (0,0,{target_z}))")
    print(f"  base_link 到目标距离(初始): {dist0:.4f} m")
    print(f"  success_dist={u.success_dist}, success_ori_err={u.success_ori_err}")

    r_sum = 0.0
    d_min = dist0
    for t in range(200):
        a = env.action_space.sample()
        obs, r, d, tr, info = env.step(a)
        assert _finite(obs) and _finite(r), "Reach: step 出现 NaN/Inf"
        d_min = min(d_min, float(info["distance"]))
        r_sum += float(r)
        if d or tr:
            break
    print(f"  随机策略 ~200 步: min distance={d_min:.4f} m, 累计 reward={r_sum:.2f}")
    env.close()
    print("  [OK] Reach 环境步进正常。\n")


def check_twist() -> None:
    print("=== Fr3TwistCap-v0 ===")
    env = gym.make("Fr3TwistCap-v0", twist_positive_only=False)
    u = env.unwrapped
    obs, _ = env.reset(seed=0)
    assert _finite(obs), "Twist: obs 含 NaN/Inf"

    cap0 = float(u.data.qpos[u._cap_qpos_adr])
    r_sum = 0.0
    cap_max_dev = 0.0
    for _ in range(300):
        a = env.action_space.sample()
        obs, r, d, tr, info = env.step(a)
        assert _finite(obs) and _finite(r), "Twist: step 出现 NaN/Inf"
        r_sum += float(r)
        cap_now = float(u.data.qpos[u._cap_qpos_adr])
        cap_max_dev = max(cap_max_dev, abs(cap_now - cap0))
    print(f"  cap_twist 随机动作下最大 |Δ角|(近似): {cap_max_dev:.6f} rad")
    print(f"  success_accum_angle 阈值: {u.success_accum_angle} rad (~{math.degrees(u.success_accum_angle):.1f}°)")
    print(f"  累计 reward (片段): {r_sum:.2f}")
    if cap_max_dev < 1e-8:
        print(
            "  [WARN] 随机探索几乎未转动瓶盖：可能摩擦过大/关节阻尼大，或需学出来的抓取后再扭；"
            "不阻止开训，但若长期 accum_twist≈0 请调 XML friction 或奖励。"
        )
    else:
        print("  [OK] 瓶盖关节在扰动下可动。")
    env.close()
    print("  [OK] Twist 环境与奖励数值正常。\n")


def main() -> None:
    print("设备: torch.cuda.is_available()=%s" % torch.cuda.is_available())
    if torch.cuda.is_available():
        print("  CUDA 设备: %s" % torch.cuda.get_device_name(0))
    print("说明: MuJoCo 并行主要在 CPU；GPU 用于 SB3 策略网络。\n")

    check_reach()
    check_twist()
    print("全部检查项跑完。若仅 WARN，请酌情调场景后仍可进行长训。")


if __name__ == "__main__":
    main()
