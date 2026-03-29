#!/usr/bin/env python3
"""评估预训练 PPO：输出成功率、回报、以及 cap 世界坐标（与 scene.xml 一致）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

import fr3_linkerhand_robot.rl.envs.reach_bottle  # noqa: F401 — register
import gymnasium as gym
import mujoco
from fr3_linkerhand_robot.rl.envs.reach_bottle import ReachBottleEnv
from stable_baselines3 import PPO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", type=str, help="PPO 模型 .zip 路径，如 fr3_reach_ppo.zip")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-z-offset", type=float, default=0.08)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()

    env = gym.make(
        "Fr3ReachBottle-v0",
        render_mode="human" if args.render else None,
        target_offset_world=(0.0, 0.0, args.target_z_offset),
    )
    u = env.unwrapped
    assert isinstance(u, ReachBottleEnv)

    env.reset(seed=args.seed)
    mujoco.mj_forward(u.model, u.data)
    bid_cap = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_BODY, "cap")
    cap_world = u.data.xpos[bid_cap].copy()
    tp = u._target_pos()
    print("cap 刚体世界坐标 xpos（reset+forward 后）:")
    print(f"  cap xpos ≈ [{cap_world[0]:.4f}, {cap_world[1]:.4f}, {cap_world[2]:.4f}] m")
    print(
        "  说明：scene.xml 里写的是 bottle 的 pos；cap 是子体，"
        "世界坐标 = bottle + 子体偏移（不是单独一行 0.7 0 0.9）。"
    )
    print(f"  目标点 target_pos ≈ [{tp[0]:.4f}, {tp[1]:.4f}, {tp[2]:.4f}] m\n")

    model = PPO.load(args.model)

    successes = 0
    rewards_all = []
    dist_end = []
    ori_end = []
    min_dist_ep = []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        trunc = False
        ep_rew = 0.0
        info: dict = {}
        dmin = float("inf")
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, trunc, info = env.step(action)
            ep_rew += float(r)
            dmin = min(dmin, float(info.get("distance", 1e9)))
        successes += int(bool(info.get("success", False)))
        rewards_all.append(ep_rew)
        dist_end.append(float(info.get("distance", -1.0)))
        ori_end.append(float(info.get("ori_err", -1.0)))
        min_dist_ep.append(dmin)

    env.close()

    sd = u.success_dist
    so = u.success_ori_err
    dist_ok_only = sum(1 for d, o in zip(dist_end, ori_end) if d < sd and o >= so)
    pos_fail = sum(1 for d in dist_end if d >= sd)

    print(f"评估 {args.episodes} 回合（deterministic policy）:")
    print(f"  成功率: {successes}/{args.episodes} = {100.0 * successes / max(args.episodes, 1):.1f}%")
    print(f"  平均回报: {np.mean(rewards_all):.3f} ± {np.std(rewards_all):.3f}")
    print(f"  结束时平均距离: {np.mean(dist_end):.4f} m（全程最小距离平均: {np.mean(min_dist_ep):.4f} m）")
    print(f"  结束时平均朝向误差 ori_err: {np.mean(ori_end):.4f}（阈值 < {so}）")
    print(f"  判定阈值: success_dist={sd} m, success_ori_err={so}")
    print(
        "  失败分解（最后一帧）: "
        f"距离仍远 (>={sd} m): {pos_fail} 局; "
        f"距离已够但朝向未达标: {dist_ok_only} 局"
    )
    if successes == 0 and np.mean(dist_end) > 0.2:
        print(
            "\n  提示: 距离长期 >20cm 通常表示训练步数不足或探索太难。"
            "建议: --timesteps 至少 3e5～1e6; 或减小 arm_qpos_noise; 已加入距离塑形奖励请重新训练。"
        )


if __name__ == "__main__":
    main()
