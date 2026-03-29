#!/usr/bin/env python3
"""评估 Fr3TwistCap-v0 策略。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

import fr3_linkerhand_robot.rl.envs.twist_cap  # noqa: F401
import gymnasium as gym
from stable_baselines3 import PPO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", type=str)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()

    env = gym.make(
        "Fr3TwistCap-v0",
        render_mode="human" if args.render else None,
    )
    model = PPO.load(args.model)

    ok = 0
    rews = []
    accs = []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = trunc = False
        ep_r = 0.0
        info = {}
        while not (done or trunc):
            a, _ = model.predict(obs, deterministic=True)
            obs, r, done, trunc, info = env.step(a)
            ep_r += float(r)
        ok += int(bool(info.get("success")))
        rews.append(ep_r)
        accs.append(float(info.get("accum_twist", 0.0)))

    env.close()
    print(f"成功率 {ok}/{args.episodes} = {100*ok/max(args.episodes,1):.1f}%")
    print(f"平均回报 {np.mean(rews):.2f} ± {np.std(rews):.2f}")
    print(f"回合结束平均累计扭角 accum_twist ≈ {np.mean(accs):.3f} rad")


if __name__ == "__main__":
    main()
