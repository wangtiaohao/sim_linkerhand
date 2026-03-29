#!/usr/bin/env python3
"""PPO 训练拧瓶盖 Fr3TwistCap-v0（参考 twisting-lids 奖励：转角 + 指尖-盖距离 + 动作惩罚）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

import fr3_linkerhand_robot.rl.envs.twist_cap  # noqa: F401 — register Fr3TwistCap-v0
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env


class _SuccessTBCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self._buf: list[float] = []

    def _on_step(self) -> bool:
        loc = self.locals or {}
        infos = loc.get("infos")
        dones = loc.get("dones")
        if infos is None or dones is None:
            return True
        dones = np.asarray(dones).reshape(-1)
        for i, info in enumerate(infos):
            if i >= len(dones) or not dones[i]:
                continue
            if isinstance(info, dict) and "success" in info:
                self._buf.append(float(info["success"]))
        if len(self._buf) > 500:
            self._buf = self._buf[-500:]
        if self.logger is not None and self._buf and self.n_calls % 2048 == 0:
            self.logger.record("rollout/success_rate", float(np.mean(self._buf[-128:])))
        return True


class _RenderCallback(BaseCallback):
    def __init__(self, every: int) -> None:
        super().__init__()
        self.every = max(1, every)
        self._step = 0

    def _on_step(self) -> bool:
        self._step += 1
        if self._step % self.every != 0:
            return True
        try:
            self.training_env.render()
        except Exception:
            pass
        return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PPO Fr3TwistCap-v0（默认长训 + 多并行；MuJoCo 在 CPU）"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=5_000_000,
        help="默认 5e6 适合过夜长训",
    )
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--save", type=str, default="fr3_twist_ppo")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto | cuda | cpu，用于 SB3 策略网络",
    )
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-every", type=int, default=2)
    parser.add_argument(
        "--success-angle",
        type=float,
        default=0.75,
        help="累计正扭角达到该值(rad) 视为成功，约 43°",
    )
    parser.add_argument(
        "--both-twist-directions",
        action="store_true",
        help="对 |Δθ| 给奖励；默认只对正方向（一种拧开向）",
    )
    args = parser.parse_args()

    _tb_dir = Path(__file__).resolve().parent / "tb_logs_twist"
    try:
        import tensorboard  # noqa: F401

        tensorboard_log = str(_tb_dir)
    except ImportError:
        tensorboard_log = None
        print("[train_twist_ppo] 未安装 tensorboard；pip install tensorboard")

    if args.render and args.n_envs != 1:
        print("[train_twist_ppo] --render → n_envs=1")
        args.n_envs = 1

    def _make() -> gym.Env:
        return gym.make(
            "Fr3TwistCap-v0",
            render_mode="human" if args.render else None,
            success_accum_angle=args.success_angle,
            twist_positive_only=not args.both_twist_directions,
        )

    env = make_vec_env(_make, n_envs=args.n_envs)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=args.learning_rate,
        tensorboard_log=tensorboard_log,
        device=args.device,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
    )
    print("[train_twist_ppo] 策略设备:", model.device, "| n_envs:", args.n_envs)

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints_twist"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    callbacks: list[BaseCallback] = [
        CheckpointCallback(
            save_freq=max(50_000 // args.n_envs, 1),
            save_path=str(ckpt_dir),
            name_prefix="ppo_fr3_twist",
        ),
        _SuccessTBCallback(),
    ]
    if args.render:
        callbacks.append(_RenderCallback(every=args.render_every))

    model.learn(total_timesteps=args.timesteps, callback=CallbackList(callbacks))
    model.save(args.save)
    print(f"Saved {args.save}.zip")
    env.close()


if __name__ == "__main__":
    main()
