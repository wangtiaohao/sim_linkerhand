#!/usr/bin/env python3
"""使用 Stable-Baselines3 PPO 训练 Fr3ReachBottle-v0（机械臂预定位）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 仓库根目录（sim_linkerhand），保证可 import fr3_linkerhand_robot
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

import fr3_linkerhand_robot.rl.envs.reach_bottle  # noqa: F401 — 触发 gym.register
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env


class _SuccessTBCallback(BaseCallback):
    """把近期 episode 结束时的 success 记入 TensorBoard（曲线名 rollout/success_rate）。"""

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
    """每步或每隔若干步刷新 MuJoCo passive viewer（仅 n_envs=1 时适用）。"""

    def __init__(self, every: int):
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
        description="PPO on Fr3ReachBottle-v0（默认适合长训/多核；物理在 CPU，策略在 GPU）"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=4_000_000,
        help="默认 4e6 步量级，适合过夜；可改小做试验",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=16,
        help="并行环境数（受 CPU 核数限制；GPU 只加速神经网络）",
    )
    parser.add_argument("--save", type=str, default="fr3_reach_ppo")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='PyTorch 设备：auto | cuda | cuda:0 | cpu（SB3 策略网络）',
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
        help="每次更新每条轨迹采集步数（SB3 PPO）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="GPU 较好时可增大 batch 以吃满显存",
    )
    parser.add_argument(
        "--target-z-offset",
        type=float,
        default=0.08,
        help="目标在瓶盖 cap 世界位置基础上沿世界 +Z 抬高（米），默认 0.08=8cm，俯视接近瓶口",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="弹出 MuJoCo 可视化窗口（会强制 n_envs=1，训练会明显变慢）",
    )
    parser.add_argument(
        "--render-every",
        type=int,
        default=1,
        help="配合 --render：每多少步环境步刷新一次画面（越大越快、越不流畅）",
    )
    parser.add_argument(
        "--arm-noise",
        type=float,
        default=0.03,
        help="reset 时臂关节位置噪声（弧度）；略小更易收敛，默认 0.03",
    )
    parser.add_argument(
        "--w-shaping",
        type=float,
        default=0.25,
        help="距离塑形 exp(-dist/sigma) 系数，帮助远处也有学习信号",
    )
    args = parser.parse_args()

    _tb_dir = Path(__file__).resolve().parent / "tb_logs"
    try:
        import tensorboard  # noqa: F401
        tensorboard_log = str(_tb_dir)
    except ImportError:
        tensorboard_log = None
        print(
            "[train_ppo] 未安装 tensorboard，已关闭 TensorBoard 日志；"
            "可执行: pip install tensorboard"
        )

    if args.render and args.n_envs != 1:
        print("[train_ppo] --render 已启用：将 n_envs 从 %d 改为 1（多并行环境无法共用一个窗口）" % args.n_envs)
        args.n_envs = 1

    def _make() -> gym.Env:
        return gym.make(
            "Fr3ReachBottle-v0",
            render_mode="human" if args.render else None,
            target_offset_world=(0.0, 0.0, args.target_z_offset),
            arm_qpos_noise_std=args.arm_noise,
            w_shaping=args.w_shaping,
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
    print("[train_ppo] 策略设备:", model.device, "| 并行环境数:", args.n_envs)

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="ppo_fr3_reach",
    )
    callbacks = [ckpt_cb, _SuccessTBCallback()]
    if args.render:
        callbacks.append(_RenderCallback(every=args.render_every))
    cb = CallbackList(callbacks)

    model.learn(total_timesteps=args.timesteps, callback=cb)
    model.save(args.save)
    print(f"Saved model to {args.save}.zip")
    env.close()


if __name__ == "__main__":
    main()
