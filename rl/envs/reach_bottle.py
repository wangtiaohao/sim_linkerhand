"""Gymnasium 环境：机械臂 7 维控制，手部固定 home，目标为瓶口上方 + 朝向约束。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

_SCENE_XML = Path(__file__).resolve().parent.parent.parent / "scene.xml"
_KEY_NAME = "home"
# 用手掌根部刚体（与法兰平移一致），比 flange site 更符合「手掌盖在瓶子上方」
_BODY_EE = "base_link"
_BODY_CAP = "cap"


def _scene_path() -> str:
    p = _SCENE_XML
    if not p.is_file():
        raise FileNotFoundError(f"scene.xml not found at {p}")
    return os.fspath(p)


class ReachBottleEnv(gym.Env):
    """
    动作：7 维，[-1,1] 线性映射到 7 个臂关节 position actuator 目标。
    手部 ctrl 固定为 keyframe home 中的后 16 维。
    观测：7 维臂关节角（缩放）+ 手掌相对目标位置(3) + 朝向误差标量(1)。

    目标位置：瓶盖刚体 ``cap`` 的世界坐标 + ``target_offset_world``。
    默认 ``(0,0,0.08)`` 表示在**世界系 +Z** 方向比瓶盖参考点高 **8 cm**（俯视接近瓶口）。
    末端位姿：刚体 ``base_link``（手掌根部）的 ``xpos`` / ``xmat``。

    ``w_shaping`` / ``shaping_sigma``：额外稠密奖励 ``w_shaping*exp(-dist/sigma)``，远处也有梯度信号，便于 PPO 探索（旧策略若未用此项，需重新训练才有意义）。
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        target_offset_world: tuple[float, float, float] = (0.0, 0.0, 0.08),
        desired_axis_world: tuple[float, float, float] = (0.0, 0.0, -1.0),
        ee_axis_local: tuple[float, float, float] = (0.0, 0.0, -1.0),
        w_pos: float = 1.0,
        w_ori: float = 0.5,
        w_vel: float = 0.01,
        w_shaping: float = 0.25,
        shaping_sigma: float = 0.35,
        success_dist: float = 0.03,
        success_ori_err: float = 0.08,
        arm_qpos_noise_std: float = 0.05,
        n_substeps: int = 20,
        max_episode_steps: int = 500,
        xml_path: Optional[str] = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self._xml_path = xml_path or _scene_path()
        self.model = mujoco.MjModel.from_xml_path(self._xml_path)
        self.data = mujoco.MjData(self.model)

        self._target_offset_world = np.array(target_offset_world, dtype=np.float64)
        self._d_des = np.array(desired_axis_world, dtype=np.float64)
        self._d_des /= np.linalg.norm(self._d_des) + 1e-12
        self._ee_axis_local = np.array(ee_axis_local, dtype=np.float64)
        self._ee_axis_local /= np.linalg.norm(self._ee_axis_local) + 1e-12

        self.w_pos = w_pos
        self.w_ori = w_ori
        self.w_vel = w_vel
        self.w_shaping = w_shaping
        self.shaping_sigma = max(shaping_sigma, 1e-6)
        self.success_dist = success_dist
        self.success_ori_err = success_ori_err
        self.arm_qpos_noise_std = arm_qpos_noise_std
        self.n_substeps = n_substeps
        self._max_episode_steps = max_episode_steps

        self._key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, _KEY_NAME)
        if self._key_id < 0:
            raise RuntimeError(f"Keyframe '{_KEY_NAME}' not found in model")

        self._body_ee = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, _BODY_EE)
        if self._body_ee < 0:
            raise RuntimeError(f"Body '{_BODY_EE}' not found")

        self._body_cap = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, _BODY_CAP)
        if self._body_cap < 0:
            raise RuntimeError(f"Body '{_BODY_CAP}' not found")

        self._nu_arm = 7
        self._nu = self.model.nu
        self._hand_ctrl = np.array(self.model.key_ctrl[self._key_id, 7 : self._nu].copy())

        low = np.full(7, -1.0, dtype=np.float32)
        high = np.full(7, 1.0, dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, shape=(7,), dtype=np.float32)

        obs_dim = 7 + 3 + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._step_count = 0
        self._viewer = None
        self._renderer: Any = None

    def _target_pos(self) -> np.ndarray:
        cap = self.data.xpos[self._body_cap].copy()
        return cap + self._target_offset_world

    def _ee_orientation_error(self) -> float:
        """1 - cos(angle) 等价于 1 - dot(d_curr, d_des)（单位向量）。"""
        R = self.data.xmat[self._body_ee].reshape(3, 3)
        d_curr = R @ self._ee_axis_local
        d_curr /= np.linalg.norm(d_curr) + 1e-12
        c = float(np.clip(np.dot(d_curr, self._d_des), -1.0, 1.0))
        return 1.0 - c

    def _get_obs(self) -> np.ndarray:
        q_arm = self.data.qpos[:7].astype(np.float64)
        ee = self.data.xpos[self._body_ee].copy()
        target = self._target_pos()
        rel = (ee - target) / 0.5
        ori_err = np.array([self._ee_orientation_error()], dtype=np.float64)
        q_scaled = (q_arm / np.pi).astype(np.float64)
        return np.concatenate([q_scaled, rel, ori_err]).astype(np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._key_id)

        if self.arm_qpos_noise_std > 0.0 and self.np_random is not None:
            noise = self.np_random.normal(0.0, self.arm_qpos_noise_std, size=7)
            self.data.qpos[:7] += noise
            self.data.ctrl[:7] = self.data.qpos[:7].copy()
        else:
            self.data.ctrl[:7] = self.data.qpos[:7].copy()

        self.data.ctrl[7 : self._nu] = self._hand_ctrl
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        obs = self._get_obs()
        info: dict[str, Any] = {}
        return obs, info

    def step(self, action: np.ndarray):
        action = np.clip(action.astype(np.float64), -1.0, 1.0)
        cr = self.model.actuator_ctrlrange
        for i in range(self._nu_arm):
            lo, hi = cr[i]
            u = 0.5 * (lo + hi) + 0.5 * (hi - lo) * action[i]
            self.data.ctrl[i] = u
        self.data.ctrl[7 : self._nu] = self._hand_ctrl

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        ee = self.data.xpos[self._body_ee]
        target = self._target_pos()
        dist = float(np.linalg.norm(ee - target))
        ori_err = self._ee_orientation_error()
        qvel_arm = self.data.qvel[:7]

        reward = (
            -self.w_pos * (dist**2)
            -self.w_ori * ori_err
            -self.w_vel * float(np.sum(qvel_arm**2))
            + self.w_shaping * float(np.exp(-dist / self.shaping_sigma))
        )

        success = dist < self.success_dist and ori_err < self.success_ori_err
        terminated = success
        truncated = self._step_count >= self._max_episode_steps

        obs = self._get_obs()
        info = {
            "distance": dist,
            "ori_err": ori_err,
            "success": success,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        if self.render_mode == "human":
            try:
                import mujoco.viewer as mjv
            except ImportError:
                return None
            if self._viewer is None:
                self._viewer = mjv.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._viewer = None


def register_env() -> None:
    gym.register(
        id="Fr3ReachBottle-v0",
        entry_point="fr3_linkerhand_robot.rl.envs.reach_bottle:ReachBottleEnv",
        max_episode_steps=500,
    )


register_env()
