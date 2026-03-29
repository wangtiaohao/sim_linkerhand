"""Gymnasium 拧瓶盖任务：单手 FR3+Linkerhand，固定瓶身，奖励设计参考 twisting-lids (rotation + 指尖-盖距离 shaping)。"""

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
_BODY_CAP = "cap"

# 指尖 site（与 fr3_linkerhand.xml 一致）
_FINGER_SITES = (
    "site_thumb_distal",
    "site_index_distal",
    "site_middle_distal",
    "site_ring_distal",
    "site_pinky_distal",
)


def _scene_path() -> str:
    p = _SCENE_XML
    if not p.is_file():
        raise FileNotFoundError(f"scene.xml not found at {p}")
    return os.fspath(p)


class TwistCapEnv(gym.Env):
    """
    动作：23 维 [-1,1]，映射到全部 arm+hand position actuator。
    观测：臂+手 qpos(28)/π、cap 转角、cap 角速度、五指到 cap 原点距离(5)。

    奖励（参考 isaacgymenvs/tasks/rewarder/twist.py，缩放到 MuJoCo 单手）：
    - 瓶盖转角增量（clamp）× rotation_reward_scale；可选仅奖励「拧开」方向。
    - 指尖接近 cap：inverse-distance shaping × finger_distance_reward_scale。
    - 动作 L2 惩罚。
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        rotation_reward_scale: float = 120.0,
        finger_distance_reward_scale: float = 2.0,
        action_penalty_scale: float = 0.003,
        dtheta_clip: float = 0.06,
        success_accum_angle: float = 0.75,
        twist_positive_only: bool = True,
        arm_qpos_noise_std: float = 0.02,
        hand_qpos_noise_std: float = 0.03,
        n_substeps: int = 20,
        max_episode_steps: int = 700,
        xml_path: Optional[str] = None,
        cap_qpos_adr: int = 28,
        cap_dof_adr: int = 28,
    ):
        super().__init__()
        self.render_mode = render_mode
        self._xml_path = xml_path or _scene_path()
        self.model = mujoco.MjModel.from_xml_path(self._xml_path)
        self.data = mujoco.MjData(self.model)

        self.rotation_reward_scale = rotation_reward_scale
        self.finger_distance_reward_scale = finger_distance_reward_scale
        self.action_penalty_scale = action_penalty_scale
        self.dtheta_clip = dtheta_clip
        self.success_accum_angle = success_accum_angle
        self.twist_positive_only = twist_positive_only
        self.arm_qpos_noise_std = arm_qpos_noise_std
        self.hand_qpos_noise_std = hand_qpos_noise_std
        self.n_substeps = n_substeps
        self._max_episode_steps = max_episode_steps
        self._cap_qpos_adr = cap_qpos_adr
        self._cap_dof_adr = cap_dof_adr

        self._key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, _KEY_NAME)
        if self._key_id < 0:
            raise RuntimeError(f"Keyframe '{_KEY_NAME}' not found")

        self._body_cap = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, _BODY_CAP)
        if self._body_cap < 0:
            raise RuntimeError(f"Body '{_BODY_CAP}' not found")

        self._site_ids: list[int] = []
        for s in _FINGER_SITES:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s)
            if sid < 0:
                raise RuntimeError(f"Site '{s}' not found")
            self._site_ids.append(sid)

        self._nu = self.model.nu
        self._nq_arm_hand = 28
        self._hand_ctrl = np.array(self.model.key_ctrl[self._key_id, 7 : self._nu].copy())

        low = np.full(self._nu, -1.0, dtype=np.float32)
        high = np.full(self._nu, 1.0, dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, shape=(self._nu,), dtype=np.float32)

        obs_dim = 28 + 1 + 1 + 5  # q arm+hand, cap pos, cap vel, 5 dists
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._step_count = 0
        self._last_cap_angle = 0.0
        self._accum_twist = 0.0
        self._viewer = None
        self._renderer: Any = None

    def _finger_cap_shaping(self) -> float:
        """twisting-lids: 0.1/(2*dist+0.03) 形式的反距离奖励，按指累加。"""
        cap = self.data.xpos[self._body_cap]
        total = 0.0
        cap_max = 0.1 / (0.01 * 2 + 0.03)
        for sid in self._site_ids:
            p = self.data.site_xpos[sid]
            dist = float(np.linalg.norm(p - cap))
            r = 0.1 / (dist * 2.0 + 0.03)
            r = float(np.clip(r, 0.0, cap_max))
            total += r
        return total

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[: self._nq_arm_hand].astype(np.float64) / np.pi
        cap_a = self.data.qpos[self._cap_qpos_adr]
        cap_w = self.data.qvel[self._cap_dof_adr]
        cap_a_n = np.array([cap_a / (2 * np.pi)], dtype=np.float64)
        cap_w_n = np.array([np.clip(cap_w, -4.0, 4.0) / 4.0], dtype=np.float64)
        cap = self.data.xpos[self._body_cap]
        dists = []
        for sid in self._site_ids:
            d = float(np.linalg.norm(self.data.site_xpos[sid] - cap))
            dists.append(d / 0.35)
        return np.concatenate([q, cap_a_n, cap_w_n, np.array(dists, dtype=np.float64)]).astype(
            np.float32
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._key_id)

        if self.np_random is not None:
            self.data.qpos[:7] += self.np_random.normal(0.0, self.arm_qpos_noise_std, size=7)
            self.data.qpos[7:28] += self.np_random.normal(
                0.0, self.hand_qpos_noise_std, size=21
            )
            self.data.qpos[7:28] = np.clip(self.data.qpos[7:28], -2.0, 3.0)
            self.data.ctrl[:7] = self.data.qpos[:7].copy()
            for i in range(7, self._nu):
                j = i - 7
                hj = float(self._hand_ctrl[j])
                self.data.ctrl[i] = np.clip(
                    hj + self.np_random.normal(0, self.hand_qpos_noise_std * 0.5),
                    self.model.actuator_ctrlrange[i, 0],
                    self.model.actuator_ctrlrange[i, 1],
                )
        else:
            self.data.ctrl[: self._nu] = self.model.key_ctrl[self._key_id].copy()

        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._last_cap_angle = float(self.data.qpos[self._cap_qpos_adr])
        self._accum_twist = 0.0

        obs = self._get_obs()
        return obs, {}

    def step(self, action: np.ndarray):
        action = np.clip(action.astype(np.float64), -1.0, 1.0)
        cr = self.model.actuator_ctrlrange
        for i in range(self._nu):
            lo, hi = cr[i]
            u = 0.5 * (lo + hi) + 0.5 * (hi - lo) * action[i]
            self.data.ctrl[i] = u

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        cap_now = float(self.data.qpos[self._cap_qpos_adr])
        dtheta = cap_now - self._last_cap_angle
        self._last_cap_angle = cap_now
        dtheta = float(np.clip(dtheta, -self.dtheta_clip, self.dtheta_clip))
        if self.twist_positive_only:
            dtheta_eff = max(0.0, dtheta)
        else:
            dtheta_eff = abs(dtheta)
        r_rot = self.rotation_reward_scale * dtheta_eff
        self._accum_twist += dtheta_eff

        r_finger = self.finger_distance_reward_scale * self._finger_cap_shaping()
        r_act = -self.action_penalty_scale * float(np.sum(action**2))

        reward = float(r_rot + r_finger + r_act)

        success = self._accum_twist >= self.success_accum_angle
        terminated = success
        truncated = self._step_count >= self._max_episode_steps

        obs = self._get_obs()
        info = {
            "accum_twist": self._accum_twist,
            "dtheta": dtheta,
            "success": success,
        }
        return obs, reward, terminated, truncated, info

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


def register_twist_cap_env() -> None:
    try:
        gym.register(
            id="Fr3TwistCap-v0",
            entry_point="fr3_linkerhand_robot.rl.envs.twist_cap:TwistCapEnv",
            max_episode_steps=700,
        )
    except Exception as e:
        if "already registered" not in str(e).lower():
            raise


register_twist_cap_env()
