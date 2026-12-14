"""Forward-only 2D navigation env: 180-degree front lidar, v in [0, v_max], omega in [-omega_max, omega_max]."""
import numpy as np
from lidar_nav_env import LidarNavEnv


class FwdLidarNavEnv(LidarNavEnv):
    def __init__(self, **kw):
        kw.setdefault("fov", np.pi)        # 180-deg forward
        super().__init__(**kw)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        v = (a[0] + 1.0) * 0.5 * self.v_max          # forward-only: [-1,1] -> [0, v_max]
        omega = a[1] * self.omega_max
        self.theta = (self.theta + omega * self.dt + np.pi) % (2 * np.pi) - np.pi
        self.pos = self.pos + v * np.array([np.cos(self.theta), np.sin(self.theta)]) * self.dt
        self.pos = np.clip(self.pos, 0.0, self.size)
        self.prev_a = a                               # store RAW policy action (obs consistency)
        self.t += 1
        gdist = np.linalg.norm(self.goal - self.pos)
        terminated = False
        reward = self.step_penalty
        if self.dense_progress:
            reward += 0.1 * (self._prev_gdist - gdist)
        self._prev_gdist = gdist
        info = {}
        if self._collided():
            reward = -1.0; terminated = True; info["event"] = "collision"
        elif gdist < self.goal_radius:
            reward = 1.0; terminated = True; info["event"] = "goal"; info["is_success"] = True
        truncated = self.t >= self.max_steps
        if terminated and "is_success" not in info:
            info["is_success"] = False
        if truncated and not terminated:
            info["is_success"] = False
        info["achieved_goal"] = self.pos.copy()
        info["desired_goal"] = self.goal.copy()
        return self._get_obs(), float(reward), terminated, truncated, info


if __name__ == "__main__":
    e = FwdLidarNavEnv(n_obstacles=8, seed=0)
    o, _ = e.reset()
    assert o.shape == (16,), o.shape
    # ray angles should span [-pi/2, pi/2]
    print(f"fov={e.ray_angles.min():.2f}..{e.ray_angles.max():.2f} rad "
          f"({np.degrees(e.ray_angles.min()):.0f}..{np.degrees(e.ray_angles.max()):.0f} deg), "
          f"{np.degrees(e.ray_angles[1]-e.ray_angles[0]):.1f} deg/ray")
    # forward-only check: a[0]=-1 -> v=0, a[0]=1 -> v=v_max
    for a0 in (-1.0, 0.0, 1.0):
        p0 = e.pos.copy(); e.theta = 0.0
        e.step([a0, 0.0]); print(f"a0={a0:+.0f} -> moved {np.linalg.norm(e.pos-p0):.3f} m (v_max*dt={e.v_max*e.dt})")
    print("FwdLidarNavEnv OK")
