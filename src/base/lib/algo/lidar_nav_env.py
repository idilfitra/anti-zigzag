"""2D differential-drive robot navigation env with lidar (base class of FwdLidarNavEnv)."""
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except Exception:                      # allows import before gymnasium is installed
    _HAS_GYM = False
    class _Base: pass
    gym = type("gym", (), {"Env": _Base})


class LidarNavEnv(gym.Env if _HAS_GYM else object):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(self, n_obstacles=8, size=10.0, n_rays=30, n_sectors=10,
                 max_range=5.0, v_max=0.5, omega_max=1.0, dt=0.2, max_steps=200,
                 goal_radius=0.5, robot_radius=0.3, obs_radius=(0.4, 0.9),
                 step_penalty=0.0, dense_progress=False, min_spawn_dist=7.0,
                 fov=2 * np.pi, seed=None):
        assert n_rays % n_sectors == 0, "n_rays must be divisible by n_sectors"
        self.n_obstacles = n_obstacles
        self.size = size
        self.n_rays = n_rays
        self.n_sectors = n_sectors
        self.rays_per_sector = n_rays // n_sectors
        self.max_range = max_range
        self.v_max = v_max
        self.omega_max = omega_max
        self.dt = dt
        self.max_steps = max_steps
        self.goal_radius = goal_radius
        self.robot_radius = robot_radius
        self.obs_radius = obs_radius
        self.step_penalty = step_penalty
        self.dense_progress = dense_progress
        self.min_spawn_dist = min_spawn_dist        # min robot<->goal spawn distance (m)
        # ray angles relative to robot heading, spanning fov, centered at 0
        self.ray_angles = np.linspace(-fov / 2, fov / 2, n_rays, endpoint=(fov < 2 * np.pi - 1e-6))
        self._rng = np.random.default_rng(seed)

        obs_dim = n_sectors + 6
        if _HAS_GYM:
            self.observation_space = spaces.Box(-1.0, 1.0, (obs_dim,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.obs_dim = obs_dim

    # ---------------- core geometry ----------------
    def _raycast(self):
        ang = self.theta + self.ray_angles
        dirs = np.stack([np.cos(ang), np.sin(ang)], axis=-1)          # (R,2)
        p = self.pos
        t = np.full(self.n_rays, self.max_range, dtype=float)
        # obstacles (circles)
        if self.n_obstacles > 0:
            oc = self.obs_pos - p                                    # (K,2)
            proj = dirs @ oc.T                                       # (R,K)
            perp2 = (oc ** 2).sum(1)[None, :] - proj ** 2            # (R,K)
            disc = self.obs_r[None, :] ** 2 - perp2                  # (R,K)
            tt = proj - np.sqrt(np.maximum(disc, 0.0))
            tt = np.where((disc >= 0) & (proj > 0) & (tt > 0), tt, np.inf)
            t = np.minimum(t, tt.min(axis=1))
        # walls (box [0,size]^2)
        dx, dy = dirs[:, 0], dirs[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(dx > 0, (self.size - p[0]) / dx,
                          np.where(dx < 0, (0.0 - p[0]) / dx, np.inf))
            ty = np.where(dy > 0, (self.size - p[1]) / dy,
                          np.where(dy < 0, (0.0 - p[1]) / dy, np.inf))
        twall = np.minimum(np.where(tx > 0, tx, np.inf), np.where(ty > 0, ty, np.inf))
        t = np.minimum(t, twall)
        return np.clip(t, 0.0, self.max_range)

    def _sector_mins(self):
        ld = self._raycast().reshape(self.n_sectors, self.rays_per_sector).min(axis=1)
        return ld / self.max_range                                   # [0,1]

    def _collided(self):
        if self.n_obstacles > 0:
            d = np.linalg.norm(self.obs_pos - self.pos, axis=1) - self.obs_r
            if d.min() < self.robot_radius:
                return True
        m = self.robot_radius
        return (self.pos < m).any() or (self.pos > self.size - m).any()

    def _get_obs(self):
        gv = self.goal - self.pos                                    # world-frame goal vector
        bearing = (np.arctan2(gv[1], gv[0]) - self.theta + np.pi) % (2 * np.pi) - np.pi
        feats = np.array([
            self.prev_a[0], self.prev_a[1],          # v_{t-1} : prev linear & angular velocity | 2
            gv[0] / self.size, gv[1] / self.size,    # p_t     : relative goal position (world)  | 2
            self.theta / np.pi,                       # yaw     : robot heading theta_t           | 1
            bearing / np.pi,                          # alpha   : rotation / heading error to goal | 1
        ], dtype=float)
        return np.concatenate([self._sector_mins(), feats]).astype(np.float32)

    # ---------------- sampling helpers ----------------
    def _free(self, q, clearance):
        if (q < clearance).any() or (q > self.size - clearance).any():
            return False
        if self.n_obstacles > 0:
            if (np.linalg.norm(self.obs_pos - q, axis=1) - self.obs_r < clearance).any():
                return False
        return True

    # ---------------- gym API ----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        # place obstacles
        self.obs_r = rng.uniform(self.obs_radius[0], self.obs_radius[1], self.n_obstacles)
        self.obs_pos = rng.uniform(1.0, self.size - 1.0, (self.n_obstacles, 2))
        # start & goal in free space, sufficiently separated
        for _ in range(1000):
            start = rng.uniform(0.8, self.size - 0.8, 2)
            if self._free(start, self.robot_radius + 0.1):
                break
        best_goal, best_d = None, -1.0          # robust: free goal, as far as possible, >= min_spawn_dist
        for _ in range(2000):
            goal = rng.uniform(0.8, self.size - 0.8, 2)
            if not self._free(goal, self.goal_radius + 0.1):
                continue
            d = float(np.linalg.norm(goal - start))
            if d > best_d:
                best_d, best_goal = d, goal
            if d >= self.min_spawn_dist:
                break
        self.pos = start.astype(float)
        self.goal = (best_goal if best_goal is not None else goal).astype(float)
        self.theta = float(rng.uniform(-np.pi, np.pi))
        self.prev_a = np.zeros(2)
        self.t = 0
        self._prev_gdist = np.linalg.norm(self.goal - self.pos)
        return self._get_obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        v = a[0] * self.v_max
        omega = a[1] * self.omega_max
        self.theta = (self.theta + omega * self.dt + np.pi) % (2 * np.pi) - np.pi
        self.pos = self.pos + v * np.array([np.cos(self.theta), np.sin(self.theta)]) * self.dt
        self.pos = np.clip(self.pos, 0.0, self.size)
        self.prev_a = a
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
        # expose goals for HER relabeling (achieved = robot pos, desired = target)
        info["achieved_goal"] = self.pos.copy()
        info["desired_goal"] = self.goal.copy()
        return self._get_obs(), float(reward), terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal):
        """Goal-conditioned sparse reward used by HER relabeling: +1 if the achieved
        position reaches the (possibly relabeled) desired goal, else 0."""
        d = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        return (d < self.goal_radius).astype(np.float32) if np.ndim(d) else float(d < self.goal_radius)

    def relabel_obs(self, obs, achieved_pos, new_goal):
        """Recompute the goal-dependent obs dims (p_t at idx 12:14, alpha at idx 15)
        for a relabeled goal, keeping lidar/v_{t-1}/yaw unchanged. Used by PPO-HER."""
        obs = np.array(obs, dtype=np.float32, copy=True)
        theta = obs[14] * np.pi
        gv = np.asarray(new_goal) - np.asarray(achieved_pos)
        bearing = (np.arctan2(gv[1], gv[0]) - theta + np.pi) % (2 * np.pi) - np.pi
        obs[12] = gv[0] / self.size
        obs[13] = gv[1] / self.size
        obs[15] = bearing / np.pi
        return obs

    # ---------------- optional render ----------------
    def render(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_xlim(0, self.size); ax.set_ylim(0, self.size); ax.set_aspect("equal")
        for c, r in zip(self.obs_pos, self.obs_r):
            ax.add_patch(plt.Circle(c, r, color="0.4"))
        ax.add_patch(plt.Circle(self.goal, self.goal_radius, color="tab:green", alpha=0.6))
        ax.add_patch(plt.Circle(self.pos, self.robot_radius, color="tab:blue"))
        ax.plot([self.pos[0], self.pos[0] + np.cos(self.theta)],
                [self.pos[1], self.pos[1] + np.sin(self.theta)], "b-")
        return fig


if __name__ == "__main__":
    # sanity check (random policy) -- run AFTER gymnasium is installed
    env = LidarNavEnv(n_obstacles=8, seed=0)
    obs, _ = env.reset()
    assert obs.shape == (16,), obs.shape
    print("obs_dim =", obs.shape, "| action_dim =", env.action_space.shape if _HAS_GYM else (2,))
    print("first obs:", np.round(obs, 2))
    ep_ret, steps, succ = [], 0, 0
    for ep in range(20):
        obs, _ = env.reset(); done = False; R = 0
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample() if _HAS_GYM
                                                 else np.random.uniform(-1, 1, 2))
            R += r; steps += 1; done = term or trunc
        succ += int(info.get("is_success", False)); ep_ret.append(R)
    print(f"random policy: mean_return={np.mean(ep_ret):.2f}  success={succ}/20  (sanity: obs/step OK)")
