"""GridNavEnv: FwdLidarNavEnv on a fixed grid map (BARN format)."""
from __future__ import annotations

import paths  # noqa: F401

import numpy as np

from nav_env_fwd import FwdLidarNavEnv
from core.grid_map import GridMap

try:
    from scipy.ndimage import distance_transform_edt
    _HAVE_SCIPY = True
except Exception:                       # pragma: no cover
    _HAVE_SCIPY = False


class GridNavEnv(FwdLidarNavEnv):
    def __init__(self, grid_map: GridMap, min_spawn_dist: float = 7.0, seed=None, **kw):
        # n_obstacles=0: the parent's circle machinery is unused (we override raycast/collision)
        kw.setdefault("max_range", 5.0)
        super().__init__(n_obstacles=0, size=grid_map.size, min_spawn_dist=min_spawn_dist,
                         seed=seed, **kw)
        self.grid = np.asarray(grid_map.grid, bool)
        self.G = self.grid.shape[0]
        self.cs = self.size / self.G
        # raw clearance field [m] for spawn validity (distance to nearest obstacle cell)
        if self.grid.any() and _HAVE_SCIPY:
            self.clr_raw = distance_transform_edt(~self.grid) * self.cs
        else:
            self.clr_raw = np.full((self.G, self.G), self.size, float)
        # circle arrays kept empty so any inherited reference is harmless
        self.obs_pos = np.empty((0, 2))
        self.obs_r = np.empty((0,))
        self._march_step = self.cs * 0.25

    # ---------------- grid geometry overrides ----------------
    def _raycast(self):
        """Vectorised grid raycast: distance to first obstacle cell or wall per ray."""
        ang = self.theta + self.ray_angles                     # (R,)
        ca, sa = np.cos(ang), np.sin(ang)
        ts = np.arange(self._march_step, self.max_range + self._march_step, self._march_step)  # (T,)
        px = self.pos[0] + np.outer(ca, ts)                    # (R, T)
        py = self.pos[1] + np.outer(sa, ts)
        outside = (px < 0) | (px > self.size) | (py < 0) | (py > self.size)
        ix = np.clip((px / self.cs).astype(int), 0, self.G - 1)
        iy = np.clip((py / self.cs).astype(int), 0, self.G - 1)
        hit = outside | self.grid[ix, iy]                      # (R, T)
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)                             # 0 when no hit -> handled by any_hit
        dist = np.where(any_hit, ts[first], self.max_range)
        return np.clip(dist, 0.0, self.max_range)

    def _collided(self):
        x, y = self.pos
        m = self.robot_radius
        if x < m or x > self.size - m or y < m or y > self.size - m:
            return True
        ci, cj = int(x / self.cs), int(y / self.cs)
        rc = int(np.ceil(self.robot_radius / self.cs)) + 1
        r2 = self.robot_radius ** 2
        for di in range(-rc, rc + 1):
            for dj in range(-rc, rc + 1):
                i, j = ci + di, cj + dj
                if 0 <= i < self.G and 0 <= j < self.G and self.grid[i, j]:
                    bx = min(max(x, i * self.cs), (i + 1) * self.cs)
                    by = min(max(y, j * self.cs), (j + 1) * self.cs)
                    if (x - bx) ** 2 + (y - by) ** 2 < r2:
                        return True
        return False

    # ---------------- free-space spawn ----------------
    def _free(self, q, clearance):
        """True iff q is >= `clearance` from walls AND not inside / too close to an obstacle cell."""
        if (q < clearance).any() or (q > self.size - clearance).any():
            return False
        ci, cj = int(q[0] / self.cs), int(q[1] / self.cs)
        if not (0 <= ci < self.G and 0 <= cj < self.G):
            return False
        if self.grid[ci, cj]:
            return False
        return self.clr_raw[ci, cj] >= clearance

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        # random free start.  NOTE: `_free` is a COARSE cell-based clearance test (clr_raw EDT);
        # a free cell adjacent to an obstacle can pass it yet still place the robot's disc in
        # collision with the obstacle box.  So we additionally reject any candidate that fails the
        # FINE continuous collision test `_collided` -> the robot never spawns already-colliding.
        start = None
        for _ in range(3000):
            q = rng.uniform(self.robot_radius, self.size - self.robot_radius, 2)
            if self._free(q, self.robot_radius + 0.05):
                self.pos = q                      # set so the fine collision test can evaluate
                if not self._collided():
                    start = q
                    break
        if start is None:                                   # degenerate map: fall back to grid center-ish
            start = np.array([self.size * 0.5, self.size * 0.5])
        # random free goal, as far as possible, >= min_spawn_dist
        best_goal, best_d = None, -1.0
        for _ in range(5000):
            q = rng.uniform(self.goal_radius, self.size - self.goal_radius, 2)
            if not self._free(q, self.goal_radius + 0.05):
                continue
            d = float(np.linalg.norm(q - start))
            if d > best_d:
                best_d, best_goal = d, q
            if d >= self.min_spawn_dist:
                break
        self.pos = start.astype(float)
        self.goal = (best_goal if best_goal is not None else start + np.array([1.0, 0.0])).astype(float)
        self.theta = float(rng.uniform(-np.pi, np.pi))
        self.prev_a = np.zeros(2)
        self.t = 0
        self._prev_gdist = float(np.linalg.norm(self.goal - self.pos))
        return self._get_obs(), {}

    def reset_fixed(self, start, goal, theta: float = 0.0):
        """Reset at an EXACT start/goal (no sampling)."""
        self.pos = np.asarray(start, float).reshape(2).copy()
        self.goal = np.asarray(goal, float).reshape(2).copy()
        self.theta = float(theta)
        self.prev_a = np.zeros(2)
        self.t = 0
        self._prev_gdist = float(np.linalg.norm(self.goal - self.pos))
        return self._get_obs()


if __name__ == "__main__":
    import paths  # noqa: F401
    from core.grid_map import generate_cellular
    gm = GridMap(generate_cellular(20, np.random.default_rng(1)), size=10.0)
    env = GridNavEnv(gm, min_spawn_dist=7.0, seed=0)
    o, _ = env.reset()
    assert o.shape == (16,), o.shape
    # spawn must be free (not inside obstacle) and start<->goal >= min_spawn_dist (best effort)
    ci, cj = int(env.pos[0] / env.cs), int(env.pos[1] / env.cs)
    assert not env.grid[ci, cj], "start inside obstacle!"
    print(f"obs {o.shape}, start->goal {np.linalg.norm(env.goal-env.pos):.2f}m, "
          f"lidar fov {np.degrees(env.ray_angles.min()):.0f}..{np.degrees(env.ray_angles.max()):.0f}deg")
    # run a few random steps, ensure forward-only (no reverse)
    succ = coll = 0
    for ep in range(20):
        env.reset(); done = False
        while not done:
            o, r, term, trunc, info = env.step(env.action_space.sample())
            done = term or trunc
        succ += int(info.get("is_success", False)); coll += int(info.get("event") == "collision")
    print(f"20 random eps: success={succ} collision={coll}  (forward-only, 180deg grid lidar)")
    print("GridNavEnv OK")
