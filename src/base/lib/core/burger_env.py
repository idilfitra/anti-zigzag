"""BurgerGridNavEnv: 2D TurtleBot3 Burger env at 5 Hz in a k-scaled world; action mapping follows OpenCR firmware."""
from __future__ import annotations

import paths  # noqa: F401

import json
import math
import os

import numpy as np

from core.grid_env import GridNavEnv
from core.grid_map import GridMap

K_BURGER = 0.4123644558451231              # tb3_specs.k_factor() (float repr)
WHEEL_R = 0.033                             # FIRMWARE wheel_radius
SEP = 0.160                                # FIRMWARE wheel_separation
MODEL_MOTOR_RPM = 61
TURNING_RADIUS = 0.080
LIMIT_X_MAX_VELOCITY = 337
VELOCITY_CONSTANT_VALUE = 1263.632956882
UNIT_DXL_RADS = 0.229 * (2.0 * math.pi / 60.0)                       # 0.229 rpm -> rad/s
V_MAX_FW = WHEEL_R * 2 * math.pi * MODEL_MOTOR_RPM / 60.0             # limit_firmware()["v_limit"]
W_MAX_FW = V_MAX_FW / TURNING_RADIUS                                 # limit_firmware()["w_max"]

DT_5HZ = 0.2
MAX_STEPS_5HZ = 200
V_MAX_5HZ = 0.21
OMEGA_MAX_5HZ = 1.0
MAX_SUBSTEP = 0.01

DEFAULT_PARAM_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "env",
                                  "parameter_burger_5hz.json")


def firmware_wheel_command(v_cmd: float, w_cmd: float):
    v = min(max(v_cmd, -V_MAX_FW), V_MAX_FW)
    w = min(max(w_cmd, -W_MAX_FW), W_MAX_FW)
    lim = LIMIT_X_MAX_VELOCITY; c = VELOCITY_CONSTANT_VALUE
    out = []
    for vr in (v - w * SEP / 2, v + w * SEP / 2):
        u = min(max(vr * c, -lim), lim)
        out.append(float(int(u)) * UNIT_DXL_RADS)            # (int32_t): truncate toward zero
    return out[0], out[1]


def load_params(param=None) -> dict:
    """param: None (default file), JSON path, or dict of tau_left_s, tau_right_s, w_lim_left_rads, w_lim_right_rads."""
    if param is None:
        param = DEFAULT_PARAM_FILE
    if isinstance(param, str):
        with open(param, encoding="utf-8") as f:
            d = json.load(f)
        p = d["parameter"] if "parameter" in d else d
    else:
        p = dict(param)
    out = {}
    for key in ("tau_left_s", "tau_right_s", "w_lim_left_rads", "w_lim_right_rads"):
        x = float(p[key])
        if not (x > 0 and math.isfinite(x)):
            raise ValueError("invalid parameter %s: %r" % (key, x))
        out[key] = x
    return out


class BurgerGridNavEnv(GridNavEnv):
    """k-scaled GridNavEnv with 5 Hz Burger motion. Constructor signature = GridNavEnv
    (grid_map & min_spawn_dist & kwargs in UNSCALED 2D units, as in core.trainer) + Burger options.
    The v_max / omega_max kwargs of the 2D config are IGNORED (recorded in self.kw_2d_ignored); v_limit 0.21 and
    omega_max_burger 1.0 are used instead. dt and max_steps come from the arguments (defaults 0.2 s and 200 steps)."""

    def __init__(self, grid_map: GridMap, min_spawn_dist: float = 7.0, seed=None, k: float = K_BURGER,
                 param=None, dt: float = DT_5HZ, max_steps: int = MAX_STEPS_5HZ, v_limit: float = V_MAX_5HZ,
                 omega_max_burger: float = OMEGA_MAX_5HZ, max_substep: float = MAX_SUBSTEP, **kw):
        kw2d = dict(kw)
        kw2d.setdefault("max_range", 5.0)
        # spawn: ORIGINAL unscaled 2D GridNavEnv (same as Tb3NavEnv.sim)
        self._spawn = GridNavEnv(grid_map, min_spawn_dist=min_spawn_dist, seed=seed, **kw2d)
        self.k = float(k)
        kws = dict(kw2d)
        self.kw_2d_ignored = {nm: kws.pop(nm) for nm in ("dt", "v_max", "omega_max", "max_steps") if nm in kws}
        for nm, default_val in (("robot_radius", 0.3), ("goal_radius", 0.5), ("max_range", 5.0)):
            kws[nm] = kws.get(nm, default_val) * self.k
        gk = GridMap(np.asarray(grid_map.grid, bool).copy(), size=grid_map.size * self.k, name=grid_map.name)
        super().__init__(gk, min_spawn_dist=min_spawn_dist * self.k, seed=seed, dt=float(dt), v_max=float(v_limit),
                         omega_max=float(omega_max_burger), max_steps=int(max_steps), **kws)
        self.param = load_params(param)
        self.n_sub = int(math.ceil(self.dt / float(max_substep) - 1e-9))
        self.h_sub = self.dt / self.n_sub
        h = self.h_sub
        self._e = []; self._g = []
        for key in ("tau_left_s", "tau_right_s"):
            tau = self.param[key]
            e = math.exp(-h / tau)
            self._e.append(e)
            self._g.append(tau / h * (1.0 - e))     # mean of (w - target)/(w0 - target) over one substep
        self._wlim = (self.param["w_lim_left_rads"], self.param["w_lim_right_rads"])
        self.wheel_w = [0.0, 0.0]

    # ---------------- spawn / reset ----------------
    def reset(self, *, seed=None, options=None):
        self._spawn.reset(seed=seed)                         # ORIGINAL 2D spawn (identical RNG/logic)
        k = self.k
        self.pos = np.asarray(self._spawn.pos, float) * k
        self.goal = np.asarray(self._spawn.goal, float) * k
        self.theta = float(self._spawn.theta)
        self.prev_a = np.zeros(2)
        self.t = 0
        self._prev_gdist = float(np.linalg.norm(self.goal - self.pos))
        self.wheel_w = [0.0, 0.0]
        return self._get_obs(), {}

    def reset_fixed(self, start, goal, theta: float = 0.0):
        """Reset at an exact physical pose (scaled world); wheel speeds set to zero."""
        self.wheel_w = [0.0, 0.0]
        return super().reset_fixed(start, goal, theta)

    # ---------------- wheel model + unicycle ----------------
    def effective_target(self, wl_t: float, wr_t: float):
        a, b = self._wlim
        return (math.copysign(min(abs(wl_t), a), wl_t), math.copysign(min(abs(wr_t), b), wr_t))

    def move(self, wl_t: float, wr_t: float):
        tl, tr = self.effective_target(wl_t, wr_t)
        el, er = self._e; gl, gr = self._g
        h = self.h_sub
        wl, wr = self.wheel_w
        x, y = float(self.pos[0]), float(self.pos[1])
        th = float(self.theta)
        for _ in range(self.n_sub):
            wl_avg = tl + (wl - tl) * gl
            wr_avg = tr + (wr - tr) * gr
            wl = tl + (wl - tl) * el
            wr = tr + (wr - tr) * er
            v = WHEEL_R * (wl_avg + wr_avg) / 2.0
            om = WHEEL_R * (wr_avg - wl_avg) / SEP
            dth = om * h
            if abs(dth) > 1e-9:
                x += v / om * (math.sin(th + dth) - math.sin(th))
                y -= v / om * (math.cos(th + dth) - math.cos(th))
            else:
                x += v * h * math.cos(th + 0.5 * dth)
                y += v * h * math.sin(th + 0.5 * dth)
            th += dth
        self.wheel_w = [wl, wr]
        self.pos = np.array([x, y], float)
        self.theta = float((th + np.pi) % (2 * np.pi) - np.pi)

    def continuous_response(self, wl_t: float, wr_t: float, t: np.ndarray, w0=(0.0, 0.0)):
        """Wheel and robot speeds of the 2D model at time t (s) after a constant command from wheel speeds w0."""
        tl, tr = self.effective_target(wl_t, wr_t)
        t = np.asarray(t, float)
        wl = tl + (w0[0] - tl) * np.exp(-t / self.param["tau_left_s"])
        wr = tr + (w0[1] - tr) * np.exp(-t / self.param["tau_right_s"])
        return wl, wr, WHEEL_R * (wl + wr) / 2.0, WHEEL_R * (wr - wl) / SEP

    # ---------------- gym step ----------------
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        v = (a[0] + 1.0) * 0.5 * self.v_max          # forward only: [-1,1] -> [0, v_max]
        omega = a[1] * self.omega_max
        wl_t, wr_t = firmware_wheel_command(v, omega)
        self.move(wl_t, wr_t)
        self.prev_a = a                               # RAW policy action (obs consistency)
        self.t += 1
        gdist = np.linalg.norm(self.goal - self.pos)
        terminated = False
        reward = self.step_penalty
        if self.dense_progress:
            reward += 0.1 * (self._prev_gdist - gdist) / self.k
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
        info["wheel_target"] = (wl_t, wr_t)
        info["wheel_achieved"] = (self.wheel_w[0], self.wheel_w[1])
        return self._get_obs(), float(reward), terminated, truncated, info


def create_env_burger(map_name: str = "hard79", seed=None, reward: str = "sparse", param=None, **opts):
    """Convenience factory: map from lib/env/<map_name>.json and 2D kwargs from config.EnvConfig (min_spawn 7.0)."""
    from config import AppConfig
    a = AppConfig()
    kw = a.env.env_kwargs()
    kw["dense_progress"] = (reward == "dense")
    kw["step_penalty"] = -0.010 if reward == "dense" else 0.0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gm = GridMap.load(os.path.join(root, "env", map_name + ".json"))
    return BurgerGridNavEnv(gm, min_spawn_dist=7.0, seed=seed, param=param, **kw, **opts)
