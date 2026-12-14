# -*- coding: utf-8 -*-
"""Tb3NavEnv: MuJoCo navigation env with the same observation/action contract as the 2D env. 1 ms physics, 5 Hz policy
('5hz' preset from backend_lf; class default '10hz'); wheel motors and action mapping follow the OpenCR firmware."""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(HERE)
for _p in (os.path.join(ROOT_DIR, "shared"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sim_paths as path_cfg  # noqa: E402

import numpy as np  # noqa: E402
import gymnasium as gym  # noqa: E402
import mujoco  # noqa: E402

import tb3_specs as S  # noqa: E402
import tb3_world as TD  # noqa: E402


def yaw_pitch_roll(q):
    w, x, y, z = (float(v) for v in q)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    s = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    return yaw, math.asin(s), math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))


def quat_zyx(yaw, pitch, roll):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


# 5 Hz preset: dt 0.2 s, 200 steps, v_max 0.21 m/s, omega = a1 x 1.0 rad/s. World, robot, motor, firmware,
# obs/collision/success (original 2D code x k), and spawn are the same for both presets.
PRESETS = {"10hz": None,
           "5hz": dict(dt=0.2, max_steps=200, v_max_physical=0.21, omega_max=1.0)}


def scaled_env_2d(map_name, reward, seed, k, settings="10hz"):
    """ORIGINAL GridNavEnv with 2D geometry x k (kwargs = path_cfg.env_kwargs x k for length quantities)."""
    from core.grid_env import GridNavEnv
    from core.grid_map import GridMap
    gm = path_cfg.load_map(map_name)
    kw = path_cfg.env_kwargs(reward)
    for nm in ("robot_radius", "goal_radius", "max_range", "v_max"):
        kw[nm] = kw[nm] * k
    st = PRESETS[settings]
    if st is not None:
        kw["dt"] = st["dt"]; kw["max_steps"] = st["max_steps"]
        kw["v_max"] = st["v_max_physical"]; kw["omega_max"] = st["omega_max"]
    gk = GridMap(np.asarray(gm.grid, bool).copy(), size=gm.size * k, name=gm.name)
    return GridNavEnv(gk, min_spawn_dist=path_cfg.MIN_SPAWN * k, seed=seed, **kw)


def _cfg_motor(motor, voltage):
    if motor == "xl430":
        mt = S.motor(voltage)
        return dict(kind="xl430", voltage=voltage, tau_s=mt["torque_stop"], w0=mt["w0"],
                    b=mt["torque_stop"] / mt["w0"])
    if motor == "ideal":
        mt = S.motor(voltage)
        # same servo gain as xl430 (kv + tau_s/w0) so that ONLY the speed limit / back EMF differ
        return dict(kind="ideal", voltage=None, tau_s=mt["torque_stop"], w0=float("inf"), b=0.0,
                    kv_add=mt["torque_stop"] / mt["w0"])
    raise ValueError(motor)


class Tb3NavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, map_name="hard79", reward="sparse", seed=None, k=None, timestep=TD.DEFAULT_TIMESTEP,
                 kv=TD.DEFAULT_KV, motor="xl430", voltage=12.0, config="sphere_floor", firmware=True,
                 log_contacts=True, visual=False, world_empty=False, armature=TD.DEFAULT_ARMATURE,
                 settings="10hz"):
        super().__init__()
        seed = path_cfg.EVAL_BASE if seed is None else seed
        self.k = S.k_factor() if k is None else float(k)
        self.settings = settings
        self.sim = path_cfg.create_env_2d(map_name, reward, seed)                  # ORIGINAL 2D: spawn only
        self.simk = scaled_env_2d(map_name, reward, seed, self.k, settings)  # ORIGINAL 2D, scaled: obs/collision
        s = self.simk
        self.map_name, self.reward_type = map_name, reward
        self.size, self.dt, self.max_steps = s.size, s.dt, s.max_steps
        self.v_max, self.omega_max, self.goal_radius = s.v_max, s.omega_max, s.goal_radius
        self.step_penalty, self.dense = s.step_penalty, bool(s.dense_progress)
        self.observation_space, self.action_space = self.sim.observation_space, self.sim.action_space
        self.timestep, self.kv, self.config = float(timestep), float(kv), config
        self.armature = float(armature)
        self.mt = _cfg_motor(motor, voltage)
        self.kv_actuator = self.kv + self.mt.get("kv_add", 0.0)
        self.firmware = bool(firmware)
        self.fw = S.limit_firmware()
        self.n_sub = int(round(self.dt / self.timestep))
        if abs(self.n_sub * self.timestep - self.dt) > 1e-12:
            raise ValueError("agent dt must be a multiple of the physics timestep")
        self.visual = bool(visual)
        self.world_empty = bool(world_empty)          # True: floor only (calibration); obs/collision still from simk
        self.xml = TD.mjcf(None if world_empty else s.grid, self.k, timestep=self.timestep, kv=self.kv_actuator,
                           f_stall=self.mt["tau_s"], wheel_damping=self.mt["b"], config=config, visual=visual,
                           armature=self.armature)
        self.ctrl_factor = (self.kv_actuator + self.mt["b"]) / self.kv_actuator
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self._jl = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wheel_left_j")])
        self._jr = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wheel_right_j")])
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        self.g_floor, self.g_body = gid("floor"), gid("body")
        sid = lambda n: int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)])  # noqa: E731
        self._adr_obst, self._adr_body = sid("contact_obstacle"), sid("contact_body_floor")
        self._adr_rl, self._adr_rr = sid("contact_wheel_left_floor"), sid("contact_wheel_right_floor")
        self.n_obstacle = int(sum(1 for i in range(m.ngeom)
                                   if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("cell_")))
        self.z_axle = float(S.URDF["wheel_z"])                    # center_axis relative to base_link
        self.log_contacts = bool(log_contacts)
        self._equilibrium = self._compute_equilibrium()
        self.prev_a = np.zeros(2); self.t = 0
        self.error_reset = 0.0
        self._ep = {}
        self._ray_grp = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        self._ray_gid = np.zeros(1, np.int32)
        self.obs2d_reset = None
        self.cb_substep = None                          # optional f(env) called after each mj_step (calibration/render)

    # ---------------- attribute delegation (read by full_eval) ----------------
    @property
    def pos(self):
        return self.simk.pos

    @property
    def theta(self):
        return self.simk.theta

    @property
    def goal(self):
        return self.simk.goal

    @property
    def grid(self):
        return self.simk.grid

    # ---------------- physics ----------------
    def _compute_equilibrium(self):
        """Drop the robot level in an empty world for 1 s (wheel cmd 0) -> equilibrium z, pitch, roll; deterministic."""
        xml = TD.mjcf(None, self.k, timestep=self.timestep, kv=self.kv_actuator, f_stall=self.mt["tau_s"],
                      wheel_damping=self.mt["b"], config=self.config, visual=False, armature=self.armature)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for _ in range(int(round(1.0 / self.timestep))):
            mujoco.mj_step(m, d)
        _, p, r = yaw_pitch_roll(d.qpos[3:7])
        return dict(z=float(d.qpos[2]), pitch=float(p), roll=float(r),
                    v_residual=float(np.abs(d.qvel[:6]).max()))

    def pose_from_qpos(self, q):
        """(x, y) of the wheel-axle midpoint + yaw/pitch/roll from the base qpos."""
        quat = np.asarray(q[3:7], float)
        off = np.zeros(3)
        mujoco.mju_rotVecQuat(off, np.array([0.0, 0.0, self.z_axle]), quat)
        yaw, pitch, roll = yaw_pitch_roll(quat)
        return np.array([q[0] + off[0], q[1] + off[1]], float), yaw, pitch, roll

    def teleport(self, x, y, theta):
        m, d, st = self.m, self.d, self._equilibrium
        mujoco.mj_resetData(m, d)
        quat = quat_zyx(theta, st["pitch"], st["roll"])
        off = np.zeros(3)
        mujoco.mju_rotVecQuat(off, np.array([0.0, 0.0, self.z_axle]), quat)
        d.qpos[0:3] = [x - off[0], y - off[1], st["z"]]
        d.qpos[3:7] = quat
        mujoco.mj_forward(m, d)
        p, yaw, _, _ = self.pose_from_qpos(d.qpos)
        dyaw = (yaw - theta + math.pi) % (2 * math.pi) - math.pi
        self.dev_spawn_m = float(math.hypot(p[0] - x, p[1] - y))
        self.dev_spawn_rad = float(abs(dyaw))
        self.error_reset = float(max(abs(p[0] - x), abs(p[1] - y), abs(dyaw)))

    def cmd_wheel(self, v_cmd, w_cmd):
        """commanded (v, w) -> left/right wheel angular speed targets [rad/s] through the OpenCR firmware chain."""
        if not self.firmware:
            return (v_cmd - w_cmd * S.SEP / 2) / S.WHEEL_R, (v_cmd + w_cmd * S.SEP / 2) / S.WHEEL_R
        fw = self.fw
        v = min(max(v_cmd, -fw["v_limit"]), fw["v_limit"])
        w = min(max(w_cmd, -fw["w_max"]), fw["w_max"])
        lim = S.FIRMWARE["LIMIT_X_MAX_VELOCITY"]; c = S.FIRMWARE["VELOCITY_CONSTANT_VALUE"]
        out = []
        for vr in (v - w * S.SEP / 2, v + w * S.SEP / 2):
            u = min(max(vr * c, -lim), lim)
            out.append(float(int(u)) * S.UNIT_DXL_RADS)            # (int32_t): truncate toward zero
        return out[0], out[1]

    def raycast_physics(self, pos, theta, height=None):
        """30 physics rays (mj_ray, obstacles+walls only) from the axle center at LDS height -> distances clipped at 5k.
        Geometry check ONLY (for reference); observations use the scaled 2D grid raycast."""
        s = self.simk
        if height is None:
            height = S.URDF["base_joint_z"] + S.URDF["lds_xyz"][2]
        out = np.empty(s.n_rays)
        p = np.array([pos[0], pos[1], height], float)
        for i, ang in enumerate(theta + s.ray_angles):
            v = np.array([math.cos(ang), math.sin(ang), 0.0])
            r = mujoco.mj_ray(self.m, self.d, p, v, self._ray_grp, 1, -1, self._ray_gid)
            out[i] = s.max_range if r < 0 else min(r, s.max_range)
        return out

    # ---------------- gym API ----------------
    def reset(self, *, seed=None, options=None):
        obs2d, _ = self.sim.reset(seed=seed)                       # ORIGINAL 2D spawn (identical RNG/logic)
        self.obs2d_reset = np.asarray(obs2d, np.float32).copy()
        s, k = self.simk, self.k
        s.pos = np.asarray(self.sim.pos, float) * k
        s.goal = np.asarray(self.sim.goal, float) * k
        s.theta = float(self.sim.theta)
        s.prev_a = np.zeros(2); s.t = 0
        s._prev_gdist = float(np.linalg.norm(s.goal - s.pos))
        self.teleport(float(s.pos[0]), float(s.pos[1]), s.theta)
        self.prev_a = np.zeros(2); self.t = 0
        self._prev_gdist = float(np.linalg.norm(s.goal - s.pos))
        p0, yaw0, _, _ = self.pose_from_qpos(self.d.qpos)
        self._p_prev, self._yaw_prev = p0, yaw0
        self._ep = dict(n_substep_contact_obstacle=0, n_step_contact_obstacle=0, step_contact_first=None,
                        n_substep_body_floor=0, n_step_body_floor=0, max_pitch_deg=0.0, max_roll_deg=0.0,
                        min_z=float(self.d.qpos[2]), step_collision_2d=None, error_reset=self.error_reset,
                        n_step_wheel_exceed_w0=0, n_substep_torque_saturated=0, n_step=0,
                        n_substep_wheel_lifted=0, n_step_wheel_lifted=0,
                        sum_abs_error_v_2d=0.0, sum_abs_error_w=0.0, sum_v_achieved_2d=0.0,
                        sum_v_cmd_2d=0.0, sum_abs_w_achieved=0.0, sum_abs_w_cmd=0.0)
        obs = s._get_obs()
        return obs, {"dev_spawn_m": self.dev_spawn_m, "dev_spawn_rad": self.dev_spawn_rad,
                     "pose_physics_initial": (float(p0[0]), float(p0[1]), float(yaw0))}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        v = (a[0] + 1.0) * 0.5 * self.v_max                         # v_max: 0.21 m/s (5hz) or 0.5 k (10hz)
        w = a[1] * self.omega_max
        wl, wr = self.cmd_wheel(v, w)
        m, d = self.m, self.d
        d.ctrl[0] = wl * self.ctrl_factor; d.ctrl[1] = wr * self.ctrl_factor
        tau_s, w0 = self.mt["tau_s"], self.mt["w0"]
        sd, ar, ab = d.sensordata, self._adr_obst, self._adr_body
        kr = kb = saturated = lifted = 0
        arl, arr = self._adr_rl, self._adr_rr
        af = d.actuator_force
        limit = tau_s - 1e-12
        for _ in range(self.n_sub):
            mujoco.mj_step(m, d)
            if self.cb_substep is not None:
                self.cb_substep(self)
            if self.log_contacts:
                if sd[ar] > 0:
                    kr += 1
                if sd[ab] > 0:
                    kb += 1
                if abs(af[0]) >= limit or abs(af[1]) >= limit:
                    saturated += 1
                if sd[arl] <= 0 or sd[arr] <= 0:
                    lifted += 1
        p, yaw, pitch, roll = self.pose_from_qpos(d.qpos)
        th = (yaw + np.pi) % (2 * np.pi) - np.pi
        s = self.simk
        s.pos = p; s.theta = float(th); s.prev_a = a
        self.prev_a = a
        self.t += 1; s.t = self.t
        # ---- 2D criteria exactly as in FwdLidarNavEnv.step, on the scaled geometry ----
        gdist = np.linalg.norm(s.goal - s.pos)
        terminated = False
        reward = self.step_penalty
        if self.dense:
            reward += 0.1 * (self._prev_gdist - gdist) / self.k
        self._prev_gdist = gdist
        info = {}
        if s._collided():
            reward = -1.0; terminated = True; info["event"] = "collision"
        elif gdist < self.goal_radius:
            reward = 1.0; terminated = True; info["event"] = "goal"; info["is_success"] = True
        truncated = self.t >= self.max_steps
        if terminated and "is_success" not in info:
            info["is_success"] = False
        if truncated and not terminated:
            info["is_success"] = False
        info["achieved_goal"] = s.pos.copy()
        info["desired_goal"] = s.goal.copy()
        # ---- physics log (for reference) ----
        dp = p - self._p_prev
        dyaw = (yaw - self._yaw_prev + math.pi) % (2 * math.pi) - math.pi
        hmid = self._yaw_prev + 0.5 * dyaw
        v_achieved = (dp[0] * math.cos(hmid) + dp[1] * math.sin(hmid)) / self.dt
        w_achieved = dyaw / self.dt
        self._p_prev, self._yaw_prev = p, yaw
        e = self._ep
        e["n_step"] += 1
        if max(abs(wl), abs(wr)) > w0:
            e["n_step_wheel_exceed_w0"] += 1
        e["n_substep_torque_saturated"] += saturated
        e["n_substep_wheel_lifted"] += lifted
        if lifted:
            e["n_step_wheel_lifted"] += 1
        e["sum_abs_error_v_2d"] += abs(v_achieved - v) / self.k
        e["sum_abs_error_w"] += abs(w_achieved - w)
        e["sum_v_achieved_2d"] += v_achieved / self.k; e["sum_v_cmd_2d"] += v / self.k
        e["sum_abs_w_achieved"] += abs(w_achieved); e["sum_abs_w_cmd"] += abs(w)
        if kr:
            e["n_substep_contact_obstacle"] += kr; e["n_step_contact_obstacle"] += 1
            if e["step_contact_first"] is None:
                e["step_contact_first"] = self.t
        if kb:
            e["n_substep_body_floor"] += kb; e["n_step_body_floor"] += 1
        e["max_pitch_deg"] = max(e["max_pitch_deg"], abs(math.degrees(pitch)))
        e["max_roll_deg"] = max(e["max_roll_deg"], abs(math.degrees(roll)))
        e["min_z"] = min(e["min_z"], float(d.qpos[2]))
        if info.get("event") == "collision":
            e["step_collision_2d"] = self.t
        info["contact_physical"] = int(kr)
        info["body_floor"] = int(kb)
        info["z"] = float(d.qpos[2]); info["roll"] = float(roll); info["pitch"] = float(pitch)
        info["v_achieved"] = float(v_achieved); info["w_achieved"] = float(w_achieved)
        info["wheel_target"] = (wl, wr); info["substep_torque_saturated"] = int(saturated)
        info["substep_wheel_lifted"] = int(lifted)
        return s._get_obs(), float(reward), terminated, truncated, info

    def episode_physics_summary(self):
        return dict(self._ep)

    def physics_meta(self):
        U = S.URDF
        return dict(
            simulator="MuJoCo", version=mujoco.__version__, robot="TurtleBot3 Burger (official ROBOTIS URDF, tb3_specs.py)",
            factor_scale_k=self.k, r_collision_burger=self.k * S.R_2D, arena=self.size,
            timestep=self.timestep, substep_per_step=self.n_sub, integrator=TD.INTEGRATOR, cone=TD.CONE,
            impratio=TD.IMPRATIO, iterations=int(self.m.opt.iterations), tolerance=float(self.m.opt.tolerance),
            config_wheel=self.config, kv=self.kv, kv_actuator=self.kv_actuator, armature_wheel=self.armature,
            motor=dict(self.mt, w0=(None if not math.isfinite(self.mt["w0"]) else self.mt["w0"])),
            firmware=self.firmware, limit_firmware=self.fw,
            cmd_wheel="OpenCR firmware: clip v/w, wheel = v -+ w*0.160/2, x1263.63 clip +-337 int -> x0.229 rpm",
            balanced=self._equilibrium, friction_floor=TD.FLOOR_MU, friction_wheel=TD.WHEEL_MU,
            mass_robot_kg=float(self.m.body_subtreemass[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base_link")]),
            height_obstacle=self.k * TD.OBSTACLE_HEIGHT_2D, n_box_cell=self.n_obstacle, ngeom=int(self.m.ngeom),
            v_max_cmd=self.v_max, omega_max_burger=self.omega_max, radius_robot_2d_scaled=float(self.simk.robot_radius),
            radius_goal=float(self.goal_radius), range_lidar=float(self.simk.max_range),
            log_contact_per_substep=self.log_contacts, visual_mesh=self.visual,
            wheel_r=U["wheel_r"], dist_wheel=S.SEP)
