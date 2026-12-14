# -*- coding: utf-8 -*-
"""Tb3NavEnvLF: Tb3NavEnv with a physical lidar (mj_multiRay from the base_scan frame)."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

import tb3_nav_env as TNE  # noqa: E402
from tb3_nav_env import Tb3NavEnv  # noqa: E402

OBSTACLE_GROUP = np.array([1, 0, 0, 0, 0, 0], np.uint8)


class Tb3NavEnvLF(Tb3NavEnv):
    """Tb3NavEnv + physical mj_multiRay lidar from base_scan."""
    lidar_mode = "lf"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        m = self.m
        self._bid_lds = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_scan"))
        self._sid_axle = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "center_axis"))
        s = self.simk
        beam_angles = np.asarray(s.ray_angles, float)
        self._lf_n = int(beam_angles.shape[0])
        self._lf_dirs = np.stack([np.cos(beam_angles), np.sin(beam_angles), np.zeros_like(beam_angles)], axis=1)   # LDS frame
        self._lf_gid = np.zeros(self._lf_n, np.int32)
        self._lf_dist = np.zeros(self._lf_n, np.float64)
        self._lf_max = float(s.max_range)
        s._raycast = self.lidar_physical            # obs = 2D code with physical rays (instance, not class)

    def pose_lds(self):
        """(3D position, 3x3 rotation matrix) of body base_scan at the current qpos."""
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self._bid_lds].copy(), self.d.xmat[self._bid_lds].reshape(3, 3).copy()

    def lidar_physical(self):
        p, R = self.pose_lds()
        vec = np.ascontiguousarray((self._lf_dirs @ R.T).ravel())
        mujoco.mj_multiRay(self.m, self.d, p, vec, OBSTACLE_GROUP, 1, -1, self._lf_gid, self._lf_dist, None,
                           self._lf_n, self._lf_max)
        r = np.where(self._lf_dist < 0, self._lf_max, self._lf_dist)
        return np.minimum(r, self._lf_max)

    def lds_origin_body_frame(self):
        """R_base^T (xpos base_scan - site center_axis) at the current qpos."""
        mujoco.mj_kinematics(self.m, self.d)
        Rb = self.d.xmat[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base_link")].reshape(3, 3)
        return Rb.T @ (self.d.xpos[self._bid_lds] - self.d.site_xpos[self._sid_axle])

    def set_planar_pose(self, x, y, theta):
        """Static FLAT pose (pitch = roll = 0, equilibrium z, qvel 0), wheel-axle center at (x, y); mj_forward."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [x, y, self._equilibrium["z"]]
        d.qpos[3:7] = TNE.quat_zyx(theta, 0.0, 0.0)
        mujoco.mj_forward(m, d)
        p, yaw, pitch, roll = self.pose_from_qpos(d.qpos)
        s = self.simk
        s.pos = p
        s.theta = float((yaw + np.pi) % (2 * np.pi) - np.pi)
        return p, yaw, pitch, roll
