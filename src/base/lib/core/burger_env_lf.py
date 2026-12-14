# -*- coding: utf-8 -*-
"""BurgerGridNavEnvLF: BurgerGridNavEnv with the LDS lidar (ray origin 0.032 m behind the wheel-axle center)."""
from __future__ import annotations

import paths  # noqa: F401

import os

from core.burger_env import BurgerGridNavEnv
from core.grid_map import GridMap
from core.lidar_lf import LDS_X, LDS_Y, obstacle_boxes, raycast_exact, lds_point


class BurgerGridNavEnvLF(BurgerGridNavEnv):
    """BurgerGridNavEnv + lidar cast from the LDS point (exact raycast)."""
    lidar_mode = "lf"

    def __init__(self, grid_map: GridMap, min_spawn_dist: float = 7.0, seed=None, lds_offset=(LDS_X, LDS_Y), **kw):
        super().__init__(grid_map, min_spawn_dist=min_spawn_dist, seed=seed, **kw)
        self.lds_offset = (float(lds_offset[0]), float(lds_offset[1]))
        self._boxes = obstacle_boxes(self.grid, self.size)

    def lds_point(self):
        return lds_point(self.pos, float(self.theta), self.lds_offset[0], self.lds_offset[1])

    def _raycast(self):
        return raycast_exact(self.lds_point(), self.theta + self.ray_angles, self._boxes, self.size, self.max_range)


def create_env_burger_lf(map_name: str = "hard79", seed=None, reward: str = "sparse", param=None, **opts):
    """Factory = core.burger_env.create_env_burger with class BurgerGridNavEnvLF (2D kwargs from config.EnvConfig)."""
    from config import AppConfig
    a = AppConfig()
    kw = a.env.env_kwargs()
    kw["dense_progress"] = (reward == "dense")
    kw["step_penalty"] = -0.010 if reward == "dense" else 0.0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gm = GridMap.load(os.path.join(root, "env", map_name + ".json"))
    return BurgerGridNavEnvLF(gm, min_spawn_dist=7.0, seed=seed, param=param, **kw, **opts)
