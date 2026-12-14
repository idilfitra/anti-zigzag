# -*- coding: utf-8 -*-
"""Exact raycast of the TurtleBot3 Burger LDS lidar against the obstacle boxes of a 2D map."""
from __future__ import annotations

import math

import numpy as np

LDS_X = -0.032                 # m, URDF scan_joint x relative to base_link (= wheel-axle center in the xy plane)
LDS_Y = 0.0                    # m
LDS01_MIN_RANGE = 0.12     # m (for reference; not modeled)


def obstacle_boxes(grid, size: float) -> np.ndarray:
    """(N, 4) [x0, x1, y0, y1] for every occupied cell; cell corners are i * cs with cs = size / G."""
    grid = np.asarray(grid, bool)
    G = grid.shape[0]
    cs = size / G
    ii, jj = np.nonzero(grid)
    return np.stack([ii * cs, (ii + 1) * cs, jj * cs, (jj + 1) * cs], axis=1).astype(float)


def lds_point(pos, theta: float, dx: float = LDS_X, dy: float = LDS_Y) -> np.ndarray:
    """LDS point on the floor plane: pos + R(theta) (dx, dy)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([pos[0] + c * dx - s * dy, pos[1] + s * dx + c * dy], float)


def raycast_exact(origin, world_angles, box: np.ndarray, size: float, max_range: float) -> np.ndarray:
    """Exact distance from point `origin` (2,) along world angles (R,) to the first box or wall, clipped to max_range."""
    world_angles = np.asarray(world_angles, float)
    dx, dy = np.cos(world_angles), np.sin(world_angles)
    ox, oy = float(origin[0]), float(origin[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        ix, iy = 1.0 / dx, 1.0 / dy
        tx = np.where(dx > 0, (size - ox) * ix, np.where(dx < 0, (0.0 - ox) * ix, np.inf))
        ty = np.where(dy > 0, (size - oy) * iy, np.where(dy < 0, (0.0 - oy) * iy, np.inf))
        t = np.minimum(np.where(tx >= 0, tx, np.inf), np.where(ty >= 0, ty, np.inf))
        if box.shape[0]:
            t1 = (box[None, :, 0] - ox) * ix[:, None]
            t2 = (box[None, :, 1] - ox) * ix[:, None]
            t3 = (box[None, :, 2] - oy) * iy[:, None]
            t4 = (box[None, :, 3] - oy) * iy[:, None]
            tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
            tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
            hit_mask = (tmax >= tmin) & (tmax >= 0.0)
            tb = np.where(hit_mask, np.maximum(tmin, 0.0), np.inf)
            t = np.minimum(t, tb.min(axis=1))
    return np.clip(t, 0.0, max_range)
