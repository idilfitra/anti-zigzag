"""GridMap: G x G obstacle grid map on a square arena, read/write .json."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class GridMap:
    grid: np.ndarray                 # (G, G) bool, True = obstacle
    size: float = 10.0               # arena side length [m]
    start: np.ndarray = field(default_factory=lambda: np.array([1.0, 5.0]))   # default start [m]
    goal: np.ndarray = field(default_factory=lambda: np.array([9.0, 5.0]))    # default goal [m]
    name: str = ""

    def __post_init__(self):
        self.grid = np.asarray(self.grid, bool)
        self.start = np.asarray(self.start, float).reshape(2)
        self.goal = np.asarray(self.goal, float).reshape(2)

    @property
    def G(self) -> int:
        return int(self.grid.shape[0])

    @property
    def cs(self) -> float:
        return self.size / self.G

    @property
    def obstacle_fraction(self) -> float:
        return float(self.grid.mean())

    def copy(self) -> "GridMap":
        return GridMap(self.grid.copy(), self.size, self.start.copy(), self.goal.copy(), self.name)

    # ---------------- JSON ----------------
    def to_dict(self) -> dict:
        # The environment = the OBSTACLE MAP only. start/goal are deliberately NOT saved: training
        # and testing sample RANDOM spawns (>= min_spawn_dist, free space) every episode, so a fixed
        # start/goal is not part of the environment.
        d = dict(size=float(self.size), G=self.G, grid=self.grid.astype(int).tolist())
        if self.name:
            d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GridMap":
        return cls(grid=np.array(d["grid"], bool), size=float(d["size"]),
                   start=np.array(d.get("start", [1.0, 5.0]), float),
                   goal=np.array(d.get("goal", [9.0, 5.0]), float),
                   name=str(d.get("name", "")))

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)
        if not self.name:
            self.name = os.path.splitext(os.path.basename(path))[0]
        return path

    @classmethod
    def load(cls, path: str) -> "GridMap":
        with open(path, "r", encoding="utf-8") as f:
            gm = cls.from_dict(json.load(f))
        if not gm.name:
            gm.name = os.path.splitext(os.path.basename(path))[0]
        return gm

    @classmethod
    def empty(cls, G: int = 20, size: float = 10.0) -> "GridMap":
        return cls(grid=np.zeros((int(G), int(G)), bool), size=float(size))

    # ---------------- Gazebo .world export ----------------
    def to_gazebo_world(self, path: str, wall_height: float = 0.6) -> str:
        size, G, cs = self.size, self.G, self.cs
        off = size / 2.0
        boxes = []                                  # row-wise run-length merge -> fewer boxes
        for j in range(G):
            i = 0
            while i < G:
                if self.grid[i, j]:
                    i0 = i
                    while i < G and self.grid[i, j]:
                        i += 1
                    cx = ((i0 + i) / 2.0) * cs - off
                    cy = (j + 0.5) * cs - off
                    boxes.append((cx, cy, (i - i0) * cs, cs))
                else:
                    i += 1
        t = 0.1
        walls = [(0, -off - t / 2, size + 2 * t, t), (0, off + t / 2, size + 2 * t, t),
                 (-off - t / 2, 0, t, size + 2 * t), (off + t / 2, 0, t, size + 2 * t)]

        def box(name, cx, cy, sx, sy, sz, col):
            return (f'  <model name="{name}"><static>true</static>'
                    f'<pose>{cx:.3f} {cy:.3f} {sz/2:.3f} 0 0 0</pose><link name="link">'
                    f'<collision name="c"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>'
                    f'<visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>'
                    f'<material><ambient>{col}</ambient><diffuse>{col}</diffuse></material></visual></link></model>')

        P = ['<?xml version="1.0"?>', '<sdf version="1.6">', '<world name="generated_env">',
             '  <include><uri>model://ground_plane</uri></include>',
             '  <include><uri>model://sun</uri></include>']
        for k, (cx, cy, sx, sy) in enumerate(walls):
            P.append(box(f"wall_{k}", cx, cy, sx, sy, 0.5, "0.2 0.2 0.2 1"))
        for k, (cx, cy, sx, sy) in enumerate(boxes):
            P.append(box(f"obs_{k}", cx, cy, sx, sy, wall_height, "0.4 0.4 0.4 1"))
        P.append(f"  <!-- spawn (centered) start: {self.start[0]-off:.2f} {self.start[1]-off:.2f}"
                 f"  goal: {self.goal[0]-off:.2f} {self.goal[1]-off:.2f} -->")
        P += ['</world>', '</sdf>']
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(P))
        return path


def generate_cellular(G: int, rng: np.random.Generator) -> np.ndarray:
    """Cellular-automaton obstacle grid."""
    g = (rng.random((G, G)) < rng.uniform(0.25, 0.42)).astype(np.int8)
    for _ in range(int(rng.integers(2, 5))):
        p = np.pad(g, 1, constant_values=1)
        nb = sum(p[1 + di:G + 1 + di, 1 + dj:G + 1 + dj]
                 for di in (-1, 0, 1) for dj in (-1, 0, 1)) - g
        g = np.where(nb > 4, 1, np.where(nb < 4, 0, g)).astype(np.int8)
    return g.astype(bool)


if __name__ == "__main__":
    import paths  # noqa: F401
    rng = np.random.default_rng(0)
    gm = GridMap(generate_cellular(20, rng), size=10.0, name="demo")
    print(f"GridMap {gm.G}x{gm.G} size={gm.size} obstacle_frac={gm.obstacle_fraction:.2f}")
    p = gm.save("results/_gm_test.json")
    back = GridMap.load(p)
    assert np.array_equal(back.grid, gm.grid)
    gm.to_gazebo_world("results/_gm_test.world")
    os.remove(p); os.remove("results/_gm_test.world")
    print("grid_map OK (json round-trip + gazebo export)")
