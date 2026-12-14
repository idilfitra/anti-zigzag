"""EnvSpec: descriptor of one environment (grid map, name, difficulty)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from core.grid_map import GridMap


@dataclass
class EnvSpec:
    index: int                       # order key (sequential training + plot ordering)
    name: str                        # display label (e.g. "easy_01" or "n=8")
    kind: str = "grid"               # "grid" | "density"
    grid_map: GridMap | None = None  # for kind == "grid"
    nobs: int | None = None          # for kind == "density"
    difficulty: float = math.nan     # BARN score 0-100 (grid)
    level_band: str = ""             # EASY/MEDIUM/HARD (grid)

    @property
    def level(self) -> int:
        return int(self.index)

    @classmethod
    def grid(cls, index: int, name: str, grid_map: GridMap,
             difficulty: float = math.nan, level_band: str = "") -> "EnvSpec":
        return cls(index=int(index), name=name or f"env{index}", kind="grid",
                   grid_map=grid_map, difficulty=float(difficulty), level_band=level_band)

    @classmethod
    def density(cls, nobs: int, index: int | None = None, name: str | None = None) -> "EnvSpec":
        return cls(index=int(nobs if index is None else index),
                   name=name or f"n={nobs}", kind="density", nobs=int(nobs))

    def short_label(self) -> str:
        if self.kind == "grid":
            d = f" ({self.difficulty:.0f})" if self.difficulty == self.difficulty else ""
            return f"{self.name}{d}"
        return self.name
