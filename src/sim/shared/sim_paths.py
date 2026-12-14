# -*- coding: utf-8 -*-
"""Puts the base library folder (2D env code and metrics) on sys.path for the MuJoCo simulator modules."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True


def _find_extracted() -> str:
    cand = [os.environ.get("SIMROBOT_EXTRACTED"),
            os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "base", "lib"))]
    for c in cand:
        if c and os.path.isfile(os.path.join(c, "paths.py")):
            return os.path.normpath(c)
    raise FileNotFoundError("base library folder not found (set SIMROBOT_EXTRACTED)")


EXTRACTED = _find_extracted()
if EXTRACTED not in sys.path:
    sys.path.insert(0, EXTRACTED)
import paths  # noqa: E402,F401


# ---- 2D env settings, 10 Hz ----
DT = 0.1
MAXSTEP = 400
MIN_SPAWN = 7.0
EVAL_BASE = 90000                                     # FixedSeedEval: episode i -> seed 90001+i


def make_app(reward: str = "sparse"):
    """AppConfig exactly as train.build_app(reward) + 10 Hz env overrides (DT, MAXSTEP above).
    Only the env part matters for evaluation."""
    from config import AppConfig
    a = AppConfig()
    a.env.min_spawn_dist = MIN_SPAWN
    a.env.step_penalty = -0.010 if reward == "dense" else 0.0
    a.train.reward_type = reward
    a.env.dt = DT
    a.env.max_steps = MAXSTEP
    return a


def env_kwargs(reward: str = "sparse") -> dict:
    """GridNavEnv kwargs exactly as in core.trainer._env_kwargs (dense_progress follows reward)."""
    a = make_app(reward)
    kw = a.env.env_kwargs()
    kw["dense_progress"] = (reward == "dense")
    return kw


def load_map(name: str = "hard79"):
    from core.grid_map import GridMap
    return GridMap.load(os.path.join(EXTRACTED, "env", name + ".json"))


def create_env_2d(map_name: str = "hard79", reward: str = "sparse", seed: int = EVAL_BASE):
    """The ORIGINAL 2D GridNavEnv, exactly as in core.trainer.make_eval_env_fn (grid)."""
    from core.grid_env import GridNavEnv
    return GridNavEnv(load_map(map_name), min_spawn_dist=MIN_SPAWN, seed=seed, **env_kwargs(reward))
