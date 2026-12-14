# -*- coding: utf-8 -*-
"""Training/evaluation env backend selector: '2d' (BurgerGridNavEnvLF) or 'mj' (Tb3NavEnvLF, MuJoCo), both with the LDS
lidar. Also records env step time."""
from __future__ import annotations

import paths  # noqa: F401

import os
import sys
import time

import gymnasium as gym

K_L1 = 0.5
BACKEND = ("2d", "mj")
LIDAR = ("lf", "center")
MJ_LF = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *([".."] * 3), "sim", "tb3_mujoco"))
EXTRACTED = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TIMING = {"train": [0.0, 0, 0.0, 0], "eval": [0.0, 0, 0.0, 0]}


def reset_timing():
    for k in TIMING:
        TIMING[k] = [0.0, 0, 0.0, 0]


_TNE = None


def tb3():
    global _TNE
    if _TNE is not None:
        return _TNE
    os.environ["SIMROBOT_EXTRACTED"] = EXTRACTED
    if MJ_LF not in sys.path:
        sys.path.insert(0, MJ_LF)
    import tb3_nav_env as TNE  # noqa: E402
    import tb3_nav_env_lf as TNL  # noqa: E402
    import sim_paths as path_cfg  # noqa: E402
    if os.path.normcase(os.path.normpath(path_cfg.EXTRACTED)) != os.path.normcase(os.path.normpath(EXTRACTED)):
        raise RuntimeError("[LF] path_cfg.EXTRACTED != this lib folder: " + str(path_cfg.EXTRACTED))
    for mod in (TNE, TNL):
        if os.path.normcase(os.path.dirname(os.path.abspath(mod.__file__))) != os.path.normcase(MJ_LF):
            raise RuntimeError("[LF] " + mod.__name__ + " is not from " + MJ_LF + ": " + mod.__file__)
    if TNL.Tb3NavEnv is not TNE.Tb3NavEnv:
        raise RuntimeError("[LF] Tb3NavEnvLF does not inherit from the same Tb3NavEnv")
    _TNE = (TNE, TNL)
    return _TNE


def create_env(backend: str, map_name: str, seed, reward: str = "sparse", k: float = K_L1, lidar: str = "lf"):
    """Bare env (no wrappers) for backend '2d' / 'mj', lidar 'lf' / 'center', gain k, and the 5 Hz preset."""
    if lidar not in LIDAR:
        raise ValueError("[LF] unknown lidar: %r" % (lidar,))
    if backend == "2d":
        if lidar == "lf":
            from core.burger_env_lf import create_env_burger_lf
            return create_env_burger_lf(map_name, seed=seed, reward=reward, k=float(k))
        from core.burger_env import create_env_burger
        return create_env_burger(map_name, seed=seed, reward=reward, k=float(k))
    if backend == "mj":
        TNE, TNL = tb3()
        cls = TNL.Tb3NavEnvLF if lidar == "lf" else TNE.Tb3NavEnv
        return cls(map_name, reward, seed=seed, k=float(k), settings="5hz")
    raise ValueError("[LF] unknown backend: %r" % (backend,))


class EnvTimeLogger(gym.Wrapper):
    """Measures wall-clock time of step()/reset() of the wrapped env; passes everything through unchanged."""

    def __init__(self, env, group: str = "train"):
        super().__init__(env)
        self.group = group

    def step(self, action):
        t = time.perf_counter()
        out = self.env.step(action)
        w = TIMING[self.group]
        w[0] += time.perf_counter() - t
        w[1] += 1
        return out

    def reset(self, **kw):
        t = time.perf_counter()
        out = self.env.reset(**kw)
        w = TIMING[self.group]
        w[2] += time.perf_counter() - t
        w[3] += 1
        return out


def make_train_venv_for(backend: str, lidar: str = "lf"):
    """Replaces core.trainer.make_train_venv: DummyVecEnv n_envs x Monitor(EnvTimeLogger(env)), seed 1000*seed + i."""
    def make_train_venv(app, spec, seed, reward_type, method="", obs_noise=0.0, noise=None):
        from stable_baselines3.common.vec_env import DummyVecEnv
        from stable_baselines3.common.monitor import Monitor
        if noise is not None or float(obs_noise or 0.0) > 0.0:
            raise RuntimeError("[LF] train_lf runs WITHOUT noise")
        if method == "SIVA" or spec.kind != "grid":
            raise RuntimeError("[LF] grid maps only, no SIVA")
        n_envs = app.ppo.n_envs
        map_name = spec.name
        return DummyVecEnv([
            (lambda s=1000 * seed + i: Monitor(EnvTimeLogger(create_env(backend, map_name, s, reward_type, lidar=lidar),
                                                             "train")))
            for i in range(n_envs)])
    make_train_venv.backend_lf = (backend, lidar)
    return make_train_venv


def make_eval_env_fn_for(backend: str, lidar: str = "lf"):
    """Replaces core.trainer.make_eval_env_fn: mk(eval_seed) -> EnvTimeLogger(backend env, 'eval')."""
    def make_eval_env_fn(app, spec, reward_type):
        map_name = spec.name
        return lambda es: EnvTimeLogger(create_env(backend, map_name, es, reward_type, lidar=lidar), "eval")
    make_eval_env_fn.backend_lf = (backend, lidar)
    return make_eval_env_fn


def base_env(e):
    return e.unwrapped
