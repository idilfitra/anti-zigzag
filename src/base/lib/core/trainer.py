"""Training/evaluation env builders and the evaluation summary for study2d/train.py."""
from __future__ import annotations

import paths  # noqa: F401

from typing import Any, Callable

from config import AppConfig
from core.env_spec import EnvSpec


# -------------------------------------------------------------------------------------
# env builders
# -------------------------------------------------------------------------------------
def _env_kwargs(app: AppConfig, reward_type: str) -> dict[str, Any]:
    kw = app.env.env_kwargs()
    kw["dense_progress"] = (reward_type == "dense")
    return kw


def make_train_venv(app: AppConfig, spec: EnvSpec, seed: int, reward_type: str,
                    method: str = "", obs_noise: float = 0.0, noise: "dict | None" = None):
    """DummyVecEnv of n_envs Monitor-wrapped envs. Training obs noise: a core.obs_noise wrapper on the i-th training env,
    Monitor(*ObsNoise(Env)), RNG default_rng([5005, seed, i]).
      ``noise`` = spec from core.obs_noise.make_noise_spec(...):
          {"model": "structured", "s_lidar", "s_pos", "s_head"} -> StructuredObsNoise
          {"model": "uniform", "sigma"}                          -> TrainObsNoise
      ``obs_noise > 0`` (simple form, only when ``noise`` is None) = {"model": "uniform", "sigma": obs_noise}.
      No noise (``noise`` None and ``obs_noise`` 0) -> NO wrapper, the venv is exactly the original."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    n_envs = app.ppo.n_envs
    kw = _env_kwargs(app, reward_type)
    if method == "SIVA":
        raise ValueError("method SIVA is not included")
    noise_spec = noise
    if noise_spec is None and float(obs_noise or 0.0) > 0.0:
        noise_spec = dict(model="uniform", sigma=float(obs_noise))
    if noise_spec is not None:                               # all sigmas 0 -> None -> no wrapper
        from core.obs_noise import make_noise_spec
        noise_spec = make_noise_spec(**noise_spec)

    def _dn(env, i):                                   # training obs-noise wrapper
        if noise_spec is not None:
            from core.obs_noise import wrap_train
            return wrap_train(env, noise_spec, seed, i)
        return env

    if spec.kind == "grid":
        gm, msd = spec.grid_map, app.env.min_spawn_dist
        from core.grid_env import GridNavEnv
        return DummyVecEnv([
            (lambda s=1000 * seed + i, i=i: Monitor(_dn(GridNavEnv(gm, min_spawn_dist=msd, seed=s, **kw), i)))
            for i in range(n_envs)])
    # legacy density (random circles)
    base = dict(n_obstacles=spec.nobs, size=app.env.size,
                min_spawn_dist=app.env.min_spawn_dist, **kw)
    from nav_env_fwd import FwdLidarNavEnv
    return DummyVecEnv([
        (lambda s=1000 * seed + i, i=i: Monitor(_dn(FwdLidarNavEnv(seed=s, **base), i))) for i in range(n_envs)])


def make_eval_env_fn(app: AppConfig, spec: EnvSpec, reward_type: str) -> Callable[[int], Any]:
    """``mk(eval_seed) -> env``: PURE-TASK eval env (no SIVA shaping), paired suite."""
    kw = _env_kwargs(app, reward_type)
    if spec.kind == "grid":
        from core.grid_env import GridNavEnv
        gm, msd = spec.grid_map, app.env.min_spawn_dist
        return lambda es: GridNavEnv(gm, min_spawn_dist=msd, seed=es, **kw)
    from nav_env_fwd import FwdLidarNavEnv
    base = dict(n_obstacles=spec.nobs, size=app.env.size,
                min_spawn_dist=app.env.min_spawn_dist, **kw)
    return lambda es: FwdLidarNavEnv(seed=es, **base)


def eval_seed_fn_for(app: AppConfig, spec: EnvSpec) -> Callable[[int], int]:
    """GRID: base+1000+k per checkpoint (paired, fresh spawns). Density: fixed base."""
    base = int(app.train.eval_seed)
    if spec.kind == "grid":
        return lambda n_done: base + 1000 + int(n_done)
    return lambda n_done: base


# -------------------------------------------------------------------------------------
# streaming eval + render callback
# -------------------------------------------------------------------------------------


# summary metric keys per checkpoint
SUMMARY_KEYS = (
    "success", "collision", "timeout", "mean_return", "return_std",
    "jerk", "jerk_std", "jerk_succ", "jerk_succ_std",
    "jerk_v", "jerk_v_succ", "jerk_v_lp", "jerk_v_lp_succ",
    "jerk_w", "jerk_w_succ", "jerk_w_lp", "jerk_w_lp_succ",
    "omega_zigzag", "omega_zigzag_succ", "omega_zigzag_succ_std",
    "omega_zigzag_gap", "omega_zigzag_gap_succ", "omega_zigzag_gap_succ_std",
    "jerk_lp", "jerk_lp_succ", "omega_zigzag_lp", "omega_zigzag_lp_succ",
    "omega_zigzag_gap_lp", "omega_zigzag_gap_lp_succ",
    "action_rate", "action_rate_succ",
    "omega_zigzag_perstep", "omega_zigzag_perstep_succ",
    "omega_zigzag_per100", "omega_zigzag_per100_succ",
    "omega_zigzag_gap_perstep", "omega_zigzag_gap_perstep_succ",
    "omega_zigzag_gap_per100", "omega_zigzag_gap_per100_succ",
    "jerk_per100", "jerk_per100_succ", "jerk_v_per100", "jerk_v_per100_succ",
    "jerk_w_per100", "jerk_w_per100_succ",
    "mean_steps", "mean_steps_succ", "mean_steps_succ_std",
    "mean_speed", "net_disp", "episodes", "zig_gap_tau", "lowpass_hz", "obs_noise",
)


def eval_summary(m: dict) -> dict:
    return {k: m.get(k) for k in SUMMARY_KEYS}
