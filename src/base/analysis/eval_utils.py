# -*- coding: utf-8 -*-
"""Eval helpers: load SB3 models, summarize env geometry/lidar, firmware table, episode records, metric aggregates."""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
if DIR not in sys.path:
    sys.path.insert(1, DIR)

import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import zipfile  # noqa: E402

import train_lf as R  # noqa: E402

TAG_BK = {"2D": "2d", "MJ": "mj", "MJL2D": "mj"}


# ---------------------------------------------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------------------------------------------


def geom_summary(env):
    g = R.geom(env)
    return {k: g[k] for k in ("k", "size", "cell", "robot_radius", "goal_radius", "max_range", "min_spawn_scaled", "dt",
                              "max_steps", "v_max", "omega_max", "n_rays", "n_sectors", "step_penalty", "dense_progress",
                              "spawn_size_2d", "spawn_min_dist_2d")}


def lidar_env(env):
    g = R.geom(env)
    return dict(lidar=g["lidar"], origin_lidar=g["origin_lidar"], ray_angles=g["ray_angles"])


def firmware_table(tag, env):
    """mapping action -> (v, omega) -> firmware wheel command for 21 x 21 actions on this backend env."""
    import numpy as np
    from core.burger_env import firmware_wheel_command
    A = np.linspace(-1.0, 1.0, 21)
    out = []
    for a0 in A:
        for a1 in A:
            v, w = (a0 + 1.0) * 0.5 * env.v_max, a1 * env.omega_max
            r = env.cmd_wheel(v, w) if TAG_BK[tag] == "mj" else firmware_wheel_command(v, w)
            out.append([float(v), float(w), float(r[0]), float(r[1])])
    return out


# ---------------------------------------------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------------------------------------------


def data_model(p_zip):
    """contents of 'data' in the SB3 zip WITHOUT unpickling: plain values as is, serialized values only as ':type:'."""
    with zipfile.ZipFile(p_zip) as z:
        d = json.loads(z.read("data").decode("utf-8"))
        name = z.namelist()
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and ":serialized:" in v:
            out[k] = {":type:": v.get(":type:")}
        else:
            out[k] = v
    return out, name


def policy_weights(p_zip):
    import torch
    with zipfile.ZipFile(p_zip) as z:
        return torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)


def load_policy(p_zip, method_name):
    T = R.prepare_T()
    R.install_backend(T, "2d")
    tg = [t for t in R.list_tasks(backend="2D") if t["method_name"] == method_name][0]
    R.install_cfg(T, tg)
    app = T.build_app(R.REWARD)
    spec = T.spec_for(R.MAP_NAME)
    venv = T.make_train_venv(app, spec, R.SEED, R.REWARD, method=method_name)
    try:
        model = T.build_model(method_name, R.REWARD, venv, R.SEED, app)
    finally:
        try:
            venv.close()
        except Exception:
            pass
    model.policy.load_state_dict(policy_weights(p_zip), strict=True)
    model.policy.set_training_mode(False)
    return model


# ---------------------------------------------------------------------------------------------------------------
# METRICS from per-episode records
# ---------------------------------------------------------------------------------------------------------------
def episode_records(res, traj, episode, omega_max):
    import numpy as np
    raw = res["raw"]
    out = []
    for j, (e, t) in enumerate(zip(episode, traj)):
        A = np.asarray(t["act"], np.float64)
        P = np.vstack([np.asarray(e["start"], np.float64)[None, :], np.asarray(t["pos"], np.float64)])
        pj = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        w = A[:, 1] * float(omega_max)
        dw = np.abs(np.diff(w))
        ok = bool(raw["success"][j])
        outcome = "goal" if ok else ("collision" if bool(raw["collision"][j]) else ("timeout" if bool(raw["timeout"][j]) else "other"))
        zs, zg = float(raw["zigzag"][j]), float(raw["zigzag_gap"][j])
        out.append(dict(i=int(e["i"]), seed=int(e["seed"]), outcome=outcome, success=ok, timesteps=int(raw["steps"][j]),
                        length_m=pj, z_sign=(zs if math.isfinite(zs) else None), z_gap=(zg if math.isfinite(zg) else None),
                        sum_abs_domega=float(np.sum(dw)), n_domega=int(len(dw)), ret=float(raw["ret"][j]),
                        dist_final_goal=float(np.hypot(*(np.asarray(t["pos"][-1], np.float64) - np.asarray(e["goal"]))))))
        if int(t["steps"]) != out[-1]["timesteps"]:
            raise RuntimeError("step count traj != raw in episode " + str(j))
    return out


def aggregate(eps, idx=None):
    """Aggregate over per-episode records (idx = subset of episode indices; None = all).
    Z_gap/100 & Z_sign/100 = POOLED rate over successes (Sigma counts / Sigma steps x 100), as in core.metrics."""
    import numpy as np
    E = [eps[i] for i in idx] if idx is not None else list(eps)
    n = len(E)
    if n == 0:
        return dict(n=0)
    su = np.array([e["success"] for e in E], bool)
    L = np.array([e["timesteps"] for e in E], float)
    Pj = np.array([e["length_m"] for e in E], float)
    zs = np.array([np.nan if e["z_sign"] is None else e["z_sign"] for e in E], float)
    zg = np.array([np.nan if e["z_gap"] is None else e["z_gap"] for e in E], float)
    sw = np.array([e["sum_abs_domega"] for e in E], float)
    nw = np.array([e["n_domega"] for e in E], float)

    def rate(c, m):
        s = float(np.sum(L[m]))
        return 100.0 * float(np.nansum(c[m])) / s if (m.any() and s > 0) else None

    def f(x):
        return float(x) if (x is not None and np.isfinite(x)) else None

    all_rows = np.ones(n, bool)
    return dict(
        n=n, n_success=int(su.sum()), success=float(su.mean()),
        collision=float(np.mean([e["outcome"] == "collision" for e in E])),
        timeout=float(np.mean([e["outcome"] == "timeout" for e in E])),
        step_mean_success=f(L[su].mean()) if su.any() else None,
        step_median_success=f(np.median(L[su])) if su.any() else None,
        step_mean_all=f(L.mean()),
        length_mean_success=f(Pj[su].mean()) if su.any() else None,
        length_median_success=f(np.median(Pj[su])) if su.any() else None,
        length_mean_all=f(Pj.mean()),
        Z_gap_100=rate(zg, su), Z_sign_100=rate(zs, su),
        Z_gap_100_all=rate(zg, all_rows), Z_sign_100_all=rate(zs, all_rows),
        domega_mean_success=(f(sw[su].sum() / nw[su].sum()) if (su.any() and nw[su].sum() > 0) else None),
        domega_mean_all=(f(sw.sum() / nw.sum()) if nw.sum() > 0 else None))
