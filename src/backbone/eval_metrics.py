# -*- coding: utf-8 -*-
"""Test C metrics recomputed from the per-step trace (.npz): success, collision, return, steps, zigzag, jerk."""
from __future__ import annotations

import math

import numpy as np

OUTCOME_CODES = {"goal": 0, "collision": 1, "timeout": 2, "other": 3}
EVENT_CODES = {None: 0, "goal": 1, "collision": 2, "timeout": 3}
GAP_TAU = 0.2
DT = 0.2
V_MAX = 0.21
OMEGA_MAX = 1.0


def gap_reversals(w, gap=GAP_TAU):
    w = np.asarray(w, float)
    n = 0
    for i in range(1, len(w)):
        if w[i - 1] * w[i] < 0.0 and min(abs(w[i - 1]), abs(w[i])) >= gap:
            n += 1
    return int(n)


def per_episode(z):
    """z: trace dict/NpzFile. -> list of per-episode dicts (outcome, steps, path length, z_sign, z_gap,
    sum of |dw|, |dv|, jerk, ret)."""
    off = np.asarray(z["offsets"], np.int64)
    A = np.asarray(z["a_executed"], np.float64)
    P = np.asarray(z["pose"], np.float64)
    S = np.asarray(z["start"], np.float64)
    outcome = np.asarray(z["outcome"], np.int64)
    ret = np.asarray(z["ret"], np.float64)
    seed = np.asarray(z["seed"], np.int64)
    inv = {v: k for k, v in OUTCOME_CODES.items()}
    out = []
    for i in range(len(off) - 1):
        a = A[off[i]:off[i + 1]]
        p = P[off[i]:off[i + 1], :2]
        n = len(a)
        Pj = np.vstack([S[i][None, :], p])
        v = (a[:, 0] + 1.0) * 0.5 * V_MAX
        w = a[:, 1] * OMEGA_MAX
        zs = float(np.sum(np.abs(np.diff(np.sign(a[:, 1]))) > 0)) if n >= 2 else float("nan")
        zg = float(gap_reversals(a[:, 1], GAP_TAU)) if n >= 2 else float("nan")
        jerk = float(np.mean(np.linalg.norm(np.diff(a, n=2, axis=0), axis=1))) if n >= 3 else float("nan")
        jw = float(np.mean(np.abs(np.diff(a[:, 1], n=2)))) if n >= 3 else float("nan")
        jv = float(np.mean(np.abs(np.diff(a[:, 0], n=2)))) if n >= 3 else float("nan")
        out.append(dict(i=i, seed=int(seed[i]), outcome=inv[int(outcome[i])], success=int(outcome[i]) == 0, timesteps=n,
                        length_m=float(np.sum(np.linalg.norm(np.diff(Pj, axis=0), axis=1))),
                        z_sign=(zs if math.isfinite(zs) else None), z_gap=(zg if math.isfinite(zg) else None),
                        sum_abs_domega=float(np.sum(np.abs(np.diff(w)))), sum_abs_dv=float(np.sum(np.abs(np.diff(v)))),
                        n_domega=max(0, n - 1), jerk=(jerk if math.isfinite(jerk) else None), jerk_w=(jw if math.isfinite(jw) else None),
                        jerk_v=(jv if math.isfinite(jv) else None), ret=float(ret[i])))
    return out


def aggregate(eps):
    n = len(eps)
    if n == 0:
        return dict(n=0)
    su = np.array([e["success"] for e in eps], bool)
    L = np.array([e["timesteps"] for e in eps], float)
    Pj = np.array([e["length_m"] for e in eps], float)

    def arr(k):
        return np.array([np.nan if e[k] is None else e[k] for e in eps], float)

    zs, zg, jk, jw, jv = arr("z_sign"), arr("z_gap"), arr("jerk"), arr("jerk_w"), arr("jerk_v")
    sw, sv = arr("sum_abs_domega"), arr("sum_abs_dv")
    nw = np.array([e["n_domega"] for e in eps], float)
    R = np.array([e["ret"] for e in eps], float)
    all_rows = np.ones(n, bool)

    def f(x):
        return float(x) if (x is not None and np.isfinite(x)) else None

    def rate(c, m):
        s = float(np.sum(L[m]))
        return 100.0 * float(np.nansum(c[m])) / s if (m.any() and s > 0) else None

    def pool(c, m):
        s = float(np.sum(nw[m]))
        return float(np.sum(c[m])) / s if (m.any() and s > 0) else None

    def mean(x, m):
        x = x[m]
        x = x[np.isfinite(x)]
        return float(np.mean(x)) if x.size else None

    return dict(
        n=n, n_success=int(su.sum()), success=float(su.mean()),
        collision=float(np.mean([e["outcome"] == "collision" for e in eps])),
        timeout=float(np.mean([e["outcome"] == "timeout" for e in eps])),
        step_mean_success=f(L[su].mean()) if su.any() else None,
        step_median_success=f(np.median(L[su])) if su.any() else None,
        step_mean_all=f(L.mean()), step_median_all=f(np.median(L)),
        time_to_goal_mean_s=f(L[su].mean() * DT) if su.any() else None,
        time_to_goal_median_s=f(np.median(L[su]) * DT) if su.any() else None,
        length_mean_success=f(Pj[su].mean()) if su.any() else None,
        length_median_success=f(np.median(Pj[su])) if su.any() else None,
        length_mean_all=f(Pj.mean()),
        Z_sign_100=rate(zs, su), Z_gap_100=rate(zg, su), Z_sign_100_all=rate(zs, all_rows), Z_gap_100_all=rate(zg, all_rows),
        domega_mean_success=pool(sw, su), domega_mean_all=pool(sw, all_rows),
        dv_mean_success=pool(sv, su), dv_mean_all=pool(sv, all_rows),
        jerk_mean_success=mean(jk, su), jerk_mean_all=mean(jk, all_rows),
        jerk_w_mean_success=mean(jw, su), jerk_w_mean_all=mean(jw, all_rows),
        jerk_v_mean_success=mean(jv, su), jerk_v_mean_all=mean(jv, all_rows),
        jerk_v_physical_mean_success=(None if mean(jv, su) is None else 0.5 * V_MAX * mean(jv, su)),
        return_mean=f(R.mean()), return_mean_success=f(R[su].mean()) if su.any() else None, return_sd=f(R.std()))


def from_npz(p):
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    eps = per_episode(d)
    return eps, aggregate(eps)
