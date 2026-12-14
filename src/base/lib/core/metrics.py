"""Evaluation of a frozen policy on a fixed-seed episode suite: success, collision, timeout, return, path length,
jerk, and the zigzag index (omega sign changes per 100 steps)."""
from __future__ import annotations

import paths  # noqa: F401

from typing import Any, Callable

import numpy as np

from stats_utils import iqm, stratified_bootstrap_ci, t_interval


def _nanmean(x) -> float:
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _nanstd(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.std(x)) if x.size else float("nan")


GAP_TAU = 0.2   # default gap-zigzag threshold (SWRR)


def _gap_reversals(omega, gap: float = GAP_TAU) -> int:
    """Count REAL omega sign reversals: |w| >= gap on both sides (SWRR, Markkula 2006)."""
    w = np.asarray(omega, float)
    n = 0
    for i in range(1, len(w)):
        if w[i - 1] * w[i] < 0.0 and min(abs(w[i - 1]), abs(w[i])) >= gap:
            n += 1
    return int(n)


def _lowpass(A: np.ndarray, hz: float, dt: float) -> np.ndarray:
    """2nd-order zero-phase Butterworth per action column; EMA fallback when scipy is missing /
    the episode is too short for filtfilt."""
    fs = 1.0 / dt
    wn = min(max(hz / (fs / 2.0), 1e-3), 0.99)          # Nyquist normalization, safe clamp
    try:
        from scipy.signal import butter, filtfilt
        b, a = butter(2, wn)
        if len(A) > 3 * max(len(b), len(a)):
            return np.stack([filtfilt(b, a, A[:, j]) for j in range(A.shape[1])], axis=1)
    except Exception:
        pass
    alpha = 1.0 - np.exp(-2.0 * np.pi * hz * dt)        # EMA fallback (coarse but monotone)
    out = np.empty_like(A)
    acc = A[0]
    for i in range(len(A)):
        acc = acc + alpha * (A[i] - acc)
        out[i] = acc
    return out


def _smooth_metrics(A: np.ndarray, gap_tau: float) -> dict[str, float]:
    """action_rate / zigzag / zigzag_gap / jerk from one action sequence (T,2)."""
    return dict(
        arate=float(np.mean(np.linalg.norm(np.diff(A, axis=0), axis=1))) if len(A) >= 2 else np.nan,
        zig=float(np.sum(np.abs(np.diff(np.sign(A[:, 1]))) > 0)) if len(A) >= 2 else np.nan,
        ziggap=float(_gap_reversals(A[:, 1], gap_tau)) if len(A) >= 2 else np.nan,
        jerk=float(np.mean(np.linalg.norm(np.diff(A, n=2, axis=0), axis=1))) if len(A) >= 3 else np.nan,
        jerk_v=float(np.mean(np.abs(np.diff(A[:, 0], n=2)))) if len(A) >= 3 else np.nan,
        jerk_w=float(np.mean(np.abs(np.diff(A[:, 1], n=2)))) if len(A) >= 3 else np.nan,
        nsteps=float(len(A)),
    )


def _pack_smooth(dicts: list[dict], ok: np.ndarray, suffix: str = "") -> dict[str, float]:
    """Aggregate per-episode smoothness metrics -> all/std/succ/succ_std (used by full_eval &
    offline recompute)."""
    def col(k):
        return np.array([d[k] for d in dicts], float) if dicts else np.array([np.nan])

    def m_succ(x):
        x = np.asarray(x, float)[ok] if len(x) == len(ok) else np.asarray([], float)
        return float(np.nanmean(x)) if (ok.any() and np.isfinite(x).any()) else float("nan")

    def s_succ(x):
        x = np.asarray(x, float)[ok] if len(x) == len(ok) else np.asarray([], float)
        x = x[np.isfinite(x)]
        return float(np.std(x)) if x.size else float("nan")

    out: dict[str, float] = {}
    for short, name in (("arate", "action_rate"), ("zig", "omega_zigzag"),
                        ("ziggap", "omega_zigzag_gap"), ("jerk", "jerk"),
                        ("jerk_v", "jerk_v"), ("jerk_w", "jerk_w")):
        v = col(short)
        out[f"{name}{suffix}"] = _nanmean(v)
        out[f"{name}{suffix}_std"] = _nanstd(v)
        out[f"{name}{suffix}_succ"] = m_succ(v)
        out[f"{name}{suffix}_succ_std"] = s_succ(v)
    # Computed from per-episode integer counts (full precision, no information lost). 1 scalar per run/checkpoint;
    # variance appears ACROSS SEEDS (aggregate_seeds), not across episodes.
    nsteps = col("nsteps")
    okm = ok if len(ok) == len(nsteps) else np.ones(len(nsteps), bool)

    def _pooled_rate(cnt, mask):
        n = float(np.nansum(cnt[mask])); s = float(np.nansum(nsteps[mask]))
        return (n / s) if s > 0 else float("nan")

    for short, name in (("zig", "omega_zigzag"), ("ziggap", "omega_zigzag_gap")):
        cnt = col(short)
        r_all = _pooled_rate(cnt, np.ones(len(cnt), bool))
        r_succ = _pooled_rate(cnt, okm) if okm.any() else float("nan")
        out[f"{name}_perstep{suffix}"] = r_all
        out[f"{name}_per100{suffix}"] = r_all * 100 if np.isfinite(r_all) else float("nan")
        out[f"{name}_perstep{suffix}_succ"] = r_succ
        out[f"{name}_per100{suffix}_succ"] = r_succ * 100 if np.isfinite(r_succ) else float("nan")
    for base in ("jerk", "jerk_v", "jerk_w"):
        for sfx in ("", "_succ"):
            k = f"{base}{suffix}{sfx}"
            jv = out.get(k)
            out[f"{base}_per100{suffix}{sfx}"] = (jv * 100) if (jv is not None and np.isfinite(jv)) else float("nan")
    return out


def full_eval(model, make_env, seed: int, episodes: int = 100, v_max: float = 0.5,
              zig_gap_tau: float = 0.2, lowpass_hz: float | None = None, dt: float = 0.2,
              obs_noise: float = 0.0,
              on_step: Callable[[dict], None] | None = None,
              should_stop: Callable[[], bool] | None = None,
              keep_actions: bool = False) -> dict[str, Any]:
    env = make_env(seed)
    rng_noise = np.random.default_rng(seed) if obs_noise else None
    ok_, coll_, tout_, steps_, ret_, mv_, ndisp_ = [], [], [], [], [], [], []
    raws, lps = [], []                              # per-episode smoothness metric dicts (raw & lp)
    ep_actions: list[np.ndarray] = []               # per-episode action sequences (when keep_actions)
    for ep in range(episodes):
        if should_stop is not None and should_stop():
            break
        obs, _ = env.reset()
        base = env.unwrapped
        start = base.pos.copy()
        acts = []
        done = term = trunc = False
        R, n = 0.0, 0
        while not done:
            ob = obs
            if rng_noise is not None:
                ob = np.asarray(obs, np.float32) + rng_noise.normal(
                    0.0, obs_noise, size=np.shape(obs)).astype(np.float32)
            a, _ = model.predict(ob, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            acts.append(np.asarray(a, float))
            R += float(r)
            n += 1
            done = term or trunc
            if on_step is not None:
                on_step(dict(episode=ep, step=n, pos=base.pos.copy(), theta=float(base.theta),
                             goal=base.goal.copy(), reward=float(r), done=done,
                             event=info.get("event"), action=np.asarray(a, float), env=base))
        A = np.array(acts)
        ok_.append(bool(info.get("is_success", False)))
        coll_.append(info.get("event") == "collision")
        tout_.append((not term) and trunc)
        steps_.append(n)
        ret_.append(R)
        mv_.append(float(np.mean((A[:, 0] + 1) * 0.5 * v_max)) if len(A) else np.nan)
        ndisp_.append(float(np.linalg.norm(base.pos - start)))
        if keep_actions:
            ep_actions.append(np.asarray(A, np.float32))
        raws.append(_smooth_metrics(A, zig_gap_tau))
        if lowpass_hz:
            lps.append(_smooth_metrics(_lowpass(A, lowpass_hz, dt), zig_gap_tau)
                       if len(A) >= 3 else dict(arate=np.nan, zig=np.nan, ziggap=np.nan, jerk=np.nan, jerk_v=np.nan, jerk_w=np.nan, nsteps=float(len(A))))

    ok = np.array(ok_, bool)

    def col(dicts, k):
        return np.array([d[k] for d in dicts], float) if dicts else np.array([np.nan])

    def m_succ(x):
        x = np.asarray(x, float)[ok] if len(x) == len(ok) else np.asarray([], float)
        return float(np.nanmean(x)) if (ok.any() and np.isfinite(x).any()) else float("nan")

    def s_succ(x):
        x = np.asarray(x, float)[ok] if len(x) == len(ok) else np.asarray([], float)
        x = x[np.isfinite(x)]
        return float(np.std(x)) if x.size else float("nan")

    res: dict[str, Any] = dict(
        episodes=int(ok.size),
        success=float(ok.mean()) if ok.size else float("nan"),
        collision=float(np.mean(coll_)) if coll_ else float("nan"),
        timeout=float(np.mean(tout_)) if tout_ else float("nan"),
        mean_return=_nanmean(ret_), return_std=_nanstd(ret_),
        mean_steps=_nanmean(steps_), mean_steps_std=_nanstd(steps_),
        mean_steps_succ=m_succ(np.array(steps_, float)), mean_steps_succ_std=s_succ(np.array(steps_, float)),
        mean_speed=_nanmean(mv_), net_disp=_nanmean(ndisp_),
        zig_gap_tau=float(zig_gap_tau),
        lowpass_hz=(float(lowpass_hz) if lowpass_hz else None),
        obs_noise=float(obs_noise),
    )
    res.update(_pack_smooth(raws, ok))
    if lowpass_hz:
        res.update(_pack_smooth(lps, ok, suffix="_lp"))
    res["raw"] = dict(success=ok, steps=np.array(steps_), ret=np.array(ret_, float),
                      collision=np.array(coll_, bool), timeout=np.array(tout_, bool),
                      zigzag=col(raws, "zig"), zigzag_gap=col(raws, "ziggap"),
                      jerk=col(raws, "jerk"), action_rate=col(raws, "arate"),
                      jerk_v=col(raws, "jerk_v"), jerk_w=col(raws, "jerk_w"))
    if keep_actions:
        res["episode_actions"] = ep_actions
    return res


# -------------------------------------------------------------------------------------
# OFFLINE lowpass: recompute the *_lp metrics from the stored FINAL eval action sequences
# (per-episode actions and success flags saved by the caller), without retraining or re-evaluating.
# -------------------------------------------------------------------------------------
def recompute_lowpass(final: dict, episode_actions, ep_success, hz: float, dt: float = 0.2,
                      gap_tau: float | None = None) -> dict[str, float]:
    """Update dict with new ``*_lp`` metrics for the final checkpoint, from the raw action sequences."""
    tau = float(gap_tau if gap_tau is not None
                else (final.get("zig_gap_tau") if final.get("zig_gap_tau") is not None else GAP_TAU))
    ok = np.asarray(ep_success, bool)
    lps = [(_smooth_metrics(_lowpass(np.asarray(A, float), hz, dt), tau)
            if len(A) >= 3 else dict(arate=np.nan, zig=np.nan, ziggap=np.nan, jerk=np.nan, jerk_v=np.nan, jerk_w=np.nan, nsteps=float(len(A))))
           for A in episode_actions]
    out = _pack_smooth(lps, ok, suffix="_lp")
    out["lowpass_hz"] = float(hz)
    return out


def apply_offline_lowpass(results: list[dict], hz: float, gap_tau: float | None = None) -> int:
    """Apply the offline lowpass to every result that has stored final action sequences.
    Modifies ``r['final']`` in place (*_lp keys + lowpass_hz); returns the number of runs updated."""
    n = 0
    for r in results:
        fin = r.get("final")
        use_best = bool(r.get("best_actions"))
        acts = r.get("best_actions") if use_best else r.get("final_actions")
        if not isinstance(fin, dict) or not acts:
            continue
        ok = r.get("best_ep_success") if use_best else r.get("final_ep_success")
        if ok is None:
            raw = fin.get("raw")
            ok = raw.get("success") if isinstance(raw, dict) else None
        if ok is None or len(ok) != len(acts):
            continue
        fin.update(recompute_lowpass(fin, acts, ok, hz,
                                     dt=float(r.get("dt") or 0.2), gap_tau=gap_tau))
        n += 1
    return n


# "Lower is better" metrics (bar/Pareto orientation).
LOWER_IS_BETTER = {"jerk", "jerk_succ", "jerk_lp", "jerk_lp_succ",
                   "jerk_v", "jerk_v_succ", "jerk_v_lp", "jerk_v_lp_succ",
                   "jerk_w", "jerk_w_succ", "jerk_w_lp", "jerk_w_lp_succ",
                   "omega_zigzag", "omega_zigzag_succ", "omega_zigzag_lp", "omega_zigzag_lp_succ",
                   "omega_zigzag_gap", "omega_zigzag_gap_succ",
                   "omega_zigzag_gap_lp", "omega_zigzag_gap_lp_succ",
                   "action_rate", "action_rate_succ", "collision", "timeout",
                   "mean_steps", "mean_steps_succ",
                   "omega_zigzag_perstep", "omega_zigzag_perstep_succ",
                   "omega_zigzag_per100", "omega_zigzag_per100_succ",
                   "omega_zigzag_gap_perstep", "omega_zigzag_gap_perstep_succ",
                   "omega_zigzag_gap_per100", "omega_zigzag_gap_per100_succ",
                   "jerk_per100", "jerk_per100_succ", "jerk_v_per100", "jerk_v_per100_succ",
                   "jerk_w_per100", "jerk_w_per100_succ"}

# Metric labels for axis titles.
METRIC_LABELS = {
    "success": "Success rate", "collision": "Collision rate", "timeout": "Timeout rate",
    "mean_return": "Avg reward (task)",
    "jerk_succ": "Jerk (success-only)", "jerk": "Jerk (all-ep)",
    "jerk_v_succ": "Jerk-v throttle (succ)", "jerk_v": "Jerk-v throttle (all-ep)",
    "jerk_w_succ": "Jerk-w steering (succ)", "jerk_w": "Jerk-w steering (all-ep)",
    "omega_zigzag_succ": "Zigzag (success-only)", "omega_zigzag": "Zigzag (all-ep)",
    "omega_zigzag_gap_succ": "Zigzag-gap τ (succ)", "omega_zigzag_gap": "Zigzag-gap τ (all)",
    "jerk_lp": "Jerk LP-filtered (all-ep)", "jerk_lp_succ": "Jerk LP-filtered (succ)",
    "jerk_v_lp": "Jerk-v LP (all-ep)", "jerk_w_lp": "Jerk-w LP (all-ep)",
    "omega_zigzag_lp_succ": "Zigzag LP-filtered (succ)",
    "omega_zigzag_gap_lp_succ": "Zigzag-gap LP (succ)",
    "action_rate_succ": "Action-rate (success-only)", "action_rate": "Action-rate (all-ep)",
    "mean_steps_succ": "Steps to goal (succ)", "mean_steps": "Steps (all-ep)",
    "mean_speed": "Mean speed", "net_disp": "Net displacement",
    "omega_zigzag_per100": "Zigzag /100 step (all-ep)", "omega_zigzag_per100_succ": "Zigzag /100 step (succ)",
    "omega_zigzag_perstep": "Zigzag /step (all-ep)", "omega_zigzag_perstep_succ": "Zigzag /step (succ)",
    "omega_zigzag_gap_per100": "Zigzag-gap /100 step (all-ep)", "omega_zigzag_gap_per100_succ": "Zigzag-gap /100 step (succ)",
    "omega_zigzag_gap_perstep": "Zigzag-gap /step (all-ep)", "omega_zigzag_gap_perstep_succ": "Zigzag-gap /step (succ)",
    "jerk_per100": "Jerk /100 step (all-ep)", "jerk_per100_succ": "Jerk /100 step (succ)",
    "jerk_v_per100": "Jerk-v /100 step (all-ep)", "jerk_v_per100_succ": "Jerk-v /100 step (succ)",
    "jerk_w_per100": "Jerk-w /100 step (all-ep)", "jerk_w_per100_succ": "Jerk-w /100 step (succ)",
}


def aggregate_seeds(values: list[float]) -> dict[str, float]:
    """Aggregate a per-seed metric: mean, std, IQM + bootstrap 95% CI."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if v.size == 0:
        return dict(mean=np.nan, std=np.nan, iqm=np.nan, ci_lo=np.nan, ci_hi=np.nan, n=0)
    mean, lo_t, hi_t, _ = t_interval(v)
    point, lo, hi = stratified_bootstrap_ci(v, agg=iqm)
    return dict(mean=float(np.mean(v)), std=float(np.std(v)), iqm=float(point),
                ci_lo=float(lo), ci_hi=float(hi), n=int(v.size),
                t_lo=float(lo_t), t_hi=float(hi_t))


def peak_aggregate(per_seed_curves, xs, metric: str = "success",
                   metrics: list[str] | None = None) -> dict[str, Any]:
    """PEAK checkpoint (argmax of the seed-mean ``metric``) + all metrics at that checkpoint."""
    runs = [c for c in per_seed_curves if c]
    if not runs:
        return {}
    L = min(len(c) for c in runs)
    if L == 0:
        return {}
    xs = list(xs)[:L]
    metrics = metrics or list(runs[0][0].keys())

    def _col(key):
        return np.array([[(np.nan if c[i].get(key) is None else float(c[i].get(key, np.nan)))
                          for i in range(L)] for c in runs], float)

    with np.errstate(all="ignore"):
        mean_curve = np.nanmean(_col(metric), axis=0)
    if not np.isfinite(mean_curve).any():
        return {}
    k = int(np.nanargmax(mean_curve))
    out: dict[str, Any] = {"peak_metric": metric, "peak_step": int(xs[k]),
                           "peak_eval_idx": int(k + 1), "peak": float(mean_curve[k]),
                           "peak_std": float(np.nanstd(_col(metric)[:, k]))}
    for key in metrics:
        colv = _col(key)[:, k]
        with np.errstate(all="ignore"):
            out[f"{key}_at_peak"] = float(np.nanmean(colv))
            out[f"{key}_at_peak_std"] = (float(np.nanstd(colv[np.isfinite(colv)]))
                                         if np.isfinite(colv).any() else float("nan"))
    return out
