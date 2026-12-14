"""Evaluation statistics: bootstrap confidence intervals, IQM, paired permutation test, Wilcoxon, normalized AUC."""
import numpy as np

try:
    from scipy import stats as _sps
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


# ----------------------------- basic intervals -----------------------------
def t_interval(x, confidence=0.95):
    """Mean and half-width of the two-sided t confidence interval for the mean.
    Returns (mean, lo, hi, halfwidth). Use for small-sample (>=2) seed aggregates."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(np.mean(x)) if n else np.nan
    if n < 2:
        return m, m, m, 0.0
    sd = float(np.std(x, ddof=1))
    se = sd / np.sqrt(n)
    if _HAS_SCIPY:
        tcrit = float(_sps.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    else:                       # normal approx fallback
        tcrit = 1.96
    hw = tcrit * se
    return m, m - hw, m + hw, hw


def iqm(x):
    """Interquartile mean: mean of the middle 50% (robust to outlier seeds)."""
    x = np.sort(np.asarray(x, float))
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    if n < 4:
        return float(np.mean(x))
    lo, hi = int(np.floor(n * 0.25)), int(np.ceil(n * 0.75))
    return float(np.mean(x[lo:hi]))


def stratified_bootstrap_ci(x, agg=iqm, reps=10000, confidence=0.95, rng=None):
    """Bootstrap CI for an aggregate statistic over runs (resample runs w/ replacement).
    Returns (point, lo, hi). 'point' is agg on the full sample."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(0) if rng is None else rng
    point = agg(x)
    if n < 2:
        return point, point, point
    boot = np.empty(reps)
    for b in range(reps):
        boot[b] = agg(x[rng.integers(0, n, n)])
    a = (1.0 - confidence) / 2.0
    return float(point), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


# ----------------------------- paired comparisons -----------------------------
def paired_permutation_test(a, b, reps=20000, rng=None, alternative="greater"):
    """Exact-ish paired permutation test on per-seed differences d=a-b via sign flips.
    H0: distribution of d is symmetric about 0. Returns (mean_diff, p_value).
    alternative: 'greater' (a>b), 'less', or 'two-sided'."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    n = len(d)
    if n == 0:
        return np.nan, np.nan
    obs = float(np.mean(d))
    rng = np.random.default_rng(0) if rng is None else rng
    # enumerate exactly if small, else sample sign flips
    if n <= 16:
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1   # (2^n, n) in {-1,1}
        stats = (signs * d[None, :]).mean(1)
    else:
        signs = rng.integers(0, 2, size=(reps, n)) * 2 - 1
        stats = (signs * d[None, :]).mean(1)
    if alternative == "greater":
        p = float(np.mean(stats >= obs - 1e-12))
    elif alternative == "less":
        p = float(np.mean(stats <= obs + 1e-12))
    else:
        p = float(np.mean(np.abs(stats) >= abs(obs) - 1e-12))
    return obs, p


def wilcoxon_paired(a, b, alternative="greater"):
    """Wilcoxon signed-rank paired test (scipy). Returns (statistic, p_value) or (nan,nan).
    alternative 'greater' means a>b."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 1 or np.allclose(a, b):
        return np.nan, np.nan
    if not _HAS_SCIPY:
        return np.nan, np.nan
    try:
        res = _sps.wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return np.nan, np.nan


def probability_of_improvement(a, b, rng=None, reps=10000):
    """P(X_a > X_b) over independent draws from the two seed populations (rliable metric),
    with ties counted as 0.5. Returns (point, lo, hi) via bootstrap over seeds."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan

    def _poi(aa, bb):
        cmp = aa[:, None] - bb[None, :]
        return float((np.sum(cmp > 0) + 0.5 * np.sum(cmp == 0)) / cmp.size)

    point = _poi(a, b)
    rng = np.random.default_rng(0) if rng is None else rng
    boot = np.empty(reps)
    for i in range(reps):
        boot[i] = _poi(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))])
    return point, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


# ----------------------------- curve-based metrics -----------------------------
def normalized_auc(curve, xs=None):
    """Trapezoidal area under a (success-rate vs steps) curve, normalized to [0,1] by the
    x-range. A budget-matched sample-efficiency metric: higher = learns more, sooner."""
    y = np.asarray(curve, float)
    x = np.arange(len(y), dtype=float) if xs is None else np.asarray(xs, float)
    if len(y) < 2:
        return float(y.mean()) if len(y) else np.nan
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def steps_to_threshold(curve, xs, threshold, interpolate=True):
    """Jensen-SAFE: first x at which a SINGLE-SEED curve reaches `threshold`.
    Returns np.inf if never reached (right-censored). Linear interpolation between
    eval points by default. Apply this PER SEED, then aggregate the resulting array."""
    y = np.asarray(curve, float); x = np.asarray(xs, float)
    above = np.where(y >= threshold)[0]
    if len(above) == 0:
        return np.inf
    i = int(above[0])
    if i == 0 or not interpolate:
        return float(x[i])
    y0, y1, x0, x1 = y[i - 1], y[i], x[i - 1], x[i]   # interpolate crossing
    if y1 == y0:
        return float(x1)
    frac = (threshold - y0) / (y1 - y0)
    return float(x0 + frac * (x1 - x0))


def summarize_steps_to_threshold(per_seed_steps, budget):
    """Aggregate per-seed steps-to-threshold with explicit right-censoring handling.
    Returns dict: n_reached, n_total, frac_reached, median_all (censored->budget),
    mean_reached, iqm_reached. NEVER computes the metric from a mean curve."""
    s = np.asarray(per_seed_steps, float)
    n = len(s)
    reached = s[np.isfinite(s)]
    censored_filled = np.where(np.isfinite(s), s, float(budget))
    return dict(
        n_reached=int(len(reached)), n_total=int(n),
        frac_reached=float(len(reached) / n) if n else np.nan,
        median_all_censored=float(np.median(censored_filled)) if n else np.nan,
        mean_reached=float(np.mean(reached)) if len(reached) else np.inf,
        iqm_reached=iqm(reached) if len(reached) else np.inf,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # smoke test: A clearly > B
    A = np.array([0.8, 0.85, 0.78, 0.9, 0.82, 0.88])
    B = np.array([0.6, 0.65, 0.55, 0.7, 0.62, 0.6])
    print("t_interval(A):", [round(v, 4) for v in t_interval(A)])
    print("IQM(A):", round(iqm(A), 4), "| boot CI:", [round(v, 4) for v in stratified_bootstrap_ci(A, rng=rng)])
    print("perm A>B:", [round(v, 5) for v in paired_permutation_test(A, B, rng=rng)])
    print("wilcoxon A>B:", [round(v, 5) if np.isfinite(v) else v for v in wilcoxon_paired(A, B)])
    print("P(A>B):", [round(v, 4) for v in probability_of_improvement(A, B, rng=rng)])
    # steps-to-threshold Jensen demo
    xs = np.array([0, 1, 2, 3, 4, 5]) * 30000.0
    c1 = np.array([0, 0, 0.2, 0.6, 0.8, 0.9]); c2 = np.array([0, 0.5, 0.9, 0.9, 0.9, 0.9])
    s1 = steps_to_threshold(c1, xs, 0.5); s2 = steps_to_threshold(c2, xs, 0.5)
    mean_curve = (c1 + c2) / 2
    s_meancurve = steps_to_threshold(mean_curve, xs, 0.5)
    per_seed_mean = np.mean([s1, s2])
    print(f"steps@0.5  seed1={s1:.0f} seed2={s2:.0f}  per-seed-mean={per_seed_mean:.0f} "
          f"vs from-mean-curve={s_meancurve:.0f}  (Jensen gap demo)")
    print("AUC c1:", round(normalized_auc(c1, xs), 4), "AUC c2:", round(normalized_auc(c2, xs), 4))
    print("summarize:", summarize_steps_to_threshold([s1, s2, np.inf], budget=150000))
