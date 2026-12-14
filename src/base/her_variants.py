# -*- coding: utf-8 -*-
"""HER label builders for variants 2a/2b and a per-rollout label statistics logger. Installed at runtime into
ppo_her.HERPPO. Paper runs use the dense scheme without HER; this module is still loaded by the training path."""
from __future__ import annotations

import os
import csv
import math
import time

import numpy as np

NEW_VARIANTS = ("hist_m1", "hist_cut")
LOG_STATE = {"p": None}
HV_COLUMNS = ["update", "timesteps", "variant", "n_orig", "n_segment", "N_h", "n_merged", "frac_her", "n_minibatch_per_epoch",
              "adam_max", "n_adam", "stop_kl", "adam_cumulative", "n_collision_orig", "n_success_orig", "n_timeout_orig",
              "n_transition_collision_in_copy", "n_collision_labeled_pos", "n_collision_labeled_neg", "n_label_pos", "n_label_neg",
              "n_label_zero", "n_terminal_copy", "n_after_terminal_first_kept", "n_dropped_after_terminal",
              "n_segment_dropped", "n_dropped_only_collision", "n_dropped_initial_in_radius", "n_her_bootstrap",
              "check_identical_hist", "check_invariant", "n_float64_diff_radius", "sec_label"]


# ---------------------------------------------------------------------------------------------------------------
# per-step event logger (no RNG; only reads infos)
# ---------------------------------------------------------------------------------------------------------------
def _capture_class():
    from stable_baselines3.common.callbacks import BaseCallback

    class _EventCapture(BaseCallback):
        """per step: collision (event 'collision'), success (event 'goal'), timeout (TimeLimit.truncated), done."""

        def _on_rollout_start(self):
            self.col, self.succ, self.tr, self.dn = [], [], [], []

        def _on_step(self):
            inf = self.locals["infos"]
            self.col.append(np.array([i.get("event", "") == "collision" for i in inf], bool))
            self.succ.append(np.array([i.get("event", "") == "goal" for i in inf], bool))
            self.tr.append(np.array([bool(i.get("TimeLimit.truncated", False)) for i in inf], bool))
            self.dn.append(np.asarray(self.locals["dones"]).astype(bool).copy())
            return True

        def arrays(self):
            return np.stack(self.col), np.stack(self.succ), np.stack(self.tr), np.stack(self.dn)

    return _EventCapture


# ---------------------------------------------------------------------------------------------------------------
# label builder (pure numpy; segment order = original _build_her: env, then time)
# ---------------------------------------------------------------------------------------------------------------
def segments(starts):
    T, E = np.asarray(starts).shape
    out = []
    for e in range(E):
        seg = 0
        for t in range(1, T + 1):
            if t == T or starts[t, e] > 0.5:
                out.append((e, seg, t - 1))
                seg = t
    return out


def build_labels(variant, obs, acts, starts, ag, dg, col, size, r_goal, relabel):
    if variant not in ("hist", "hist_m1", "hist_cut"):
        raise ValueError(variant)
    Ho, Ha, Hr, Hd, idx, segs = [], [], [], [], [], []
    st = dict(n_segment=0, n_transition_collision_in_copy=0, n_collision_labeled_pos=0, n_collision_labeled_neg=0,
              n_after_terminal_first_kept=0, n_dropped_after_terminal=0, n_terminal_copy=0,
              n_float64_diff_radius=0)
    for (e, t0, t1) in segments(starts):
        st["n_segment"] += 1
        new_goal = ag[t1, e].copy()                                   # 'final' (= original _build_her)
        i0 = len(Ho)
        already_terminal = False
        for tt in range(t0, t1 + 1):
            o = obs[tt, e]
            pos = dg[tt, e] - o[12:14] * size                         # = original _build_her
            reached = np.linalg.norm(ag[tt, e] - new_goal) < r_goal   # = original _build_her (float32)
            r64 = float(np.linalg.norm(np.asarray(ag[tt, e], np.float64) - np.asarray(new_goal, np.float64))) < r_goal
            st["n_float64_diff_radius"] += int(bool(r64) != bool(reached))
            c = bool(col[tt, e])
            if variant == "hist":
                r, d = (1.0 if reached else 0.0), (1.0 if (reached or tt == t1) else 0.0)
            elif variant == "hist_m1":
                r, d = (1.0 if reached else 0.0), (1.0 if (reached or tt == t1) else 0.0)
                if c:
                    r, d = -1.0, 1.0
            else:                                                     # hist_cut: env task rule w.r.t. g'
                if c:
                    r, d = -1.0, 1.0
                elif reached:
                    r, d = 1.0, 1.0
                else:
                    r, d = 0.0, 0.0
            if already_terminal:
                st["n_after_terminal_first_kept"] += 1
            Ho.append(relabel(o, pos, new_goal))
            Ha.append(acts[tt, e])
            Hr.append(r)
            Hd.append(d)
            idx.append((tt, e))
            if c:
                st["n_transition_collision_in_copy"] += 1
                st["n_collision_labeled_pos"] += int(r > 0)
                st["n_collision_labeled_neg"] += int(r < 0)
            task_terminal = bool(reached) or c                       # actual terminal w.r.t. g'
            if task_terminal:
                st["n_terminal_copy"] += 1
                already_terminal = True
            if variant == "hist_cut" and d > 0.5:
                st["n_dropped_after_terminal"] += t1 - tt
                break
        if variant == "hist_cut" and Hd[-1] < 0.5:
            raise RuntimeError("[hv] hist_cut: segment (e=%d, %d..%d) without a terminal" % (e, t0, t1))
        segs.append((e, t0, t1, i0, len(Ho)))
    Hr_a = np.asarray(Hr, np.float32)
    st.update(N_h=len(Ho), n_label_pos=int(np.sum(Hr_a > 0.5)), n_label_neg=int(np.sum(Hr_a < -0.5)),
              n_label_zero=int(np.sum(np.abs(Hr_a) < 0.5)))
    return dict(Ho=Ho, Ha=Ha, Hr=Hr, Hd=Hd, idx=idx, seg=segs, st=st)


def finish_her(self, Ho, Ha, Hr, Hd):
    """= tail of the original HERPPO._build_her (verbatim): relabeled values & log-probs under the CURRENT policy,
    GAE reset at done."""
    import torch as th
    if not Ho:
        return None
    Ho = np.asarray(Ho, np.float32); Ha = np.asarray(Ha, np.float32)
    Hr = np.asarray(Hr, np.float32); Hd = np.asarray(Hd, np.float32)
    dev = self.device
    with th.no_grad():
        ot, at = th.as_tensor(Ho, device=dev), th.as_tensor(Ha, device=dev)
        values = self.policy.predict_values(ot).flatten().cpu().numpy()
        _, logp, _ = self.policy.evaluate_actions(ot, at)
        logp = logp.cpu().numpy()
    N = len(Hr); adv = np.zeros(N, np.float32); last_adv = last_val = 0.0
    g, lam = self.gamma, self.gae_lambda
    for i in range(N - 1, -1, -1):                                 # GAE per episode (reset at done)
        nonterm = 0.0 if Hd[i] > 0.5 else 1.0
        nxt = 0.0 if Hd[i] > 0.5 else last_val
        delta = Hr[i] + g * nxt * nonterm - values[i]
        last_adv = delta + g * lam * nonterm * (last_adv if nonterm else 0.0)
        adv[i] = last_adv; last_val = values[i]
    return Ho, Ha, logp.astype(np.float32), adv.astype(np.float32), (adv + values).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# invariants across variants on the same rollout data
# ---------------------------------------------------------------------------------------------------------------
def check_invariant(Lh, Lm, Lc, col, ag, r_goal):
    problems = []
    if len(Lh["Ho"]) != len(Lm["Ho"]) or Lh["idx"] != Lm["idx"]:
        problems.append("2a: length/index differs from hist")
        return problems
    for j, (t, e) in enumerate(Lh["idx"]):
        if not np.array_equal(Lh["Ho"][j], Lm["Ho"][j]) or not np.array_equal(Lh["Ha"][j], Lm["Ha"][j]):
            problems.append("2a: obs/action differs at j=%d" % j)
            break
        if bool(col[t, e]):
            if not (Lm["Hr"][j] == -1.0 and Lm["Hd"][j] == 1.0 and Lh["Hd"][j] == 1.0):
                problems.append("2a: collision transition j=%d is not -1/terminal" % j)
                break
        elif Lm["Hr"][j] != Lh["Hr"][j] or Lm["Hd"][j] != Lh["Hd"][j]:
            problems.append("2a: non-collision transition j=%d differs from hist" % j)
            break
    if len(Lh["seg"]) != len(Lc["seg"]):
        problems.append("2b: segment count differs")
        return problems
    for (sh, sc) in zip(Lh["seg"], Lc["seg"]):
        e, t0, t1, a0, a1 = sh
        e2, u0, u1, b0, b1 = sc
        if (e, t0, t1) != (e2, u0, u1):
            problems.append("2b: segments do not pair up")
            break
        g = ag[t1, e]
        k_term = None
        for k in range(t0, t1 + 1):
            if bool(col[k, e]) or np.linalg.norm(ag[k, e] - g) < r_goal:
                k_term = k
                break
        n_expected = (k_term - t0 + 1) if k_term is not None else None
        if n_expected is None or b1 - b0 != n_expected:
            problems.append("2b: segment copy length (e=%d,%d..%d) %s != first terminal %s" % (e, t0, t1, b1 - b0, n_expected))
            break
        for q in range(n_expected):
            jh, jc = a0 + q, b0 + q
            if not np.array_equal(Lh["Ho"][jh], Lc["Ho"][jc]) or not np.array_equal(Lh["Ha"][jh], Lc["Ha"][jc]):
                problems.append("2b: prefix obs/action differs")
                break
            k = t0 + q
            expected_r = -1.0 if bool(col[k, e]) else (1.0 if np.linalg.norm(ag[k, e] - g) < r_goal else 0.0)
            expected_d = 1.0 if q == n_expected - 1 else 0.0
            if Lc["Hr"][jc] != expected_r or Lc["Hd"][jc] != expected_d:
                problems.append("2b: copy reward/done j=%d (%s,%s) != task rule (%s,%s)" % (jc, Lc["Hr"][jc], Lc["Hd"][jc],
                                                                                            expected_r, expected_d))
                break
        if problems:
            break
    return problems


# ---------------------------------------------------------------------------------------------------------------
# installation into ppo_her.HERPPO (once per process)
# ---------------------------------------------------------------------------------------------------------------
def _adam(model):
    n = 0
    opt = model.policy.optimizer
    for grp in opt.param_groups:
        for p in grp["params"]:
            s = opt.state.get(p)
            if s and "step" in s:
                n = max(n, int(float(s["step"])))
    return n


def _write_row(p, row):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=HV_COLUMNS, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerow({k: row.get(k, "") for k in HV_COLUMNS})


def install(PH):
    if getattr(PH, "_hv_installed", False):
        return PH
    from stable_baselines3.common.callbacks import CallbackList
    EventCapture = _capture_class()
    H = PH.HERPPO
    PH.LABEL_HER = tuple(PH.LABEL_HER) + NEW_VARIANTS                 # set_her_label reads this module global
    learn0, build0, train0, ex0 = H.learn, H._build_her, H.train, H._excluded_save_params

    def learn_hv(self, total_timesteps, callback=None, **kw):
        if not getattr(self, "_hv_active", False):
            return learn0(self, total_timesteps, callback=callback, **kw)
        self._hv_ev = EventCapture()
        self._hv_n = 0
        callback = self._hv_ev if callback is None else CallbackList([callback, self._hv_ev])
        return learn0(self, total_timesteps, callback=callback, **kw)

    def build_her_hv(self, obs, acts, starts):
        if not getattr(self, "_hv_active", False):
            return build0(self, obs, acts, starts)
        lab = getattr(self, "her_label", "hist")
        t0 = time.perf_counter()
        col, succ, tr, dn = self._hv_ev.arrays()
        T, E = np.asarray(starts).shape
        if col.shape != (T, E):
            raise RuntimeError("[hv] event metadata %s != buffer %s" % (col.shape, (T, E)))
        for t in range(T - 1):                                        # collision/done -> start of the next episode
            if not np.array_equal(dn[t].astype(np.float32), np.asarray(starts[t + 1], np.float32)):
                raise RuntimeError("[hv] done[t] != episode_starts[t+1] (t=%d)" % t)
        if np.any(col & ~dn):
            raise RuntimeError("[hv] collision without done")
        base = dict(n_collision_orig=int(col.sum()), n_success_orig=int(succ.sum()), n_timeout_orig=int(tr.sum()), n_orig=T * E)
        if lab == "k":
            out = build0(self, obs, acts, starts)
            rk = dict(getattr(self, "_hk_pending", None) or {})
            nh = int(rk.get("N_h", 0))
            pos, neg = int(rk.get("n_label_pos_her", 0)), int(rk.get("n_label_neg_her", 0))
            st = dict(base, variant="k", n_segment=rk.get("n_segment"), N_h=nh, n_label_pos=pos, n_label_neg=neg,
                      n_label_zero=nh - pos - neg,
                      n_transition_collision_in_copy=rk.get("n_transition_collision_in_her"),
                      n_collision_labeled_pos=rk.get("n_collision_labeled_pos"),
                      n_collision_labeled_neg=rk.get("n_her_terminal_collision"),
                      n_terminal_copy=int(rk.get("n_her_terminal_success", 0)) + int(rk.get("n_her_terminal_collision", 0)),
                      n_after_terminal_first_kept=0,
                      n_dropped_after_terminal=rk.get("n_transition_clipped_after_terminal"),
                      n_segment_dropped=int(rk.get("n_dropped_only_collision", 0)) + int(rk.get("n_dropped_initial_in_radius", 0)),
                      n_dropped_only_collision=rk.get("n_dropped_only_collision"),
                      n_dropped_initial_in_radius=rk.get("n_dropped_initial_in_radius"),
                      n_her_bootstrap=rk.get("n_her_bootstrap"), check_identical_hist="", check_invariant="")
            self._hv_stat = st
            st["sec_label"] = round(time.perf_counter() - t0, 4)
            return out
        ag, dg = self._gc.arrays()
        rg, sz = float(self.goal_radius), self.size
        Lh = build_labels("hist", obs, acts, starts, ag, dg, col, sz, rg, self._relabel)
        Lm = build_labels("hist_m1", obs, acts, starts, ag, dg, col, sz, rg, self._relabel)
        Lc = build_labels("hist_cut", obs, acts, starts, ag, dg, col, sz, rg, self._relabel)
        problems = check_invariant(Lh, Lm, Lc, col, ag, rg)
        if problems:
            raise RuntimeError("[hv] TECHNICAL STOP label invariant: " + "; ".join(problems[:3]))
        check_ident = ""
        if lab == "hist":
            out = build0(self, obs, acts, starts)                     # ORIGINAL PATH
            mine = finish_her(self, Lh["Ho"], Lh["Ha"], Lh["Hr"], Lh["Hd"])
            same = (out is None and mine is None) or (out is not None and mine is not None and all(
                np.array_equal(a, b) for a, b in zip(out, mine)))
            if not same:
                raise RuntimeError("[hv] TECHNICAL STOP: 'hist' builder != original _build_her")
            check_ident = 1
            L = Lh
        else:
            L = Lm if lab == "hist_m1" else Lc
            out = finish_her(self, L["Ho"], L["Ha"], L["Hr"], L["Hd"])
        st = dict(base, variant=lab, **{k: v for k, v in L["st"].items()})
        st.update(n_segment_dropped=0, n_dropped_only_collision=0, n_dropped_initial_in_radius=0, n_her_bootstrap=0,
                  check_identical_hist=check_ident, check_invariant=1, sec_label=round(time.perf_counter() - t0, 4))
        self._hv_stat = st
        if getattr(self, "_hv_save_eval", False):
            self._hv_last = dict(obs=np.array(obs, copy=True), acts=np.array(acts, copy=True),
                                 starts=np.array(starts, copy=True), ag=ag.copy(), dg=dg.copy(), col=col.copy(),
                                 Lh=Lh, Lm=Lm, Lc=Lc, out=out, variant=lab)
        return out

    def train_hv(self):
        if not getattr(self, "_hv_active", False):
            return train0(self)
        a0 = _adam(self)
        self._hv_stat = None
        r = train0(self)
        a1 = _adam(self)
        st = dict(self._hv_stat or {})
        nh = int(st.get("N_h") or 0)
        n_merged = int(st.get("n_orig") or 0) + nh
        bs = int(self.batch_size)
        n_mb = int(math.ceil(n_merged / float(bs))) if n_merged else 0
        st.update(update=self._hv_n, timesteps=int(self.num_timesteps), n_merged=n_merged,
                  frac_her=(nh / float(n_merged) if n_merged else ""), n_minibatch_per_epoch=n_mb,
                  adam_max=int(self.n_epochs) * n_mb, n_adam=a1 - a0, adam_cumulative=a1,
                  stop_kl=int((a1 - a0) < int(self.n_epochs) * n_mb))
        self._hv_n += 1
        if LOG_STATE["p"]:
            _write_row(LOG_STATE["p"], st)
        return r

    def ex_hv(self):
        return ex0(self) + ["_hv_ev", "_hv_stat", "_hv_active", "_hv_n", "_hv_save_eval", "_hv_last"]

    H.learn, H._build_her, H.train, H._excluded_save_params = learn_hv, build_her_hv, train_hv, ex_hv
    PH._hv_installed = True
    PH._hv_orig = dict(learn=learn0, _build_her=build0, train=train0, _excluded_save_params=ex0)
    return PH
