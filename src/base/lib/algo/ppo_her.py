"""On-policy PPO + HER (Crowder et al., 2024): HER-relabeled transitions are added to the rollout data, then a single
PPO update runs on the combined set."""
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
import csv
import math
import os
import time

LABEL_HER = ("hist", "k")                                                                    # her_label choices
HK_K_PROGRESS = 0.1                                                                           # = nav_env_fwd 0.1*(d_pre-d_post)
HK_SUPPORT_EXTRA = 0.05                                                                   # _free(g', r_goal + 0.05) (logged only)
# CSV columns of per-rollout Hk label statistics (file: train.her_path)
HK_COLUMNS = [
    "update", "timesteps", "her_label", "n_orig", "N_h", "n_merged", "frac_her_merged",
    "n_minibatch_per_epoch", "size_minibatch_last", "adam_max", "n_adam", "stop_kl_inferred",
    "adam_cumulative_before", "adam_cumulative_after",
    "n_segment", "n_segment_used", "n_dropped_only_collision", "n_dropped_initial_in_radius",
    "n_transition_clipped_after_terminal", "n_her_terminal_success", "n_her_terminal_collision",
    "n_her_bootstrap", "n_boot_timeout", "n_boot_limit_rollout", "n_boot_final_real_not_terminal",
    "n_label_pos_her", "n_label_neg_her", "frac_label_pos_her", "n_label_pos_orig", "frac_label_pos_merged",
    "n_transition_collision_in_her", "n_collision_labeled_pos",                                 # must be 0 for Hk
    "n_segment_final_collision", "n_segment_final_success", "n_segment_final_timeout", "n_segment_final_limit_rollout",
    "n_goal_check_support", "n_goal_outside_support", "frac_goal_outside_support",                   # logged only
    "dist_goal_initial_mean", "dist_goal_initial_min", "dist_goal_initial_max", "n_dist_goal_initial_below_7m",
    "n_orig_success", "n_orig_collision", "n_orig_timeout",
    "v_her_mean", "adv_her_mean", "adv_her_sd", "ret_her_mean", "n_check_reward_meta", "sec_build",
]


def hk_wrap_angle(x):
    """= core/obs_noise.py wrap_angle (radians to [-pi, pi))."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def hk_task_reward(p_pre, p_post, g, collision, R, P, r_goal, k=HK_K_PROGRESS):
    """TASK reward & terminal w.r.t. goal g, float64 positions, order = FwdLidarNavEnv.step: collision -> (-1, terminal)
    takes precedence; ||g - p_post|| < r_goal -> (+1, terminal); otherwise P + R*k*(||g - p_pre|| - ||g - p_post||),
    nonterminal. -> (reward, terminal, kind)"""
    g = np.asarray(g, np.float64)
    d_post = np.linalg.norm(g - np.asarray(p_post, np.float64))
    if bool(collision):
        return -1.0, True, "collision"
    if d_post < r_goal:
        return 1.0, True, "success"
    r = float(P)
    if R:
        r += k * (np.linalg.norm(g - np.asarray(p_pre, np.float64)) - d_post)
    return float(r), False, "nonterminal"


def hk_relabel_obs(o, g_orig, g_new, size):
    """relabeled obs: goal vector o_g + (g' - g)/S (float64 then float32) -> the noise residual is KEPT; lidar 0-9,
    previous action 10-11, heading 14 unchanged; bearing 15 = wrap(atan2(o13', o12') - o14*pi)/pi."""
    o2 = np.array(o, dtype=np.float32, copy=True)
    shift = (np.asarray(g_new, np.float64) - np.asarray(g_orig, np.float64)) / float(size)
    o2[12] = float(o[12]) + float(shift[0])
    o2[13] = float(o[13]) + float(shift[1])
    o2[15] = hk_wrap_angle(np.arctan2(float(o2[13]), float(o2[12])) - float(o2[14]) * np.pi) / np.pi
    return o2


def hk_segments(starts):
    starts = np.asarray(starts)
    T, E = starts.shape
    out = []
    for e in range(E):
        t0 = 0
        for t in range(1, T + 1):
            if t == T or starts[t, e] > 0.5:
                out.append((e, t0, t - 1))
                t0 = t
    return out


def hk_build(obs, acts, starts, M, R, P, size, r_goal, support_fn=None, goal_strategy=None):
    T, E = np.asarray(starts).shape
    O, A, Rw, Tm, TE, SEG, SEGG, SEGTE, BOOT = [], [], [], [], [], [], [], [], []
    st = dict(n_segment=0, n_dropped_only_collision=0, n_dropped_initial_in_radius=0, n_segment_used=0,
              n_transition_clipped_after_terminal=0, n_her_terminal_success=0, n_her_terminal_collision=0,
              n_her_bootstrap=0, n_boot_timeout=0, n_boot_limit_rollout=0, n_boot_final_real_not_terminal=0,
              n_segment_final_collision=0, n_segment_final_success=0, n_segment_final_timeout=0,
              n_segment_final_limit_rollout=0, n_goal_outside_support=0, n_goal_check_support=0,
              n_dist_goal_initial_below_7m=0, n_transition_collision_in_her=0, n_collision_labeled_pos=0)
    dist = []
    for (e, t0, t1) in hk_segments(starts):
        st["n_segment"] += 1
        if bool(M["done"][t1, e]):                                                           # segment end type (real)
            if bool(M["collision"][t1, e]):
                st["n_segment_final_collision"] += 1
            elif bool(M["success"][t1, e]):
                st["n_segment_final_success"] += 1
            else:
                st["n_segment_final_timeout"] += 1
        else:
            st["n_segment_final_limit_rollout"] += 1
        if goal_strategy is None:                                                            # 'final' Hk
            g = None
            for t in range(t1, t0 - 1, -1):                                                  # last non-collision transition
                if not bool(M["collision"][t, e]):
                    g = np.array(M["p_post"][t, e], np.float64, copy=True)
                    break
            if g is None:                                                                    # collision-only segment
                st["n_dropped_only_collision"] += 1
                continue
        else:                                                                                # tests only
            g = np.asarray(goal_strategy(M, e, t0, t1), np.float64)
        d0 = float(np.linalg.norm(g - np.asarray(M["p_pre"][t0, e], np.float64)))
        if d0 < r_goal:                                                                      # start already in radius
            st["n_dropped_initial_in_radius"] += 1
            continue
        if support_fn is not None:                                                       # logged only
            st["n_goal_check_support"] += 1
            if not support_fn(g):
                st["n_goal_outside_support"] += 1
        dist.append(d0)
        if d0 < 7.0:
            st["n_dist_goal_initial_below_7m"] += 1
        row = []
        for t in range(t0, t1 + 1):                                                          # cut at the first terminal
            r, term, kind = hk_task_reward(M["p_pre"][t, e], M["p_post"][t, e], g, M["collision"][t, e],
                                            R, P, r_goal)
            row.append((t, r, term, kind))
            if term:
                break
        st["n_segment_used"] += 1
        st["n_transition_clipped_after_terminal"] += (t1 - t0 + 1) - len(row)
        SEG.append(len(O))
        SEGG.append(g.copy())
        SEGTE.append((e, t0, t1))
        for (t, r, term, kind) in row:
            O.append(hk_relabel_obs(obs[t, e], M["goal"][t, e], g, size))
            A.append(np.asarray(acts[t, e], np.float32))
            Rw.append(r)
            Tm.append(term)
            TE.append((t, e))
            if term and kind == "success":
                st["n_her_terminal_success"] += 1
            if term and kind == "collision":
                st["n_her_terminal_collision"] += 1
            if bool(M["collision"][t, e]):
                st["n_transition_collision_in_her"] += 1
                if r > 0:
                    st["n_collision_labeled_pos"] += 1
        t_last, _r, term_last, _j = row[-1]
        if term_last:                                                                       # virtual terminal: no bootstrap
            BOOT.append(None)
            continue
        if t_last != t1:
            raise RuntimeError("[hbp] Hk: relabel stopped before the segment end without a terminal")
        st["n_her_bootstrap"] += 1
        if bool(M["done"][t1, e]):
            if bool(M["truncated"][t1, e]):                                                  # timeout -> V(s_T relabel)
                boot_kind = "timeout"
                st["n_boot_timeout"] += 1
            else:                                                                            # real end, not a g' terminal
                boot_kind = "final_episode_real_not_terminal_g"
                st["n_boot_final_real_not_terminal"] += 1
            ob = hk_relabel_obs(M["obs_terminal"][(t1, e)], M["goal"][t1, e], g, size)        # obs before auto-reset
        elif t1 == M["T"] - 1:                                                               # rollout end -> V(s_next relabel)
            boot_kind = "limit_rollout"
            st["n_boot_limit_rollout"] += 1
            ob = hk_relabel_obs(M["final_obs"][e], M["goal_final"][e], g, size)
        else:
            raise RuntimeError("[hbp] Hk: inconsistent metadata (segment ends without done/rollout limit, e=%d t1=%d)"
                               % (e, t1))
        BOOT.append((boot_kind, ob))
    st.update(dist_goal_initial_mean=(float(np.mean(dist)) if dist else float("nan")),
              dist_goal_initial_min=(float(np.min(dist)) if dist else float("nan")),
              dist_goal_initial_max=(float(np.max(dist)) if dist else float("nan")),
              frac_goal_outside_support=(st["n_goal_outside_support"] / st["n_goal_check_support"]
                                      if st["n_goal_check_support"] else float("nan")))
    st["N_h"] = len(O)
    D, Ad = np.asarray(obs).shape[-1], np.asarray(acts).shape[-1]
    return dict(obs=(np.asarray(O, np.float32) if O else np.zeros((0, D), np.float32)),
                act=(np.asarray(A, np.float32) if A else np.zeros((0, Ad), np.float32)),
                r=np.asarray(Rw, np.float64), term=np.asarray(Tm, bool), te=TE, seg_ptr=SEG,
                seg_goal=SEGG, seg_te0=SEGTE, boot=BOOT, summary=st)


def hk_gae(r, term, values, seg_ptr, v_boot, gamma, lam):
    """GAE per segment (float64). term can only occur at the last transition of a segment; a nonterminal last
    transition uses v_boot[s] (V(relabeled bootstrap obs)); None -> error."""
    N = len(r)
    adv = np.zeros(N, np.float64)
    ptr = list(seg_ptr) + [N]
    for s in range(len(seg_ptr)):
        a, b = ptr[s], ptr[s + 1]
        last = 0.0
        for i in range(b - 1, a - 1, -1):
            if term[i]:                                                                      # terminal: no bootstrap
                last = float(r[i]) - float(values[i])
            else:
                if i + 1 < b:
                    nxt, carry = float(values[i + 1]), last
                else:
                    if v_boot[s] is None:
                        raise RuntimeError("[hbp] Hk: nonterminal last transition without a bootstrap value")
                    nxt, carry = float(v_boot[s]), 0.0
                last = (float(r[i]) + gamma * nxt - float(values[i])) + gamma * lam * carry
            adv[i] = last
    return adv


class _MetaHk(BaseCallback):
    """physical metadata per transition (t, e) for Hk: p_pre/p_post/goal float64, collision (`collision`)/success
    (`success`)/terminated/truncated/done, terminal obs BEFORE auto-reset, obs & goal at the end of the rollout. NO RNG
    and does NOT change transitions (only reads info/locals/env attributes). Checks at every step (TECHNICAL STOP on
    failure): goal fixed within an episode; event <-> terminated; truncated -> done; env pos == achieved_goal when not
    done; float32(hk_task_reward(p_pre, p_post, g, collision, R, P)) == env reward (before SB3's timeout bootstrap)."""

    def __init__(self, r_goal, size):
        super().__init__(verbose=0)
        self.r_goal, self.size = float(r_goal), float(size)
        self.R, self.P = None, None
        self.n_reward_checks = 0
        self.L = None

    def _basis(self):
        return [e.unwrapped for e in self.model.get_env().envs]

    def _on_training_start(self):
        B = self._basis()
        dp = {bool(b.dense_progress) for b in B}
        sp = {float(b.step_penalty) for b in B}
        rg = {float(b.goal_radius) for b in B}
        sz = {float(b.size) for b in B}
        if len(dp) != 1 or len(sp) != 1 or rg != {self.r_goal} or sz != {self.size}:
            raise RuntimeError("[hbp] _MetaHk: env settings not uniform / model mismatch (dense %s, P %s, r_goal %s, "
                               "size %s)" % (dp, sp, rg, sz))
        self.R, self.P = (1 if dp.pop() else 0), sp.pop()

    def _on_rollout_start(self):
        B = self._basis()
        self.cur_pos = np.array([np.asarray(b.pos, np.float64) for b in B], np.float64)
        self.cur_goal = np.array([np.asarray(b.goal, np.float64) for b in B], np.float64)
        self.L = dict(p_pre=[], p_post=[], goal=[], collision=[], success=[], terminated=[], truncated=[], done=[],
                      obs_pol=[], ep_start=[])
        self.obs_terminal = {}
        self.final_obs = None

    def _on_step(self):
        loc = self.locals
        infos, dones, rewards = loc["infos"], np.asarray(loc["dones"]), np.asarray(loc["rewards"])
        B = self._basis()
        E = len(B)
        t = len(self.L["p_pre"])
        pp, pq, gg = self.cur_pos.copy(), np.zeros((E, 2)), np.zeros((E, 2))
        tab, succ, term, trunc = (np.zeros(E, bool) for _ in range(4))
        for e in range(E):
            inf = infos[e]
            ag = np.asarray(inf["achieved_goal"], np.float64)
            dg = np.asarray(inf["desired_goal"], np.float64)
            if not np.array_equal(dg, self.cur_goal[e]):
                raise RuntimeError("[hbp] _MetaHk: goal changed mid-episode (t=%d e=%d)" % (t, e))
            ev = inf.get("event", "")
            tr = bool(inf.get("TimeLimit.truncated", False))
            d = bool(dones[e])
            te_ = d and not tr
            if te_ != (ev in ("collision", "goal")):
                raise RuntimeError("[hbp] _MetaHk: terminated does not match event (t=%d e=%d ev=%r)" % (t, e, ev))
            if tr and not d:
                raise RuntimeError("[hbp] _MetaHk: truncated without done")
            pq[e], gg[e] = ag, dg
            tab[e], succ[e], term[e], trunc[e] = ev == "collision", ev == "goal", te_, tr
            r64, t_h, _j = hk_task_reward(pp[e], ag, dg, ev == "collision", self.R, self.P, self.r_goal)
            if np.float32(r64) != np.float32(rewards[e]) or t_h != te_:
                raise RuntimeError("[hbp] _MetaHk: task reward/terminal (g'=g) != env (t=%d e=%d: %r vs %r)"
                                   % (t, e, r64, float(rewards[e])))
            self.n_reward_checks += 1
            if d:                                                                            # terminal obs BEFORE auto-reset
                self.obs_terminal[(t, e)] = np.array(inf["terminal_observation"], np.float32, copy=True)
            self.cur_pos[e] = np.asarray(B[e].pos, np.float64)                              # p_pre of the next step
            self.cur_goal[e] = np.asarray(B[e].goal, np.float64)
            if not d and not np.array_equal(self.cur_pos[e], ag):
                raise RuntimeError("[hbp] _MetaHk: env pos != achieved_goal without reset (t=%d e=%d)" % (t, e))
        self.L["p_pre"].append(pp); self.L["p_post"].append(pq); self.L["goal"].append(gg)
        self.L["collision"].append(tab); self.L["success"].append(succ); self.L["terminated"].append(term)
        self.L["truncated"].append(trunc); self.L["done"].append(dones.astype(bool).copy())
        self.L["obs_pol"].append(np.array(self.model._last_obs, np.float32, copy=True))
        self.L["ep_start"].append(np.asarray(self.model._last_episode_starts).astype(np.float32).copy())
        self.final_obs = np.array(loc["new_obs"], np.float32, copy=True)
        return True

    def as_arrays(self, obs, starts):
        """metadata dict (T, E, ...) + alignment check with the rollout buffer (obs & episode_starts bit-identical)."""
        M = {k: np.stack(v) for k, v in self.L.items()}
        T = M["p_pre"].shape[0]
        if T != np.asarray(starts).shape[0]:
            raise RuntimeError("[hbp] _MetaHk: metadata length %d != buffer %d" % (T, np.asarray(starts).shape[0]))
        if not np.array_equal(M["obs_pol"], np.asarray(obs, np.float32)):
            raise RuntimeError("[hbp] _MetaHk: metadata obs not aligned with the buffer")
        if not np.array_equal(M["ep_start"], np.asarray(starts, np.float32)):
            raise RuntimeError("[hbp] _MetaHk: metadata episode_starts not aligned with the buffer")
        for t in range(T - 1):
            if not np.array_equal(M["done"][t].astype(np.float32), np.asarray(starts[t + 1], np.float32)):
                raise RuntimeError("[hbp] _MetaHk: done[t] != episode_starts[t+1] (t=%d)" % t)
        M["T"] = T
        M["obs_terminal"] = dict(self.obs_terminal)
        M["final_obs"] = self.final_obs.copy()
        M["goal_final"] = self.cur_goal.copy()
        M["R"], M["P"] = self.R, self.P
        return M


class _GoalCapture(BaseCallback):
    def _on_rollout_start(self):
        self.ag_list, self.dg_list = [], []

    def _on_step(self):
        infos = self.locals["infos"]
        self.ag_list.append(np.array([i.get("achieved_goal", (0.0, 0.0)) for i in infos], np.float32))
        self.dg_list.append(np.array([i.get("desired_goal", (0.0, 0.0)) for i in infos], np.float32))
        return True

    def arrays(self):
        return np.stack(self.ag_list), np.stack(self.dg_list)          # (T, E, 2)


class HERPPO(PPO):
    def __init__(self, *args, size=10.0, goal_radius=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = size
        self.goal_radius = goal_radius
        self._gc = None
        self.her_label = "hist"
        self.her_log = None          # CSV path for per-rollout label statistics ('k' only); None = not written
        self._hk_meta = None           # _MetaHk callback ('k' only)
        self._hk_pending = None          # last rollout statistics row, written after train() (after the last Adam step)
        self._hk_n_updates = 0
        self._hk_history = []          # all statistics rows (in memory; for tests)
        self._hk_keep_detail = False    # True -> keep details of the last build in _hk_last (unit tests)
        self._hk_last = None
        self._hk_goal_strategy = None

    def set_her_label(self, label, log_enabled=None):
        if label not in LABEL_HER:
            raise ValueError("[hbp] unknown her_label: %r (choices %s)" % (label, LABEL_HER))
        self.her_label = label
        self.her_log = log_enabled
        return self

    def _excluded_save_params(self):
        x = super()._excluded_save_params() + ["her_log", "_hk_meta", "_hk_pending", "_hk_n_updates",
                                                "_hk_history", "_hk_keep_detail", "_hk_last",
                                                "_hk_goal_strategy"]
        return x + (["her_label"] if getattr(self, "her_label", "hist") == "hist" else [])

    def learn(self, total_timesteps, callback=None, **kwargs):
        self._gc = _GoalCapture()
        callback = self._gc if callback is None else CallbackList([callback, self._gc])
        if getattr(self, "her_label", "hist") != "k":                                       # label 'hist': plain HERPPO path
            return super().learn(total_timesteps, callback=callback, **kwargs)
        self._hk_meta = _MetaHk(self.goal_radius, self.size)                                 # label 'k' (Hk)
        callback = CallbackList([callback, self._hk_meta])
        outcome = super().learn(total_timesteps, callback=callback, **kwargs)
        self._hk_flush_pending()                                                               # last rollout row
        return outcome

    def _relabel(self, o, pos, new_goal):
        o = o.copy()
        theta = float(o[14] * np.pi)
        gv = new_goal - pos
        bearing = (np.arctan2(gv[1], gv[0]) - theta + np.pi) % (2 * np.pi) - np.pi
        o[12] = gv[0] / self.size; o[13] = gv[1] / self.size; o[15] = bearing / np.pi
        return o

    def _build_her(self, obs, acts, starts):
        """Return relabeled (obs, act, old_log_prob, advantage, return) computed
        under the CURRENT policy, or None if no transitions."""
        if getattr(self, "her_label", "hist") == "k":                                       # label 'k' (Hk)
            return self._build_her_k(obs, acts, starts)
        ag, dg = self._gc.arrays()
        T, E = starts.shape
        Ho, Ha, Hr, Hd = [], [], [], []
        for e in range(E):
            seg = 0
            for t in range(1, T + 1):
                if t == T or starts[t, e] > 0.5:                       # episode segment [seg, t-1]
                    t0, t1 = seg, t - 1
                    new_goal = ag[t1, e].copy()                        # 'final' strategy
                    for tt in range(t0, t1 + 1):
                        o = obs[tt, e]
                        pos = dg[tt, e] - o[12:14] * self.size
                        reached = np.linalg.norm(ag[tt, e] - new_goal) < self.goal_radius
                        Ho.append(self._relabel(o, pos, new_goal))
                        Ha.append(acts[tt, e])
                        Hr.append(1.0 if reached else 0.0)
                        Hd.append(1.0 if (reached or tt == t1) else 0.0)
                    seg = t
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

    def _hk_count_adam(self):
        """cumulative Adam steps = optimizer state 'step' (max over parameters); read-only."""
        n = 0
        opt = self.policy.optimizer
        for grp in opt.param_groups:
            for p in grp["params"]:
                st = opt.state.get(p)
                if st and "step" in st:
                    n = max(n, int(float(st["step"])))
        return n

    def _hk_flush_pending(self):
        row = self._hk_pending
        if row is None:
            return
        self._hk_pending = None
        ses = self._hk_count_adam()
        row["adam_cumulative_after"] = ses
        row["n_adam"] = ses - int(row["adam_cumulative_before"])
        row["stop_kl_inferred"] = int(row["n_adam"] < int(row["adam_max"]))
        self._hk_history.append(row)
        if self.her_log:
            p = self.her_log
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
            new = not os.path.exists(p)
            with open(p, "a", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=HK_COLUMNS, extrasaction="ignore")
                if new:
                    wr.writeheader()
                wr.writerow({k: row.get(k, "") for k in HK_COLUMNS})

    def _build_her_k(self, obs, acts, starts):
        t_start = time.perf_counter()
        self._hk_flush_pending()                                                               # previous rollout row
        if self._hk_meta is None or self._hk_meta.L is None:
            raise RuntimeError("[hbp] her_label 'k' without _MetaHk metadata (HERPPO learn() not used?)")
        M = self._hk_meta.as_arrays(obs, starts)                                                 # + buffer sync check
        env0 = self._hk_meta._basis()[0]
        rg = float(self.goal_radius)
        fs = None
        if hasattr(env0, "_free"):                                                           # reset support: logged only
            fs = (lambda g, _e=env0, _c=rg + HK_SUPPORT_EXTRA: bool(_e._free(np.asarray(g, np.float64), _c)))
        H = hk_build(obs, acts, starts, M, M["R"], M["P"], self.size, rg, support_fn=fs,
                     goal_strategy=self._hk_goal_strategy)
        st = H["summary"]
        N_h = int(st["N_h"])
        n_orig = int(np.asarray(starts).shape[0] * np.asarray(starts).shape[1])
        n_merged, bs = n_orig + N_h, int(self.batch_size)
        n_mb = int(math.ceil(n_merged / float(bs)))
        n_pos, n_neg = int(np.sum(H["r"] > 0.5)), int(np.sum(H["r"] < -0.5))
        n_pos_orig = int(np.sum(M["success"]))                                                # real-stream reward +1
        nan = float("nan")
        row = dict(update=self._hk_n_updates, timesteps=int(self.num_timesteps), her_label="k", n_orig=n_orig,
                   N_h=N_h, n_merged=n_merged, frac_her_merged=N_h / float(n_merged), n_minibatch_per_epoch=n_mb,
                   size_minibatch_last=n_merged - (n_mb - 1) * bs, adam_max=int(self.n_epochs) * n_mb,
                   adam_cumulative_before=self._hk_count_adam(),
                   n_label_pos_her=n_pos, n_label_neg_her=n_neg,
                   frac_label_pos_her=(n_pos / float(N_h) if N_h else nan), n_label_pos_orig=n_pos_orig,
                   frac_label_pos_merged=(n_pos + n_pos_orig) / float(n_merged),
                   n_orig_success=int(np.sum(M["success"])), n_orig_collision=int(np.sum(M["collision"])),
                   n_orig_timeout=int(np.sum(M["truncated"])), n_check_reward_meta=int(self._hk_meta.n_reward_checks))
        row.update({k: v for k, v in st.items() if k in HK_COLUMNS and k != "N_h"})
        self._hk_n_updates += 1
        if N_h == 0:                                                                         # = 'if not Ho: return None'
            row.update(v_her_mean=nan, adv_her_mean=nan, adv_her_sd=nan, ret_her_mean=nan,
                       sec_build=round(time.perf_counter() - t_start, 4))
            self._hk_pending = row
            if self._hk_keep_detail:
                self._hk_last = dict(obs=np.array(obs, copy=True), acts=np.array(acts, copy=True),
                                     starts=np.array(starts, copy=True), M=M, H=H, values=None, logp=None,
                                     v_boot=[], adv=None, ret=None, row=row,
                                     ag_dg=(self._gc.arrays() if self._gc is not None else None))
            return None
        Ho, Ha = H["obs"], H["act"]
        dev = self.device
        with th.no_grad():                                                                   # no RNG
            ot, at = th.as_tensor(Ho, device=dev), th.as_tensor(Ha, device=dev)
            values = self.policy.predict_values(ot).flatten().cpu().numpy()
            _, logp, _ = self.policy.evaluate_actions(ot, at)
            logp = logp.cpu().numpy()
            boot_obs = [b[1] for b in H["boot"] if b is not None]
            vb = (self.policy.predict_values(th.as_tensor(np.asarray(boot_obs, np.float32), device=dev))
                  .flatten().cpu().numpy() if boot_obs else np.zeros(0, np.float32))
        v_boot, j = [], 0
        for b in H["boot"]:
            if b is None:
                v_boot.append(None)
            else:
                v_boot.append(float(vb[j]))
                j += 1
        adv = hk_gae(H["r"], H["term"], values.astype(np.float64), H["seg_ptr"], v_boot,
                     float(self.gamma), float(self.gae_lambda))
        ret = adv + values.astype(np.float64)                                                # target = raw adv + V
        row.update(v_her_mean=float(values.mean()), adv_her_mean=float(adv.mean()), adv_her_sd=float(adv.std()),
                   ret_her_mean=float(ret.mean()), sec_build=round(time.perf_counter() - t_start, 4))
        self._hk_pending = row
        if self._hk_keep_detail:                                                              # details for unit tests
            self._hk_last = dict(obs=np.array(obs, copy=True), acts=np.array(acts, copy=True),
                                 starts=np.array(starts, copy=True), M=M, H=H, values=values.copy(),
                                 logp=logp.copy(), v_boot=list(v_boot), adv=adv.copy(), ret=ret.copy(),
                                 row=row, ag_dg=(self._gc.arrays() if self._gc is not None else None))
        return Ho, Ha, logp.astype(np.float32), adv.astype(np.float32), ret.astype(np.float32)

    def train(self):
        """Single PPO update over original + HER-relabeled transitions (Crowder)."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        rb = self.rollout_buffer
        od, ad = rb.observations.shape[-1], rb.actions.shape[-1]

        # original transitions (with SB3-computed advantages / returns / old log-probs)
        o_obs = rb.observations.reshape(-1, od); o_act = rb.actions.reshape(-1, ad)
        o_lp = rb.log_probs.reshape(-1); o_adv = rb.advantages.reshape(-1); o_ret = rb.returns.reshape(-1)

        her = self._build_her(np.array(rb.observations), np.array(rb.actions), np.array(rb.episode_starts))
        if her is not None:
            h_obs, h_act, h_lp, h_adv, h_ret = her
            obs = np.concatenate([o_obs, h_obs]); act = np.concatenate([o_act, h_act])
            oldlp = np.concatenate([o_lp, h_lp]); adv = np.concatenate([o_adv, h_adv]); ret = np.concatenate([o_ret, h_ret])
        else:
            obs, act, oldlp, adv, ret = o_obs, o_act, o_lp, o_adv, o_ret

        dev = self.device
        obs_t = th.as_tensor(obs, device=dev); act_t = th.as_tensor(act, device=dev)
        oldlp_t = th.as_tensor(oldlp, device=dev); adv_t = th.as_tensor(adv, device=dev); ret_t = th.as_tensor(ret, device=dev)
        N = obs_t.shape[0]; bs = self.batch_size; idx = np.arange(N); go = True

        for _ in range(self.n_epochs):
            np.random.shuffle(idx)
            for s in range(0, N, bs):
                b = th.as_tensor(idx[s:s + bs], device=dev)
                values, logp, entropy = self.policy.evaluate_actions(obs_t[b], act_t[b])
                values = values.flatten()
                a = adv_t[b]
                if self.normalize_advantage and len(a) > 1:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = th.exp(logp - oldlp_t[b])
                pl = -th.min(a * ratio, a * th.clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
                vl = F.mse_loss(ret_t[b], values)
                el = -th.mean(entropy) if entropy is not None else -logp.mean()
                loss = pl + self.ent_coef * el + self.vf_coef * vl
                with th.no_grad():
                    lr = logp - oldlp_t[b]
                    approx_kl = th.mean((th.exp(lr) - 1) - lr).item()
                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    go = False; break
                self.policy.optimizer.zero_grad(); loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            if not go:
                break
