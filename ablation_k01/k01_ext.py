# -*- coding: utf-8 -*-
"""Anti-zigzag penalty variants for the ablation.

R1 (in the reward): r_{t+1} -= K * g(o_t) * ReLU(-tanh(3 w_t) * tanh(3 w_{t+1})), w = executed angular velocity.
R2 (in the loss, Zou form): g(s_t) * 1[w_t * w_{t+1} < 0] * (w_{t+1} - w_t)^2, w = angular component of the policy mean.
The extensions are installed at runtime by install_common() and install_r1(). K (rz_K) and lambda (lambda_zig) are
passed via --weights and must match the values in K01_FACTORS.json in this folder."""
from __future__ import annotations

import os
import io
import sys
import csv
import json
import math
import time

sys.dont_write_bytecode = True
K01 = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(K01)
BACKBONE_DIR = os.path.join(ROOT_DIR, "src", "backbone")
if BACKBONE_DIR not in sys.path:
    sys.path.insert(0, BACKBONE_DIR)
import numpy as np  # noqa: E402

import backbone_utils as U  # noqa: E402
import antizigzag as AZ  # noqa: E402

VERSION = "k01"
RZ_KEY = "rz_K"
ZOU_FORM = "zou"
ZOU_SUFFIX = "-zou"
RZ_SUFFIX = "-rz"
INFO_KEY = "k01_r1"
K_TANH = 3.0
GATE = dict(clear_thr=0.3, bear_thr=0.5, goal_thr=0.3)
P_FACTORS = os.path.join(K01, "K01_FACTORS.json")
R1_FORMULA = ("r_{t+1} -= K * g(o_t) * ReLU(-tanh(3 w_t) * tanh(3 w_{t+1})), w = executed omega (clipped), "
              "pairs within one episode")
ZOU_FORMULA = "g(s_t) * 1[w_t * w_t+1 < 0] * (w_t+1 - w_t)^2, w = mu(s)[1]"
TOL_TORCH = 1e-6
TOL_LOGP_DIAG = 1e-4
U_MU_DEFINITION = ("u_mu_{t+1} = g(o_t) ReLU(-tanh(3 mu_t) tanh(3 mu_{t+1})), mu = policy Gaussian mean, angular "
                   "component (unclipped), on the same obs used for sampling, same pairs as u (within an episode); "
                   "DIAGNOSTIC, not part of the reward")
R1_INTERPRETATION_NOTE = ("R1 changes TWO things at once relative to AZ in the loss: (1) penalty location, loss -> "
                          "reward; (2) penalty signal, policy mu -> sampled action (mu + exploration noise). ratio_u_mu = "
                          "sum u_mu / sum u = how much of the penalty remains when action = mu; the rest comes from "
                          "sampling noise. The R1 penalty can drop just by shrinking the noise (log_std_w): compare "
                          "log_std_w_rollout here and log_std_w_post in the R1 loss log with the CAPS-L2 0.02 run without "
                          "the penalty.")
STATUS = {"common": False, "r1": None}


def read_factors(p=None):
    with io.open(p or P_FACTORS, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------------
# pure functions (numpy float64)
# ---------------------------------------------------------------------------------------------------------------
def gate_np(o, clear_thr=0.3, bear_thr=0.5, goal_thr=0.3):
    """g(o) nominal gate: clip(min o[0:10] / 0.3) * clip(1 - |o[15]| / 0.5) * clip(||o[12:14]|| / 0.3) (float64)."""
    o = np.asarray(o, np.float64)
    fc = np.clip(np.min(o[..., 0:10], axis=-1) / clear_thr, 0.0, 1.0)
    fb = np.clip(1.0 - np.abs(o[..., 15]) / bear_thr, 0.0, 1.0)
    fd = np.clip(np.sqrt(o[..., 12] ** 2 + o[..., 13] ** 2) / goal_thr, 0.0, 1.0)
    return fc * fb * fd


def sign_np(w0, w1):
    """ReLU(-tanh(3 w0) tanh(3 w1)) (float64; +0.0, not -0.0)."""
    return np.maximum(0.0, -np.tanh(K_TANH * np.asarray(w0, np.float64)) * np.tanh(K_TANH * np.asarray(w1, np.float64))) + 0.0


def r1_form(o_t, w_t, w_t1):
    """u_{t+1} = g(o_t) * ReLU(-tanh(3 w_t) tanh(3 w_{t+1})) (WITHOUT K)."""
    return float(gate_np(o_t) * sign_np(w_t, w_t1))


def w_executed(action):
    """omega of the action the env EXECUTES (= Tb3NavEnv.step: np.clip(np.asarray(action, dtype=float), -1, 1)[1])."""
    return float(np.clip(np.asarray(action, dtype=float), -1.0, 1.0).reshape(-1)[1])


def policy_mu_w(policy, obs_tensor, actions=None, log_probs=None):
    import torch as th
    with th.no_grad():
        dist = policy.get_distribution(obs_tensor)
        mu = dist.distribution.mean
        d_lp = float("nan")
        if actions is not None and log_probs is not None:
            a = th.as_tensor(np.asarray(actions), dtype=mu.dtype, device=mu.device)
            lp = dist.log_prob(a).reshape(-1)
            lp0 = th.as_tensor(log_probs).reshape(-1).to(device=lp.device, dtype=lp.dtype)
            d_lp = float((lp - lp0).abs().max())
    return mu[:, 1].detach().double().cpu().numpy(), d_lp


def policy_log_std_w(policy):
    ls = getattr(policy, "log_std", None)
    try:
        return float(ls.detach().reshape(-1)[1])
    except Exception:
        return float("nan")


def pen_zou(wc, wn, p):
    """R2 (torch): 1[w_t w_t+1 < 0] (w_t+1 - w_t)^2 -- mask indicator (no gradient), differentiable squared difference.
    Argument p (zig_tanh, k, ...) is IGNORED (like antizigzag.pen_magnitude)."""
    return ((wc * wn) < 0).to(wc.dtype) * (wn - wc) ** 2


# ---------------------------------------------------------------------------------------------------------------
# install_common: weights/tag/form (training and test processes)
# ---------------------------------------------------------------------------------------------------------------
def install_common():
    """ADDITIVE & idempotent: (1) form 'zou' in backbone_utils.WEIGHT_SCHEMA of the AZ methods + tag suffix '-zou';
    antizigzag.FORM_PENALTY/FORMULAS['zou']; antizigzag.register_penalties also registers
    az_variants.AZ_PENALTIES['zou'] = pen_zou. (2) weight key 'rz_K' (CAPSL2 method ONLY, number > 0) + tag suffix
    '-rz<K>'. Other weights/tags (without 'rz_K', sign/magnitude forms) are UNCHANGED."""
    if STATUS["common"]:
        return STATUS["common"]
    for lg in U.AZ_METHODS:
        tx = U.WEIGHT_SCHEMA[lg]["text"]
        if tuple(tx["form"]) != tuple(U.AZ_FORMS):
            raise RuntimeError("[k01] WEIGHT_SCHEMA[%s] forms %r are not as expected" % (lg, tx["form"]))
        tx["form"] = tuple(U.AZ_FORMS) + (ZOU_FORM,)
    U.AZ_FORMS = tuple(U.AZ_FORMS) + (ZOU_FORM,)
    orig_norm, orig_tag, orig_suffix = U.normalize_weights, U.tag, U.gate_suffix

    def normalize_weights_k01(method_name, weights):
        if isinstance(weights, dict) and RZ_KEY in weights:
            if method_name != "CAPSL2":
                raise ValueError("[k01] key %r is only for method CAPSL2 (R1), not %r" % (RZ_KEY, method_name))
            K = weights[RZ_KEY]
            if isinstance(K, bool) or not isinstance(K, (int, float)) or not math.isfinite(float(K)) or float(K) <= 0:
                raise ValueError("[k01] %s must be a finite number > 0: %r" % (RZ_KEY, K))
            b = orig_norm(method_name, {k: v for k, v in weights.items() if k != RZ_KEY})
            b[RZ_KEY] = float(K)
            return b
        return orig_norm(method_name, weights)

    def gate_suffix_k01(b):
        s = orig_suffix(b)
        if b.get("form") == ZOU_FORM:
            s += ZOU_SUFFIX
        return s

    def tag_k01(method_name, weights):
        b = normalize_weights_k01(method_name, weights)
        t = orig_tag(method_name, {k: v for k, v in b.items() if k != RZ_KEY})
        if RZ_KEY in b:
            t += RZ_SUFFIX + U.fnum(b[RZ_KEY])
        if not U.RE_TAG.match(t) or "_" in t:
            raise ValueError("[k01] invalid tag: " + t)
        return t

    normalize_weights_k01._orig = orig_norm
    tag_k01._orig = orig_tag
    gate_suffix_k01._orig = orig_suffix
    U.normalize_weights, U.tag, U.gate_suffix = normalize_weights_k01, tag_k01, gate_suffix_k01
    if ZOU_FORM in AZ.FORM_PENALTY or ZOU_FORM in AZ.FORMULAS:
        raise RuntimeError("[k01] antizigzag already has form 'zou' from another source")
    AZ.FORM_PENALTY[ZOU_FORM] = ZOU_FORM
    AZ.FORMULAS[ZOU_FORM] = ZOU_FORMULA
    orig_dp = AZ.register_penalties

    def register_penalties_k01():
        AV = orig_dp()
        if ZOU_FORM not in AV.AZ_PENALTIES:
            AV.AZ_PENALTIES[ZOU_FORM] = pen_zou
            AV.AZ_FORMULAS[ZOU_FORM] = "1[w_t w_t+1 < 0] (w_t+1 - w_t)^2"
        elif AV.AZ_PENALTIES[ZOU_FORM] is not pen_zou:
            raise RuntimeError("[k01] az_variants.AZ_PENALTIES['zou'] already exists from another source")
        return AV

    register_penalties_k01._orig = orig_dp
    AZ.register_penalties = register_penalties_k01
    STATUS["common"] = dict(version=VERSION, time=time.strftime("%Y-%m-%d %H:%M:%S"), form_az=list(U.AZ_FORMS), key_rz=RZ_KEY)
    return STATUS["common"]


# ---------------------------------------------------------------------------------------------------------------
# R1: reward wrapper for the training env + training checker
# ---------------------------------------------------------------------------------------------------------------
_CLS_CACHE = {}


def wrapper_class():
    if "W" in _CLS_CACHE:
        return _CLS_CACHE["W"]
    import gymnasium as gym

    class RewardPenaltyK01(gym.Wrapper):
        """[k01 R1] r_{t+1} <- float32(float64(float32(r_env)) - K g(o_t) ReLU(-tanh(3 w_t) tanh(3 w_{t+1})));
        pairs in one episode. K = 0 is for measurement only (reward unchanged; u is still recorded in info)."""

        def __init__(self, env, K, index=0):
            super().__init__(env)
            K = float(K)
            if not (math.isfinite(K) and K >= 0.0):
                raise ValueError("[k01] K must be finite and >= 0: %r" % K)
            self.k01_K = K
            self.k01_index = int(index)
            self._k01_o = None          # obs at which the NEXT action is chosen
            self._k01_prev = None       # (o_t, w_t) of the previous step in the same episode
            self.k01_n_reset = 0

        def reset(self, **kw):
            obs, info = self.env.reset(**kw)
            self._k01_o = np.array(obs, copy=True)
            self._k01_prev = None
            self.k01_n_reset += 1
            return obs, info

        def step(self, action):
            if self._k01_o is None:
                raise RuntimeError("[k01] step before reset")
            w = w_executed(action)
            o_cur = self._k01_o
            obs, r, term, trunc, info = self.env.step(action)
            r_orig = float(np.float32(r))
            if self._k01_prev is not None:
                o_l, w_l = self._k01_prev
                g = float(gate_np(o_l))
                s = float(sign_np(w_l, w))
                u = g * s
                valid = True
                check11 = abs(float(o_cur[11]) - float(np.float32(w_l)))
            else:
                g = s = w_l = float("nan")
                u = 0.0
                valid = False
                check11 = abs(float(o_cur[10])) + abs(float(o_cur[11]))          # episode start: last action in obs = 0
            r_new = float(np.float32(np.float64(r_orig) - self.k01_K * u))
            info[INFO_KEY] = dict(u=u, K=self.k01_K, pen=self.k01_K * u, r_orig=r_orig, r=r_new, w=w, w_prev=w_l, g=g, s=s, valid=valid,
                                  check11=check11)
            self._k01_prev = None if (term or trunc) else (o_cur, w)
            self._k01_o = np.array(obs, copy=True)
            return obs, r_new, term, trunc, info

    RewardPenaltyK01.__qualname__ = "RewardPenaltyK01"
    RewardPenaltyK01.__module__ = __name__
    _CLS_CACHE["W"] = RewardPenaltyK01
    return RewardPenaltyK01


def wrap_venv(venv, K):
    """wrap EVERY DummyVecEnv env (outside Monitor) with RewardPenaltyK01(K). -> the same venv."""
    W = wrapper_class()
    if not hasattr(venv, "envs"):
        raise RuntimeError("[k01] training venv is not a DummyVecEnv (no .envs)")
    for i in range(len(venv.envs)):
        if isinstance(venv.envs[i], W):
            raise RuntimeError("[k01] env %d is already wrapped" % i)
        venv.envs[i] = W(venv.envs[i], K, i)
    return venv


def install_r1(K, log_enabled=True):
    """R1 training process ONLY. (a) core.backend_lf.make_train_venv_for is wrapped (via locations.prepare_T, before
    train_lf._worker calls install_backend) -> training env = RewardPenaltyK01(Monitor(EnvTimeLogger(env))); the
    backend_lf attribute is copied (the per-run MJ gate still checks it). (b) run_logger.rollout_logger_class -> K01
    checker subclass (r1_checker_class)."""
    import locations as J
    import run_logger as C
    K = float(K)
    if not (math.isfinite(K) and K > 0):
        raise ValueError("[k01] R1 K must be > 0")
    if STATUS["r1"] is not None:
        if STATUS["r1"]["K"] != K:
            raise RuntimeError("[k01] R1 is already installed with a different K")
        return STATUS["r1"]
    orig_prepare = J.prepare_T

    def prepare_T_k01(R=None):
        T = orig_prepare(R)
        BK = T._BK
        if not getattr(BK, "_k01_r1_installed", False):
            orig_mtvu = BK.make_train_venv_for

            def make_train_venv_for_k01(backend, lidar="lf"):
                f = orig_mtvu(backend, lidar)

                def make_train_venv(app, spec, seed, reward_type, method="", obs_noise=0.0, noise=None):
                    return wrap_venv(f(app, spec, seed, reward_type, method=method, obs_noise=obs_noise, noise=noise), K)
                make_train_venv.backend_lf = f.backend_lf
                make_train_venv._k01_K = K
                return make_train_venv
            make_train_venv_for_k01._orig = orig_mtvu
            BK.make_train_venv_for = make_train_venv_for_k01
            BK._k01_r1_installed = True
        return T

    prepare_T_k01._orig = orig_prepare
    J.prepare_T = prepare_T_k01
    orig_kpr = C.rollout_logger_class

    def rollout_logger_class_k01():
        return r1_checker_class(orig_kpr(), K, log_enabled)
    rollout_logger_class_k01._orig = orig_kpr
    C.rollout_logger_class = rollout_logger_class_k01
    STATUS["r1"] = dict(K=K, formula=R1_FORMULA, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    return STATUS["r1"]


R1_COLUMNS = ["update", "timesteps", "n_step_env", "n_pair_valid", "n_penalized", "sum_u", "sum_pen", "pen_mean_step",
              "n_ep_done", "pen_mean_ep_done", "u_mean_ep_done", "length_mean_ep_done", "r_mean", "r_orig_mean",
              "max_delta_r", "max_delta_u_np", "max_delta_u_torch", "max_check11", "n_violations",
              "sum_u_mu", "ratio_u_mu", "u_mu_mean_ep_done", "log_std_w_rollout", "max_delta_logp_mu", "n_check_logp", "n_mu_nan",
              "n_diag_error"]
STAT_R1 = {}


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def _ratio(a, b):
    return float(a) / float(b) if b else None


def r1_checker_class(Base, K, log_enabled=True):
    """R1 subclass of RolloutLogger (run_logger): logs and checks the K u_{t+1} reward penalty of each rollout."""
    import torch as th
    W = wrapper_class()

    class RolloutLoggerK01(Base):
        def __init__(self, scheme, p_ep, p_dn=None, method_name=None):
            super().__init__(scheme, p_ep, p_dn, method_name)
            self.k01_K = float(K)
            d_run = os.path.dirname(os.path.dirname(os.path.abspath(p_ep)))
            rt = os.path.splitext(os.path.basename(p_ep))[0]
            self.k01_dir = os.path.join(d_run, "k01")
            self.k01_rt = rt
            self.k01_p_csv = os.path.join(self.k01_dir, rt + "_r1_rollout.csv")
            self.k01_p_json = os.path.join(self.k01_dir, rt + "_r1.json")
            self.k01_p_npz = os.path.join(self.k01_dir, rt + "_r1_steps.npz")
            self.k01_prev = None
            self.k01_L = dict(u=[], r=[], r_orig=[], valid=[], g=[], w=[], u_mu=[], mu=[])
            self.k01_ep = dict(pen=[], u=[], n=[], event=[], timesteps=[], u_mu=[])
            self.k01_tot = dict(n_step=0, n_pair=0, n_penalized=0, sum_u=0.0, sum_pen=0.0, max_r=0.0, max_u_np=0.0,
                                max_u_torch=0.0, max_check11=0.0, n_violations=0, n_rollout=0,
                                sum_u_mu=0.0, max_logp=0.0, n_check_logp=0, n_mu_nan=0)
            self.k01_examples = []
            self.k01_log_std = []
            self.k01_diag_errors = []
            self.k01_n_diag_errors = 0

        def _diag_error(self, e):
            self.k01_n_diag_errors += 1
            self.k01_R["n_diag_error"] = self.k01_R.get("n_diag_error", 0) + 1
            if len(self.k01_diag_errors) < 5:
                self.k01_diag_errors.append(dict(timesteps=int(getattr(self, "num_timesteps", 0) or 0), error="%s: %s" % (type(e).__name__, e)))

        def _on_training_start(self):
            m = self.model
            expected = dict(caas_clear_thr=GATE["clear_thr"], caas_bear_thr=GATE["bear_thr"], goaldist_thr=GATE["goal_thr"],
                         gate_goaldist=True, lambda_zig=0.0)
            actual = {k: getattr(m, k, None) for k in expected}
            if actual != expected:
                raise RuntimeError("[k01] R1 model: gate/AZ attributes %r != %r" % (actual, expected))
            envs = self.training_env.envs
            if not all(isinstance(e, W) and e.k01_K == self.k01_K for e in envs):
                raise RuntimeError("[k01] not all R1 training envs are wrapped in RewardPenaltyK01(K=%r)" % self.k01_K)
            self.k01_prev = [None] * len(envs)
            self.k01_ep_running = [[0.0, 0.0, 0, 0.0] for _ in envs]
            os.makedirs(self.k01_dir, exist_ok=True)
            for p in (self.k01_p_csv, self.k01_p_json, self.k01_p_npz):
                if os.path.exists(p):
                    os.replace(p, p + ".old_" + time.strftime("%Y%m%d_%H%M%S"))

        def _on_rollout_start(self):
            super()._on_rollout_start()
            self.k01_R = dict(n_step=0, n_pair=0, n_penalized=0, sum_u=0.0, sum_pen=0.0, max_r=0.0, max_u_np=0.0,
                              max_u_torch=0.0, max_check11=0.0, n_violations=0, r=0.0, r_orig=0.0, ep_pen=[], ep_u=[], ep_n=[],
                              sum_u_mu=0.0, ep_u_mu=[], max_logp=0.0, n_check_logp=0, n_mu_nan=0, n_diag_error=0, log_std_w=float("nan"))
            try:
                self.k01_R["log_std_w"] = policy_log_std_w(self.model.policy)
            except Exception as e:
                self._diag_error(e)

        def _violation(self, i, reason, **kw):
            self.k01_R["n_violations"] += 1
            if len(self.k01_examples) < 8:
                self.k01_examples.append(dict(timesteps=int(self.num_timesteps), env=i, reason=reason, **kw))

        def _on_step(self):
            loc = self.locals
            infos, dones = loc["infos"], loc["dones"]
            rw = np.asarray(loc["rewards"])
            act = np.asarray(loc["clipped_actions"])
            o_now = np.asarray(self.model._last_obs)
            n = len(infos)
            R = self.k01_R
            r_orig = np.empty(n, np.float32)
            u_np = np.zeros(n)
            valid_r = np.zeros(n, bool)
            prev_o = [self.k01_prev[i][0] for i in range(n) if self.k01_prev[i] is not None]
            if prev_o:
                with th.no_grad():
                    g_t = self.model._smooth_gate(th.as_tensor(np.asarray(prev_o, np.float32), device=self.model.device)).cpu().numpy()
            mu_now = np.full(n, np.nan)
            try:
                ot = loc.get("obs_tensor")
                if ot is None:
                    ot = self.model.policy.obs_to_tensor(o_now)[0]
                mu_now, d_lp = policy_mu_w(self.model.policy, ot, loc.get("actions"), loc.get("log_probs"))
                if mu_now.shape != (n,):
                    raise ValueError("mu shape %r != (%d,)" % (mu_now.shape, n))
                if d_lp == d_lp:
                    R["max_logp"] = max(R["max_logp"], d_lp)
                    R["n_check_logp"] += 1
            except Exception as e:
                self._diag_error(e)
                mu_now = np.full(n, np.nan)
            j = 0
            for i in range(n):
                rec = infos[i].get(INFO_KEY)
                if rec is None:
                    self._violation(i, "k01 info missing")
                    r_orig[i] = rw[i]
                    continue
                w = float(np.float64(act[i, 1]))
                if rec["w"] != w:
                    self._violation(i, "w wrapper != clipped_actions", w_wr=rec["w"], w_sb3=w)
                if rec["K"] != self.k01_K:
                    self._violation(i, "K wrapper != K run", K=rec["K"])
                pv = self.k01_prev[i]
                u_mu = 0.0
                if pv is not None:
                    o_l, w_l, mu_l = pv
                    u_np[i] = r1_form(o_l, w_l, w)
                    if math.isfinite(mu_l) and math.isfinite(float(mu_now[i])):
                        u_mu = r1_form(o_l, mu_l, float(mu_now[i]))
                    else:
                        u_mu = float("nan")
                    u_t = float(g_t[j]) * float(sign_np(w_l, w))
                    j += 1
                    valid_r[i] = True
                    R["max_u_torch"] = max(R["max_u_torch"], abs(u_t - rec["u"]))
                    if abs(u_t - rec["u"]) > TOL_TORCH:
                        self._violation(i, "u wrapper vs base-code gate (torch) > 1e-6", u=rec["u"], u_torch=u_t)
                if bool(rec["valid"]) != bool(valid_r[i]):
                    self._violation(i, "valid pair wrapper != checker", valid_wr=rec["valid"], valid_check=bool(valid_r[i]))
                du = abs(u_np[i] - rec["u"])
                R["max_u_np"] = max(R["max_u_np"], du)
                if du != 0.0:
                    self._violation(i, "u wrapper != independent u (VecEnv obs + SB3 action)", u=rec["u"], u_np=u_np[i])
                expected = float(np.float32(np.float64(rec["r_orig"]) - self.k01_K * rec["u"]))
                dr = max(abs(float(rw[i]) - expected), abs(float(rec["r"]) - expected))
                R["max_r"] = max(R["max_r"], dr)
                if not (float(rw[i]) == expected == float(rec["r"])):
                    self._violation(i, "r != float32(r_orig - K u)", r=float(rw[i]), expected=expected)
                R["max_check11"] = max(R["max_check11"], float(rec["check11"]))
                if rec["check11"] != 0.0:
                    self._violation(i, "obs[11] != previous w (pair integrity)", check11=rec["check11"])
                r_orig[i] = np.float32(rec["r_orig"])
                R["n_step"] += 1
                R["n_pair"] += int(valid_r[i])
                R["n_penalized"] += int(rec["u"] > 0)
                R["sum_u"] += float(rec["u"])
                R["sum_pen"] += self.k01_K * float(rec["u"])
                R["r"] += float(rw[i])
                R["r_orig"] += float(r_orig[i])
                ej = self.k01_ep_running[i]
                ej[0] += self.k01_K * float(rec["u"])
                ej[1] += float(rec["u"])
                ej[2] += 1
                if math.isfinite(u_mu):
                    R["sum_u_mu"] += u_mu
                    ej[3] += u_mu
                else:
                    R["n_mu_nan"] += 1
                if log_enabled:
                    L = self.k01_L
                    L["u"].append(float(rec["u"])); L["r"].append(float(rw[i])); L["r_orig"].append(float(r_orig[i]))
                    L["valid"].append(bool(valid_r[i])); L["g"].append(float(rec["g"])); L["w"].append(w)
                    L["u_mu"].append(u_mu); L["mu"].append(float(mu_now[i]))
                if bool(dones[i]):
                    R["ep_pen"].append(ej[0]); R["ep_u"].append(ej[1]); R["ep_n"].append(ej[2]); R["ep_u_mu"].append(ej[3])
                    self.k01_ep["pen"].append(ej[0]); self.k01_ep["u"].append(ej[1]); self.k01_ep["n"].append(ej[2])
                    self.k01_ep["u_mu"].append(ej[3])
                    self.k01_ep["event"].append(str(infos[i].get("event") or ("timeout" if infos[i].get("TimeLimit.truncated") else "")))
                    self.k01_ep["timesteps"].append(int(self.num_timesteps))
                    self.k01_ep_running[i] = [0.0, 0.0, 0, 0.0]
                    self.k01_prev[i] = None
                else:
                    self.k01_prev[i] = (np.array(o_now[i], copy=True), w, float(mu_now[i]))
            orig = loc["rewards"]
            loc["rewards"] = r_orig                       # ORIGINAL check (exact dense01) on the reward WITHOUT penalty
            try:
                return super()._on_step()
            finally:
                loc["rewards"] = orig

        def _on_rollout_end(self):
            R = self.k01_R
            T_ = self.k01_tot
            T_["n_rollout"] += 1
            for k in ("n_step", "n_pair", "n_penalized", "sum_u", "sum_pen", "n_violations"):
                T_[k] += R[k]
            for k in ("max_r", "max_u_np", "max_u_torch", "max_check11"):
                T_[k] = max(T_[k], R[k])
            for k in ("sum_u_mu", "n_check_logp", "n_mu_nan"):
                T_[k] += R[k]
            T_["max_logp"] = max(T_["max_logp"], R["max_logp"])
            self.k01_log_std.append(R["log_std_w"])
            nan = float("nan")
            n = max(1, R["n_step"])
            row = dict(update=self.k, timesteps=int(self.num_timesteps), n_step_env=R["n_step"], n_pair_valid=R["n_pair"],
                       n_penalized=R["n_penalized"], sum_u=R["sum_u"], sum_pen=R["sum_pen"], pen_mean_step=R["sum_pen"] / n,
                       n_ep_done=len(R["ep_pen"]), pen_mean_ep_done=(float(np.mean(R["ep_pen"])) if R["ep_pen"] else nan),
                       u_mean_ep_done=(float(np.mean(R["ep_u"])) if R["ep_u"] else nan),
                       length_mean_ep_done=(float(np.mean(R["ep_n"])) if R["ep_n"] else nan), r_mean=R["r"] / n, r_orig_mean=R["r_orig"] / n,
                       max_delta_r=R["max_r"], max_delta_u_np=R["max_u_np"], max_delta_u_torch=R["max_u_torch"],
                       max_check11=R["max_check11"], n_violations=R["n_violations"],
                       sum_u_mu=R["sum_u_mu"], ratio_u_mu=(R["sum_u_mu"] / R["sum_u"] if R["sum_u"] else nan),
                       u_mu_mean_ep_done=(float(np.mean(R["ep_u_mu"])) if R["ep_u_mu"] else nan), log_std_w_rollout=R["log_std_w"],
                       max_delta_logp_mu=(R["max_logp"] if R["n_check_logp"] else nan), n_check_logp=R["n_check_logp"], n_mu_nan=R["n_mu_nan"],
                       n_diag_error=R["n_diag_error"])
            _write_csv(self.k01_p_csv, R1_COLUMNS, row)
            if R["n_violations"]:
                raise RuntimeError("[k01] TECHNICAL STOP R1 update %d: %d reward-penalty check violations (e.g. %s)" % (
                    self.k, R["n_violations"], json.dumps(self.k01_examples, default=str)[:1500]))
            if R["n_step"] >= 2048 and R["n_pair"] == 0:
                raise RuntimeError("[k01] TECHNICAL STOP R1: no valid pair in this rollout")
            super()._on_rollout_end()

        def _on_training_end(self):
            super()._on_training_end()
            T_ = self.k01_tot
            E = self.k01_ep
            summary = dict(version=VERSION, formula=R1_FORMULA, K=self.k01_K, checks=GATE, rt=self.k01_rt, num_timesteps=int(self.num_timesteps),
                           n_rollout=T_["n_rollout"], n_step_env=T_["n_step"], n_pair_valid=T_["n_pair"],
                           n_penalized=T_["n_penalized"], sum_u=T_["sum_u"], sum_pen=T_["sum_pen"],
                           max_delta_r=T_["max_r"], max_delta_u_np=T_["max_u_np"], max_delta_u_torch=T_["max_u_torch"],
                           tol_u_torch=TOL_TORCH, max_check11=T_["max_check11"], n_violations=T_["n_violations"],
                           n_ep_done=len(E["pen"]), pen_mean_ep=(float(np.mean(E["pen"])) if E["pen"] else None),
                           u_mean_ep=(float(np.mean(E["u"])) if E["u"] else None),
                           pen_mean_ep_10pct_initial=(float(np.mean(E["pen"][:max(1, len(E["pen"]) // 10)])) if E["pen"] else None),
                           pen_mean_ep_10pct_final=(float(np.mean(E["pen"][-max(1, len(E["pen"]) // 10):])) if E["pen"] else None),
                           example_violation=self.k01_examples, npz=os.path.basename(self.k01_p_npz) if log_enabled else None,
                           time=time.strftime("%Y-%m-%d %H:%M:%S"))
            n10 = max(1, len(E["u"]) // 10)
            ls = [x for x in self.k01_log_std if x == x]
            summary.update(
                definition_u_mu=U_MU_DEFINITION, note_interpretation=R1_INTERPRETATION_NOTE,
                sum_u_mu=T_["sum_u_mu"], ratio_u_mu_total=_ratio(T_["sum_u_mu"], T_["sum_u"]),
                u_mu_mean_ep=_mean(E["u_mu"]), pen_mu_mean_ep=(self.k01_K * _mean(E["u_mu"]) if E["u_mu"] else None),
                u_mean_ep_10pct_initial=_mean(E["u"][:n10]), u_mean_ep_10pct_final=_mean(E["u"][-n10:]),
                u_mu_mean_ep_10pct_initial=_mean(E["u_mu"][:n10]), u_mu_mean_ep_10pct_final=_mean(E["u_mu"][-n10:]),
                ratio_u_mu_10pct_initial=_ratio(sum(E["u_mu"][:n10]), sum(E["u"][:n10])),
                ratio_u_mu_10pct_final=_ratio(sum(E["u_mu"][-n10:]), sum(E["u"][-n10:])),
                length_ep_10pct_initial=_mean(E["n"][:n10]), length_ep_10pct_final=_mean(E["n"][-n10:]),
                log_std_w_rollout_initial=(ls[0] if ls else None), log_std_w_rollout_final=(ls[-1] if ls else None),
                log_std_w_rollout_min=(min(ls) if ls else None), log_std_w_rollout_max=(max(ls) if ls else None), n_log_std_w=len(ls),
                max_delta_logp_mu=(T_["max_logp"] if T_["n_check_logp"] else None), n_check_logp=T_["n_check_logp"], n_mu_nan=T_["n_mu_nan"],
                n_diag_error=self.k01_n_diag_errors, diag_error=self.k01_diag_errors, tol_logp_validation=TOL_LOGP_DIAG)
            if log_enabled:
                L = self.k01_L
                np.savez_compressed(self.k01_p_npz, u=np.asarray(L["u"], np.float64), r=np.asarray(L["r"], np.float32),
                                    r_orig=np.asarray(L["r_orig"], np.float32), valid=np.asarray(L["valid"], bool),
                                    g=np.asarray(L["g"], np.float32), w=np.asarray(L["w"], np.float32),
                                    ep_pen=np.asarray(E["pen"], np.float64), ep_u=np.asarray(E["u"], np.float64),
                                    ep_n=np.asarray(E["n"], np.int32), ep_event=np.asarray(E["event"]), ep_step=np.asarray(E["timesteps"], np.int64),
                                    K=np.asarray(self.k01_K), n_env=np.asarray(len(self.training_env.envs)),
                                    u_mu=np.asarray(L["u_mu"], np.float64), mu=np.asarray(L["mu"], np.float32),
                                    ep_u_mu=np.asarray(E["u_mu"], np.float64), log_std_w_rollout=np.asarray(self.k01_log_std, np.float64),
                                    desc=np.asarray("step order: per VecEnv step, env 0..n-1; u without K; "
                                                          "pen = K u; u_mu, mu, ep_u_mu, log_std_w_rollout = "
                                                          "diagnostics (not part of the reward)"))
            STAT_R1.update(summary)
            os.makedirs(self.k01_dir, exist_ok=True)
            with io.open(self.k01_p_json, "w", encoding="utf-8") as f:
                json.dump(U.clean(summary), f, indent=1, ensure_ascii=False, default=str)

    RolloutLoggerK01.__qualname__ = "RolloutLoggerK01"
    RolloutLoggerK01.__module__ = __name__
    return RolloutLoggerK01


def _write_csv(p, column, row):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=column, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerow({k: row.get(k, "") for k in column})


# ---------------------------------------------------------------------------------------------------------------
# K01 run variants
# ---------------------------------------------------------------------------------------------------------------


def variant_from(method_name, b):
    if method_name == "CAPSL2" and RZ_KEY in b:
        return "R1"
    if method_name == "AZCAPS" and b.get("form") == ZOU_FORM:
        return "R2"
    return None
