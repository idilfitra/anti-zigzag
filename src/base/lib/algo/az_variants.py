# -*- coding: utf-8 -*-
"""AZ penalty forms selectable through the model attribute az_penalty_name, plus extra AZ variant options."""
from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback


# ================================================================================================
# (1) PENALTY FUNCTIONS
# ================================================================================================
def _soft_threshold(w, tau):
    """S_tau(w) = sign(w) * max(|w| - tau, 0); derivative 1 outside the band, 0 inside the band."""
    return th.sign(w) * th.relu(w.abs() - tau)


def pen_orig(wc, wn, p):
    """Default penalty: ReLU(-tanh(k w_t) tanh(k w_{t+1})) if zig_tanh, otherwise ReLU(-w_t w_{t+1})."""
    if p["zig_tanh"]:
        wc = th.tanh(p["k"] * wc); wn = th.tanh(p["k"] * wn)
    return th.relu(-wc * wn)


def pen_dead_zone(wc, wn, p):
    a = _soft_threshold(wc, p["tau"]); b = _soft_threshold(wn, p["tau"])
    if p["zig_tanh"]:
        a = th.tanh(p["k"] * a); b = th.tanh(p["k"] * b)
    return th.relu(-a * b)


def pen_product_threshold(wc, wn, p):
    if p["zig_tanh"]:
        wc = th.tanh(p["k"] * wc); wn = th.tanh(p["k"] * wn)
    return th.relu(-wc * wn - p["tau"])


def pen_soft_hysteresis(wc, wn, p):
    m = th.sigmoid((th.minimum(wc.abs(), wn.abs()) - p["h"]) / p["temperature"])
    return pen_orig(wc, wn, p) * m


AZ_PENALTIES = {
    "orig": pen_orig,
    "dead_zone": pen_dead_zone,
    "product_threshold": pen_product_threshold,
    "soft_hysteresis": pen_soft_hysteresis,
}

AZ_FORMULAS = {
    "orig": "ReLU(-s(w_t) s(w_t+1)), s(w)=tanh(k w)",
    "dead_zone": "ReLU(-s(S_tau(w_t)) s(S_tau(w_t+1))), S_tau(w)=sign(w)max(|w|-tau,0)",
    "product_threshold": "ReLU(-s(w_t) s(w_t+1) - tau)",
    "soft_hysteresis": "ReLU(-s(w_t) s(w_t+1)) * sigmoid((min(|w_t|,|w_t+1|)-h)/temperature)",
}


def az_penalty(name, wc, wn, zig_tanh=True, k=3.0, tau=0.0, h=0.0, temperature=0.05):
    """p(w_t, w_{t+1}) per pair (tensor (B,)), BEFORE the gate and lambda."""
    return AZ_PENALTIES[name](wc, wn, dict(zig_tanh=bool(zig_tanh), k=k, tau=tau, h=h, temperature=temperature))


# ------------------------------------------------------------------------------------------------
# extra components: competence-based lambda + bound loss on the action mean
# ------------------------------------------------------------------------------------------------
def sr_mean(success_buffer):
    """(SRbar, n): mean is_success in the SB3 ep_success_buffer (Python float, no gradient); (0.0, 0) if empty/None."""
    if success_buffer is None or len(success_buffer) == 0:
        return 0.0, 0
    return float(np.mean([float(x) for x in success_buffer])), int(len(success_buffer))


def factor_competence(sr, sr_ref):
    """min(1, SRbar / SR*) for SR* > 0 (lambda_k = lambda_zig * factor); 1.0 if SR* <= 0 (feature off)."""
    if sr_ref <= 0:
        return 1.0
    return min(1.0, float(sr) / float(sr_ref))


def loss_limit(mu, limit=1.1):
    """per sample: sum_j ( max(0, mu_j - B)^2 + max(0, -B - mu_j)^2 ), mu (N, A) -> (N,). Zero inside [-B, B];
    gradient 2 (|mu_j| - B) outside (form of bound_loss in rl_games a2c_continuous, soft bound B)."""
    return ((mu - limit).clamp_min(0.0) ** 2 + (-limit - mu).clamp_min(0.0) ** 2).sum(1)


# ================================================================================================
# (2) VARIANT OPTIONS (defaults = exactly the original AZ)
# ================================================================================================
AZ_OPTIONS = {
    "az_penalty_name": "orig",          # key into AZ_PENALTIES
    "az_k": 3.0,                   # tanh gain (original 3.0)
    "az_tau": 0.0,                 # dead_zone band (normalized action units) / product threshold (unitless)
    "az_h": 0.0,                   # soft_hysteresis band (action units)
    "az_temperature": 0.05,               # soft_hysteresis sigmoid temperature
    "az_gate_obs": "noise",     # 'noise' (default) | 'clean': obs used by g(s) of the AZ term
    "az_pair_obs": "noise",    # 'noise' (default) | 'clean' : obs where w_t, w_{t+1} are evaluated for the AZ term
    "az_warmup_start": 0,       # lambda_eff = 0 before this step
    "az_warmup_step": 0,     # linear ramp length after az_warmup_start (0 = jump straight to lambda_zig)
    # OFF BY DEFAULT
    "az_sr_ref": 0.0,              # SR* for competence-based lambda (0 = off -> lambda_zig as is)
    "az_cb": 0.0,                  # Gaussian mean bound loss coefficient c_b (0 = off)
    "az_limit_mu": 1.1,            # soft bound B of the bound loss (used only if az_cb > 0)
    "az_logstd_min": None,         # log sigma floor after each optimizer.step (None = off)
}
# model attributes that may also be changed via set_az_variant
ALLOWED_OLD_KEYS = ("lambda_zig", "gate_zig", "gate_goaldist", "goaldist_thr", "zig_tanh",
                    "caps_lambda_t", "caps_lambda_s", "gradcaps_lambda", "jacx_w")


def normalize_options(kw):
    """Validate & normalize a variant options dict -> new dict (correct types). Error on an invalid key/value."""
    out = {}
    for k, v in dict(kw or {}).items():
        if k in AZ_OPTIONS:
            d = AZ_OPTIONS[k]
            if d is None:                                   # option with default None (az_logstd_min)
                v = None if v is None else float(v)
            elif isinstance(d, str):
                v = str(v)
            elif isinstance(d, int) and not isinstance(d, bool):
                v = int(v)
            else:
                v = float(v)
        elif k in ALLOWED_OLD_KEYS:
            v = bool(v) if k in ("gate_zig", "gate_goaldist", "zig_tanh") else float(v)
        else:
            raise ValueError("unknown AZ variant option: " + repr(k))
        out[k] = v
    if out.get("az_penalty_name", "orig") not in AZ_PENALTIES:
        raise ValueError("unknown az_penalty_name: " + repr(out.get("az_penalty_name")) + " (choices " + str(list(AZ_PENALTIES)) + ")")
    for k in ("az_gate_obs", "az_pair_obs"):
        if out.get(k, "noise") not in ("noise", "clean"):
            raise ValueError(k + " must be 'noise' or 'clean'")
    if out.get("az_tau", 0.0) < 0 or out.get("az_h", 0.0) < 0 or out.get("az_temperature", 0.05) <= 0:
        raise ValueError("az_tau/az_h must be >= 0 and az_temperature > 0")
    if out.get("az_warmup_start", 0) < 0 or out.get("az_warmup_step", 0) < 0:
        raise ValueError("warm-up schedule must be >= 0")
    if out.get("az_sr_ref", 0.0) < 0 or out.get("az_cb", 0.0) < 0 or out.get("az_limit_mu", 1.1) <= 0:
        raise ValueError("az_sr_ref/az_cb must be >= 0 and az_limit_mu > 0")
    lm = out.get("az_logstd_min", None)
    if lm is not None and not np.isfinite(lm):
        raise ValueError("az_logstd_min must be finite or None")
    return out


# ================================================================================================
# (3) CLEAN OBS BUFFER
# ================================================================================================
class CleanObsBuffer(BaseCallback):
    """Stores CLEAN obs aligned with rollout_buffer.observations.

    SB3 2.x collect_rollouts order per step: policy obs = self._last_obs -> env.step -> callback.on_step
    (locals hold new_obs) -> rollout_buffer.add(self._last_obs, ...) -> self._last_obs = new_obs.
    So buffer row t = clean obs of _last_obs = the clean obs we stored at the PREVIOUS step
    (or at on_rollout_start for t = 0). The noise wrapper (core.obs_noise) keeps the pair
    (last_clean_obs, obs_noise_last) of the LAST obs it emitted; after DummyVecEnv.step that is
    the obs returned for that env (the reset obs if the episode ended), equal to new_obs[i].
    The match is checked BITWISE per env per step (obs_noise_last == policy obs); mismatch -> RuntimeError.
    Env without a wrapper (sigma 0): clean obs = policy obs. This callback uses no RNG at all."""

    def __init__(self):
        super().__init__(verbose=0)
        self.row = []
        self.cur_obs = None
        self.n_check = 0
        self.n_noisy_envs = 0

    def _extract(self, policy_obs):
        from core.obs_noise import find_noise
        envs = getattr(self.model.get_env(), "envs", None)
        if envs is None:
            raise RuntimeError("[az_noise] CleanObsBuffer needs a DummyVecEnv (.envs attribute)")
        ob = np.asarray(policy_obs)
        out = np.array(ob, np.float32, copy=True)
        n_d = 0
        for i, e in enumerate(envs):
            w = find_noise(e)
            if w is None:
                continue
            if w.obs_noise_last is None or not np.array_equal(np.asarray(w.obs_noise_last, np.float32), ob[i]):
                raise RuntimeError("[az_noise] clean obs not aligned with policy obs in env %d" % i)
            out[i] = w.last_clean_obs
            n_d += 1
        self.n_check += 1
        self.n_noisy_envs = n_d
        return out

    def _on_rollout_start(self):
        self.row = []
        self.cur_obs = self._extract(self.model._last_obs)

    def _on_step(self):
        self.row.append(self.cur_obs)
        self.cur_obs = self._extract(self.locals["new_obs"])
        return True

    def as_arrays(self):
        """(T, E, D) float32 aligned with rollout_buffer.observations; None if empty."""
        return np.stack(self.row).astype(np.float32) if self.row else None
