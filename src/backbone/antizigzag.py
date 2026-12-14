# -*- coding: utf-8 -*-
"""AZ (anti-zigzag) methods: PaperVariantHERPPO with gate factor switches and per-update AZ statistics.

Sign penalty: ReLU(-tanh(3 w_t) * tanh(3 w_{t+1})), w = angular component of the policy mean on pairs of consecutive
steps. The context gate g = f_clear * f_bear * f_goal (obstacle clearance, heading error to the goal, goal distance) can
be switched off. Loss term = lambda_zig * mean(g * penalty), computed in algo/paper_variants.py. The 'magnitude'
form ((w_{t+1} - w_t)^2) is available as an ablation variant."""
from __future__ import annotations

import os
import csv

import backbone_utils as U

# ---------------------------------------------------------------------------------------------------------------
# formulas & penalties
# ---------------------------------------------------------------------------------------------------------------
K_TANH = 3.0
FORMULAS = {"sign": "g(s_t) * ReLU(-tanh(3 w_t) * tanh(3 w_t+1))", "magnitude": "g(s_t) * (w_t+1 - w_t)^2"}
FORM_PENALTY = {"sign": "orig", "magnitude": "magnitude"}     # run form -> key of az_variants.AZ_PENALTIES


def pen_magnitude(wc, wn, p):
    """Magnitude variant: (w_t+1 - w_t)^2 (size of the angular change; no tanh, no ReLU)."""
    return (wn - wc) ** 2


def register_penalties():
    """Register 'magnitude' in az_variants.AZ_PENALTIES (ADDITIVE; existing keys are not touched). Idempotent.
    -> az_variants module."""
    import az_variants as AV
    if "magnitude" not in AV.AZ_PENALTIES:
        AV.AZ_PENALTIES["magnitude"] = pen_magnitude
        AV.AZ_FORMULAS["magnitude"] = "(w_t+1 - w_t)^2"
    elif AV.AZ_PENALTIES["magnitude"] is not pen_magnitude:
        raise RuntimeError("[AZ] az_variants.AZ_PENALTIES['magnitude'] already exists from another source")
    return AV


AZ_COLUMNS = ["az_form", "az_gate_on", "az_f_clear", "az_f_bear", "az_f_goal", "az_clear_thr", "az_bear_thr", "az_goal_thr",
              "az_n_pair", "az_frac_reversed", "az_g_mean", "az_g_weighted", "az_g_weighted_sign", "az_penalty_mean",
              "az_full", "az_full_x_lambda", "az_weights_effective", "az_weights_effective_mean_g"]
_K = {}


def az_class():
    if "AZ" in _K:
        return _K["AZ"]
    import torch as th
    import paper_variants as PVM
    AV = register_penalties()
    if PVM.az_penalty is not AV.az_penalty or PVM.CAPSHERPPO._caas_gate.__qualname__ != "CAPSHERPPO._caas_gate":
        raise RuntimeError("[AZ] paper_variants.az_penalty / CAPSHERPPO._caas_gate are not the base code functions")
    PV = PVM.PaperVariantHERPPO

    class AZHERPPO(PV):
        """PaperVariantHERPPO + gate factor switches + per-update AZ statistics.
        train() = PaperVariantHERPPO.train (base)."""

        def __init__(self, *args, az_f_clear=True, az_f_bear=True, **kwargs):
            super().__init__(*args, **kwargs)
            self.az_f_clear = bool(az_f_clear)
            self.az_f_bear = bool(az_f_bear)

        def _smooth_gate(self, obs):
            """Both switches on -> EXACTLY PaperVariantHERPPO._smooth_gate (clearance x bearing x goal).
            Factor off -> 1."""
            if self.az_f_clear and self.az_f_bear:
                return super()._smooth_gate(obs)
            g = th.ones(obs.shape[0], dtype=obs.dtype, device=obs.device)
            if self.az_f_clear:
                clearance = obs[:, 0:10].min(dim=1).values
                g = g * (clearance / self.caas_clear_thr).clamp(0.0, 1.0)
            if self.az_f_bear:
                g = g * (1.0 - obs[:, 15].abs() / self.caas_bear_thr).clamp(0.0, 1.0)
            if self.gate_goaldist:
                dist = th.linalg.norm(obs[:, 12:14], dim=1)
                g = g * (dist / self.goaldist_thr).clamp(0.0, 1.0)
            return g

        def _az_stats(self, Ocur, Onxt):
            nan = float("nan")
            out = {k: nan for k in AZ_COLUMNS}
            out.update(az_form=("magnitude" if self.az_penalty_name == "magnitude" else ("sign" if self.az_penalty_name == "orig" else self.az_penalty_name)),
                       az_gate_on=int(bool(self.gate_zig)), az_f_clear=int(self.az_f_clear), az_f_bear=int(self.az_f_bear),
                       az_f_goal=int(bool(self.gate_goaldist)), az_clear_thr=float(self.caas_clear_thr),
                       az_bear_thr=float(self.caas_bear_thr), az_goal_thr=float(self.goaldist_thr), az_n_pair=0)
            if Ocur is None:
                return out
            with th.no_grad():
                wc = self._policy_mean(Ocur)[:, 1]
                wn = self._policy_mean(Onxt)[:, 1]
                pen = AV.az_penalty(self.az_penalty_name, wc, wn, **self._pk_az())
                p_sign = AV.az_penalty("orig", wc, wn, zig_tanh=True, k=K_TANH)
                g = self._smooth_gate(Ocur) if self.gate_zig else th.ones_like(pen)
                lam = float(self.lambda_zig)
                sp, st = float(pen.sum()), float(p_sign.sum())
                gp = float((g * pen).sum())
                out.update(az_n_pair=int(Ocur.shape[0]), az_frac_reversed=float((wc * wn < 0).float().mean()),
                           az_g_mean=float(g.mean()), az_g_weighted=(gp / sp if sp > 0 else nan),
                           az_g_weighted_sign=(float((g * p_sign).sum()) / st if st > 0 else nan),
                           az_penalty_mean=float(pen.mean()), az_full=float((g * pen).mean()),
                           az_full_x_lambda=lam * float((g * pen).mean()), az_weights_effective=(lam * gp / sp if sp > 0 else nan),
                           az_weights_effective_mean_g=lam * float(g.mean()))
            return out

        def _pre_stats(self, rb, Oreal, Ocur, Onxt, Ccur, Cnxt):
            st = super()._pre_stats(rb, Oreal, Ocur, Onxt, Ccur, Cnxt)
            st.update(self._az_stats(Ocur, Onxt))
            return st

        def _write_loss(self, row):
            """= PaperVariantHERPPO._write_loss with the base LOSS_COLUMNS + AZ_COLUMNS (appended at the end)."""
            p = self.log_loss
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
            new = not os.path.exists(p)
            cols = list(PVM.LOSS_COLUMNS) + [k for k in AZ_COLUMNS if k not in PVM.LOSS_COLUMNS]
            with open(p, "a", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                if new:
                    wr.writeheader()
                wr.writerow({k: row.get(k, "") for k in cols})

    AZHERPPO.__qualname__ = "AZHERPPO"
    AZHERPPO.__module__ = __name__
    globals()["AZHERPPO"] = AZHERPPO
    _K["AZ"] = AZHERPPO
    return AZHERPPO


def kwarg_model(method_name, b, use_her=True):
    """AZHERPPO constructor kwargs for run weights b (besides the shared PPO/HER ones). Mapping =
    core.model_factory.make_model AZONLY/AZSX/AZSL2/AZSG (common + _az_kw_zig), with weights and gate taken from
    the RUN."""
    from config import CAPS_SIGMA
    kw = dict(use_her=use_her, smooth_mode="caps", caas_clear_thr=b["clear_thr"], caas_bear_thr=b["bear_thr"], lambda_zig=b["lambda_zig"],
              zig_tanh=True, gate_zig=b["gate"], gate_goaldist=b["f_goal"], goaldist_thr=b["goal_thr"], az_f_clear=b["f_clear"],
              az_f_bear=b["f_bear"])
    if method_name == "AZ":
        kw.update(caps_sigma=CAPS_SIGMA, caps_lambda_t=0.0, caps_lambda_s=0.0)
    elif method_name == "AZJACX":
        kw.update(caps_sigma=CAPS_SIGMA, caps_lambda_t=0.0, caps_lambda_s=0.0, jacx_w=b["w"])
    elif method_name == "AZCAPS":
        kw.update(caps_sigma=b["sigma"], caps_lambda_t=b["lambda_t"], caps_lambda_s=b["lambda_s"], caps_unsquared=b["caps_unsquared"])
    elif method_name == "AZGCP":
        kw.update(caps_sigma=CAPS_SIGMA, caps_lambda_t=0.0, caps_lambda_s=0.0, gradcaps_lambda=b["lambda_gc"], gradcaps_eps=b["eps"])
    else:
        raise ValueError(method_name)
    return kw


def required_az_attrs(method_name, b):
    """AZ/gate attributes that MUST be set (used by methods.expected_attrs; checked at every update)."""
    return dict(lambda_zig=b["lambda_zig"], zig_tanh=True, gate_zig=b["gate"], gate_goaldist=b["f_goal"], caas_clear_thr=b["clear_thr"],
                caas_bear_thr=b["bear_thr"], goaldist_thr=b["goal_thr"], az_f_clear=b["f_clear"], az_f_bear=b["f_bear"],
                az_penalty_name=FORM_PENALTY[b["form"]], az_k=K_TANH, az_tau=0.0, az_h=0.0, az_gate_obs="noise", az_pair_obs="noise",
                az_warmup_start=0, az_warmup_step=0, az_sr_ref=0.0, az_limit_mu=1.1)


def term_expected(method_name, b):
    """Active loss terms that MUST be present (purity): backbone terms + az_before_lambda."""
    s = {"az_before_lambda"}
    bb = U.BACKBONE_AZ[method_name]
    if bb == "JACX":
        s.add("jacx")
    elif bb == "GCP":
        s.add("gradcaps_t")
    elif bb == "CAPSL2":
        s |= ({"caps_t"} if b["lambda_t"] > 0 else set()) | ({"caps_s"} if b["lambda_s"] > 0 else set())
    return s
