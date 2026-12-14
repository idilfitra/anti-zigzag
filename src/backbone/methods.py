# -*- coding: utf-8 -*-
"""Model builder per method (PPO, CAPSL2, GCP, JACX, AZ, AZ+backbone) with weights from the run arguments."""
from __future__ import annotations

import math

import backbone_utils as U

GCP_FORBIDDEN = ("caps_lambda_t", "caps_lambda_s", "jacx_w", "lambda_zig", "az_cb")
_K = {}


def pv_class():
    from paper_variants import PaperVariantHERPPO
    return PaperVariantHERPPO


def gcp_class():
    if "GCP" in _K:
        return _K["GCP"]
    PV = pv_class()

    class GCPPureHERPPO(PV):
        """Pure Grad-CAPS (Lee et al. 2024, Eq. 18, temporal term only; Lee ignores lambda_S). CAPS/JACX/AZ paths
        are disabled."""

        def __init__(self, *args, gradcaps_lambda=None, gradcaps_eps=None, **kwargs):
            forbidden = sorted(k for k in kwargs if k in ("caps_lambda_t", "caps_lambda_s", "caps_unsquared", "jacx_w", "lambda_zig"))
            if forbidden:
                raise TypeError("[GCP] kwarg %s is REMOVED from the pure Grad-CAPS method" % forbidden)
            if gradcaps_lambda is None or gradcaps_eps is None:
                if kwargs.get("_init_setup_model", True) is not False:
                    raise TypeError("[GCP] gradcaps_lambda and gradcaps_eps are required (run weights)")
                gl, ge = 0.0, 1e-2          # ONLY for BaseAlgorithm.load: the real values are restored from the zip
            else:
                gl, ge = float(gradcaps_lambda), float(gradcaps_eps)
                if not (gl > 0 and math.isfinite(gl) and ge > 0 and math.isfinite(ge)):
                    raise ValueError("[GCP] gradcaps_lambda and gradcaps_eps must be > 0: %r %r" % (gradcaps_lambda, gradcaps_eps))
            super().__init__(*args, caps_lambda_t=0.0, caps_lambda_s=0.0, jacx_w=0.0, lambda_zig=0.0, gradcaps_lambda=gl,
                             gradcaps_eps=ge, **kwargs)

        def __setattr__(self, k, v):
            if k in GCP_FORBIDDEN and (v is None or float(v) != 0.0):
                raise RuntimeError("[GCP] %s = %r REJECTED: that term is removed from pure Grad-CAPS" % (k, v))
            super().__setattr__(k, v)

        def _caps_dist(self, *a, **k):
            raise RuntimeError("[GCP] CAPS distance (CAPS spatial/temporal terms) is REMOVED from pure Grad-CAPS")

        def _jacx_fro2(self, *a, **k):
            raise RuntimeError("[GCP] Action-Jacobian term is REMOVED from the pure Grad-CAPS method")

    GCPPureHERPPO.__qualname__ = "GCPPureHERPPO"
    GCPPureHERPPO.__module__ = __name__
    globals()["GCPPureHERPPO"] = GCPPureHERPPO
    _K["GCP"] = GCPPureHERPPO
    return GCPPureHERPPO


def expected_class(method_name):
    if method_name in U.AZ_METHODS:
        import antizigzag as AZ
        return AZ.az_class()
    if method_name == "HER":
        from ppo_her import HERPPO
        return HERPPO
    if method_name == "PPO":
        from stable_baselines3 import PPO
        return PPO
    if method_name == "GCP":
        return gcp_class()
    return pv_class()


def build(method_name, venv, seed, app, weights, scheme="sparse"):
    """Model of the method with the run weights. PPO kw = core.model_factory._base_kw (identical to make_model /
    make_model_noher)."""
    if scheme not in U.REWARD_SCHEMES or method_name not in U.METHODS_BY_REWARD[scheme]:
        raise ValueError("method %r is not a method of scheme %r" % (method_name, scheme))
    b = U.normalize_weights(method_name, weights)
    from core.model_factory import _base_kw, _resolve_device
    from config import AZ_GATE, CAPS_SIGMA
    kw = _base_kw(app, seed, _resolve_device(app))
    her = dict(target_kl=app.her.target_kl, size=app.env.size, goal_radius=app.env.goal_radius)
    use_her = scheme == "sparse"
    if method_name == "HER":
        from ppo_her import HERPPO
        m = HERPPO("MlpPolicy", venv, **her, **kw)
    elif method_name == "PPO":
        from stable_baselines3 import PPO
        m = PPO("MlpPolicy", venv, **kw)                 # = make_model_noher('PPO'): plain SB3 PPO, no target_kl
    else:
        common = dict(use_her=use_her, smooth_mode="caps", caas_clear_thr=AZ_GATE["caas_clear_thr"],
                      caas_bear_thr=AZ_GATE["caas_bear_thr"])
        if method_name == "CAPSL2":
            m = pv_class()("MlpPolicy", venv, **her, **kw, **common, caps_sigma=b["sigma"], caps_lambda_t=b["lambda_t"],
                           caps_lambda_s=b["lambda_s"], caps_unsquared=b["caps_unsquared"])
        elif method_name == "JACX":
            m = pv_class()("MlpPolicy", venv, **her, **kw, **common, caps_sigma=CAPS_SIGMA, caps_lambda_t=0.0, caps_lambda_s=0.0,
                           jacx_w=b["w"])
        elif method_name == "GCP":
            m = gcp_class()("MlpPolicy", venv, **her, **kw, **common, caps_sigma=CAPS_SIGMA, gradcaps_lambda=b["lambda_gc"],
                            gradcaps_eps=b["eps"])
        elif method_name in U.AZ_METHODS:
            import antizigzag as AZ
            # use_her False (as in CAPSL2/JACX/GCP dense). Scheme 'dense' (-0.001) is still rejected up front.
            if not use_her and scheme != "dense01":
                raise ValueError("AZ methods only for the sparse scheme (PPO+HER 2b) or dense01 (PPO without HER)")
            m = AZ.az_class()("MlpPolicy", venv, **her, **kw, **AZ.kwarg_model(method_name, b, use_her=use_her))
            m.set_az_variant(az_penalty_name=AZ.FORM_PENALTY[b["form"]])
        else:
            raise ValueError(method_name)
    m.bb_method = method_name
    m.bb_weights = dict(b)
    m.bb_scheme = scheme
    problems = check_attr(m, method_name, b, n_envs=int(venv.num_envs), scheme=scheme)
    if problems:
        raise RuntimeError("[bb] model %s/%s not as expected: %s" % (scheme, method_name, "; ".join(problems)))
    return m


def expected_attrs(method_name, b, scheme="sparse"):
    """Smoothing attributes that MUST be set (exact values)."""
    if method_name in ("HER", "PPO"):
        return {}
    target_attrs = dict(caps_lambda_t=0.0, caps_lambda_s=0.0, jacx_w=0.0, gradcaps_lambda=0.0, lambda_zig=0.0, az_cb=0.0,
                        az_logstd_min=None, use_her=(scheme == "sparse"), smooth_mode="caps")
    if method_name == "CAPSL2":
        target_attrs.update(caps_lambda_t=b["lambda_t"], caps_lambda_s=b["lambda_s"], caps_sigma=b["sigma"], caps_unsquared=b["caps_unsquared"])
    elif method_name == "JACX":
        target_attrs.update(jacx_w=b["w"])
    elif method_name == "GCP":
        target_attrs.update(gradcaps_lambda=b["lambda_gc"], gradcaps_eps=b["eps"])
    elif method_name in U.AZ_METHODS:
        import antizigzag as AZ
        bb = U.BACKBONE_AZ[method_name]
        if bb == "JACX":
            target_attrs.update(jacx_w=b["w"])
        elif bb == "CAPSL2":
            target_attrs.update(caps_lambda_t=b["lambda_t"], caps_lambda_s=b["lambda_s"], caps_sigma=b["sigma"], caps_unsquared=b["caps_unsquared"])
        elif bb == "GCP":
            target_attrs.update(gradcaps_lambda=b["lambda_gc"], gradcaps_eps=b["eps"])
        target_attrs.update(AZ.required_az_attrs(method_name, b))
    return target_attrs


def check_attr(m, method_name, b, n_envs=None, scheme="sparse"):
    """-> violations (empty = pass): exact class, smoothing attributes, protocol PPO settings, recorded weights."""
    problems = []
    K = expected_class(method_name)
    if type(m) is not K:
        problems.append("class %s != %s" % (type(m).__name__, K.__name__))
    for k, v in expected_attrs(method_name, b, scheme).items():
        x = getattr(m, k, "<not set>")
        if (v is None and x is not None) or (v is not None and x != v):
            problems.append("%s = %r != %r" % (k, x, v))
    if method_name in ("HER", "PPO") and any(hasattr(m, k) for k in ("caps_lambda_t", "jacx_w", "gradcaps_lambda")):
        problems.append("baseline method has smoothing attributes")
    if U.is_dense(scheme) and bool(getattr(m, "use_her", False)):
        problems.append("dense: use_her True")
    H = U.expected_ppo(scheme, method_name)
    pk = m.policy_kwargs.get("net_arch", {}) if isinstance(m.policy_kwargs, dict) else {}
    actual = dict(n_steps=int(m.n_steps), batch_size=int(m.batch_size), n_epochs=int(m.n_epochs), gamma=float(m.gamma),
                  gae_lambda=float(m.gae_lambda), clip_range=float(m.clip_range(1.0)), ent_coef=float(m.ent_coef),
                  learning_rate=float(m.learning_rate), target_kl=(None if m.target_kl is None else float(m.target_kl)),
                  vf_coef=float(m.vf_coef), max_grad_norm=float(m.max_grad_norm), net_pi=list(pk.get("pi", [])),
                  net_vf=list(pk.get("vf", [])), obs_dim=int(m.observation_space.shape[0]))
    if "size" in H:
        actual.update(size=float(getattr(m, "size", float("nan"))), goal_radius=float(getattr(m, "goal_radius", float("nan"))))
    if n_envs is not None:
        actual["n_envs"] = int(n_envs)
    for k, v in actual.items():
        if H[k] != v:
            problems.append("PPO %s = %r != protocol %r" % (k, v, H[k]))
    if getattr(m, "bb_method", None) != method_name or getattr(m, "bb_weights", None) != dict(b):
        problems.append("recorded bb_method/bb_weights do not match")
    if getattr(m, "bb_scheme", scheme) != scheme:
        problems.append("recorded bb_scheme %r != %r" % (getattr(m, "bb_scheme", None), scheme))
    return problems


def installed(m, n_envs):
    """Summary of the installed attributes (recorded in _run_config.json)."""
    out = dict(cls=type(m).__name__, mro=[c.__name__ for c in type(m).__mro__[:5]], seed=int(m.seed),
               her_label=getattr(m, "her_label", None), hv_active=bool(getattr(m, "_hv_active", False)),
               bb_active=bool(getattr(m, "_bb_active", False)), dn_active=bool(getattr(m, "_dn_active", False)),
               bb_method=getattr(m, "bb_method", None), bb_weights=getattr(m, "bb_weights", None), bb_scheme=getattr(m, "bb_scheme", None),
               size=(float(m.size) if hasattr(m, "size") else None),
               goal_radius=(float(m.goal_radius) if hasattr(m, "goal_radius") else None), n_steps=int(m.n_steps),
               batch_size=int(m.batch_size), n_epochs=int(m.n_epochs),
               target_kl=(None if m.target_kl is None else float(m.target_kl)), learning_rate=float(m.learning_rate),
               gamma=float(m.gamma), gae_lambda=float(m.gae_lambda), clip_range=float(m.clip_range(1.0)), ent_coef=float(m.ent_coef),
               vf_coef=float(m.vf_coef), max_grad_norm=float(m.max_grad_norm), n_envs=int(n_envs),
               obs_dim=int(m.observation_space.shape[0]), use_her=bool(getattr(m, "use_her", type(m).__name__ == "HERPPO")))
    for k in ("caps_lambda_t", "caps_lambda_s", "caps_sigma", "caps_unsquared", "jacx_w", "gradcaps_lambda", "gradcaps_eps",
              "lambda_zig", "az_cb", "az_logstd_min", "smooth_mode",
              "zig_tanh", "gate_zig", "gate_goaldist", "caas_clear_thr", "caas_bear_thr", "goaldist_thr", "az_f_clear", "az_f_bear",
              "az_penalty_name", "az_k", "az_tau", "az_h", "az_gate_obs", "az_pair_obs", "az_warmup_start", "az_warmup_step",
              "az_sr_ref", "az_limit_mu"):
        if hasattr(m, k):
            v = getattr(m, k)
            out[k] = v if (v is None or isinstance(v, (bool, str))) else float(v)
    return out
