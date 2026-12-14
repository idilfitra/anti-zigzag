"""Model builders for every method, configured from AppConfig."""
from __future__ import annotations

import paths  # noqa: F401

from typing import Any

from config import AppConfig, METHODS, AZ_GATE, CAPS_SIGMA, GRADCAPS_EPS


def _resolve_device(app: AppConfig) -> str:
    dev = (app.compute.device or "cpu").lower()
    if dev in ("cuda", "gpu"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"
    return "cpu"


def _base_kw(app: AppConfig, seed: int, device: str) -> dict[str, Any]:
    p = app.ppo
    return dict(
        policy_kwargs=p.policy_kwargs(),
        n_steps=p.n_steps, batch_size=p.batch_size, n_epochs=p.n_epochs,
        gamma=p.gamma, gae_lambda=p.gae_lambda, clip_range=p.clip_range,
        ent_coef=p.ent_coef, learning_rate=p.learning_rate,
        max_grad_norm=p.max_grad_norm, vf_coef=p.vf_coef,
        seed=seed, verbose=0, device=device,
    )


def make_model(method: str, venv, seed: int, app: AppConfig | None = None):
    """Build the SB3 model for ``method`` on vec-env ``venv`` with ``seed``."""
    app = app or AppConfig()
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; known={list(METHODS)}")
    dev = _resolve_device(app)
    kw = _base_kw(app, seed, dev)
    her = dict(target_kl=app.her.target_kl, size=app.env.size, goal_radius=app.env.goal_radius)

    if method == "PPO":
        from stable_baselines3 import PPO
        return PPO("MlpPolicy", venv, **kw)

    if method in ("HER", "SIVA"):                 # SIVA not included (rejected by core.trainer)
        from ppo_her import HERPPO
        return HERPPO("MlpPolicy", venv, **her, **kw)

    # ---- all other arms: one PaperVariantHERPPO code path ----
    from paper_variants import PaperVariantHERPPO
    common = dict(use_her=True, smooth_mode="caps", caps_sigma=CAPS_SIGMA,
                  caas_clear_thr=AZ_GATE["caas_clear_thr"],
                  caas_bear_thr=AZ_GATE["caas_bear_thr"])

    if method == "CAPSL2":
        c = app.capsl2
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=c.lambda_t, caps_lambda_s=c.lambda_s,
                                  caps_unsquared=True)
    if method == "GRADCAPS":
        g = app.gradcaps
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=0.0, caps_lambda_s=g.lambda_s,
                                  gradcaps_lambda=g.lambda_gc, gradcaps_eps=GRADCAPS_EPS)
    if method == "JACX":
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=0.0, caps_lambda_s=0.0, jacx_w=app.jacx.w)
    if method == "AZONLY":
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=0.0, caps_lambda_s=0.0,
                                  lambda_zig=app.azonly.lambda_zig, **_az_kw_zig())
    if method == "AZSX":
        x = app.azsx
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=0.0, caps_lambda_s=0.0, jacx_w=x.w,
                                  lambda_zig=x.lambda_zig, **_az_kw_zig())
    if method == "AZSL2":
        z = app.azsl2
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=z.lambda_t, caps_lambda_s=z.lambda_s,
                                  caps_unsquared=True,
                                  lambda_zig=z.lambda_zig, **_az_kw_zig())
    if method == "AZSG":
        g = app.azsg
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=0.0, caps_lambda_s=g.lambda_s,
                                  gradcaps_lambda=g.lambda_gc, gradcaps_eps=GRADCAPS_EPS,
                                  lambda_zig=g.lambda_zig, **_az_kw_zig())
    raise ValueError(method)                       # unknown or not included method (e.g. AZS)


def _az_kw_zig() -> dict[str, Any]:
    """Subset of AZ_GATE that PaperVariantHERPPO accepts for the sign term."""
    return dict(zig_tanh=AZ_GATE["zig_tanh"], gate_zig=AZ_GATE["gate_zig"],
                gate_goaldist=AZ_GATE["gate_goaldist"], goaldist_thr=AZ_GATE["goaldist_thr"])


def save_model(model, path: str) -> str:
    """Save the SB3 policy to .zip, robust for the HER family (drops the transient _gc callback)."""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    gc = getattr(model, "_gc", None)
    try:
        if gc is not None:
            model._gc = None
        model.save(path)
    finally:
        if gc is not None:
            model._gc = gc
    return path


def network_arch_summary(app: AppConfig) -> str:
    p = app.ppo
    return (f"MlpPolicy: actor pi={p.net_pi}, critic vf={p.net_vf}, tanh; "
            f"obs_dim={app.env.obs_dim}, act_dim=2 (Box[-1,1]^2)")
