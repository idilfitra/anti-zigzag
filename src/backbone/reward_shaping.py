# -*- coding: utf-8 -*-
"""dense01 reward override: -0.01 per step + 0.1 (d_prev - d) / k; collision -1 and success +1 (terminal).
The 'dense' scheme uses -0.001 per step; 'sparse' uses 0."""
from __future__ import annotations

import backbone_utils as U

MARKER = "_bb_reward"


def factory_default(scheme):
    return U.STEP_PENALTY_DENSE_ENV_FROZEN if U.is_dense(scheme) else 0.0


def apply_reward(e, scheme):
    """Override the env step_penalty (2D or MJ) for the scheme; idempotent; -> the same env."""
    b = e.unwrapped
    if getattr(b, MARKER, None) is not None:
        if b._bb_reward.get("scheme") != scheme:
            raise RuntimeError("[reward_shaping] env already marked with scheme %r, requested %r"
                               % (b._bb_reward.get("scheme"), scheme))
        return e
    dense = bool(getattr(b, "dense", getattr(b, "dense_progress", False)))
    sp0 = float(b.step_penalty)
    if dense != U.is_dense(scheme) or sp0 != factory_default(scheme) or abs(float(b.k) - U.K_WORLD) > 1e-15:
        raise RuntimeError("[reward_shaping] factory env %s unexpected: dense %r, step_penalty %r (expected %r), k %r"
                           % (type(b).__name__, dense, sp0, factory_default(scheme), getattr(b, "k", None)))
    new = U.step_penalty(scheme)
    b.step_penalty = new
    for name in ("simk", "sim"):
        s = getattr(b, name, None)
        if s is not None and hasattr(s, "step_penalty"):
            s.step_penalty = new
    setattr(b, MARKER, dict(version=U.REWARD_VERSION[scheme] if U.is_dense(scheme) else "sparse (+1/-1/0)", scheme=scheme,
                            step_penalty_factory=sp0, step_penalty=new, k=float(b.k)))
    return e


def installed(T):
    BK = getattr(T, "_BK", None)
    return bool(getattr(T, "_bb_reward_installed", False) and BK is not None and getattr(BK, "_bb_reward_installed", False))


def install(T):
    """Wrap T._BK.create_env and T.build_app (once per process; idempotent)."""
    BK = T._BK
    if not getattr(BK, "_bb_reward_installed", False):
        orig = BK.create_env

        def create_env_bb(backend, map_name, seed, reward="sparse", k=BK.K_L1, lidar="lf"):
            # reward = study SCHEME (sparse | dense | dense01); the env factory gets the env reward (dense01 -> 'dense')
            return apply_reward(orig(backend, map_name, seed, U.reward_env(reward), k=k, lidar=lidar), reward)

        create_env_bb._bb_orig = orig
        BK.create_env = create_env_bb
        BK._bb_create_env_orig = orig
        BK._bb_reward_installed = True
    if not getattr(T, "_bb_reward_installed", False):
        app_orig = T.build_app

        def build_app_bb(reward):
            a = app_orig(U.reward_env(reward))         # dense01 -> 'dense' AppConfig, step penalty set per scheme
            if U.is_dense(reward):
                if float(a.env.step_penalty) != U.STEP_PENALTY_DENSE_ENV_FROZEN:
                    raise RuntimeError("[reward_shaping] AppConfig dense factory step_penalty %r != %r"
                                       % (a.env.step_penalty, U.STEP_PENALTY_DENSE_ENV_FROZEN))
                a.env.step_penalty = U.step_penalty(reward)
            return a

        build_app_bb._orig = getattr(app_orig, "_orig", app_orig)
        build_app_bb._bb_wrapped = app_orig
        T.build_app = build_app_bb
        T._bb_reward_installed = True
    return T
