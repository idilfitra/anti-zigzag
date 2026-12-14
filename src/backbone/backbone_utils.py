# -*- coding: utf-8 -*-
"""Constants, weight schema of each method, run naming rule (tag), and result folder locations."""
from __future__ import annotations

import io
import os
import re
import json
import math

import locations as J

# ---------------------------------------------------------------------------------------------------------------
# locations
# ---------------------------------------------------------------------------------------------------------------
ROOT_DIR = J.RESULTS_DIR
SWEEP_ROOT = os.path.join(ROOT_DIR, "sweep")

BASE_5HZ_DIR = J.BASE_5HZ_DIR
ALGO = J.ALGO


def reward_root(scheme, root=None):
    return os.path.join(root or SWEEP_ROOT, scheme)


def run_root(scheme, root=None):
    return os.path.join(reward_root(scheme, root), "run")


def root_eval(scheme, root=None):
    return os.path.join(reward_root(scheme, root), "eval")


# ---------------------------------------------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------------------------------------------
HER_VARIANT = "hist_cut"
LABEL_DENSE = "no_HER"                                 # CFG label_her marker, dense schemes (recorded only; no HER)
REWARD_SCHEMES = ("sparse", "dense", "dense01")
AZ_METHODS = ["AZ", "AZJACX", "AZCAPS", "AZGCP"]
BACKBONE_AZ = {"AZ": None, "AZJACX": "JACX", "AZCAPS": "CAPSL2", "AZGCP": "GCP"}
BB_SPARSE_OLD = ["HER", "CAPSL2", "GCP", "JACX"]
# AZ methods (antizigzag.AZHERPPO) exist for the sparse and dense01 schemes; the 'dense' scheme (-0.001) has none.
METHODS_BY_REWARD = {"sparse": BB_SPARSE_OLD + AZ_METHODS, "dense": ["PPO", "CAPSL2", "GCP", "JACX"],
                     "dense01": ["PPO", "CAPSL2", "GCP", "JACX"] + AZ_METHODS}
REWARD_ENV = {"sparse": "sparse", "dense": "dense", "dense01": "dense"}    # base env reward (dense01 = dense env)
METHOD_LIST = ["HER", "PPO", "CAPSL2", "GCP", "JACX"] + AZ_METHODS
MJ_MAPS = list(J.MJ_MAPS)

BACKEND, LIDAR, ENV_CLASS = "mj", "lf", "Tb3NavEnvLF"
TOTAL = 300_000
FINAL_STEP = 301056
CKPT_EVERY = 10_000
CKPT_STEPS = [CKPT_EVERY * k for k in range(1, TOTAL // CKPT_EVERY + 1)]   # 30 points 10k..300k
N_EP_EVAL = 300
EVAL_SEED_BASE = 777000
STEP_PENALTY_DENSE = -0.001
STEP_PENALTY_DENSE_ENV_FROZEN = -0.010            # env default (burger_env_lf / Tb3NavEnv) OVERRIDDEN by reward_shaping
DENSE_PROGRESS_COEF = 0.1                        # 0.1 (d_prev - d)/k ; k = K_WORLD (base env formula, scaled by /k)
REWARD_VERSION_DENSE = "dense: -0.001/step + 0.1(d_prev-d)/k; collision -1, success +1 (terminal, checked first); timeout truncation"
STEP_PENALTY_DENSE01 = -0.01
REWARD_VERSION_DENSE01 = ("dense01: -0.01/step + 0.1(d_prev-d)/k; collision -1, success +1 (terminal, checked first); timeout truncation "
                          "(= dense scheme except for the step penalty)")
STEP_PENALTY_BY_REWARD = {"sparse": 0.0, "dense": STEP_PENALTY_DENSE, "dense01": STEP_PENALTY_DENSE01}
REWARD_VERSION = {"sparse": "sparse +1/-1/0 + HER 2b", "dense": REWARD_VERSION_DENSE, "dense01": REWARD_VERSION_DENSE01}
K_WORLD = 0.5


def is_dense(scheme):
    """True for the dense reward schemes (dense -0.001 and dense01 -0.01): 'dense' env + progress, PPO without HER."""
    return REWARD_ENV.get(scheme) == "dense"


def step_penalty(scheme):
    """PRODUCTION step penalty of the scheme (installed by reward_shaping): sparse 0, dense -0.001, dense01 -0.01."""
    return STEP_PENALTY_BY_REWARD[scheme]


def reward_env(scheme):
    """Reward requested from the env factory ('sparse' | 'dense'); unknown scheme -> KeyError."""
    return REWARD_ENV[scheme]


# expected PPO settings per scheme/method (checked on every built model)
PPO_BASE = dict(n_steps=512, batch_size=512, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                learning_rate=3e-4, vf_coef=0.5, max_grad_norm=0.5, net_pi=[128, 128], net_vf=[128, 128], n_envs=4, obs_dim=16)


def expected_ppo(scheme, method_name):
    """Protocol PPO settings: target_kl 0.05 for all methods except dense PPO (paper baseline without a KL target)."""
    h = dict(PPO_BASE)
    h["target_kl"] = None if (is_dense(scheme) and method_name == "PPO") else 0.05
    if not (is_dense(scheme) and method_name == "PPO"):
        h.update(size=5.0, goal_radius=0.25)
    return h


# ---------------------------------------------------------------------------------------------------------------
# WEIGHT SCHEMA per method
# ---------------------------------------------------------------------------------------------------------------
NOMINAL_GATE = dict(clear_thr=0.3, bear_thr=0.5, goal_thr=0.3)     # = config.AZ_GATE caas_clear_thr/caas_bear_thr/goaldist_thr
GATE_FLAGS = {"gate": True, "f_clear": True, "f_bear": True, "f_goal": True}
AZ_FORMS = ("sign", "magnitude")                                       # sign (paper, default) / magnitude (ablation)
WEIGHT_SCHEMA = {
    "HER": dict(required=(), flag={}),
    "PPO": dict(required=(), flag={}),
    "CAPSL2": dict(required=("lambda_t", "lambda_s", "sigma"), flag={"caps_unsquared": True}),
    "GCP": dict(required=("lambda_gc", "eps"), flag={}),
    "JACX": dict(required=("w",), flag={}),
    "AZ": dict(required=("lambda_zig",), flag=dict(GATE_FLAGS), numeric=dict(NOMINAL_GATE), text={"form": AZ_FORMS}),
    "AZJACX": dict(required=("w", "lambda_zig"), flag=dict(GATE_FLAGS), numeric=dict(NOMINAL_GATE), text={"form": AZ_FORMS}),
    "AZCAPS": dict(required=("lambda_t", "lambda_s", "sigma", "lambda_zig"), flag=dict(GATE_FLAGS, caps_unsquared=True),
                   numeric=dict(NOMINAL_GATE), text={"form": AZ_FORMS}),
    "AZGCP": dict(required=("lambda_gc", "eps", "lambda_zig"), flag=dict(GATE_FLAGS), numeric=dict(NOMINAL_GATE),
                  text={"form": AZ_FORMS}),
}
WEIGHT_ABBREV = {"lambda_t": "t", "lambda_s": "s", "sigma": "sg", "lambda_gc": "gc", "eps": "e", "w": "w", "lambda_zig": "z"}
RE_TAG = re.compile(r"^[A-Za-z0-9\-]+$")


def fnum(x):
    """Number -> name fragment (point -> 'p', minus -> 'm'): 0.05 -> 0p05, 1e-05 -> 1em05, 10.0 -> 10."""
    s = repr(float(x))
    if s.endswith(".0"):
        s = s[:-2]
    return s.replace(".", "p").replace("-", "m").replace("+", "")


def normalize_weights(method_name, weights):
    """-> COMPLETE weight dict (float; bool flags filled with defaults). ValueError if the schema is violated."""
    if method_name not in WEIGHT_SCHEMA:
        raise ValueError("unknown method: %r (choices %s)" % (method_name, METHOD_LIST))
    if not isinstance(weights, dict):
        raise ValueError("weights for %s must be a dict" % method_name)
    sk = WEIGHT_SCHEMA[method_name]
    numeric, text = sk.get("numeric", {}), sk.get("text", {})
    known_keys = set(sk["required"]) | set(sk["flag"]) | set(numeric) | set(text)
    unknown_keys = sorted(set(weights) - known_keys)
    if unknown_keys:
        raise ValueError("weights for %s contain unknown keys %s (schema: required %s, flags %s, numeric %s, text %s)" % (
            method_name, unknown_keys, list(sk["required"]), list(sk["flag"]), list(numeric), list(text)))
    out = {}
    for k in sk["required"]:
        if k not in weights:
            raise ValueError("weights for %s: required key %r is missing" % (method_name, k))
        v = weights[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError("weight %s.%s must be a finite number: %r" % (method_name, k, v))
        out[k] = float(v)
    for k, default in sk["flag"].items():
        v = weights.get(k, default)
        if not isinstance(v, bool):
            raise ValueError("flag %s.%s must be bool: %r" % (method_name, k, v))
        out[k] = v
    for k, default in numeric.items():
        v = weights.get(k, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
            raise ValueError("threshold %s.%s must be a finite number > 0: %r" % (method_name, k, v))
        out[k] = float(v)
    for k, allowed in text.items():
        v = weights.get(k, allowed[0])
        if v not in allowed:
            raise ValueError("%s.%s must be one of %s: %r" % (method_name, k, list(allowed), v))
        out[k] = v
    bb = BACKBONE_AZ.get(method_name, method_name)                   # same backbone weight rules for AZ+backbone methods
    if bb == "CAPSL2":
        if out["lambda_t"] < 0 or out["lambda_s"] < 0 or (out["lambda_t"] == 0 and out["lambda_s"] == 0):
            raise ValueError("%s: lambda_t, lambda_s >= 0 and not both 0" % method_name)
        if out["sigma"] <= 0:
            raise ValueError("%s: sigma > 0" % method_name)
    if bb == "GCP" and (out["lambda_gc"] <= 0 or out["eps"] <= 0):
        raise ValueError("%s: lambda_gc > 0 and eps > 0" % method_name)
    if bb == "JACX" and out["w"] <= 0:
        raise ValueError("%s: w > 0" % method_name)
    if method_name in AZ_METHODS:
        if out["lambda_zig"] <= 0:
            raise ValueError("%s: lambda_zig > 0" % method_name)
        f = {"clear_thr": "f_clear", "bear_thr": "f_bear", "goal_thr": "f_goal"}
        if not out["gate"]:
            if not all(out[x] for x in f.values()) or any(out[k] != v for k, v in NOMINAL_GATE.items()):
                raise ValueError("%s: gate off -> factor switches & thresholds must be nominal (unused; one tag per configuration)" % method_name)
        else:
            if not any(out[x] for x in f.values()):
                raise ValueError("%s: all gate factors off = gate off -> use gate False" % method_name)
            for k, fk in f.items():
                if not out[fk] and out[k] != NOMINAL_GATE[k]:
                    raise ValueError("%s: factor %s off -> threshold %s must be nominal %g" % (method_name, fk, k, NOMINAL_GATE[k]))
    return out


def gate_suffix(b):
    if not b["gate"]:
        s = "-goff"
    else:
        s = ""
        for fk, k, a, ka in (("f_clear", "clear_thr", "-noc", "-c"), ("f_bear", "bear_thr", "-nob", "-b"), ("f_goal", "goal_thr", "-nod", "-d")):
            if not b[fk]:
                s += a
            elif b[k] != NOMINAL_GATE[k]:
                s += ka + fnum(b[k])
    if b["form"] == "magnitude":
        s += "-mag"
    return s


def tag(method_name, weights):
    """DETERMINISTIC run tag from (method, complete weights): HER | PPO | CAPSL2-t0p05-s0p05-sg0p05[-sq] |
    GCP-gc0p005-e0p01 | JACX-w0p001."""
    b = normalize_weights(method_name, weights)
    if method_name in ("HER", "PPO"):
        return method_name
    s = method_name + "".join("-" + WEIGHT_ABBREV[k] + fnum(b[k]) for k in WEIGHT_SCHEMA[method_name]["required"])
    if method_name in ("CAPSL2", "AZCAPS") and not b["caps_unsquared"]:
        s += "-sq"
    if method_name in AZ_METHODS:
        s += gate_suffix(b)
    if not RE_TAG.match(s) or "_" in s:
        raise ValueError("invalid tag: " + s)
    return s


# ---------------------------------------------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------------------------------------------
def p_episode(map_name):
    if map_name not in MJ_MAPS:
        raise ValueError("MJ test only for %s (episode set + MJ lidar obs0 reference): %r" % (MJ_MAPS, map_name))
    return J.P_EPISODE[map_name]


def p_obs0(map_name):
    if map_name not in MJ_MAPS:
        raise ValueError("obs0 reference only for %s: %r" % (MJ_MAPS, map_name))
    return J.P_OBS0[map_name]


def read_json(p, default=None):
    try:
        with io.open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            x = float(x)
    except Exception:
        pass
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def write_json(p, content):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean(content), f, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, p)


# ---------------------------------------------------------------------------------------------------------------
# naming
# ---------------------------------------------------------------------------------------------------------------
def name_run(method_name, weights, map_name, seed):
    return tag(method_name, weights) + "_" + map_name + "_s" + str(int(seed))


def name_run_train(scheme, method_name, weights, map_name, seed):
    """Run name inside the folder (rule of train._train_one: <method>_<infix_run>_<reward>_<map>_s<seed>,
    infix_run = tag)."""
    return method_name + "_" + tag(method_name, weights) + "_" + scheme + "_" + map_name + "_s" + str(int(seed))


def parse_name(name):
    parts = name.split("_")
    if len(parts) != 3 or parts[1] not in MJ_MAPS or not parts[2].startswith("s") or not parts[2][1:].isdigit() or not RE_TAG.match(parts[0]):
        raise SystemExit("unknown run name: " + name)
    return parts[0], parts[1], int(parts[2][1:])


def dir_run(scheme, method_name, weights, map_name, seed, root=None):
    return os.path.join(root or run_root(scheme), name_run(method_name, weights, map_name, seed))


def run_spec(scheme, name, root=None):
    """(method_name, weights, map_name, seed) from the run's _run_config.json (source of truth for the run weights);
    checks tag == name and the same scheme."""
    t, map_name, seed = parse_name(name)
    pm = read_json(os.path.join(root or run_root(scheme), name, "_run_config.json"), {}) or {}
    lg, b = pm.get("method_name"), pm.get("weights")
    if lg is None or b is None:
        raise RuntimeError("run " + name + ": _run_config.json has no method_name/weights")
    if pm.get("scheme") != scheme:
        raise RuntimeError("run " + name + ": scheme %r != %r" % (pm.get("scheme"), scheme))
    if tag(lg, b) != t:
        raise RuntimeError("run " + name + ": tag from JSON weights (" + tag(lg, b) + ") != name")
    return lg, normalize_weights(lg, b), map_name, seed


def p_model(scheme, method_name, weights, map_name, seed, root=None):
    return os.path.join(dir_run(scheme, method_name, weights, map_name, seed, root), "models",
                        name_run_train(scheme, method_name, weights, map_name, seed) + "_final.zip")
