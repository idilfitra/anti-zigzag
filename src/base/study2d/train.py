# -*- coding: utf-8 -*-
"""Base trainer: build AppConfig and the model, train, save the model, curves, and traces.
Output folder = ROOT (set by the caller)."""
from __future__ import annotations
import os, sys, json, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
EXTRACTED = os.path.normpath(os.path.join(HERE, "..", "lib"))
if EXTRACTED not in sys.path:
    sys.path.insert(0, EXTRACTED)
import paths  # noqa
import numpy as np
from config import AppConfig
from core.grid_map import GridMap
from core.env_spec import EnvSpec
from core.trainer import make_train_venv, make_eval_env_fn, eval_seed_fn_for, eval_summary
from core.model_factory import make_model, save_model
from core.metrics import full_eval
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure as sb3_configure
import gymnasium as gym

BB = ["CAPSL2", "JACX", "GRADCAPS"]
AZ = ["AZSX", "AZSL2", "AZSG"]
METHODS = {"sparse": ["HER"] + BB + AZ, "dense": ["PPO"] + BB + AZ}
TOTAL, EVAL_EVERY, EVAL_EPS = 300_000, 10_000, 100
ROOT = os.environ.get("STUDY_RESULT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUTC = {"goal": 0, "collision": 1, "timeout": 2}
CFG = {"steps": TOTAL, "eval_every": EVAL_EVERY, "eval_eps": EVAL_EPS,   # caller may override
       "obs_noise_train": 0.0, "obs_noise_eval": 0.0,   # UNIFORM model: train / eval sigma (0 = original)
       "noise_train": None, "noise_eval": None,         # core.obs_noise.make_noise_spec spec (takes precedence)
       "variant_az": None,                               # AZ variants (az_variants.normalize_options); None = base AZ
       "log_loss": False, "log_grad": False,     # loss-component logger <ROOT>/loss/<run>.csv
       "preset_variant": None, "folder_variant": None,    # preset & folder names (recorded only)
       "label_her": None,
       "infix_run": None,                               # run-name insert: <method>_<insert>_<reward>_<map>_s<seed>
                                                        # (None = <method>_<reward>_<map>_s<seed>)
       "level_noise": None}                           # noise-level label (e.g. 'clean'; recorded only)
EVAL_BASE = 90000   # FIXED eval suite SHARED by all runs: episode i -> seed 90001+i (at ALL checkpoints/methods/seeds)
_GM: dict[str, GridMap] = {}


class FixedSeedEval(gym.Wrapper):
    """Wrap the eval env so that the i-th reset() uses a FIXED seed (EVAL_BASE+1+i), not a sequential RNG.
    -> identical spawn suite at every checkpoint, method, and training seed (fair + clean curves)."""
    def __init__(self, env, seeds):
        super().__init__(env); self.seeds = list(seeds); self.i = 0

    def reset(self, *, seed=None, options=None):
        s = self.seeds[self.i % len(self.seeds)]; self.i += 1
        return self.env.reset(seed=int(s), options=options)


def fixed_eval_mk(app, spec, reward):
    inner = make_eval_env_fn(app, spec, reward)
    seeds = list(range(EVAL_BASE + 1, EVAL_BASE + 1 + int(app.train.eval_episodes)))
    return lambda _ignored=0: FixedSeedEval(inner(EVAL_BASE), seeds)


def spec_for(env):
    if env not in _GM:
        _GM[env] = GridMap.load(os.path.join(EXTRACTED, "env", env + ".json"))
    return EnvSpec.grid(index=0, name=env, grid_map=_GM[env])


def make_model_noher(method: str, venv, seed: int, app: "AppConfig | None" = None):
    from config import METHODS, AZ_GATE, CAPS_SIGMA, GRADCAPS_EPS
    from core.model_factory import _base_kw, _resolve_device, _az_kw_zig
    app = app or AppConfig()
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; known={list(METHODS)}")
    dev = _resolve_device(app)
    kw = _base_kw(app, seed, dev)
    her = dict(target_kl=app.her.target_kl, size=app.env.size, goal_radius=app.env.goal_radius)

    # PPO & HER without HER == plain SB3 PPO (no smoothing, no relabel)
    if method in ("PPO", "HER"):
        from stable_baselines3 import PPO
        return PPO("MlpPolicy", venv, **kw)

    from paper_variants import PaperVariantHERPPO
    common = dict(use_her=False, smooth_mode="caps", caps_sigma=CAPS_SIGMA,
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
                                  caps_unsquared=True, lambda_zig=z.lambda_zig, **_az_kw_zig())
    if method == "AZSG":
        g = app.azsg
        return PaperVariantHERPPO("MlpPolicy", venv, **her, **kw, **common,
                                  caps_lambda_t=0.0, caps_lambda_s=g.lambda_s,
                                  gradcaps_lambda=g.lambda_gc, gradcaps_eps=GRADCAPS_EPS,
                                  lambda_zig=g.lambda_zig, **_az_kw_zig())
    raise ValueError(method)


def build_app(reward):
    a = AppConfig()
    a.env.min_spawn_dist = 7.0
    a.env.step_penalty = -0.010 if reward == "dense" else 0.0
    a.train.reward_type = reward
    a.train.total_steps = CFG["steps"]
    a.train.eval_every = CFG["eval_every"]
    a.train.eval_episodes = CFG["eval_eps"]
    a.train.eval_seed = 777          # used by core.trainer.eval_seed_fn_for; evaluation here uses EVAL_BASE+1+i
    return a


def _dirs():
    for d in ("curves_raw", "raw", "training_reward", "models"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)


def control_effort(traj, vmax, wmax):
    per = []
    ok = []
    for e in traj:
        A = e["act"]
        if A.ndim != 2 or len(A) == 0:
            continue
        v = (A[:, 0] + 1.0) * 0.5 * vmax
        w = A[:, 1] * wmax
        per.append(float(np.mean(v * v + w * w))); ok.append(bool(e["succ"]))
    per = np.array(per, float); ok = np.array(ok, bool)
    ce_all = float(np.mean(per)) if per.size else float("nan")
    ce_su = float(np.mean(per[ok])) if ok.any() else float("nan")
    return ce_all, ce_su


def noise_spec_for(kind):
    """active noise spec for kind 'train' (training) / 'eval' (None = no noise = original behavior).
    CFG['noise_<kind>'] (dict spec) takes precedence; if None, the simple form obs_noise_train/obs_noise_eval is used
    (uniform model)."""
    from core.obs_noise import make_noise_spec
    s = CFG.get("noise_" + kind)
    if s is not None:
        return make_noise_spec(**s)
    return make_noise_spec("uniform", sigma=float(CFG.get("obs_noise_train" if kind == "train" else "obs_noise_eval", 0.0)))


def eval_capture(model, mk, seed, episodes, vmax, dt, step, obs_noise=0.0, noise=None):
    """full_eval + capture raw per-episode data (actions, positions, outcome). Return (res, traj).
    noise=None & obs_noise=0 -> exactly the original. Structured noise -> model wrapped in StructuredNoisyPolicy
    (RNG default_rng(90000) created ANEW on each call = each checkpoint), then full_eval with obs_noise=0.
    Uniform noise -> full_eval(obs_noise=sigma)."""
    traj = []
    cur = {"a": [], "p": [], "th": [], "r": [], "start": None, "goal": None}
    st = {"ep": -1}

    def on_step(d):
        if d["episode"] != st["ep"]:
            st["ep"] = d["episode"]
            cur["start"] = np.asarray(d["pos"], np.float32); cur["goal"] = np.asarray(d["goal"], np.float32)
        cur["a"].append(np.asarray(d["action"], np.float32))
        cur["p"].append(np.asarray(d["pos"], np.float32))
        cur["th"].append(np.float32(d["theta"])); cur["r"].append(float(d["reward"]))
        if d["done"]:
            ev = d.get("event")
            traj.append(dict(step=step, act=np.array(cur["a"], np.float32),
                             pos=np.array(cur["p"], np.float32), th=np.array(cur["th"], np.float32),
                             ret=float(sum(cur["r"])), steps=len(cur["a"]),
                             outcome=ev, succ=(ev == "goal"),
                             start=cur["start"], goal=cur["goal"]))
            cur["a"], cur["p"], cur["th"], cur["r"] = [], [], [], []
            cur["start"] = cur["goal"] = None

    pred, on = model, float(obs_noise)
    if noise is not None:
        if noise["model"] == "structured":
            from core.obs_noise import StructuredNoisyPolicy, EVAL_NOISE_SEED
            pred = StructuredNoisyPolicy(model, noise["s_lidar"], noise["s_pos"], noise["s_head"],
                                         EVAL_NOISE_SEED)
            on = 0.0
        else:
            on = float(noise["sigma"])
    res = full_eval(pred, mk, seed, episodes, v_max=vmax, dt=dt, keep_actions=False, on_step=on_step,
                    obs_noise=on)   # uniform: eval noise in core/metrics.py (rng = default_rng(seed))
    return res, traj


class CurveCB(BaseCallback):
    def __init__(self, mk, vmax, wmax, dt, eval_eps, every, obs_noise=0.0, noise=None):
        super().__init__()
        self.mk = mk; self.vmax = vmax; self.wmax = wmax; self.dt = dt; self.eps = eval_eps
        self.obs_noise = float(obs_noise)   # eval obs-noise sigma (uniform model, simple form)
        self.noise = noise                  # eval noise spec (None = clean)
        self.every = every; self.nextstep = every; self.k = 0
        self.curve = []; self.raw = []
        self.best_succ = -1.0; self.best_state = None; self.best_step = 0

    def _do_eval(self):
        import torch
        step = int(self.num_timesteps)
        seed = EVAL_BASE   # fixed suite (mk ignores this seed, uses 90001..90100)
        res, traj = eval_capture(self.model, self.mk, seed, self.eps, self.vmax, self.dt, step, self.obs_noise,
                                 noise=self.noise)
        cea, ces = control_effort(traj, self.vmax, self.wmax)
        row = eval_summary(res)
        if self.noise is not None:          # eval-noise markers (extra columns, only when noisy)
            row["noise_eval_model"] = self.noise["model"]
            for k in ("s_lidar", "s_pos", "s_head", "sigma"):
                if k in self.noise:
                    row["noise_eval_" + k] = float(self.noise[k])
        row["step"] = step; row["eval_seed"] = seed
        row["control_effort"] = cea; row["control_effort_succ"] = ces
        self.curve.append(row); self.raw.append(traj)
        jl = getattr(self, "live_path", None)     # log each evaluation at once (I/O only, no RNG)
        if jl:
            with open(jl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                                     for k, v in row.items()}) + "\n")
        s = float(res.get("success", float("nan")))
        if np.isfinite(s) and s > self.best_succ:
            self.best_succ = s; self.best_step = step
            self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.policy.state_dict().items()}

    def _on_step(self):
        if self.num_timesteps >= self.nextstep:
            self._do_eval(); self.k += 1; self.nextstep += self.every
        return True


def save_raw(path, raw):
    ck, outc, steps, ret, succ, start, goal = [], [], [], [], [], [], []
    acts, poss, off = [], [], [0]
    for eps in raw:
        for e in eps:
            ck.append(e["step"]); outc.append(OUTC.get(e["outcome"], 3)); steps.append(e["steps"])
            ret.append(e["ret"]); succ.append(bool(e["succ"]))
            start.append(e["start"]); goal.append(e["goal"])
            acts.append(e["act"]); poss.append(np.column_stack([e["pos"], e["th"]]))
            off.append(off[-1] + len(e["act"]))
    np.savez_compressed(
        path, ckpt_step=np.array(ck, np.int32), outcome=np.array(outc, np.int8),
        n_steps=np.array(steps, np.int32), ret=np.array(ret, np.float32), succ=np.array(succ, bool),
        start=np.array(start, np.float32), goal=np.array(goal, np.float32),
        offsets=np.array(off, np.int64),
        act_flat=(np.concatenate(acts).astype(np.float32) if acts else np.zeros((0, 2), np.float32)),
        pos_flat=(np.concatenate(poss).astype(np.float32) if poss else np.zeros((0, 3), np.float32)))


def _spec_desc(s, kind):
    """noise spec + definition + RNG scheme, for the note."""
    from core.obs_noise import NOISE_DEFINITIONS, TAG_RNG, EVAL_NOISE_SEED
    if s is None:
        return None
    d = dict(s)
    d["definition"] = NOISE_DEFINITIONS[s["model"]]
    if kind == "train":
        d["rng"] = "numpy default_rng([%d, seed, env_index]), one Generator per training env" % TAG_RNG
        d["when"] = "every reset and every step (terminal obs included) in each training env; inner env stays clean"
    elif s["model"] == "structured":
        d["rng"] = ("numpy default_rng(%d) created ANEW at each checkpoint; one draw per predict; predict "
                    "wrapper StructuredNoisyPolicy + full_eval(obs_noise=0)" % EVAL_NOISE_SEED)
    else:
        d["rng"] = "numpy default_rng(%d) per checkpoint (core/metrics.py full_eval(obs_noise=sigma))" % EVAL_BASE
    return d


def _write_noise_note(run, venv, spec_train, spec_eval, seed, cb):
    """<ROOT>/noise/<run>.json: training/eval noise model & sigma, RNG scheme, statistics of the difference
    noisy_obs - clean_obs per training env (collected by the wrappers during training)."""
    from core.obs_noise import find_noise
    st = []
    for e in getattr(venv, "envs", []):
        w = find_noise(e)
        st.append(w.stats() if w is not None else None)
    os.makedirs(os.path.join(ROOT, "noise"), exist_ok=True)
    cols = ("obs_noise", "noise_eval_model", "noise_eval_s_lidar", "noise_eval_s_pos", "noise_eval_s_head",
            "noise_eval_sigma")
    json.dump(dict(run=run, seed=int(seed),
                   model_noise_train=(spec_train or {}).get("model"), model_noise_eval=(spec_eval or {}).get("model"),
                   noise_train=_spec_desc(spec_train, "train"), noise_eval=_spec_desc(spec_eval, "eval"),
                   wrapper_installed=[s is not None for s in st], stats_per_env=st,
                   marker_curve=[{k: r.get(k) for k in cols if k in r} for r in cb.curve],
                   level_noise=CFG.get("level_noise")),                       # level label (recorded only)
              open(os.path.join(ROOT, "noise", run + ".json"), "w"), indent=1)


def _write_variant_note(run, model):
    """<ROOT>/variant/<run>.json: requested variant options (CFG) and AZ/CAPS attributes ACTUALLY SET on the model."""
    os.makedirs(os.path.join(ROOT, "variant"), exist_ok=True)
    attr = {k: getattr(model, k) for k in ("lambda_zig", "zig_tanh", "gate_zig", "gate_goaldist", "goaldist_thr",
                                           "caas_clear_thr", "caas_bear_thr", "caps_lambda_t", "caps_lambda_s",
                                           "caps_sigma", "caps_unsquared",
                                           "jacx_w", "gradcaps_lambda", "gradcaps_eps")
            if hasattr(model, k)}
    if hasattr(model, "az_options"):
        attr.update(model.az_options())
    json.dump(dict(run=run, cls=type(model).__name__, variant_az_requested=CFG.get("variant_az"),
                   preset_variant=CFG.get("preset_variant"), folder_variant=CFG.get("folder_variant"),
                   installed=attr, log_loss=bool(CFG.get("log_loss")), log_grad=CFG.get("log_grad"),
                   label_her_requested=(CFG.get("label_her") or "hist"),
                   label_her_installed=getattr(model, "her_label", None),
                   her_log=getattr(model, "her_log", None), infix_run=CFG.get("infix_run"),
                   level_noise=CFG.get("level_noise")),
              open(os.path.join(ROOT, "variant", run + ".json"), "w"), indent=1, default=str)


def build_model(method, reward, venv, seed, app):
    """= base builder (make_model / make_model_noher) + AZ variant options CFG['variant_az'] for methods that
    use the AZ term (PaperVariantHERPPO with lambda_zig > 0, e.g. AZSL2). Other methods (CAPSL2) are NOT touched.
    The model constructor does not use the variant options (it only stores attributes), so setting them after
    construction is equivalent to passing them to the constructor; no RNG is used."""
    builder = make_model_noher if reward == "dense" else make_model
    model = builder(method, venv, seed, app)
    kw = CFG.get("variant_az")
    if kw and hasattr(model, "set_az_variant") and float(getattr(model, "lambda_zig", 0.0)) > 0:
        model.set_az_variant(**kw)
    lh = CFG.get("label_her") or "hist"                                  # HER label builder option
    if lh != "hist":                                                     # 'hist' = untouched (original path)
        if not hasattr(model, "set_her_label") or not bool(getattr(model, "use_her", False)):
            raise RuntimeError("[hbp] label_her %r requires a HERPPO-family model with use_her=True (%s)"
                               % (lh, type(model).__name__))
        model.set_her_label(lh)                                         # no RNG
    return model


def her_path(run):
    """CSV file of HER label 'k' (Hk) statistics per rollout, one per run."""
    return os.path.join(ROOT, "her_label", run + ".csv")


def loss_path(run):
    """CSV file of the loss logger, one per run."""
    return os.path.join(ROOT, "loss", run + ".csv")


def _train_one(task):
    env, reward, method, seed = task
    run = f"{method}_{reward}_{env}_s{seed}"
    if CFG.get("infix_run"):                                             # run-name insert (e.g. backend tag)
        run = f"{method}_{CFG['infix_run']}_{reward}_{env}_s{seed}"
    _dirs()
    curp = os.path.join(ROOT, "curves_raw", run + ".json")
    bestp = os.path.join(ROOT, "models", run + "_best.zip")
    if os.path.exists(curp) and os.path.exists(bestp) and os.path.getsize(bestp) > 0:
        return (run, "skip", 0.0, None)
    try:
        import torch
        torch.set_num_threads(1)
        app = build_app(reward); spec = spec_for(env)
        spec_train = noise_spec_for("train"); spec_eval = noise_spec_for("eval")   # None = no noise (original)
        venv = make_train_venv(app, spec, seed, reward, method=method, noise=spec_train)
        model = build_model(method, reward, venv, seed, app)            # + AZ variant options
        if CFG.get("log_loss") and hasattr(model, "log_loss"):        # loss logger per update
            pr = loss_path(run)
            if os.path.exists(pr):                                        # never mix two runs
                os.replace(pr, pr + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
            model.log_loss = pr
            model.log_grad = CFG.get("log_grad", False)
        if getattr(model, "her_label", "hist") == "k":                   # Hk label statistics per rollout
            ph = her_path(run)
            if os.path.exists(ph):                                        # do not mix two runs
                os.replace(ph, ph + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
            model.her_log = ph
        model.set_logger(sb3_configure(os.path.join(ROOT, "training_reward", run), ["csv"]))
        mk = fixed_eval_mk(app, spec, reward)
        cb = CurveCB(mk, float(app.env.v_max), float(app.env.omega_max), float(app.env.dt),
                     app.train.eval_episodes, app.train.eval_every, noise=spec_eval)
        os.makedirs(os.path.join(ROOT, "curves_live"), exist_ok=True)
        cb.live_path = os.path.join(ROOT, "curves_live", run + ".jsonl")
        if os.path.exists(cb.live_path):                                     # do not mix two runs
            os.replace(cb.live_path, cb.live_path + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
        t0 = time.time()
        model.learn(int(app.train.total_steps), callback=cb, reset_num_timesteps=True, log_interval=1)
        if not cb.curve or cb.curve[-1]["step"] < app.train.total_steps:
            cb._do_eval()
        save_model(model, os.path.join(ROOT, "models", run + "_final.zip"))
        if cb.best_state is not None:
            model.policy.load_state_dict(cb.best_state)
        save_model(model, bestp)
        _write_noise_note(run, venv, spec_train, spec_eval, seed, cb)
        _write_variant_note(run, model)
        try:
            venv.close()
        except Exception:
            pass
        json.dump(cb.curve, open(curp, "w"))
        json.dump(dict(run=run, env=env, reward=reward, method=method, seed=seed,
                       best_step=cb.best_step, best_success=cb.best_succ, n_ckpt=len(cb.curve)),
                  open(os.path.join(ROOT, "curves_raw", run + "_peak.json"), "w"))
        save_raw(os.path.join(ROOT, "raw", run + ".npz"), cb.raw)
        wall = time.time() - t0
        bs = cb.best_succ
        try:
            import gc
            del model, venv, cb
            gc.collect()
        except Exception:
            pass
        return (run, "done", wall, bs)
    except Exception:
        traceback.print_exc()
        return (run, "error", 0.0, None)
