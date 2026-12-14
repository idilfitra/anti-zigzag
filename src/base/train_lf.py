# -*- coding: utf-8 -*-
"""5 Hz training runner in a 5 x 5 m world with the LDS lidar. Installs the env backend (2D/MuJoCo), training config,
and curve callback into the train module; _worker(tg) then executes one run."""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "study2d")
EXTRACTED = os.path.join(HERE, "lib")
os.environ["SIMROBOT_EXTRACTED"] = EXTRACTED
for _p in (EXTRACTED, STUDY, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import ctypes  # noqa: E402
import traceback  # noqa: E402

ROOT_DIR = os.path.join(HERE, "results")
RUN_ROOT = os.path.join(ROOT_DIR, "run")
LIDAR = "lf"

K = 0.5
DT, MAXSTEP, V_LIMIT, OMEGA_LIMIT = 0.2, 200, 0.21, 1.0
MAP_NAME, REWARD, SEED = "hard79", "sparse", 42
TOTAL, EVAL_EVERY, EVAL_EPS = 300_000, 20_000, 100
METHOD_LIST = ["HER", "CAPSL2", "JACX", "GRADCAPS"]
BACKEND = [("MJ", "mj"), ("2D", "2d")]
LABEL_HER = "hist"


LAMBDA = {"CAPSL2": {"lambda_t": 0.05, "lambda_s": 0.05}, "AZSL2": {"lambda_t": 0.05, "lambda_s": 0.05, "lambda_zig": 1.75},
          "JACX": {"w": 0.001}, "AZSX": {"w": 0.001, "lambda_zig": 1.75},
          "GRADCAPS": {"lambda_gc": 0.005, "lambda_s": 0.3}, "AZSG": {"lambda_gc": 0.005, "lambda_s": 0.3, "lambda_zig": 0.75}}


def name_run(tag, method_name):
    return tag + "_" + method_name + "_s" + str(SEED)


def name_run_train(tag, method_name):
    """run name inside the folder (train._train_one naming rule with infix_run = tag)."""
    return method_name + "_" + tag + "_" + REWARD + "_" + MAP_NAME + "_s" + str(SEED)


def list_tasks(timesteps=TOTAL, eval_every=EVAL_EVERY, eval_eps=EVAL_EPS, root=RUN_ROOT, backend="all", method_name=None):
    out = []
    for tag, bk in BACKEND:
        if backend not in ("all", tag):
            continue
        for m in METHOD_LIST:
            if method_name is not None and m != method_name:
                continue
            out.append(dict(tag=tag, backend=bk, method_name=m, seed=SEED, map_name=MAP_NAME, reward=REWARD, timesteps=int(timesteps),
                            eval_every=int(eval_every), eval_eps=int(eval_eps),
                            dir=os.path.join(root, name_run(tag, m)), run=name_run_train(tag, m)))
    return out


_T = None


def prepare_T():
    global _T
    if _T is not None:
        return _T
    import train as T
    if os.path.normcase(os.path.abspath(T.__file__)) != os.path.normcase(os.path.join(STUDY, "train.py")):
        raise SystemExit("train.py was loaded from another location: " + T.__file__)
    from core import backend_lf as BK
    orig = T.build_app

    def build_app_b5L1(reward):
        """train.build_app (min_spawn 7, step_penalty, reward_type, CFG) + LAMBDA weights + 5 Hz/5 m."""
        a = orig(reward)
        for m, block in LAMBDA.items():
            sec = getattr(a, m.lower())
            for kk, v in block.items():
                if not hasattr(sec, kk):
                    raise AttributeError("AppConfig." + m.lower() + " has no '" + kk + "'")
                setattr(sec, kk, float(v))
        a.env.dt = float(DT)
        a.env.max_steps = int(MAXSTEP)
        a.env.v_max = float(V_LIMIT)
        a.env.omega_max = float(OMEGA_LIMIT)
        a.env.size = 10.0 * K
        a.env.goal_radius = 0.5 * K
        a.env.robot_radius = 0.3 * K
        a.env.max_range = 5.0 * K
        a.train.total_steps = int(T.CFG["steps"])
        a.train.eval_every = int(T.CFG["eval_every"])
        return a

    build_app_b5L1._orig = orig
    T.build_app = build_app_b5L1
    T._CurveCB_orig = T.CurveCB
    T._BK = BK
    T.CurveCB_b5L1 = _cb_class(T, BK)
    _T = T
    return T


def install_backend(T, backend):
    BK = T._BK
    T.make_train_venv = BK.make_train_venv_for(backend, LIDAR)
    T.make_eval_env_fn = BK.make_eval_env_fn_for(backend, LIDAR)
    T.CurveCB = T.CurveCB_b5L1


def install_cfg(T, tg):
    T.CFG.update(steps=int(tg["timesteps"]), eval_every=int(tg["eval_every"]), eval_eps=int(tg["eval_eps"]),
                 obs_noise_train=0.0, obs_noise_eval=0.0, noise_train=None, noise_eval=None, variant_az=None,
                 log_loss=True, log_grad=True,                  # loss logging on, first-minibatch gradients
                 preset_variant="orig", folder_variant=tg["tag"], label_her=LABEL_HER, infix_run=tg["tag"],
                 level_noise="clean")


def _cb_class(T, BK):
    base = T._CurveCB_orig

    class CurveCB_b5L1(base):
        run_ctx = None          # dict(run, dir, path_time) set by the worker before _train_one

        def _write(self, row):
            k = self.run_ctx
            os.makedirs(os.path.dirname(k["path_time"]), exist_ok=True)
            with io.open(k["path_time"], "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        def _snap(self, kind):
            now = time.perf_counter()
            w = self.w
            rollout = w["rollout"] + ((now - self._t_rs) if self._inside else 0.0)
            update = w["update"] + ((now - self._t_re) if self._t_re is not None else 0.0)
            el, ev = BK.TIMING["train"], BK.TIMING["eval"]
            row = dict(kind=kind, time=time.strftime("%Y-%m-%d %H:%M:%S"), step=int(self.num_timesteps),
                       wall_s=now - w["t0"], rollout_s=rollout, update_s=update, eval_s=w["eval"],
                       eval_in_rollout_s=w["eval_in"], save_s=w["save"], save_in_rollout_s=w["save_in"],
                       env_train_step_s=el[0], env_train_n_step=el[1], env_train_reset_s=el[2], env_train_n_reset=el[3],
                       env_eval_step_s=ev[0], env_eval_n_step=ev[1], env_eval_reset_s=ev[2], env_eval_n_reset=ev[3],
                       n_rollout=w["n_rollout"], n_update=w["n_update"])
            if self.curve:
                c = self.curve[-1]
                for kk in ("success", "collision", "timeout", "mean_steps", "omega_zigzag_gap_per100_succ",
                           "omega_zigzag_per100_succ"):
                    v = c.get(kk)
                    row[kk] = (float(v) if v is not None else None)
            prev = self._prev
            if prev is not None:
                d = lambda kk: row[kk] - prev[kk]  # noqa: E731
                dw = d("wall_s")
                row["seg"] = dict(
                    d_step=row["step"] - prev["step"], d_wall_s=dw,
                    step_per_sec=(d("step") / dw if dw > 0 else None),
                    step_per_sec_no_eval=((d("step") / (dw - d("eval_s") - d("save_s")))
                                                  if dw - d("eval_s") - d("save_s") > 0 else None),
                    ms_per_step_env_train=(1000.0 * d("env_train_step_s") / d("env_train_n_step")
                                              if d("env_train_n_step") > 0 else None),
                    ms_per_step_env_eval=(1000.0 * d("env_eval_step_s") / d("env_eval_n_step")
                                             if d("env_eval_n_step") > 0 else None),
                    env_train_s=d("env_train_step_s") + d("env_train_reset_s"), update_s=d("update_s"),
                    eval_s=d("eval_s"), save_s=d("save_s"))
            self._prev = row
            return row

        def _on_training_start(self):
            BK.reset_timing()
            self.w = dict(t0=time.perf_counter(), rollout=0.0, update=0.0, eval=0.0, eval_in=0.0, save=0.0, save_in=0.0,
                          n_rollout=0, n_update=0)
            self._t_rs = None
            self._t_re = None
            self._inside = False
            self._prev = None
            self._write(self._snap("start_train"))

        def _on_rollout_start(self):
            now = time.perf_counter()
            if self._t_re is not None:
                self.w["update"] += now - self._t_re
                self.w["n_update"] += 1
                self._t_re = None
            self._t_rs = now
            self._inside = True

        def _on_rollout_end(self):
            now = time.perf_counter()
            if self._t_rs is not None:
                self.w["rollout"] += now - self._t_rs
            self.w["n_rollout"] += 1
            self._inside = False
            self._t_re = now

        def _on_training_end(self):
            now = time.perf_counter()
            if self._t_re is not None:
                self.w["update"] += now - self._t_re
                self.w["n_update"] += 1
                self._t_re = None
            self._write(self._snap("final_train"))

        def _do_eval(self):
            t = time.perf_counter()
            super()._do_eval()
            te = time.perf_counter() - t
            self.w["eval"] += te
            if self._inside:
                self.w["eval_in"] += te
            k = self.run_ctx
            t2 = time.perf_counter()
            step = int(self.num_timesteps)
            d = os.path.join(k["dir"], "models", "ckpt")
            os.makedirs(d, exist_ok=True)
            T.save_model(self.model, os.path.join(d, k["run"] + "_ckpt%06d.zip" % step))
            ts = time.perf_counter() - t2
            self.w["save"] += ts
            if self._inside:
                self.w["save_in"] += ts
            self._write(self._snap("eval"))

    return CurveCB_b5L1


# ---------------------------------------------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------------------------------------------


def process_memory_mb():
    """(working set, peak working set) of this process in MB."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    if os.name != "nt":
        return None, None
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    f = k32.K32GetProcessMemoryInfo
    f.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    f.restype = ctypes.c_int
    if not f(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None, None
    return c.WorkingSetSize / 1024 ** 2, c.PeakWorkingSetSize / 1024 ** 2


def clean(x):
    import math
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
    with io.open(p, "w", encoding="utf-8") as f:
        json.dump(clean(content), f, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------------------------------------------------------
# ENV GEOMETRY
# ---------------------------------------------------------------------------------------------------------------
def origin_lidar(b):
    """ray origin relative to the wheel-axle center (xy, m): 2D lds_offset; MuJoCo body base_scan - site center_axis."""
    if hasattr(b, "lds_offset"):
        return [float(b.lds_offset[0]), float(b.lds_offset[1])]
    if hasattr(b, "_bid_lds"):
        bp = b.m.body_pos[b._bid_lds]
        sp = b.m.site_pos[b._sid_axle]
        return [float(bp[0] - sp[0]), float(bp[1] - sp[1])]
    return [0.0, 0.0]


def geom(e):
    """env geometry/settings (scaled world), the same for both backends."""
    b = e.unwrapped
    s = b.simk if hasattr(b, "simk") else b
    sp = b.sim if hasattr(b, "simk") else b._spawn                     # original unscaled 2D spawn env
    return dict(k=float(b.k), size=float(s.size), cell=float(s.cs), G=int(s.G), robot_radius=float(s.robot_radius),
                goal_radius=float(s.goal_radius), max_range=float(s.max_range), min_spawn_scaled=float(s.min_spawn_dist),
                step_raycast=float(s._march_step), n_rays=int(s.n_rays), n_sectors=int(s.n_sectors),
                ray_angles=[float(x) for x in s.ray_angles], dt=float(b.dt), max_steps=int(b.max_steps),
                v_max=float(b.v_max), omega_max=float(b.omega_max), step_penalty=float(s.step_penalty),
                dense_progress=bool(s.dense_progress), goal_radius_env=float(b.goal_radius),
                spawn_size_2d=float(sp.size), spawn_robot_radius_2d=float(sp.robot_radius),
                spawn_goal_radius_2d=float(sp.goal_radius), spawn_min_dist_2d=float(sp.min_spawn_dist),
                obs_space=[float(x) for x in list(b.observation_space.low) + list(b.observation_space.high)],
                act_space=[float(x) for x in list(b.action_space.low) + list(b.action_space.high)],
                lidar=str(getattr(b, "lidar_mode", "center")), origin_lidar=origin_lidar(b))


# ---------------------------------------------------------------------------------------------------------------
# WORKER (one run)
# ---------------------------------------------------------------------------------------------------------------


def _worker(tg):
    t_start = time.time()
    os.makedirs(tg["dir"], exist_ok=True)
    write_json(os.path.join(tg["dir"], "_start.json"),
               dict(run=tg["run"], tag=tg["tag"], method_name=tg["method_name"], pid=os.getpid(),
                    started_at=time.strftime("%Y-%m-%d %H:%M:%S"), start_epoch=t_start))
    T = prepare_T()
    install_backend(T, tg["backend"])
    install_cfg(T, tg)
    T.ROOT = tg["dir"]
    jw = os.path.join(tg["dir"], "time", tg["run"] + "_time.jsonl")
    if os.path.exists(jw):
        os.replace(jw, jw + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
    T.CurveCB_b5L1.run_ctx = dict(run=tg["run"], dir=tg["dir"], path_time=jw)
    d_log = os.path.join(tg["dir"], "_log")
    os.makedirs(d_log, exist_ok=True)
    old_out, old_err = sys.stdout, sys.stderr
    with io.open(os.path.join(d_log, tg["run"] + ".log"), "a", encoding="utf-8") as f:
        f.write("== " + time.strftime("%Y-%m-%d %H:%M:%S") + " start " + tg["run"] + " backend " + tg["backend"]
                + " method " + tg["method_name"] + " seed " + str(tg["seed"]) + " steps " + str(tg["timesteps"]) + " eval "
                + str(tg["eval_every"]) + "x" + str(tg["eval_eps"]) + " pid " + str(os.getpid()) + " HER label "
                + LABEL_HER + " k " + str(K) + "\n")
        f.flush()
        sys.stdout, sys.stderr = f, f
        try:
            outcome = T._train_one((tg["map_name"], tg["reward"], tg["method_name"], tg["seed"]))
        except Exception:
            traceback.print_exc()
            outcome = (tg["run"], "error", 0.0, None)
        finally:
            sys.stdout, sys.stderr = old_out, old_err
        f.write("== " + time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(outcome) + "\n")
    t_end = time.time()
    ws, pk = process_memory_mb()
    summary = run_time_summary(jw)
    content = dict(run=tg["run"], tag=tg["tag"], method_name=tg["method_name"], pid=os.getpid(), outcome=list(outcome),
               started_at=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
               end_time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_end)),
               wall_process_s=t_end - t_start, memory_ws_mb=ws, memory_peak_mb=pk, time=summary)
    write_json(os.path.join(tg["dir"], "_done.json"), content)
    return content


def run_time_summary(jw):
    """time-share summary from the last row of the timing jsonl."""
    try:
        rows = [json.loads(x) for x in io.open(jw, encoding="utf-8") if x.strip()]
    except Exception:
        return None
    if not rows:
        return None
    final_rows = [r for r in rows if r["kind"] == "final_train"]
    r = final_rows[-1] if final_rows else rows[-1]
    W = r["wall_s"]
    env_l = r["env_train_step_s"] + r["env_train_reset_s"]
    rollout_net = r["rollout_s"] - r["eval_in_rollout_s"] - r.get("save_in_rollout_s", r["save_s"])
    policy = rollout_net - env_l
    out = dict(timesteps=r["step"], wall_train_s=W, env_train_s=env_l, rollout_no_eval_s=rollout_net,
               policy_buffer_callback_s=policy, update_ppo_her_s=r["update_s"], eval_s=r["eval_s"],
               save_ckpt_s=r["save_s"], env_eval_s=r["env_eval_step_s"] + r["env_eval_reset_s"],
               n_env_train=r["env_train_n_step"], n_env_eval=r["env_eval_n_step"],
               ms_per_step_env_train=(1000 * r["env_train_step_s"] / r["env_train_n_step"] if r["env_train_n_step"] else None),
               ms_per_step_env_eval=(1000 * r["env_eval_step_s"] / r["env_eval_n_step"] if r["env_eval_n_step"] else None),
               ms_per_step_eval_total=(1000 * r["eval_s"] / r["env_eval_n_step"] if r["env_eval_n_step"] else None),
               ms_per_step_train_no_eval=(1000 * (W - r["eval_s"] - r["save_s"]) / r["step"] if r["step"] else None),
               step_per_sec_total=(r["step"] / W if W > 0 else None))
    if W > 0:
        out["share"] = dict(env_train=env_l / W, policy_buffer_callback=policy / W, update_ppo_her=r["update_s"] / W,
                            eval=r["eval_s"] / W, save_ckpt=r["save_s"] / W,
                            other=max(0.0, 1 - (env_l + policy + r["update_s"] + r["eval_s"] + r["save_s"]) / W))
    return out
