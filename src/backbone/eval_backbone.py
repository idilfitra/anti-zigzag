# -*- coding: utf-8 -*-
"""Test C: final model on 300 fixed episodes (seeds 777000-777299), MuJoCo 5 Hz with the physical lidar, action =
clip(policy mean). Saves the metrics (.json) and the per-step trace (.npz), and checks that model, env and reward match."""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import locations as J  # noqa: E402
import backbone_utils as U  # noqa: E402

TOL = 1e-6
ZIP_WEIGHT_KEYS = ("caps_lambda_t", "caps_lambda_s", "caps_sigma", "caps_unsquared", "jacx_w", "gradcaps_lambda", "gradcaps_eps",
                   "lambda_zig",
                   "zig_tanh", "gate_zig", "gate_goaldist", "caas_clear_thr", "caas_bear_thr", "goaldist_thr", "az_f_clear", "az_f_bear",
                   "az_penalty_name")
US_MATCH_KEYS = ("success", "collision", "timeout", "step_mean_success", "step_median_success", "step_mean_all",
                 "length_mean_success", "length_median_success", "length_mean_all", "Z_gap_100", "Z_sign_100", "Z_gap_100_all",
                 "Z_sign_100_all", "domega_mean_success", "domega_mean_all")


def load_libs():
    US = J.import_eval_utils()
    T = J.prepare_T()
    return US, T


def load_episodes(n_ep, map_name="hard79"):
    pe, po = U.p_episode(map_name), U.p_obs0(map_name)
    epi = U.read_json(pe)
    ref = U.read_json(po)
    if epi.get("map_name") != map_name:
        raise RuntimeError("episode file is not for map %s (%r)" % (map_name, epi.get("map_name")))
    episode = epi["episode"][:int(n_ep)]
    ro = ref["episode_obs0"][:int(n_ep)]
    if [r["seed"] for r in ro] != [e["seed"] for e in episode]:
        raise RuntimeError("obs0 reference does not match the episodes")
    return epi, ref, episode, ro


def recorder_classes():
    import numpy as np
    import gymnasium as gym
    import torch as th
    import eval_metrics as MC

    class PolicyRecorder:
        """model.predict AS IS + the policy mean before clipping (second forward pass, no RNG)."""

        def __init__(self, model):
            self.model = model
            self.mean = []
            self.n_clip_diff = 0

        def predict(self, obs, state=None, episode_start=None, deterministic=False):
            a, s = self.model.predict(obs, state=state, episode_start=episode_start, deterministic=deterministic)
            with th.no_grad():
                ot = self.model.policy.obs_to_tensor(obs)[0]
                mu = self.model.policy.get_distribution(ot).distribution.mean.cpu().numpy().reshape(-1)
            mu = mu.astype(np.float32)
            if not np.array_equal(np.clip(mu, -1.0, 1.0).astype(np.float32), np.asarray(a, np.float32).reshape(-1)):
                self.n_clip_diff += 1
            self.mean.append(mu)
            return a, s

    class EnvRecorder(gym.Wrapper):
        """i-th reset() -> seed of episode i; checks the initial pose/obs; records a per-step trace
        (obs/reward/info unchanged)."""

        def __init__(self, env, episode, lidar_ref, scheme):
            super().__init__(env)
            self.ep, self.lr = list(episode), [np.asarray(x, np.float64) for x in lidar_ref]
            self.scheme = scheme
            self.i, self.max_feature, self.max_pose, self.max_lidar, self.n_mismatch = 0, 0.0, 0.0, 0.0, 0
            self.rows = []           # per step
            self.epi = []            # per episode
            self.max_reward_diff = 0.0
            self.n_reward_wrong = 0
            self.physical = []

        def reset(self, *, seed=None, options=None):
            j = self.i % len(self.ep)
            e = self.ep[j]
            self.i += 1
            obs, info = self.env.reset(seed=int(e["seed"]), options=options)
            b = self.env.unwrapped
            p, q, t = [float(b.pos[0]), float(b.pos[1])], [float(b.goal[0]), float(b.goal[1])], float(b.theta)
            o = np.asarray(obs, np.float64)
            df = float(np.max(np.abs(o[10:] - np.asarray(e["obs0"], np.float64)[10:])))
            dp = float(np.max(np.abs(np.r_[np.subtract(p, e["start"]), np.subtract(q, e["goal"]), t - e["theta"]])))
            dl = float(np.max(np.abs(o[:10] - self.lr[j])))
            self.max_feature, self.max_pose, self.max_lidar = max(self.max_feature, df), max(self.max_pose, dp), max(self.max_lidar, dl)
            if df > TOL or dp > TOL or dl > TOL:
                self.n_mismatch += 1
            self.epi.append(dict(j=j, seed=int(e["seed"]), start=p, goal=q, theta0=t, i0=len(self.rows)))
            self.d_prev = float(np.linalg.norm(np.asarray(b.goal, float) - np.asarray(b.pos, float)))
            return obs, info

        def step(self, action):
            a = np.asarray(action, np.float64).reshape(-1)
            b = self.env.unwrapped
            obs, r, term, trunc, info = self.env.step(action)
            ae = np.clip(a, -1.0, 1.0)
            v, w = (ae[0] + 1.0) * 0.5 * float(b.v_max), ae[1] * float(b.omega_max)
            d = float(np.linalg.norm(np.asarray(b.goal, float) - np.asarray(b.pos, float)))
            ev = info.get("event")
            ev_k = "timeout" if (ev is None and trunc) else ev
            if self.scheme == "sparse":
                expected = 1.0 if ev == "goal" else (-1.0 if ev == "collision" else 0.0)
            else:
                expected = 1.0 if ev == "goal" else (-1.0 if ev == "collision" else
                                                  U.step_penalty(self.scheme) + U.DENSE_PROGRESS_COEF * (self.d_prev - d) / float(b.k))
            dr = abs(float(r) - expected)
            self.max_reward_diff = max(self.max_reward_diff, dr)
            self.n_reward_wrong += int(dr > 1e-12)
            rt = info.get("wheel_target", (np.nan, np.nan))
            o = np.asarray(obs, np.float64)
            self.rows.append((float(b.pos[0]), float(b.pos[1]), float(b.theta), float(ae[0]), float(ae[1]), v, w, float(rt[0]),
                              float(rt[1]), float(info.get("v_achieved", np.nan)), float(info.get("w_achieved", np.nan)), float(r),
                              MC.EVENT_CODES.get(ev_k, 0), float(np.min(o[:10])) * float(b.simk.max_range if hasattr(b, "simk") else b.max_range)))
            self.d_prev = d
            if term or trunc:
                f = b.episode_physics_summary() if hasattr(b, "episode_physics_summary") else {}
                self.physical.append({k: f.get(k) for k in ("n_step_contact_obstacle", "n_substep_torque_saturated", "n_step_wheel_exceed_w0",
                                                         "n_step_wheel_lifted", "max_pitch_deg", "max_roll_deg", "error_reset",
                                                         "step_contact_first", "step_collision_2d")})
            return obs, r, term, trunc, info

    return PolicyRecorder, EnvRecorder


def save_trace(p, wr, pk, traj, episode, scheme):
    import numpy as np
    import eval_metrics as MC
    R_ = np.asarray(wr.rows, np.float64)
    n_ep = len(wr.epi)
    off = np.asarray([e["i0"] for e in wr.epi] + [len(R_)], np.int64)
    outcome = []
    for t in traj:
        ev = t["outcome"]
        outcome.append(MC.OUTCOME_CODES["goal"] if ev == "goal" else (MC.OUTCOME_CODES["collision"] if ev == "collision" else MC.OUTCOME_CODES["timeout"]))
    ret = np.asarray([float(np.sum(R_[off[i]:off[i + 1], 11])) for i in range(n_ep)], np.float64)
    content = dict(
        offsets=off, seed=np.asarray([e["seed"] for e in wr.epi], np.int64), index=np.asarray([e["j"] for e in wr.epi], np.int32),
        start=np.asarray([e["start"] for e in wr.epi], np.float64), goal=np.asarray([e["goal"] for e in wr.epi], np.float64),
        theta0=np.asarray([e["theta0"] for e in wr.epi], np.float64), outcome=np.asarray(outcome, np.int8),
        n_step=np.diff(off).astype(np.int32), ret=ret,
        pose=R_[:, 0:3].astype(np.float32), a_raw=np.asarray(pk.mean, np.float32).reshape(-1, 2),
        a_executed=R_[:, 3:5].astype(np.float32), v_cmd=R_[:, 5].astype(np.float32), w_cmd=R_[:, 6].astype(np.float32),
        wheel_target=R_[:, 7:9].astype(np.float32), v_achieved=R_[:, 9].astype(np.float32), w_achieved=R_[:, 10].astype(np.float32),
        reward=R_[:, 11], event=R_[:, 12].astype(np.int8), lidar_min_m=R_[:, 13].astype(np.float32),
        scheme=np.asarray(scheme), column_pose=np.asarray("x_m,y_m,theta_rad (after step)"),
        code_outcome=np.asarray(json.dumps(MC.OUTCOME_CODES)), code_event=np.asarray(json.dumps({str(k): v for k, v in MC.EVENT_CODES.items()})))
    np.savez_compressed(p, **content)
    return content


def eval_one(scheme, name, run_root=None, dir_out=None, n_ep=U.N_EP_EVAL, step_final=U.FINAL_STEP):
    import numpy as np
    t0 = time.time()
    a_, ck = name.rsplit("_", 1)
    if ck != "C":
        raise SystemExit("unknown test name: " + name)
    dir_out = dir_out or U.root_eval(scheme)
    os.makedirs(dir_out, exist_ok=True)
    out = dict(task=name, scheme=scheme, ckpt="C (final model)", started_at=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(),
               n_episode=n_ep, wrapper=os.path.abspath(__file__), path_cfg=J.summary())
    G = []

    def check_item(nm, ok, detail=None):
        G.append(dict(name=nm, ok=bool(ok), detail=U.clean(detail)))

    try:
        lg, b, map_name, seed = U.run_spec(scheme, a_, run_root)
        out.update(method_name=lg, weights=b, tag=U.tag(lg, b), map_name=map_name, seed=seed)
        p_model = U.p_model(scheme, lg, b, map_name, seed, run_root)
        out["p_model"] = p_model
        US, T = load_libs()
        import eval_metrics as MC
        epi, ref, episode, ro = load_episodes(n_ep, map_name)
        check_item("test episodes %s: %d episodes + lidar obs0 reference" % (map_name, len(episode)), True,
                   dict(map_name=map_name, p_episode=U.p_episode(map_name), p_obs0=U.p_obs0(map_name)))
        dm, nz = US.data_model(p_model)
        import methods as LB
        her_family = lg != "PPO"
        ok_z = "policy.pth" in nz and "data" in nz and int(dm.get("seed", -1)) == int(seed)
        if her_family:
            ok_z &= abs(float(dm.get("size")) - 5.0) < 1e-12 and abs(float(dm.get("goal_radius")) - 0.25) < 1e-12
        if scheme == "sparse":
            ok_z &= dm.get("her_label") == U.HER_VARIANT
        else:
            ok_z &= dm.get("her_label") is None and (lg == "PPO" or dm.get("use_her") is False)
        check_item("SB3 model zip complete; seed %d; size 5.0 / goal_radius 0.25 (HER family); her_label %s" % (
            seed, U.HER_VARIANT if scheme == "sparse" else "none (dense, use_her False)"), ok_z,
            dict(num_timesteps=dm.get("num_timesteps"), seed=dm.get("seed"), her_label=dm.get("her_label"),
                 use_her=dm.get("use_her"), size=dm.get("size"), goal_radius=dm.get("goal_radius")))
        ha = LB.expected_attrs(lg, b, scheme)
        zb = {k: dm.get(k) for k in ZIP_WEIGHT_KEYS if k in dm}
        diff_z = sorted(k for k in ha if k in ZIP_WEIGHT_KEYS and dm.get(k) != ha[k])
        check_item("zip: bb_scheme/bb_method/bb_weights == run (" + scheme + " " + U.tag(lg, b) + "); weight attributes in zip == run weights",
                   dm.get("bb_method") == lg and dm.get("bb_weights") == b and dm.get("bb_scheme") == scheme and not diff_z
                   and (lg not in ("HER", "PPO") or not zb),
                   dict(bb_scheme=dm.get("bb_scheme"), bb_method=dm.get("bb_method"), bb_weights=dm.get("bb_weights"), zip_weights=zb, diff_keys=diff_z))
        check_item("final model: num_timesteps " + str(step_final), int(dm.get("num_timesteps", -1)) == int(step_final),
                   dict(num_timesteps=dm.get("num_timesteps")))
        model = US.load_policy(p_model, "HER")
        env = T._BK.create_env("mj", map_name, U.EVAL_SEED_BASE, scheme, lidar="lf")
        g = US.geom_summary(env)
        gk = {k: v for k, v in g.items() if k not in ("step_penalty", "dense_progress")}
        dk = {k: v for k, v in epi["world"].items() if k not in ("step_penalty", "dense_progress")}
        li = US.lidar_env(env)
        check_item("test env = Tb3NavEnvLF (MJ), reward scheme " + scheme + "; geometry = world of the episode file; lidar 'lf' "
                   "origin (-0.032, 0); 30 ray angles = reference", gk == dk and li["lidar"] == "lf"
                   and li["origin_lidar"] == [-0.032, 0.0] and li["ray_angles"] == ref["lidar_2d"]["ray_angles"],
                   dict(env=g))
        check_item("action mapping + OpenCR firmware bit-identical to the reference table (441 actions)",
                   US.firmware_table("MJ", env) == epi["table_firmware_ref"])
        PK, PE = recorder_classes()
        pk = PK(model)
        wr = PE(env, episode, [r["lidar_mj"] for r in ro], scheme)
        bu = env.unwrapped
        tu = time.time()
        res, traj = T.eval_capture(pk, lambda _s=0: wr, U.EVAL_SEED_BASE, len(episode), float(bu.v_max), float(bu.dt), 0)
        t_eval = time.time() - tu
        check_item("pose & features obs[10:16] & initial lidar obs[0:10] = recording / lidar_mj reference (<= 1e-6), " + str(len(episode)) + " resets",
                   wr.n_mismatch == 0 and wr.i == len(episode), dict(max_feature=wr.max_feature, max_pose=wr.max_pose,
                                                                max_lidar=wr.max_lidar, n_mismatch=wr.n_mismatch))
        check_item("executed action == clip(policy mean, -1, 1) at every step (bit)", pk.n_clip_diff == 0 and len(pk.mean) == len(wr.rows),
                   dict(n_diff=pk.n_clip_diff, n_step=len(wr.rows)))
        check_item("reward at EVERY step == rule of scheme " + scheme + (" (normal 0, collision -1, success +1, timeout 0)" if scheme == "sparse"
                                                              else " (%s + 0.1 (d_prev - d)/k; collision -1; success +1)" % format(U.step_penalty(scheme), "g")) + " (<= 1e-12)",
                   wr.n_reward_wrong == 0, dict(max_delta=wr.max_reward_diff, n_wrong=wr.n_reward_wrong))
        p_npz = os.path.join(dir_out, name + ".npz")
        content = save_trace(p_npz, wr, pk, traj, episode, scheme)
        # trace == eval_capture traj (action & pose, bit) and return per episode
        off = content["offsets"]
        same_traj = len(traj) == len(wr.epi)
        for i, t in enumerate(traj):
            if not same_traj:
                break
            same_traj = (np.array_equal(np.asarray(t["act"], np.float32), content["a_executed"][off[i]:off[i + 1]])
                         and np.array_equal(np.asarray(t["pos"], np.float32), content["pose"][off[i]:off[i + 1], :2])
                         and np.array_equal(np.asarray(t["th"], np.float32), content["pose"][off[i]:off[i + 1], 2])
                         and abs(float(t["ret"]) - float(content["ret"][i])) <= 1e-9)
        check_item("npz trace == eval_capture traj (executed action, pose, return per episode)", same_traj, dict(n_episode=len(traj)))
        # metrics from the npz (read AGAIN from the file)
        eps_n, ag = MC.from_npz(p_npz)
        eps_us = US.episode_records(res, traj, episode, float(bu.omega_max))
        ag_us = US.aggregate(eps_us)

        def same_f(x, y, tol=1e-9):
            if x is None or y is None or (isinstance(y, float) and not math.isfinite(y)):
                return (x is None) and (y is None or (isinstance(y, float) and not math.isfinite(y)))
            return abs(float(x) - float(y)) <= tol * max(1.0, abs(float(y)))
        diff_us = {k: [ag.get(k), ag_us.get(k)] for k in US_MATCH_KEYS if not same_f(ag.get(k), ag_us.get(k))}
        check_fe = dict(success=(ag["success"], res.get("success")), mean_return=(ag["return_mean"], res.get("mean_return")),
                        Z_gap_100=(ag["Z_gap_100"], res.get("omega_zigzag_gap_per100_succ")),
                        Z_sign_100=(ag["Z_sign_100"], res.get("omega_zigzag_per100_succ")),
                        mean_steps_succ=(ag["step_mean_success"], res.get("mean_steps_succ")),
                        jerk_succ=(ag["jerk_mean_success"], res.get("jerk_succ")), jerk_w_succ=(ag["jerk_w_mean_success"], res.get("jerk_w_succ")),
                        collision=(ag["collision"], res.get("collision")), timeout=(ag["timeout"], res.get("timeout")))
        diff_fe = {k: list(v) for k, v in check_fe.items() if not same_f(v[0], v[1])}
        check_item("metrics from npz == eval_utils.aggregate (%d keys) == core.metrics.full_eval (success, collision, timeout, return, Z_gap, "
                   "Z_sign, steps, jerk)" % len(US_MATCH_KEYS), not diff_us and not diff_fe, dict(diff_us=diff_us, diff_full_eval=diff_fe))
        n_id = 0
        if scheme == "sparse":
            n_id = sum(int(abs(e["ret"] - ((1.0 if e["success"] else 0.0) - (1.0 if e["outcome"] == "collision" else 0.0))) > 1e-9)
                       for e in eps_n)
        check_item("Return IDENTITY: episode return == sum of step rewards" + (" == success - collision" if scheme == "sparse" else ""),
                   n_id == 0 and all(abs(float(t["ret"]) - e["ret"]) <= 1e-9 for t, e in zip(traj, eps_n)), dict(n_mismatch=n_id))
        for e, f in zip(eps_n, wr.physical):
            e["physical"] = f
        out.update(checks=G, checks_ok=all(x["ok"] for x in G), num_timesteps_model=dm.get("num_timesteps"), world=g, aggregate=ag,
                   aggregate_eval_cross=ag_us,
                   full_eval={kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv) for kk, vv in res.items() if kk != "raw"},
                   episode=eps_n, wall_eval_s=t_eval, n_step_eval=int(len(wr.rows)),
                   ms_per_step_eval=1000.0 * t_eval / max(1, len(wr.rows)), status="ok")
    except BaseException:
        out.update(status="error", error=traceback.format_exc()[-3000:], checks=G, checks_ok=False)
    out["wall_total_s"] = time.time() - t0
    out["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    U.write_json(os.path.join(dir_out, name + ".json"), out)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", dest="scheme", required=True, choices=list(U.REWARD_SCHEMES))
    ap.add_argument("--run-name", dest="run_one", metavar="RUN_NAME", required=True)
    ap.add_argument("--run-root", default=None)
    ap.add_argument("--out-dir", dest="dir_out", metavar="OUT_DIR", default=None)
    ap.add_argument("--n-episodes", dest="n_ep", metavar="N_EPISODES", type=int, default=U.N_EP_EVAL)
    ap.add_argument("--final-step", dest="step_final", metavar="FINAL_STEP", type=int, default=U.FINAL_STEP)
    a = ap.parse_args()
    m = eval_one(a.scheme, a.run_one, a.run_root, a.dir_out, a.n_ep, a.step_final)
    print(json.dumps(dict(status=m.get("status"), checks_ok=m.get("checks_ok"),
                          aggregate={k: (m.get("aggregate") or {}).get(k) for k in ("n", "success", "collision", "timeout", "Z_sign_100",
                                                                                  "step_mean_success", "return_mean")},
                          fail=[x["name"] for x in m.get("checks", []) if not x["ok"]], error=m.get("error"))), flush=True)
    sys.exit(0 if (m.get("status") == "ok" and m.get("checks_ok")) else 2)


if __name__ == "__main__":
    main()
