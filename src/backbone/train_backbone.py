# -*- coding: utf-8 -*-
"""Train one run in MuJoCo 5 Hz:
    python train_backbone.py --reward dense01 --method AZCAPS --weights '{...}' --map hard79 --seed 42 --root <folder>
Output in <root>/<tag>_<map>_s<seed>/: final model, checkpoints, loss log, training episode records."""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import locations as J  # noqa: E402
import backbone_utils as U  # noqa: E402

INFO = {}
MODE = {"scheme": None, "method_name": None, "weights": None}
ALLOWED_TASK_DIFFS = {"tag", "method_name", "seed", "map_name", "dir", "run"}
TEST_2D = os.environ.get("BB_EVAL_BACKEND_2D") == "1"
ALLOWED_MAPS = list(U.MJ_MAPS)


def load_runner():
    """-> (R, T, PH, HV): train_lf runner, train, ppo_her, her_variants -- all from the base folder; with the loss
    logger and the bb 2b checks installed."""
    R = J.import_train_lf()
    if (R.SEED, R.MAP_NAME, R.REWARD, R.K, R.LIDAR) != (42, "hard79", "sparse", 0.5, "lf") or R.LABEL_HER not in ("hist", U.HER_VARIANT, U.LABEL_DENSE):
        raise SystemExit("STOP: runner constants are not as expected")
    if (R.TOTAL, R.EVAL_EVERY, R.EVAL_EPS) != (300_000, 20_000, 100):
        raise SystemExit("STOP: runner steps/eval != 300k / 20k x 100")
    T = J.prepare_T(R)
    import ppo_her as PH
    import run_logger as C
    C.install_her(PH)
    C.install_ppo()
    if U.BASE_5HZ_DIR not in sys.path:
        sys.path.insert(2, U.BASE_5HZ_DIR)
    import her_variants as HV
    import her_relabel as H2
    H2.install(PH, HV)
    return R, T, PH, HV


def task_bb(R, scheme, method_name, weights, map_name, seed, root, timesteps=U.TOTAL):
    b = U.normalize_weights(method_name, weights)
    if map_name not in ALLOWED_MAPS:
        raise SystemExit("unknown map: " + str(map_name))
    if scheme not in U.REWARD_SCHEMES or method_name not in U.METHODS_BY_REWARD[scheme]:
        raise SystemExit("method %r is not a method of scheme %r" % (method_name, scheme))
    bt, bk = ("2D", "2d") if TEST_2D else ("MJ", "mj")
    c = R.list_tasks(timesteps, U.CKPT_EVERY, 0, root, backend=bt, method_name="HER")
    if len(c) != 1:
        raise SystemExit("STOP: train_lf task list does not hold exactly one task")
    tg42 = c[0]
    if tg42["run"] != "HER_%s_sparse_hard79_s42" % bt or os.path.basename(tg42["dir"]) != "%s_HER_s42" % bt \
            or tg42["reward"] != "sparse" or tg42["backend"] != bk or tg42["tag"] != bt:
        raise SystemExit("STOP: the module's run naming / reward / backend rule changed: " + json.dumps(tg42))
    tg = dict(tg42)
    tg.update(tag=U.tag(method_name, b), method_name=method_name, seed=int(seed), map_name=map_name, dir=U.dir_run(scheme, method_name, b, map_name, seed, root),
              run=U.name_run_train(scheme, method_name, b, map_name, seed), reward=scheme)
    diff_keys = sorted(k for k in set(tg) | set(tg42) if tg.get(k) != tg42.get(k))
    allowed_diffs = ALLOWED_TASK_DIFFS | ({"reward"} if U.is_dense(scheme) else set())
    if not set(diff_keys) <= allowed_diffs:
        raise SystemExit("STOP: task differs outside " + str(sorted(allowed_diffs)) + ": " + str(diff_keys))
    if tg["backend"] != (bk if TEST_2D else U.BACKEND):
        raise SystemExit("STOP: task backend %r != %r" % (tg["backend"], U.BACKEND))
    return tg42, tg, diff_keys


def install_build(R, T, PH, scheme, method_name, weights):
    """Replace train.build_model & train._train_one (once per process); MODE holds the run scheme/method/weights."""
    import methods as LB
    import her_relabel as H2
    import run_logger as C
    MODE.update(scheme=scheme, method_name=method_name, weights=U.normalize_weights(method_name, weights))
    R.LABEL_HER = U.HER_VARIANT if scheme == "sparse" else U.LABEL_DENSE
    if not getattr(T, "_bb_bm", False):
        def build_model_bb(method, reward, venv, seed, app):
            sk, lg, b = MODE["scheme"], MODE["method_name"], MODE["weights"]
            if method != lg:
                raise RuntimeError("[bb] task method %r != run method %r" % (method, lg))
            if reward != sk:
                raise RuntimeError("[bb] reward %r != run scheme %r" % (reward, sk))
            lh = T.CFG.get("label_her")
            if (sk == "sparse" and lh != U.HER_VARIANT) or (U.is_dense(sk) and lh != U.LABEL_DENSE) or T.CFG.get("variant_az") is not None:
                raise RuntimeError("[bb] CFG label_her/variant_az mismatch: %r %r" % (lh, T.CFG.get("variant_az")))
            cls_names = sorted({type(e.unwrapped).__name__ for e in venv.envs})
            if cls_names != (["BurgerGridNavEnvLF"] if TEST_2D else [U.ENV_CLASS]):
                raise RuntimeError("[bb] training env is not %s: %s" % (U.ENV_CLASS, cls_names))
            model = LB.build(lg, venv, seed, app, b, sk)
            if sk == "sparse":
                H2.activate(model, PH)
            if TEST_2D:
                INFO["installed"] = LB.installed(model, venv.num_envs)
                INFO["env_train"] = cls_names
                return model
            INFO["installed"] = LB.installed(model, venv.num_envs)
            INFO["env_train"] = cls_names
            INFO["app_weights_old_not_used"] = dict(capsl2=dict(lambda_t=app.capsl2.lambda_t, lambda_s=app.capsl2.lambda_s),
                                                        jacx=dict(w=app.jacx.w),
                                                        gradcaps=dict(lambda_gc=app.gradcaps.lambda_gc, lambda_s=app.gradcaps.lambda_s))
            import reward_shaping as RW
            if not RW.installed(T):
                raise RuntimeError("[bb] reward_shaping override not installed (locations.prepare_T)")
            INFO["app_env"] = dict(step_penalty=float(app.env.step_penalty), reward_type=app.train.reward_type,
                                   size=float(app.env.size), goal_radius=float(app.env.goal_radius))
            return model

        T.build_model = build_model_bb
        T._bb_bm = True
    C.install_train_one(T, scheme, method_name)
    return T


def errors_from_log(d, run):
    p = os.path.join(d, "_log", run + ".log")
    try:
        row = io.open(p, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return None
    b = [x for x in row if "[2b]" in x or "[GCP]" in x or "[bb]" in x or "Error" in x]
    return b[-6:] or None


def run_one(scheme, method_name, weights, map_name, seed, root, timesteps):
    b = U.normalize_weights(method_name, weights)
    R, T, PH, HV = load_runner()
    import her_relabel as H2
    import run_logger as C
    tg42, tg, diff_keys = task_bb(R, scheme, method_name, b, map_name, seed, root, timesteps)
    install_build(R, T, PH, scheme, method_name, b)
    os.makedirs(tg["dir"], exist_ok=True)
    HV.LOG_STATE["p"] = os.path.join(tg["dir"], "label_hv", tg["run"] + ".csv") if scheme == "sparse" else None
    if HV.LOG_STATE["p"] and os.path.exists(HV.LOG_STATE["p"]):
        os.replace(HV.LOG_STATE["p"], HV.LOG_STATE["p"] + ".old_" + time.strftime("%Y%m%d_%H%M%S"))
    p_pm = os.path.join(tg["dir"], "_run_config.json")
    n_roll = -(-int(timesteps) // 2048)
    info = dict(name=U.name_run(method_name, b, map_name, seed), scheme=scheme, method_name=method_name, weights=b, tag=U.tag(method_name, b),
                variant=(U.HER_VARIANT if scheme == "sparse" else None), map_name=map_name, seed=int(seed), timesteps=int(timesteps), eval_2d=TEST_2D,
                n_rollout_expected=n_roll, protocol="MuJoCo, no evaluation during training, checkpoint every %d steps" % U.CKPT_EVERY,
                reward_dense=(U.REWARD_VERSION[scheme] if U.is_dense(scheme) else None),
                path_cfg=J.summary(),
                task_b16_orig=tg42, task_new=tg, key_different=diff_keys, pid=os.getpid(), python=sys.version,
                time=time.strftime("%Y-%m-%d %H:%M:%S"), log_label=HV.LOG_STATE["p"])
    U.write_json(p_pm, info)
    content = R._worker(tg)
    cfg = {k: v for k, v in T.CFG.items()}
    try:
        app = T.build_app(scheme).to_dict()
    except Exception as e:  # pragma: no cover
        app = dict(error=str(e))
    check_2b = None
    if scheme == "sparse":
        check_2b = dict(n_rollout_2b=H2.STAT["n_rollout_2b"], n_update_checked=H2.STAT["n_update_checked"],
                      N_h_min=(min(H2.STAT["N_h"]) if H2.STAT["N_h"] else None),
                      N_h_max=(max(H2.STAT["N_h"]) if H2.STAT["N_h"] else None),
                      passed=(H2.STAT["n_rollout_2b"] == n_roll and H2.STAT["n_update_checked"] == n_roll))
    outcome = list(content.get("outcome") or [0, 0])
    error_bb = None
    if scheme == "sparse" and not (check_2b or {}).get("passed") is True:
        error_bb = "[bb] STOP: 2b check failed (n_rollout_2b %s, n_update_checked %s, expected %d) -> run INVALID" % (
            (check_2b or {}).get("n_rollout_2b"), (check_2b or {}).get("n_update_checked"), n_roll)
        if len(outcome) > 1 and outcome[1] == "done":
            outcome[1] = "error"
        p_done = os.path.join(tg["dir"], "_done.json")
        cell = U.read_json(p_done, {}) or {}
        cell.update(outcome=outcome, outcome_runner_orig=content.get("outcome"), error_bb=error_bb)
        U.write_json(p_done, cell)
        content = dict(content, outcome=outcome, error_bb=error_bb)
        print(error_bb, file=sys.stderr, flush=True)
    info.update(installed=INFO.get("installed"), env_train=INFO.get("env_train"),
                app_env=INFO.get("app_env"),
                app_weights_old_not_used=INFO.get("app_weights_old_not_used"), cfg_final=cfg, app_final=app,
                check_2b=check_2b, train=dict(C.TRAIN_INFO), outcome=outcome,
                error=(([error_bb] if error_bb else []) + (errors_from_log(tg["dir"], tg["run"]) or []) if outcome[1] != "done" else None),
                end_time=time.strftime("%Y-%m-%d %H:%M:%S"))
    U.write_json(p_pm, info)
    return content


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", dest="scheme", required=True, choices=list(U.REWARD_SCHEMES))
    ap.add_argument("--method", dest="method_name", required=True, choices=U.METHOD_LIST)
    ap.add_argument("--weights", dest="weights", metavar="WEIGHTS", default="{}")
    ap.add_argument("--map", dest="map_name", required=True, choices=ALLOWED_MAPS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", dest="root", metavar="ROOT", default=None)
    ap.add_argument("--steps", dest="timesteps", metavar="STEPS", type=int, default=U.TOTAL)
    a = ap.parse_args()
    content = run_one(a.scheme, a.method_name, json.loads(a.weights), a.map_name, a.seed, a.root or U.run_root(a.scheme), a.timesteps)
    sys.exit(0 if (content.get("outcome") or [0, 0])[1] == "done" else 2)


if __name__ == "__main__":
    main()
