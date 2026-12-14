# -*- coding: utf-8 -*-
"""Run one experiment: train PPO in the MuJoCo simulator, then test the final model on 300 fixed episodes
(test C = nominal test of the final model).

Examples:
    python run_experiment.py --id M0561
    python run_experiment.py --reward dense01 --method AZCAPS --map hard79 --seed 42 \
        --weights "{\"lambda_t\": 0.02, \"lambda_s\": 0.02, \"sigma\": 0.05, \"lambda_zig\": 1.75}"

Results are written to the --out folder (default: <repo>/results):
    <out>/<reward>/run/<tag>_<map>_s<seed>/   model, checkpoint every 10k steps, training logs
    <out>/<reward>/eval/<tag>_<map>_s<seed>_C.json/.npz   test C metrics and trace
"""
import csv
import glob
import io
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKBONE_DIR = os.path.join(ROOT_DIR, "src", "backbone")
ENTRY_SCRIPTS = {"default": (os.path.join(BACKBONE_DIR, "train_backbone.py"), os.path.join(BACKBONE_DIR, "eval_backbone.py")),
                 "k01": (os.path.join(ROOT_DIR, "ablation_k01", "train_k01.py"), os.path.join(ROOT_DIR, "ablation_k01", "eval_k01.py")),
                 "k01b": (os.path.join(ROOT_DIR, "ablation_k01b", "train_k01.py"), os.path.join(ROOT_DIR, "ablation_k01b", "eval_k01.py"))}
P_RUNS = os.path.join(ROOT_DIR, "runs.csv")


def read_run(i):
    with io.open(P_RUNS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["id"] == i:
                return r
    raise SystemExit("id %s is not in runs.csv" % i)


def tag_from(method_name, weights, entry_point):
    sys.path.insert(0, BACKBONE_DIR)
    if entry_point != "default":                       # k01/k01b add the weight key rz_K and the 'zou' form
        sys.path.insert(0, os.path.join(ROOT_DIR, "ablation_" + entry_point))
        import k01_ext
        k01_ext.install_common()
    import backbone_utils as U
    return U.tag(method_name, U.normalize_weights(method_name, weights))


def main():
    import argparse
    ap = argparse.ArgumentParser(description="train + test one MuJoCo run (from runs.csv or new settings)")
    ap.add_argument("--id", help="run id in runs.csv, e.g. M0561")
    ap.add_argument("--reward", dest="scheme", choices=("sparse", "dense", "dense01"), help="reward scheme of a new run (paper: dense01)")
    ap.add_argument("--method", dest="method_name", metavar="METHOD", help="method: PPO, CAPSL2, GCP, JACX, AZ, AZCAPS, AZGCP, AZJACX (HER: sparse scheme only)")
    ap.add_argument("--weights", dest="weights", metavar="WEIGHTS", default="{}", help="method weights as JSON")
    ap.add_argument("--map", dest="map_name", choices=("hard79", "env60", "hard71"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--entry", dest="entry_point", choices=tuple(ENTRY_SCRIPTS), default="default", help="default | k01 (R1, R2 Zou form) | k01b (R1b)")
    ap.add_argument("--out", dest="out", metavar="OUT", default=os.path.join(ROOT_DIR, "results"), help="results folder")
    ap.add_argument("--steps", dest="timesteps", metavar="STEPS", type=int, default=300000, help="training steps (default 300k)")
    ap.add_argument("--no-eval", dest="no_eval", action="store_true", help="train only, no test C")
    ap.add_argument("--no-train", dest="no_train", action="store_true", help="test C only, using the existing final model")
    ap.add_argument("--dry-run", dest="show", action="store_true", help="only print the commands, do not run them")
    a = ap.parse_args()
    if bool(a.id) == bool(a.scheme):
        raise SystemExit("use one of: --id Mxxxx, or --reward --method --weights --map --seed for a new run")
    if a.id:
        r = read_run(a.id)
        scheme, method_name, weights, map_name, seed, entry_point, tag = (r["reward"], r["method"], json.loads(r["weights"]), r["map"], int(r["seed"]),
                                                       r["entry"], r["tag"])
    else:
        if not (a.method_name and a.map_name and a.seed is not None):
            raise SystemExit("a new run needs --reward --method --map --seed (and --weights for weighted methods)")
        scheme, method_name, weights, map_name, seed, entry_point = a.scheme, a.method_name, json.loads(a.weights), a.map_name, a.seed, a.entry_point
        tag = tag_from(method_name, weights, entry_point)
    out = os.path.abspath(a.out)
    run_root = os.path.join(out, scheme, "run")
    dir_eval = os.path.join(out, scheme, "eval")
    train, eval_script = ENTRY_SCRIPTS[entry_point]
    py = sys.executable
    c_train = [py, "-B", train, "--reward", scheme, "--method", method_name, "--weights", json.dumps(weights, sort_keys=True), "--map", map_name,
               "--seed", str(seed), "--root", run_root, "--steps", str(a.timesteps)]
    c_eval = [py, "-B", eval_script, "--reward", scheme, "--run-name", "%s_%s_s%d_C" % (tag, map_name, seed), "--run-root", run_root, "--out-dir", dir_eval]
    if a.timesteps != 300000:
        c_eval += ["--final-step", str(-(-a.timesteps // 2048) * 2048)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", BB_RESULTS_DIR=out)
    d_run = os.path.join(run_root, "%s_%s_s%d" % (tag, map_name, seed))
    has_model = bool(glob.glob(os.path.join(d_run, "models", "*_final.zip")))
    if a.no_train and not has_model:
        raise SystemExit("no final model yet in %s" % os.path.join(d_run, "models"))
    train = not (a.no_train or has_model)
    if train:
        print("TRAIN:", subprocess.list2cmdline(c_train))
    else:
        print("TRAIN: skipped, final model already exists in", os.path.join(d_run, "models"))
    if not a.no_eval:
        print("TEST :", subprocess.list2cmdline(c_eval))
    if a.show:
        return
    os.makedirs(run_root, exist_ok=True)
    if train:
        k = subprocess.run(c_train, cwd=ROOT_DIR, env=env).returncode
        if k != 0:
            raise SystemExit("training failed (code %d); test not run" % k)
    if not a.no_eval:
        os.makedirs(dir_eval, exist_ok=True)
        k = subprocess.run(c_eval, cwd=ROOT_DIR, env=env).returncode
        p_eval = os.path.join(dir_eval, "%s_%s_s%d_C.json" % (tag, map_name, seed))
        if k == 2 and os.path.exists(p_eval) and json.load(io.open(p_eval, encoding="utf-8")).get("status") == "ok":
            raise SystemExit("test finished, but some checks failed; see the 'checks' key in %s" % p_eval)
        if k != 0:
            raise SystemExit("test failed (code %d)" % k)
    print("DONE:", d_run)


if __name__ == "__main__":
    main()
