# -*- coding: utf-8 -*-
"""Locations of the code folders, the MuJoCo simulator, the test data, and the results folder.

All paths are computed from the location of this file, so the repo can be moved to any folder. The default results
folder is <repo>/results; the environment variable BB_RESULTS_DIR can override it. This module also loads the training runner
(train_lf), installs the reward override (reward_shaping), and prepares the evaluation module (eval_utils).
"""
from __future__ import annotations

import os
import sys
import types

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(SCRIPT_DIR)
BASE_DIR = os.path.join(CODE_DIR, "base")
BASE_5HZ_DIR = BASE_DIR
CODE_B16 = BASE_DIR
EXTRACTED = os.path.join(CODE_B16, "lib")
ALGO = os.path.join(EXTRACTED, "algo")

REPO_ROOT = os.path.dirname(CODE_DIR)
SIMROBOT = os.path.join(REPO_ROOT, "src", "sim")
MJ = os.path.join(SIMROBOT, "tb3_mujoco")
RESULTS_DIR = os.environ.get("BB_RESULTS_DIR") or os.path.join(REPO_ROOT, "results")
DATA = os.path.join(REPO_ROOT, "data")

MJ_MAPS = ("hard79", "env60", "hard71")
P_EPISODE = {p: os.path.join(DATA, "test_episodes_300_%s.json" % p) for p in MJ_MAPS}
P_OBS0 = {p: os.path.join(DATA, "initial_obs_300_%s.json" % p) for p in MJ_MAPS}


def summary():
    return dict(code=CODE_DIR, mj=MJ, results_dir=RESULTS_DIR, data=DATA, python=sys.executable)


def import_train_lf():
    """Load the train_lf runner once per process, then point its output folder to the results folder."""
    m = sys.modules.get("train_lf")
    if m is not None:
        return m
    p = os.path.join(CODE_B16, "train_lf.py")
    with open(p, "rb") as f:
        text = f.read().decode("utf-8")
    if CODE_B16 not in sys.path:
        sys.path.insert(1, CODE_B16)
    m = types.ModuleType("train_lf")
    m.__file__ = p
    sys.modules["train_lf"] = m
    try:
        exec(compile(text, p, "exec"), m.__dict__)
    except BaseException:
        sys.modules.pop("train_lf", None)
        raise
    m.ROOT_DIR = os.path.join(RESULTS_DIR, "_train_lf")
    m.RUN_ROOT = os.path.join(m.ROOT_DIR, "run")
    return m


def prepare_T(R=None):
    """The train module with the MuJoCo backend and the reward override installed. Used for training, test C, and the
    robustness tests."""
    R = R or import_train_lf()
    T = R.prepare_T()
    T._BK.MJ_LF = MJ
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    import reward_shaping as RW
    RW.install(T)
    return T


def import_eval_utils():
    """The analysis eval_utils module (model loading, env geometry, and metric aggregation functions)."""
    import_train_lf()
    d = os.path.join(CODE_B16, "analysis")
    for p in (CODE_B16, d):
        if p not in sys.path:
            sys.path.insert(1, p)
    import eval_utils as US
    return US
