# -*- coding: utf-8 -*-
"""Enforces the HER 2b ('hist_cut') labels for HER-based methods, with checks per rollout."""
from __future__ import annotations

import os
import math

import numpy as np

import backbone_utils as U

HER_VARIANT = U.HER_VARIANT
RUNTIME_BB = ["_bb_active", "_bb_n_build", "_bb_nh", "_bb_n_update"]
STAT = {"n_rollout_2b": 0, "n_update_checked": 0, "N_h": []}            # per-process counters (one run per process)
LOSS_TERMS = ("caps_t", "caps_s", "jacx", "gradcaps_t", "az_before_lambda", "loss_limit")
QN = {"_build_her": "install.<locals>.build_her_hv", "train": "install.<locals>.train_hv", "learn": "install.<locals>.learn_hv",
      "_excluded_save_params": "install.<locals>.ex_hv"}


class Halt2b(RuntimeError):
    """Violation of the HER 2b enforcement / method purity (technical stop)."""


def _inside(path, root):
    return os.path.normcase(os.path.dirname(os.path.abspath(path))) == os.path.normcase(root)


def check_integration(PH, HV, CH, PVM):
    """-> list of violations BEFORE the bb wrappers are installed (after HV.install)."""
    problems = []
    for m in (PH, CH, PVM):
        if not _inside(m.__file__, U.ALGO):
            problems.append("%s is not loaded from base/lib/algo: %s" % (m.__name__, m.__file__))
    if not _inside(HV.__file__, U.BASE_5HZ_DIR):
        problems.append("her_variants loaded from another location: " + HV.__file__)
    H, PV, C = PH.HERPPO, PVM.PaperVariantHERPPO, CH.CAPSHERPPO
    if CH.HERPPO is not H:
        problems.append("caps_her.HERPPO is not ppo_her.HERPPO (the patch would not hit the same class)")
    if PVM.CAPSHERPPO is not C or H not in PV.__mro__ or C not in PV.__mro__:
        problems.append("PaperVariantHERPPO MRO does not contain CAPSHERPPO/HERPPO")
    for k in ("_build_her",):
        if k in PV.__dict__ or k in C.__dict__:
            problems.append(k + " overridden by a subclass")
    if "learn" in C.__dict__:
        problems.append("CAPSHERPPO overrides learn")
    for k, q in QN.items():
        if getattr(getattr(H, k), "__qualname__", "") != q:
            problems.append("HERPPO.%s is not %s (her_variants.install not installed?)" % (k, q))
    if HER_VARIANT not in tuple(PH.LABEL_HER):
        problems.append("hist_cut is missing from ppo_her.LABEL_HER")
    return problems


def install(PH, HV):
    if getattr(PH, "_bb_installed", False):
        return PH
    HV.install(PH)
    import caps_her as CH
    import paper_variants as PVM
    problems = check_integration(PH, HV, CH, PVM)
    if problems:
        raise Halt2b("[2b] integration: " + "; ".join(problems))
    H, PV = PH.HERPPO, PVM.PaperVariantHERPPO
    b_hv, t_hv, ex_hv, t_pv = H._build_her, H.train, H._excluded_save_params, PV.train

    def fail(self, msg):
        raise Halt2b("[2b] TECHNICAL STOP %s update %s: %s" % (type(self).__name__, getattr(self, "_hv_n", "?"), msg))

    def build_her_bb(self, obs, acts, starts):
        if not getattr(self, "_bb_active", False):
            return b_hv(self, obs, acts, starts)
        if getattr(self, "her_label", None) != HER_VARIANT:
            fail(self, "her_label %r != %r" % (getattr(self, "her_label", None), HER_VARIANT))
        if not getattr(self, "_hv_active", False):
            fail(self, "_hv_active is off (HER labels fell back to the default)")
        if not bool(getattr(self, "use_her", True)):
            fail(self, "use_her False")
        if getattr(self, "_hv_ev", None) is None:
            fail(self, "her_variants event logger (_EventCapture) not installed -- learn() did not go through learn_hv")
        self._hv_stat = None
        out = b_hv(self, obs, acts, starts)
        st = dict(self._hv_stat or {})
        T, E = np.asarray(starts).shape
        nh = 0 if out is None else int(len(out[0]))
        check = []
        if st.get("variant") != HER_VARIANT:
            check.append("label statistics variant %r" % st.get("variant"))
        if st.get("check_invariant") != 1:
            check.append("check_invariant %r" % st.get("check_invariant"))
        if int(st.get("N_h", -1)) != nh:
            check.append("output N_h %d != statistics %s" % (nh, st.get("N_h")))
        if int(st.get("n_orig", -1)) != T * E:
            check.append("n_orig %s != %d" % (st.get("n_orig"), T * E))
        if int(st.get("n_after_terminal_first_kept", -1)) != 0:
            check.append("transitions after the first terminal are present")
        if int(st.get("N_h", 0)) + int(st.get("n_dropped_after_terminal", -1)) != T * E:
            check.append("N_h + discarded != %d" % (T * E))
        if out is not None and (len(out) != 5 or any(len(x) != nh for x in out)
                                or not all(np.all(np.isfinite(np.asarray(x, np.float64))) for x in out)):
            check.append("2b output arrays not aligned/finite")
        if check:
            fail(self, "; ".join(check))
        self._bb_n_build = int(getattr(self, "_bb_n_build", 0)) + 1
        self._bb_nh = nh
        STAT["n_rollout_2b"] += 1
        STAT["N_h"].append(nh)
        return out

    def check_post(self, n0, loss, pv):
        check = []
        if int(getattr(self, "_bb_n_build", 0)) != n0 + 1:
            check.append("2b _build_her called %d times (must be 1)" % (int(getattr(self, "_bb_n_build", 0)) - n0))
        if getattr(self, "her_label", None) != HER_VARIANT or not getattr(self, "_hv_active", False):
            check.append("label/active flag changed during the update")
        if (getattr(self, "_hv_stat", None) or {}).get("variant") != HER_VARIANT:
            check.append("label statistics of this update are not hist_cut")
        import methods as LB
        lg, b = getattr(self, "bb_method", None), getattr(self, "bb_weights", None)
        try:
            check += LB.check_attr(self, lg, U.normalize_weights(lg, b))
        except Exception as e:
            check.append("recorded weights are invalid: %s" % e)
        if pv:
            if loss is None:
                check.append("loss row is missing (the loss logger must be on for the purity check)")
            else:
                nh_bb = getattr(self, "_bb_nh", None)
                if nh_bb is None or int(loss.get("n_her", -1)) != int(nh_bb):
                    check.append("loss n_her %s != 2b N_h %s" % (loss.get("n_her"), nh_bb))
                active_terms = {k for k in LOSS_TERMS if k in loss and loss[k] is not None and not (isinstance(loss[k], float) and math.isnan(loss[k]))}
                if int(loss.get("n_minibatch", 0)) > 0:
                    if lg in U.AZ_METHODS:
                        import antizigzag as AZ
                        expected = AZ.term_expected(lg, b)
                    elif lg == "GCP":
                        expected = {"gradcaps_t"}
                    elif lg == "JACX":
                        expected = {"jacx"}
                    elif lg == "CAPSL2":
                        expected = ({"caps_t"} if b["lambda_t"] > 0 else set()) | ({"caps_s"} if b["lambda_s"] > 0 else set())
                    else:
                        expected = set()
                    if active_terms != expected:
                        check.append("PURITY %s: active loss terms %s != expected %s" % (lg, sorted(active_terms), sorted(expected)))
                if lg in U.AZ_METHODS:
                    check += check_az(self, loss, U.normalize_weights(lg, b))
        if check:
            fail(self, "; ".join(check))
        self._bb_n_update = int(getattr(self, "_bb_n_update", 0)) + 1
        STAT["n_update_checked"] += 1

    def check_az(self, r, b):
        c = []

        def f(k):
            try:
                v = float(r.get(k))
                return v if math.isfinite(v) else None
            except Exception:
                return None
        lam = float(b["lambda_zig"])
        if f("lambda_zig") != lam or f("lambda_zig_effective") != lam or f("factor_schedule") != 1.0 or f("factor_competence") != 1.0:
            c.append("AZ effective lambda %r / schedule %r / competence %r != run lambda %r" % (r.get("lambda_zig_effective"), r.get("factor_schedule"),
                                                                                           r.get("factor_competence"), lam))
        if int(r.get("n_minibatch", 0)) > 0:
            a0, a1 = f("az_before_lambda"), f("az_after_lambda")
            if a0 is None or a1 is None or a0 < 0 or abs(a1 - lam * a0) > 1e-6 * max(1.0, abs(a1)):
                c.append("AZ term not finite / az_after_lambda != lambda x az_before_lambda (%r, %r)" % (a0, a1))
            gm = f("gate_az_mean")
            if bool(b["gate"]) != (gm is not None) or (gm is not None and not 0.0 <= gm <= 1.0):
                c.append("AZ gate_az_mean %r does not match gate %s" % (r.get("gate_az_mean"), b["gate"]))
        for k, v in (("az_gate_on", int(b["gate"])), ("az_f_clear", int(b["f_clear"])), ("az_f_bear", int(b["f_bear"])),
                     ("az_f_goal", int(b["f_goal"])), ("az_clear_thr", b["clear_thr"]), ("az_bear_thr", b["bear_thr"]),
                     ("az_goal_thr", b["goal_thr"])):
            if f(k) != float(v):
                c.append("AZ %s in loss row %r != run weight %r" % (k, r.get(k), v))
        if r.get("az_form") != b["form"]:
            c.append("AZ form in loss row %r != run weight %r" % (r.get("az_form"), b["form"]))
        g_, fb = f("az_g_mean"), f("az_frac_reversed")
        if not (f("az_n_pair") or 0) > 0 or g_ is None or not 0.0 <= g_ <= 1.0 or fb is None or not 0.0 <= fb <= 1.0 \
                or f("az_full") is None or (not b["gate"] and g_ != 1.0):
            c.append("AZ gate statistics invalid: pairs %r E[g] %r flipped %r full %r" % (r.get("az_n_pair"), r.get("az_g_mean"),
                                                                                          r.get("az_frac_reversed"), r.get("az_full")))
        print("[AZ] update %s step %s | L_AZ(mb) %.5g  lambda*L_AZ %.5g | E[g] %.4f  flipped %.4f  sum(gp)/sum(p) %s  effective weight %s"
              "  (lambda %g, gate %s, form %s)" % (
                  r.get("update"), r.get("timesteps"), f("az_before_lambda") or float("nan"), f("az_after_lambda") or float("nan"),
                  g_ if g_ is not None else float("nan"), fb if fb is not None else float("nan"),
                  ("%.4f" % f("az_g_weighted")) if f("az_g_weighted") is not None else "-",
                  ("%.5g" % f("az_weights_effective")) if f("az_weights_effective") is not None else "-", lam, b["gate"], b["form"]), flush=True)
        return c

    def train_bb_her(self):
        if not getattr(self, "_bb_active", False):
            return t_hv(self)
        n0 = int(getattr(self, "_bb_n_build", 0))
        r = t_hv(self)                                                   # train_hv: original HERPPO.train + label row
        check_post(self, n0, None, False)
        return r

    def train_bb_pv(self):
        if not getattr(self, "_bb_active", False):
            return t_pv(self)
        n0 = int(getattr(self, "_bb_n_build", 0))
        a0 = HV._adam(self)
        self._hv_stat = None
        self._last_loss_row = None
        r = t_pv(self)                                                   # original PaperVariantHERPPO.train (unchanged)
        a1 = HV._adam(self)
        st = dict(self._hv_stat or {})                                   # = her_variants.train_hv logic (label logger)
        nh = int(st.get("N_h") or 0)
        n_merged = int(st.get("n_orig") or 0) + nh
        bs = int(self.batch_size)
        n_mb = int(math.ceil(n_merged / float(bs))) if n_merged else 0
        st.update(update=self._hv_n, timesteps=int(self.num_timesteps), n_merged=n_merged,
                  frac_her=(nh / float(n_merged) if n_merged else ""), n_minibatch_per_epoch=n_mb,
                  adam_max=int(self.n_epochs) * n_mb, n_adam=a1 - a0, adam_cumulative=a1,
                  stop_kl=int((a1 - a0) < int(self.n_epochs) * n_mb))
        self._hv_n += 1
        if HV.LOG_STATE["p"]:
            HV._write_row(HV.LOG_STATE["p"], st)
        check_post(self, n0, self._last_loss_row, True)
        return r

    def ex_bb(self):
        return ex_hv(self) + RUNTIME_BB

    H._build_her, H.train, H._excluded_save_params = build_her_bb, train_bb_her, ex_bb
    PV.train = train_bb_pv
    if PV._build_her is not build_her_bb or H._build_her is not build_her_bb:
        raise Halt2b("[2b] after install: PaperVariantHERPPO._build_her is not build_her_bb")
    PH._bb_installed = True
    PH._bb_funcs = dict(build_her_bb=build_her_bb, train_bb_her=train_bb_her, train_bb_pv=train_bb_pv, ex_bb=ex_bb, check_az=check_az)
    PH._bb_orig = dict(build_her_hv=b_hv, train_hv=t_hv, ex_hv=ex_hv, train_pv=t_pv)
    return PH


def activate(model, PH):
    """MUST be called for every sparse-scheme method BEFORE learn(): 2b labels + _hv_active (_EventCapture installed by
    learn_hv) + _bb_active."""
    if not getattr(PH, "_bb_installed", False):
        raise Halt2b("[2b] her_relabel.install has not been called")
    model.set_her_label(HER_VARIANT)
    model._hv_active = True
    model._bb_active = True
    model._bb_n_build = 0
    model._bb_n_update = 0
    model._bb_nh = None
    problems = check_ready(model, PH)
    if problems:
        raise Halt2b("[2b] activate: " + "; ".join(problems))
    return model


def check_ready(model, PH):
    """-> violations (empty = this method is sure to use 2b)."""
    F = getattr(PH, "_bb_funcs", {})
    K = type(model)
    problems = []
    if getattr(model, "her_label", None) != HER_VARIANT:
        problems.append("her_label %r" % getattr(model, "her_label", None))
    if not getattr(model, "_hv_active", False) or not getattr(model, "_bb_active", False):
        problems.append("_hv_active/_bb_active off")
    if not bool(getattr(model, "use_her", True)):
        problems.append("use_her False")
    if PH.HERPPO not in K.__mro__:
        problems.append("HERPPO is not in the MRO of " + K.__name__)
    if K._build_her is not F.get("build_her_bb"):
        problems.append(K.__name__ + "._build_her is not build_her_bb")
    expected_train = F.get("train_bb_her") if K is PH.HERPPO else F.get("train_bb_pv")
    if K.train is not expected_train:
        problems.append(K.__name__ + ".train is not the bb wrapper")
    if K._excluded_save_params is not F.get("ex_bb") and "_excluded_save_params" not in K.__dict__ and K is PH.HERPPO:
        problems.append("HERPPO _excluded_save_params is not ex_bb")
    ex = model._excluded_save_params()
    if not all(k in ex for k in RUNTIME_BB + ["_hv_ev", "_hv_stat", "_hv_active", "_hv_n"]):
        problems.append("2b/bb runtime attributes are not excluded from saving")
    return problems
