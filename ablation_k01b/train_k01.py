# -*- coding: utf-8 -*-
"""Train one K01 variant run (R1 or R2). Same arguments as train_backbone.py."""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
K01 = os.path.dirname(os.path.abspath(__file__))
if K01 not in sys.path:
    sys.path.insert(0, K01)
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import k01_ext as X  # noqa: E402


def _arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def main():
    X.install_common()
    U = X.U
    method_name = _arg("--method")
    weights = U.normalize_weights(method_name, json.loads(_arg("--weights", "{}")))
    variant = X.variant_from(method_name, weights)
    if variant is None:
        raise SystemExit("[k01] only for K01 runs (R1: CAPSL2 + rz_K; R2: AZCAPS form zou): %s %s" % (method_name, weights))
    fk = X.read_factors()
    if variant == "R1":
        if weights[X.RZ_KEY] != float(fk["R1"]["K"]):
            raise SystemExit("[k01] K %r != K01_FACTORS R1.K %r" % (weights[X.RZ_KEY], fk["R1"]["K"]))
        X.install_r1(weights[X.RZ_KEY])
    else:
        if weights["lambda_zig"] != float(fk["R2"]["lambda"]):
            raise SystemExit("[k01] lambda %r != K01_FACTORS R2.lambda %r" % (weights["lambda_zig"], fk["R2"]["lambda"]))
    import train_backbone as LB
    t0 = time.time()
    code = 0
    try:
        LB.main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
    finally:
        try:
            scheme, map_name, seed = _arg("--reward"), _arg("--map"), int(_arg("--seed"))
            root = _arg("--root") or U.run_root(scheme)
            d = U.dir_run(scheme, method_name, weights, map_name, seed, root)
            rt = U.name_run_train(scheme, method_name, weights, map_name, seed)
            p = os.path.join(d, "k01", rt + "_k01_launcher.json")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            content = dict(version=X.VERSION, variant=variant, method_name=method_name, weights=weights, tag=U.tag(method_name, weights), argv=sys.argv[1:],
                       status_ext=dict(common=X.STATUS["common"], r1=X.STATUS["r1"]),
                       formula=(X.R1_FORMULA if variant == "R1" else X.ZOU_FORMULA), summary_r1=(dict(X.STAT_R1) if variant == "R1" else None),
                       code_out=code, minutes=(time.time() - t0) / 60, pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
            with io.open(p, "w", encoding="utf-8") as f:
                json.dump(U.clean(content), f, indent=1, ensure_ascii=False, default=str)
        except Exception as e:  # pragma: no cover
            print("[k01] failed to write the launcher record: %r" % e, file=sys.stderr)
    sys.exit(code)


if __name__ == "__main__":
    main()
