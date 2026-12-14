# -*- coding: utf-8 -*-
"""Nominal test (test C) of one K01 variant run. Same arguments as eval_backbone.py."""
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
import k01_ext as X  # noqa: E402


def main():
    X.install_common()
    if X.STATUS["r1"] is not None:
        raise SystemExit("[k01] the R1 wrapper must not be installed in the test process")
    import eval_backbone as UJ
    UJ.main()


if __name__ == "__main__":
    main()
