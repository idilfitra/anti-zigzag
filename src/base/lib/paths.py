"""Import-time setup: add the algo/ folder to sys.path and cap BLAS/torch at one thread per process."""
import os
import sys

# --- 1. thread caps (must precede numpy/torch import anywhere in the process) ---
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# --- 2. make this folder and algo/ importable ---
FIX_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.join(FIX_DIR, "algo")

for _p in (FIX_DIR, ALGO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def set_torch_single_thread() -> None:
    """Call once per process AFTER torch is imported (workers + eval). Safe to repeat."""
    import torch
    torch.set_num_threads(1)
