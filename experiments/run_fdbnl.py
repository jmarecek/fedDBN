"""Federated baseline: FDBNL (Chen, Ma and Yue, arXiv:2412.09814), the DBN extension of NOTEARS-ADMM.

FDBNL's source (package/FDBNL.py of github.com/PeChen123/FDBN_Learning) is not vendored; pass its path.
It is run with no final threshold, so that the same threshold rules (oracle, 0.1, BIC, CV) as for fedDBN
apply.  Sites are contiguous windows, as for fedDBN.  Penalties: the authors' demo values (lambda_w = 0.35,
lambda_a = 0.25) by default; --tune runs a grid on the tuning instances of fedDBN (ER3-p1, d in {10, 20},
seeds 100-104, generated with gen_data.py --tuning), and --lw/--la run the evaluation with other values.

    python -I experiments/run_fdbnl.py --fdbnl /path/to/FDBNL.py --jobs 4
    python -I experiments/run_fdbnl.py --fdbnl /path/to/FDBNL.py --tune --jobs 4
    python -I experiments/run_fdbnl.py --fdbnl /path/to/FDBNL.py --lw 0.1 --la 0.1 --K 8 --out fdbnl_tuned.csv
"""
import argparse
import importlib.util
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from feddbn.core import split_rows  # noqa: E402
from feddbn.metrics import evaluate_all  # noqa: E402

FDBNL = None


def init(path):
    global FDBNL
    spec = importlib.util.spec_from_file_location("fdbnl_src", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    FDBNL = mod


def job(args):
    f, K, lw, la = args
    D = np.load(f)
    X, Y, Wt, At, p = D["X"], list(D["Y"]), D["W_true"], D["A_true"], int(D["p"])
    d = X.shape[1]
    parts = split_rows(X, Y, K)
    nk = min(len(px) for px, _ in parts)  # FDBNL needs equal site sizes
    Xs = np.array([px[:nk] for px, _ in parts])
    Ys = np.array([np.concatenate(py, axis=1)[:nk] for _, py in parts])
    bnds = FDBNL.opt_boundary(X, np.concatenate(Y, axis=1), d)
    t0 = time.perf_counter()
    import contextlib, io, warnings
    with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        W, A = FDBNL.FDBNL(Xs, Ys, bnds, lambda_w=lw, lambda_a=la, w_threshold=0.0, a_threshold=0.0)
    t = time.perf_counter() - t0
    A = [A[l * d:(l + 1) * d] for l in range(p)]
    cfg, dd, n, s = f.stem.split("_")
    return dict(config=cfg, d=int(dd[1:]), n=int(n[1:]), seed=int(s[1:]), method="FDBNL", K=K, time=t,
                lambda_w=lw, lambda_a=la,
                converged=not any("converge" in str(x.message) for x in w),
                **evaluate_all(Wt, At, W, A, X, Y))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdbnl", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n", type=int, default=0, help="restrict to instances with this n (0 = all)")
    ap.add_argument("--tune", action="store_true", help="penalty grid on the tuning instances, K = 8")
    ap.add_argument("--lw", type=float, default=0.35)
    ap.add_argument("--la", type=float, default=0.25)
    ap.add_argument("--K", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--out", default="fdbnl.csv")
    a = ap.parse_args()
    if a.tune:
        files = sorted((HERE / "data_tuning").glob("*.npz"))
        grid = [(lw, la) for lw in (0.02, 0.05, 0.1, 0.2, 0.35) for la in (0.05, 0.1, 0.25)]
        tasks = [(f, 8, lw, la) for f in files for lw, la in grid]
        a.out = "fdbnl_tuning.csv"
    else:
        files = sorted((HERE / "data").glob("*.npz"))
        if a.n:
            files = [f for f in files if f"_n{a.n}_" in f.name]
        tasks = [(f, K, a.lw, a.la) for f in files for K in a.K]
    tasks.sort(key=lambda t: -int(t[0].stem.split("_")[1][1:]))  # largest d first
    rows = []
    with Pool(a.jobs, initializer=init, initargs=(a.fdbnl,)) as pool:
        for i, r in enumerate(pool.imap_unordered(job, tasks)):
            rows.append(r)
            print(f"{i + 1}/{len(tasks)} {r['config']} d={r['d']} n={r['n']} K={r['K']} "
                  f"shd_best={r['shd_best']} t={r['time']:.0f}s", flush=True)
    out = HERE / "results" / a.out
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)
