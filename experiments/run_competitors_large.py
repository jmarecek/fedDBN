"""Competitors on the instances of run_scaling_large.py (saved with --part save), with a wall-clock cap.

    FDBNL   Chen, Ma and Yue (arXiv:2412.09814): DYNOTEARS under ADMM, K sites, penalties tuned for
            fedDBN's benchmark (lambda_w = 0.1, lambda_a = 0.05; results/fdbnl_tuning.csv).  Its source is
            not vendored: pass --fdbnl /path/to/FDBNL.py; run this script with python -I.
    ExDBN   the exact MIQP of ExDBN in sufficient-statistics form (exdbn_bridge.solve_exdbn_gram;
            lambda1 = 0.1, Gurobi time limit), i.e. federated in its data by one round of secure
            aggregation of the Gram matrix, solved centrally.  Needs EXDBN_PATH and Gurobi.

Every job runs in its own process and is killed at --cap seconds (recorded as a timeout).  The
estimates are scored with feddbn.scalable.evaluate_sparse, as fedDBN's.

    python -I experiments/run_competitors_large.py --methods fdbnl --fdbnl /path/FDBNL.py --ds 10,20,50,100
    EXDBN_PATH=... python experiments/run_competitors_large.py --methods exdbn --ds 10,20,50,100
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data_scaling_large"
OUT = HERE / "results"


def score(W, A, Wt, At):
    import torch
    from feddbn import scalable as S
    W_edges = np.nonzero(Wt)
    A_edges = [np.nonzero(a) for a in At]
    n_true = len(W_edges[0]) + sum(len(e[0]) for e in A_edges)
    Wt_, At_ = torch.as_tensor(np.asarray(W, float)), [torch.as_tensor(np.asarray(a, float)) for a in A]
    grid = S.quantile_grid([Wt_, *At_], n_true=n_true)
    return S.evaluate_sparse(Wt_, At_, W_edges, A_edges, grid, fixed=(0.1, 0.2, 0.3))


def one(method, f, K, a):
    D = np.load(f)
    X, Y, Wt, At = D["X"], list(D["Y"]), D["W_true"], list(D["A_true"])
    d, p = X.shape[1], len(Y)
    t0 = time.perf_counter()
    if method == "fdbnl":
        import contextlib
        import importlib.util
        import io
        import warnings
        from feddbn.core import split_rows
        spec = importlib.util.spec_from_file_location("fdbnl_src", a.fdbnl)
        F = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(F)
        parts = split_rows(X, Y, K)
        nk = min(len(px) for px, _ in parts)
        Xs = np.array([px[:nk] for px, _ in parts])
        Ys = np.array([np.concatenate(py, axis=1)[:nk] for _, py in parts])
        bnds = F.opt_boundary(X, np.concatenate(Y, axis=1), d)
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("always")
            W, Acat = F.FDBNL(Xs, Ys, bnds, lambda_w=a.lw, lambda_a=a.la, w_threshold=0.0, a_threshold=0.0)
        A = [Acat[l * d:(l + 1) * d] for l in range(p)]
        extra = dict(converged=not any("converge" in str(x.message) for x in w), lambda_w=a.lw,
                     lambda_a=a.la)
    elif method == "exdbn":
        sys.path.insert(0, str(HERE))
        import exdbn_bridge as eb
        r = eb.solve_exdbn_gram(X, Y, a.time_limit, a.threads)
        if r["failed"]:
            return dict(failed=True, time=time.perf_counter() - t0, gap=None)
        W, A = r["W"], list(r["A"])
        extra = dict(gap=r["gap"], build=r["build"], n_bin=r["n_bin"], time_limit=a.time_limit,
                     threads=a.threads)
    else:
        raise ValueError(method)
    t = time.perf_counter() - t0
    return dict(time=t, failed=False, **extra, **score(W, A, Wt, At))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="fdbnl")
    ap.add_argument("--ens", default="flattering")
    ap.add_argument("--ds", default="10,20,50,100")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--nm", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--fdbnl", default=None)
    ap.add_argument("--lw", type=float, default=0.1)
    ap.add_argument("--la", type=float, default=0.05)
    ap.add_argument("--time-limit", type=float, default=300.0, help="Gurobi time limit (ExDBN)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cap", type=float, default=3600.0, help="wall-clock cap per job (s)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--pypath", default="", help="extra import directories for the jobs (e.g. a stub)")
    ap.add_argument("--one", nargs=2, metavar=("METHOD", "FILE"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    for q in filter(None, a.pypath.split(":")):
        sys.path.insert(0, q)
    if a.one:
        print("RESULT " + json.dumps(one(a.one[0], a.one[1], a.K, a), default=float), flush=True)
        return
    out = OUT / f"scaling_large_competitors{a.suffix}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["method"], r["d"], r["seed"]) for r in rows}
    for d in [int(x) for x in a.ds.split(",")]:
        for s in [int(x) for x in a.seeds.split(",")]:
            f = DATA / f"{a.ens}_d{d}_nm{a.nm:g}_s{s}.npz"
            for method in a.methods.split(","):
                if (method, d, s) in done:
                    continue
                cmd = [sys.executable, "-I", __file__, "--one", method, str(f), "--K", str(a.K),
                       "--lw", str(a.lw), "--la", str(a.la), "--time-limit", str(a.time_limit),
                       "--threads", str(a.threads), "--pypath", a.pypath] + (
                    ["--fdbnl", a.fdbnl] if a.fdbnl else [])
                t0 = time.perf_counter()
                try:
                    pr = subprocess.run(cmd, capture_output=True, text=True, timeout=a.cap,
                                        env=dict(os.environ))
                    res = [l for l in pr.stdout.splitlines() if l.startswith("RESULT ")]
                    r = json.loads(res[-1][7:]) if res else dict(failed=True, error=pr.stderr[-300:])
                except subprocess.TimeoutExpired:
                    r = dict(failed=True, timeout=True, time=a.cap)
                row = dict(method={"fdbnl": "FDBNL", "exdbn": "ExDBN-Gram"}[method], ens=a.ens, d=d,
                           seed=s, nm=a.nm, K=a.K if method == "fdbnl" else 1,
                           wall=time.perf_counter() - t0, cap=a.cap, **r)
                rows.append(row)
                pd.DataFrame(rows).to_csv(out, index=False)
                print({k: row.get(k) for k in ("method", "d", "seed", "time", "f1_best", "shd_best",
                                               "gap", "timeout", "error")}, flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
