"""Pilot for running fedDBN on top of STRATA2.0: accuracy under the worker-failure model of STRATA2.0.

STRATA2.0 (Tomaras et al., IEEE TPDS 2026) runs training on serverless instances that may fail or
be delayed; its analysis assumes that each instance's update reaches the parameter server in a
round independently with probability q, and the system tolerates up to 60% failed instances.
This pilot emulates that model in-process (no serverless platform): K = 8 workers hold contiguous
windows of each series, each worker's update arrives with probability q (the server averages the
updates that arrive), optionally combined with bounded staleness S.  Hyperparameters are the frozen
FedDBNConfig defaults; nothing was tuned for this pilot.

Metrics: SHD/F1 at the oracle threshold (as in ExDBN and the paper) and at the fixed threshold 0.1,
which needs no ground truth.

    python experiments/run_strata_pilot.py --jobs 8
"""
import argparse
import itertools
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data"
OUT = HERE / "results"

import torch  # noqa: E402

torch.set_num_threads(1)

from feddbn import FedDBNConfig, feddbn  # noqa: E402
from feddbn.metrics import evaluate  # noqa: E402

K = 8
QS = (1.0, 0.8, 0.6, 0.4)
STALENESS = (0, 2)
FAILURE_SEEDS = (0, 1, 2)


def meta(f):
    cfg, d, n, s = f.stem.split("_")
    return dict(config=cfg, d=int(d[1:]), n=int(n[1:]), seed=int(s[1:]))


def job(args):
    f, q, S, fs = args
    D = np.load(f)
    X, Y, Wt, At = D["X"], list(D["Y"]), D["W_true"], D["A_true"]
    cfg = replace(FedDBNConfig(), participation=q, max_staleness=S, seed=fs)
    r = feddbn(X, Y, K=K, cfg=cfg)
    return dict(meta(f), K=K, participation=q, staleness=S, failure_seed=fs, rounds=r.rounds,
                floats=r.floats_communicated, time_parallel=r.time_parallel,
                loss=min(r.loss_history), **evaluate(Wt, At, r.W, r.A))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    files = sorted(f for f in DATA.glob("*.npz") if meta(f)["n"] == 1000)
    tasks = []
    for f, q, S in itertools.product(files, QS, STALENESS):
        # with q = 1 and S = 0 the run is deterministic; one seed suffices
        seeds = FAILURE_SEEDS if (q < 1.0 or S > 0) else FAILURE_SEEDS[:1]
        tasks += [(f, q, S, fs) for fs in seeds]
    print(f"{len(files)} instances, {len(tasks)} runs", flush=True)
    rows = []
    with Pool(a.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(job, tasks)):
            rows.append(row)
            if i % 50 == 0:
                print(f"{i + 1}/{len(tasks)}", flush=True)
    OUT.mkdir(exist_ok=True)
    out = OUT / "strata_pilot.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)
