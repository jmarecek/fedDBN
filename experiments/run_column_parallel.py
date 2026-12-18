"""Column (model) parallelism for fedDBN's constrained phase, in distributed mode (data pooled).

Once the topological order is fixed, the d column problems of Theta are independent.  W workers each
own d/W columns and run the masked, preconditioned Nesterov steps on them with the full statistics S;
no averaging is needed until the next projection.  Row partitioning (FedAvg), by contrast, gives every
worker all d columns, so its time per round does not fall with the number of workers.

    python experiments/run_column_parallel.py
"""
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402

torch.set_num_threads(1)
OUT = Path(__file__).resolve().parent / "results"
G = {}


def setup(d, p, seed=0):
    rng = np.random.default_rng(seed)
    m = d * (p + 1)
    n = 2 * m
    Z = rng.standard_normal((n, m)) @ (np.eye(m) + 0.1 * rng.standard_normal((m, m)) / np.sqrt(m))
    S = torch.as_tensor(Z.T @ Z / n)
    P = 1.0 / torch.diagonal(S)
    s = P.sqrt()
    L = 1.05 * float(torch.linalg.eigvalsh(s[:, None] * S * s[None, :]).max())
    order = torch.as_tensor(rng.permutation(d))
    rank = torch.empty(d, dtype=torch.long)
    rank[order] = torch.arange(d)
    M = torch.ones(m, d, dtype=torch.float64)
    M[:d] = (rank[:, None] < rank[None, :]).to(torch.float64)
    G.update(S=S, step=(1.0 / L) * P[:, None], M=M, d=d)


def steps(cols, T=100, momentum=0.95):
    S, step, M = G["S"], G["step"], G["M"][:, cols]
    c = S[:, cols]
    Th = torch.zeros_like(M)
    Th_prev = Th
    t0 = time.perf_counter()
    for _ in range(T):
        V = Th + momentum * (Th - Th_prev)
        Th_prev = Th
        Th = (V - step * (S @ V - c)) * M
    return time.perf_counter() - t0


if __name__ == "__main__":
    rows = []
    for d in (500, 1000):
        setup(d, p=1)
        ctx = get_context("fork")
        for W in (1, 2, 4, 8):
            blocks = np.array_split(np.arange(d), W)
            for rep in range(3):
                t0 = time.perf_counter()
                with ctx.Pool(W) as pool:
                    comp = pool.map(steps, blocks)
                wall = time.perf_counter() - t0
                rows.append(dict(d=d, m=2 * d, workers=W, rep=rep, wall=wall, max_compute=max(comp),
                                 stats_MB=8 * (2 * d) ** 2 / 2 ** 20))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "column_parallel.csv", index=False)
    print(df.groupby(["d", "workers"])[["wall", "max_compute"]].median())
