"""Second round of experiments for D3.5 (all synthetic; no CoDiet data).

    --part staleness  bounded staleness S in {0,1,2,4,8} with K in {4,8}, by d (reconciles the K=4 delay
                      experiment with the K=8 STRATA2.0 pilot)
    --part hetero     STRATA2.0 failure model on heterogeneous sites: site-specific weights and noise
                      (h = 0 or 0.5), independent or bursty (Markov) failures
    --part bic        thresholds chosen without the ground truth (BIC) for fedDBN K=1/8, least squares on
                      the true and the learned order, and ExDBN; input to the decomposition with BIC
    --part personal   personalised fedDBN (W shared, lag matrices kept at each site), after DaFPL, on sites
                      whose lag matrices differ

Every part uses the frozen FedDBNConfig defaults and the cached ExDBN instances (experiments/data).

    python experiments/run_round2.py --part staleness --jobs 6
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

from feddbn import Client, FedDBNConfig, feddbn, ols_on_order  # noqa: E402
from feddbn.core import order_mask, projection_order  # noqa: E402
from feddbn.metrics import evaluate_all  # noqa: E402

SEEDS = (0, 1, 2)


def meta(f):
    cfg, d, n, s = f.stem.split("_")
    return dict(config=cfg, d=int(d[1:]), n=int(n[1:]), seed=int(s[1:]))


def load(f):
    D = np.load(f)
    return D["X"], list(D["Y"]), D["W_true"], D["A_true"], int(D["p"])


def split(Th, d, p):
    return Th[:d], [Th[d + k * d: d + (k + 1) * d] for k in range(p)]


# ----------------------------------------------------------------------------- heterogeneous data
def simulate_site(W, A, n, noise, rng, burn=200):
    """x_t = x_t W + sum_l x_{t-l} A_l + e_t, i.e. x_t = (sum_l x_{t-l} A_l + e_t)(I - W)^{-1}."""
    d = W.shape[0]
    p = len(A)
    inv = np.linalg.inv(np.eye(d) - W)
    T = n + p + burn
    x = np.zeros((T, d))
    for t in range(p, T):
        u = noise * rng.standard_normal(d)
        for l in range(1, p + 1):
            u = u + x[t - l] @ A[l - 1]
        x[t] = u @ inv
        if not np.all(np.isfinite(x[t])) or np.abs(x[t]).max() > 1e3:
            return None
    x = x[burn:]
    X = x[p:]
    Y = [x[p - l: len(x) - l] for l in range(1, p + 1)]
    return X, Y


def make_sites(W, A, K, n_k, h, seed, vary="all"):
    """K sites with the same graph; site-specific weights (factor 1 + h U, U ~ U[-1,1] on the support)
    and noise levels (U[1 - h, 1 + h]).  vary='lags' perturbs only the lag matrices (W shared)."""
    sites = []
    for k in range(K):
        for attempt in range(20):
            rng = np.random.default_rng(1000 * seed + 37 * k + attempt)
            hh = h * 0.5 ** (attempt // 5)  # shrink the perturbation if the site's process explodes
            Wk = W if vary == "lags" else W * (1 + hh * rng.uniform(-1, 1, W.shape))
            Ak = [a * (1 + hh * rng.uniform(-1, 1, a.shape)) for a in A]
            noise = 1.0 if vary == "lags" else rng.uniform(1 - hh, 1 + hh)
            s = simulate_site(Wk, Ak, n_k, noise, rng)
            if s is not None:
                sites.append((s, Wk, Ak))
                break
        else:
            return None
    return sites


# ----------------------------------------------------------------------------- parts
def staleness_job(args):
    f, K, S, fs = args
    X, Y, Wt, At, p = load(f)
    r = feddbn(X, Y, K=K, cfg=replace(FedDBNConfig(), max_staleness=S, seed=fs))
    return dict(meta(f), K=K, staleness=S, failure_seed=fs, **evaluate_all(Wt, At, r.W, r.A, X, Y))


def hetero_job(args):
    f, h, q, L, fs = args
    _, _, Wt, At, p = load(f)
    sites = make_sites(Wt, list(At), K=8, n_k=125, h=h, seed=meta(f)["seed"])
    if sites is None:
        return None
    parts = [s for s, _, _ in sites]
    X = np.concatenate([s[0] for s in parts])
    Y = [np.concatenate([s[1][l] for s in parts]) for l in range(p)]
    cfg = replace(FedDBNConfig(), participation=q, failure_burst=L, seed=fs)
    r = feddbn(X, Y, K=8, cfg=cfg, parts=parts)
    return dict(meta(f), h=h, participation=q, burst=L, failure_seed=fs,
                **evaluate_all(Wt, At, r.W, r.A, X, Y))


def bic_job(f):
    import networkx as nx
    X, Y, Wt, At, p = load(f)
    d = X.shape[1]
    rows = []
    base = meta(f)
    true_order = list(nx.topological_sort(nx.DiGraph(Wt)))
    rows.append(dict(base, method="oracle", K=0,
                     **evaluate_all(Wt, At, *split(ols_on_order(X, Y, true_order), d, p), X, Y)))
    for K in (1, 8):
        r = feddbn(X, Y, K=K, cfg=FedDBNConfig())
        rows.append(dict(base, method="fedDBN", K=K, **evaluate_all(Wt, At, r.W, r.A, X, Y)))
        rows.append(dict(base, method="order", K=K,
                         **evaluate_all(Wt, At, *split(ols_on_order(X, Y, r.order), d, p), X, Y)))
    g = HERE / "results" / "exdbn" / f.name
    if g.exists():
        E = np.load(g, allow_pickle=True)
        if not bool(E["failed"]):
            rows.append(dict(base, method="ExDBN", K=0, gap=float(E["gap"]),
                             **evaluate_all(Wt, At, E["W"], list(E["A"]), X, Y)))
    return rows


def fit_personal(clients, d, p, cfg, personal=True):
    """fedDBN in which the server averages only W; each client keeps its own lag matrices (the
    domain-specific part, after DaFPL).  personal=False averages everything (plain fedDBN)."""
    m = d + p * d
    N = sum(c.n for c in clients)
    w = [c.n / N for c in clients]
    gens = [torch.Generator().manual_seed(cfg.seed * 1000 + k) for k in range(len(clients))]
    M0 = torch.ones(m, d, dtype=torch.float64)
    M0[:d, :d] -= torch.eye(d, dtype=torch.float64)
    Ths = [torch.zeros(m, d, dtype=torch.float64) for _ in clients]

    def rnd(Ths, mask):
        outs = [c.local_update(Th, mask, cfg.local_steps, cfg.batch_size, cfg.lr, cfg.l1, gens[k],
                               cfg.momentum) for k, (c, Th) in enumerate(zip(clients, Ths))]
        avg = sum(wk * o for wk, o in zip(w, outs))
        new = []
        for o in outs:
            t = avg.clone()
            if personal:
                t[d:] = o[d:]
            new.append(t * mask)
        return new

    best = (np.inf, None)
    for _ in range(cfg.epochs):
        for _ in range(cfg.rounds_unconstrained):
            Ths = rnd(Ths, M0)
        order = projection_order(Ths[0][:d].detach().clone())
        M = M0.clone()
        M[:d] = order_mask(order, d).to(torch.float64)
        Ths = [t * M for t in Ths]
        for _ in range(cfg.rounds_constrained):
            Ths = rnd(Ths, M)
        loss = sum(wk * c.loss(t) for wk, c, t in zip(w, clients, Ths))
        if loss < best[0]:
            best = (loss, [t.clone().numpy() for t in Ths])
    return best[1]


def r2(Th, X, Y):
    Z = np.concatenate([X, *Y], axis=1)
    return 1.0 - ((X - Z @ Th) ** 2).sum() / (X ** 2).sum()


def personal_job(args):
    f, hA, n_k = args
    _, _, Wt, At, p = load(f)
    d = Wt.shape[0]
    K, n_test = 8, 500
    sites = make_sites(Wt, list(At), K=K, n_k=n_k + n_test, h=hA, seed=meta(f)["seed"], vary="lags")
    if sites is None:
        return None
    train = [(s[0][:n_k], [y[:n_k] for y in s[1]]) for s, _, _ in sites]
    test = [(s[0][n_k:], [y[n_k:] for y in s[1]]) for s, _, _ in sites]
    cfg = FedDBNConfig()
    clients = [Client(X, Y) for X, Y in train]
    res = {"global": fit_personal(clients, d, p, cfg, personal=False),
           "personalised": fit_personal(clients, d, p, cfg, personal=True)}
    res["local"] = [fit_personal([c], d, p, cfg, personal=False)[0] for c in clients]
    Xp = np.concatenate([X for X, _ in train])
    Yp = [np.concatenate([Y[l] for _, Y in train]) for l in range(p)]
    rp = feddbn(Xp, Yp, K=1, cfg=cfg)
    Thp = np.concatenate([rp.W, *rp.A])
    res["pooled"] = [Thp] * K
    rows = []
    for name, Ths in res.items():
        vals = [r2(Th, X, Y) for Th, (X, Y) in zip(Ths, test)]
        rows.append(dict(meta(f), hA=hA, n_k=n_k, method=name, r2_mean=float(np.mean(vals)),
                         r2_min=float(np.min(vals))))
    return rows


def trueorder_job(f):
    """The first-order optimiser of fedDBN with the true order fixed (no projection), K in {1, 8}: the
    missing cells of the decomposition of the price of federation, so that its terms can be taken in
    every order (Shapley attribution over order, optimisation and federation)."""
    import networkx as nx
    X, Y, Wt, At, p = load(f)
    true_order = list(nx.topological_sort(nx.DiGraph(Wt)))
    rows = []
    for K in (1, 8):
        r = feddbn(X, Y, K=K, cfg=FedDBNConfig(fixed_order=true_order))
        rows.append(dict(meta(f), method="fo_true", K=K, **evaluate_all(Wt, At, r.W, r.A, X, Y)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["staleness", "hetero", "bic", "personal", "trueorder"], required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--nk", type=int, default=125, help="time points per site (part personal)")
    a = ap.parse_args()
    files = sorted(DATA.glob("*.npz"))
    f1000 = [f for f in files if meta(f)["n"] == 1000]
    if a.part == "staleness":
        tasks = [(f, K, S, fs) for f in f1000 for K in (4, 8) for S in (0, 1, 2, 4, 8)
                 for fs in (SEEDS if S > 0 else SEEDS[:1])]
        fn = staleness_job
    elif a.part == "hetero":
        tasks = []
        for f, h in itertools.product(f1000, (0.0, 0.5)):
            tasks.append((f, h, 1.0, 1.0, 0))
            tasks += [(f, h, 0.6, L, fs) for L in (1.0, 10.0) for fs in SEEDS]
        fn = hetero_job
    elif a.part == "bic":
        tasks, fn = files, bic_job
    elif a.part == "trueorder":
        tasks, fn = files, trueorder_job
    else:
        tasks = [(f, hA, a.nk) for f in f1000 for hA in (0.0, 0.5, 1.0)]
        fn = personal_job
    print(f"{len(tasks)} tasks", flush=True)
    rows = []
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks)):
            if r is not None:
                rows.extend(r if isinstance(r, list) else [r])
            if i % 25 == 0:
                print(f"{i + 1}/{len(tasks)}", flush=True)
    OUT.mkdir(exist_ok=True)
    out = OUT / (f"round2_{a.part}.csv" if a.part != "personal" or a.nk == 125
                 else f"round2_personal_nk{a.nk}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)
