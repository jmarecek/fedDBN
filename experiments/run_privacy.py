"""What fedDBN's messages reveal, and what differential privacy costs (synthetic data only).

    --part attack  An honest-but-curious server logs the (Theta_in, mask, Theta_out) triples of one site
                   during an ordinary fedDBN run (default configuration: 100 full-batch Nesterov steps,
                   Jacobi preconditioning, masks) and solves a linear system to
                   recover that site's second-moment matrix S_k = Z_k^T Z_k / n_k (up to a common factor,
                   to which the update is invariant) from the normal equations the messages satisfy,
                   by one SVD.  No secure aggregation.
    --part dp      Participant-level differential privacy for the one-round Gram-matrix federation
                   ("Analyze Gauss"): rows are clipped, each participant contributes r rows, Gaussian
                   noise calibrated to (eps, 1e-5) is added to Z^T Z, and the DBN weights are refitted on
                   the true order with a BIC threshold.  Reports SHD against the noise-free fit.

    python experiments/run_privacy.py --part attack
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
torch.set_num_threads(1)

import feddbn.core as core  # noqa: E402
from feddbn import FedDBNConfig, feddbn  # noqa: E402
from feddbn.metrics import evaluate, shd  # noqa: E402

DATA = HERE / "data"
OUT = HERE / "results"


def load(name):
    D = np.load(DATA / f"{name}.npz")
    return D["X"], list(D["Y"]), D["W_true"], D["A_true"], int(D["p"])


# ----------------------------------------------------------------------------- attack
def log_site(X, Y, K, site, max_rounds):
    """Run fedDBN (default configuration) and log the messages of client `site`."""
    log = []
    orig = core.Client.local_update
    clients = {}

    def spy(self, Theta, mask, *a, **kw):
        out = orig(self, Theta, mask, *a, **kw)
        if id(self) not in clients:
            clients[id(self)] = len(clients)
        if clients[id(self)] == site and len(log) < max_rounds:
            log.append((Theta.clone(), mask.clone(), out.clone()))
        return out

    core.Client.local_update = spy
    try:
        cfg = FedDBNConfig()
        epochs = int(np.ceil(max_rounds / (cfg.rounds_unconstrained + cfg.rounds_constrained)))
        from dataclasses import replace
        feddbn(X, Y, K=K, cfg=replace(cfg, epochs=epochs))
    finally:
        core.Client.local_update = orig
    part = core.split_rows(X, Y, K)[site]
    Z = np.concatenate([part[0], *part[1]], axis=1)
    return log, Z.T @ Z / Z.shape[0]


def local_map(S, Theta, mask, d, steps, momentum, lr=1.0):
    """The client's local update as a function of its second moments S (m x m)."""
    P = 1.0 / torch.diagonal(S).clamp_min(1e-12)
    s = P.sqrt()
    L = 1.05 * torch.linalg.eigvalsh(s[:, None] * S * s[None, :]).max()
    step = (lr / L) * P[:, None]
    c = S[:, :d]
    Th = Theta.clone()
    Th_prev = Th
    for _ in range(steps):
        V = Th + momentum * (Th - Th_prev)
        Th_prev = Th
        Th = (V - step * (S @ V - c)) * mask
    return Th


def attack(log, d, m):
    """Recover S (up to a common factor) from the logged messages of one site.

    The default local solver (100 accelerated steps) brings each message close to the minimiser of the
    site's masked least-squares problem, so every message satisfies the normal equations
    (S theta_j - S[:, j])_T = 0 on the support T of column j.  These equations are linear and homogeneous
    in the m(m+1)/2 entries of S; S is the right singular vector of the stacked system with the
    smallest singular value.  Returns (S normalised to unit mean diagonal, relative residual).
    """
    iu = np.triu_indices(m)
    pos = -np.ones((m, m), dtype=int)
    pos[iu] = np.arange(len(iu[0]))
    pos = np.maximum(pos, pos.T)
    rows = []
    for _, M, Th in log:
        M = M.numpy().astype(bool)
        Th = Th.numpy()
        for j in range(d):
            T = np.flatnonzero(M[:, j])
            for i in T:
                a = np.zeros(len(iu[0]))
                np.add.at(a, pos[i, T], Th[T, j])
                a[pos[i, j]] -= 1.0
                rows.append(a)
    A = np.array(rows)
    _, sv, Vt = np.linalg.svd(A, full_matrices=False)
    v = Vt[-1]
    S = np.zeros((m, m))
    S[iu] = v
    S = S + np.triu(S, 1).T
    S = S / np.mean(np.diag(S))
    return S, float(sv[-1] / sv[0]), int(np.sum(sv < 1e-8 * sv[0]))


def corr(S):
    s = np.sqrt(np.diag(S))
    return S / np.outer(s, s)


def active_log(client, d, m, masks):
    """Messages of `client` for masks chosen by a server that deviates from the protocol."""
    cfg = FedDBNConfig()
    g = torch.Generator().manual_seed(0)
    zero = torch.zeros(m, d, dtype=torch.float64)
    return [(zero, M, client.local_update(zero, M, cfg.local_steps, None, cfg.lr, 0.0, g, cfg.momentum))
            for M in masks]


def attack_job(name):
    X, Y, _, _, p = load(name)
    d = X.shape[1]
    m = d * (p + 1)
    log, S_true = log_site(X, Y, K=8, site=0, max_rounds=390)
    S_true = S_true / np.mean(np.diag(S_true))
    off = ~np.eye(m, dtype=bool)

    def err(S_hat):
        return dict(rel_err_S=float(np.linalg.norm(S_hat - S_true) / np.linalg.norm(S_true)),
                    rel_err_XX=float(np.linalg.norm(S_hat[:d, :d] - S_true[:d, :d])
                                     / np.linalg.norm(S_true[:d, :d])),
                    max_abs_err_corr=float(np.abs(corr(S_hat) - corr(S_true))[off].max()))

    rows = []
    base = dict(instance=name, d=d, p=p, m=m)
    # (1) passive, honest-but-curious server: the messages of an ordinary run.  Messages with the same
    #     mask satisfy (nearly) the same normal equations, so only the last one per mask is used.
    for R in (13, 390):
        last = {}
        for Ti, Mi, To in log[:R]:
            last[tuple(Mi.numpy().ravel())] = (Ti, Mi, To)
        S_hat, resid, null_dim = attack(list(last.values()), d, m)
        rows.append(dict(base, threat="passive", rounds_observed=R, distinct_masks=len(last), **err(S_hat)))
    # (2) active server sending random topological orders
    client = core.Client(*core.split_rows(X, Y, 8)[0])
    rng = np.random.default_rng(0)
    masks = []
    for _ in range(8):
        M = torch.ones(m, d, dtype=torch.float64)
        M[:d, :d] = core.order_mask(torch.as_tensor(rng.permutation(d)), d).to(torch.float64)
        masks.append(M)
    S_hat, _, _ = attack(active_log(client, d, m, masks), d, m)
    rows.append(dict(base, threat="active-random-orders", rounds_observed=8, distinct_masks=8, **err(S_hat)))
    # (3) active server sending crafted masks with one free entry per column: the local problem is
    #     one-dimensional and the message is S_ij / S_ii, read off directly
    masks = []
    for r in range(m):
        M = torch.zeros(m, d, dtype=torch.float64)
        for j in range(d):
            M[(j + r) % m, j] = 1.0
        masks.append(M)
    msgs = active_log(client, d, m, masks)
    ratio = np.zeros((m, d))
    for r, (_, _, Th) in enumerate(msgs):
        for j in range(d):
            ratio[(j + r) % m, j] = float(Th[(j + r) % m, j])
    true_ratio = S_true[:, :d] / np.diag(S_true)[:, None]
    rows.append(dict(base, threat="active-crafted-masks", rounds_observed=m, distinct_masks=m,
                     max_rel_err_ratio=float(np.max(np.abs(ratio / true_ratio - 1)[true_ratio != 0]))))
    for r in rows:
        print(r, flush=True)
    return rows


def orders_job(name):
    """The active server restricted to valid masks (random topological orders, all lags free), the
    defence recommended in the report: does the attack succeed with many more orders than 8?"""
    X, Y, _, _, p = load(name)
    d = X.shape[1]
    m = d * (p + 1)
    _, S_true = log_site(X, Y, K=8, site=0, max_rounds=1)
    S_true = S_true / np.mean(np.diag(S_true))
    client = core.Client(*core.split_rows(X, Y, 8)[0])
    rng = np.random.default_rng(0)
    masks = []
    for _ in range(400):
        M = torch.ones(m, d, dtype=torch.float64)
        M[:d, :d] = core.order_mask(torch.as_tensor(rng.permutation(d)), d).to(torch.float64)
        masks.append(M)
    msgs = active_log(client, d, m, masks)
    rows = []
    for R in (8, m, 4 * m, 400):
        S_hat, _, _ = attack(msgs[:R], d, m)
        rows.append(dict(instance=name, d=d, p=p, m=m, threat="active-random-orders", rounds_observed=R,
                         rel_err_S=float(np.linalg.norm(S_hat - S_true) / np.linalg.norm(S_true))))
    print(rows[-1], flush=True)
    return rows


# ----------------------------------------------------------------------------- differential privacy
def refit_bic(G, n, d, order, max_thresholds=60):
    """Least squares on a topological order from the Gram matrix G of Z = [X, lags], BIC threshold."""
    m = G.shape[0]
    rank = np.empty(d, dtype=int)
    rank[np.asarray(order)] = np.arange(d)
    Th = np.zeros((m, d))
    for j in range(d):
        S = np.r_[np.flatnonzero(rank < rank[j]), np.arange(d, m)]
        Th[S, j] = np.linalg.lstsq(G[np.ix_(S, S)], G[S, j], rcond=None)[0]
    vals = np.unique(np.abs(Th[Th != 0]))
    if len(vals) > max_thresholds:
        vals = np.unique(np.quantile(vals, np.linspace(0, 1, max_thresholds)))
    best_t, best_b = 0.0, np.inf
    for t in vals:
        b = 0.0
        k = 0
        for j in range(d):
            S = np.flatnonzero(np.abs(Th[:, j]) >= t)
            rss = G[j, j] - (G[S, j] @ np.linalg.lstsq(G[np.ix_(S, S)], G[S, j], rcond=None)[0]
                             if len(S) else 0.0)
            b += n * np.log(max(rss, 1e-12) / n) + np.log(n) * len(S)
            k += len(S)
        if b < best_b:
            best_t, best_b = t, b
    Th = np.where(np.abs(Th) >= best_t, Th, 0.0)
    return Th[:d], [Th[d + k * d: d + (k + 1) * d] for k in range((m - d) // d)]


def dp_job(args):
    import networkx as nx
    name, eps, r, rep = args
    X, Y, Wt, At, p = load(name)
    n, d = X.shape
    Z = np.concatenate([X, *Y], axis=1)
    Z = Z / Z.std(0)  # z-scored, as the CoDiet variables; in a deployment the scales would be public
    B = np.quantile(np.linalg.norm(Z, axis=1), 0.95)  # clipping radius (fixed a priori in practice)
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    Z = Z * np.minimum(1.0, B / nrm)
    G = Z.T @ Z
    m = G.shape[0]
    order = list(nx.topological_sort(nx.DiGraph(Wt)))
    W0, A0 = refit_bic(G, n, d, order)
    if np.isinf(eps):
        Gn = G
        sigma = 0.0
    else:
        delta = 1e-5
        sens = r * B ** 2  # Frobenius sensitivity of Z^T Z to one participant's r rows (add/remove)
        sigma = sens * np.sqrt(2 * np.log(1.25 / delta)) / eps
        rng = np.random.default_rng(1000 * rep + 7)
        E = rng.normal(0.0, sigma, (m, m))
        E = np.triu(E) + np.triu(E, 1).T
        Gn = G + E
        w, V = np.linalg.eigh(Gn)
        Gn = (V * np.maximum(w, 1e-3 * n)) @ V.T  # post-processing: project to positive definite
    W1, A1 = refit_bic(Gn, n, d, order)
    T0, T1 = ls_on_order(G, d, order), ls_on_order(Gn, d, order)
    split = lambda T: (T[:d], [T[d + k * d: d + (k + 1) * d] for k in range((m - d) // d)])
    return dict(rel_err_weights=float(np.linalg.norm(T1 - T0) / np.linalg.norm(T0)),
                shd_oracle=evaluate(Wt, At, *split(T1))["shd_best"],
                shd_oracle_nonprivate=evaluate(Wt, At, *split(T0))["shd_best"],
                min_eig_rel=float(np.linalg.eigvalsh(G).min() / np.linalg.norm(G)),
                **dict(instance=name, d=d, eps=eps, rows_per_participant=r, participants=n // r, rep=rep,
                sigma_rel=float(sigma / np.linalg.norm(G)),
                rel_err_G=float(np.linalg.norm(Gn - G) / np.linalg.norm(G)),
                shd_true=shd(Wt, At, W1, A1), shd_true_nonprivate=shd(Wt, At, W0, A0),
                shd_vs_nonprivate=shd(W0, A0, W1, A1), n_true_edges=int((Wt != 0).sum() + (At != 0).sum())))


def ls_on_order(G, d, order):
    """Least squares of each X_j on its predecessors and all lags, from the Gram matrix."""
    m = G.shape[0]
    rank = np.empty(d, dtype=int)
    rank[np.asarray(order)] = np.arange(d)
    Th = np.zeros((m, d))
    for j in range(d):
        S = np.r_[np.flatnonzero(rank < rank[j]), np.arange(d, m)]
        Th[S, j] = np.linalg.solve(G[np.ix_(S, S)], G[S, j])
    return Th


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["attack", "orders", "dp"], required=True)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if a.part in ("attack", "orders"):
        names = ([f"ER3-p1_d{d}_n1000_s{s}" for d in (10, 20) for s in range(3)]
                 + [f"ER2-p2_d10_n1000_s{s}" for s in range(3)] + [f"SF3-p1_d25_n1000_s{s}" for s in range(2)])
        tasks = names
        fn = attack_job if a.part == "attack" else orders_job
    else:
        names = [f"ER3-p1_d{d}_n1000_s{s}" for d in (10, 20) for s in range(5)]
        tasks = [(nm, eps, r, rep) for nm in names for eps in (1.0, 4.0, 16.0, 64.0, 256.0, np.inf)
                 for r in (1, 8) for rep in range(3 if np.isfinite(eps) else 1)]
        fn = dp_job
    rows = []
    with Pool(a.jobs) as pool:
        for r in pool.imap_unordered(fn, tasks):
            rows.extend(r if isinstance(r, list) else [r])
    OUT.mkdir(exist_ok=True)
    out = OUT / f"privacy_{a.part}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)
