"""Vectorised re-implementation of ExDBN's evaluation (dagsolver_utils.calculate_shd et al.).

ExDBN's conventions are kept so that numbers are comparable with the ExDBN paper:
  * SHD is computed on unordered pairs {i, j}, i > j, of each matrix; a reversed pair costs 0.5,
    any other mismatch costs 1.  For the lag matrices A_k the same pairwise rule is applied
    (so self-lag entries A_k[i, i] are not counted in SHD).
  * F1 is computed entrywise on the stacked [W; A_1; ...; A_p] support (standard F1).
  * "best" = the single threshold on |weights| minimising SHD (oracle threshold, as in ExDBN).
The ExDBN implementation is pure Python and O(d^2) per threshold; this one is NumPy.
"""
import numpy as np


def pair_shd(T: np.ndarray, E: np.ndarray) -> float:
    T = T != 0
    E = E != 0
    low = np.tril(np.ones(T.shape, dtype=bool), -1)
    diff = (E != T) | (E.T != T.T)
    rev = diff & (E == T.T) & (E.T == T)
    return float((0.5 * rev + 1.0 * (diff & ~rev))[low].sum())


def shd(W_true, A_true, W_est, A_est) -> float:
    return pair_shd(W_true, W_est) + sum(pair_shd(a, b) for a, b in zip(A_true, A_est))


def f1(W_true, A_true, W_est, A_est) -> float:
    T = np.concatenate([W_true, *A_true]) != 0
    E = np.concatenate([W_est, *A_est]) != 0
    tp = (T & E).sum()
    fp = (~T & E).sum()
    fn = (T & ~E).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def evaluate(W_true, A_true, W_est, A_est, fixed=(0.1,), max_thresholds=400):
    vals = np.abs(np.concatenate([W_est.ravel(), *[a.ravel() for a in A_est]]))
    vals = np.unique(vals[vals > 0])
    if len(vals) > max_thresholds:  # approximate oracle threshold on a quantile grid
        vals = np.quantile(vals, np.linspace(0, 1, max_thresholds))
    if len(vals) == 0:
        vals = np.array([0.0])
    best_t, best_s = vals.max(), np.inf
    for t in vals:
        s = shd(W_true, A_true, np.where(np.abs(W_est) >= t, W_est, 0),
                [np.where(np.abs(a) >= t, a, 0) for a in A_est])
        if s < best_s:
            best_t, best_s = t, s
    out = {"threshold_best": float(best_t)}
    for name, t in [("best", best_t)] + [(f"t{t}", t) for t in fixed]:
        We = np.where(np.abs(W_est) >= t, W_est, 0)
        Ae = [np.where(np.abs(a) >= t, a, 0) for a in A_est]
        out[f"shd_{name}"] = shd(W_true, A_true, We, Ae)
        out[f"f1_{name}"] = f1(W_true, A_true, We, Ae)
    out["n_true_edges"] = int((W_true != 0).sum() + sum((a != 0).sum() for a in A_true))
    return out


def _acyclic_from(W_est, vals):
    """Candidate thresholds restricted to those whose intra-slice support is acyclic (refitting a cyclic
    support by column-wise least squares is not a likelihood for a DBN)."""
    import networkx as nx
    ok = [t for t in vals if nx.is_directed_acyclic_graph(nx.DiGraph(np.abs(W_est) >= t))]
    return np.array(ok if ok else vals[-1:])


def bic_threshold(X, Y, W_est, A_est, max_thresholds=60):
    """Threshold on |weights| chosen without the ground truth, by the BIC of a least-squares refit.

    For each candidate threshold t, the support {|theta| >= t} is refitted column by column by least
    squares, and BIC(t) = sum_j n log(RSS_j / n) + log(n) * (number of edges).  Only the pooled Gram
    matrix of Z = [X, Y_1, ..., Y_p] is needed, so the choice can be federated in one round of secure
    aggregation.  Returns the chosen threshold.
    """
    Z = np.concatenate([X, *Y], axis=1)
    n, d = X.shape
    G = Z.T @ Z
    Cx = Z.T @ X
    xx = (X ** 2).sum(0)
    Th = np.concatenate([W_est, *A_est], axis=0)
    vals = np.unique(np.abs(Th[Th != 0]))
    if len(vals) == 0:
        return 0.0
    if len(vals) > max_thresholds:
        vals = np.unique(np.quantile(vals, np.linspace(0, 1, max_thresholds)))
    vals = _acyclic_from(W_est, vals)
    best_t, best_b = vals[0], np.inf
    for t in vals:
        b = 0.0
        k = 0
        for j in range(d):
            S = np.flatnonzero(np.abs(Th[:, j]) >= t)
            if len(S):
                coef = np.linalg.lstsq(G[np.ix_(S, S)], Cx[S, j], rcond=None)[0]
                rss = xx[j] - Cx[S, j] @ coef
            else:
                rss = xx[j]
            b += n * np.log(max(rss, 1e-12) / n)
            k += len(S)
        b += np.log(n) * k
        if b < best_b:
            best_t, best_b = t, b
    return float(best_t)


def cv_threshold(X, Y, W_est, A_est, folds=5, max_thresholds=60, seed=0):
    """Threshold on |weights| chosen without the ground truth, by the cross-validated error of a
    least-squares refit on the support (random folds of rows; each row carries its own lags).
    Each fold needs only fold-wise Gram matrices, so this too can be federated."""
    Z = np.concatenate([X, *Y], axis=1)
    n, d = X.shape
    Th = np.concatenate([W_est, *A_est], axis=0)
    vals = np.unique(np.abs(Th[Th != 0]))
    if len(vals) == 0:
        return 0.0
    if len(vals) > max_thresholds:
        vals = np.unique(np.quantile(vals, np.linspace(0, 1, max_thresholds)))
    vals = _acyclic_from(W_est, vals)
    idx = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(idx, folds)
    stats = []
    for te in parts:
        tr = np.setdiff1d(idx, te)
        stats.append((Z[tr].T @ Z[tr], Z[tr].T @ X[tr], Z[te], X[te]))
    best_t, best_e = vals[0], np.inf
    for t in vals:
        e = 0.0
        for G, C, Zte, Xte in stats:
            for j in range(d):
                S = np.flatnonzero(np.abs(Th[:, j]) >= t)
                pred = Zte[:, S] @ np.linalg.lstsq(G[np.ix_(S, S)], C[S, j], rcond=None)[0] if len(S) else 0.0
                e += float(((Xte[:, j] - pred) ** 2).sum())
        if e < best_e:
            best_t, best_e = t, e
    return float(best_t)


def evaluate_all(W_true, A_true, W_est, A_est, X, Y):
    """SHD/F1 at the oracle threshold, at 0.1, at the BIC and CV thresholds, and at the own support."""
    out = evaluate(W_true, A_true, W_est, A_est)
    t = bic_threshold(X, Y, W_est, A_est)
    We = np.where(np.abs(W_est) >= t, W_est, 0)
    Ae = [np.where(np.abs(a) >= t, a, 0) for a in A_est]
    out["threshold_bic"] = t
    out["shd_bic"] = shd(W_true, A_true, We, Ae)
    out["f1_bic"] = f1(W_true, A_true, We, Ae)
    t = cv_threshold(X, Y, W_est, A_est)
    We = np.where(np.abs(W_est) >= t, W_est, 0)
    Ae = [np.where(np.abs(a) >= t, a, 0) for a in A_est]
    out["threshold_cv"] = t
    out["shd_cv"] = shd(W_true, A_true, We, Ae)
    out["f1_cv"] = f1(W_true, A_true, We, Ae)
    out["shd_own"] = shd(W_true, A_true, W_est, A_est)
    out["f1_own"] = f1(W_true, A_true, W_est, A_est)
    return out
