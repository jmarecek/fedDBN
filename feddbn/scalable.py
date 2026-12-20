"""fedDBN for thousands to tens of thousands of variables.

Three pieces that the reference implementation (core.py, data.py, metrics.py) does not need at
d <= 10^3 but that dominate beyond it:

* ``simulate_dbn_sparse``: a DBN generator that never forms a dense d x d matrix.  The
  intra-slice DAG and the lag matrices are sparse; each time step is a sparse triangular solve,
  and several independent series (e.g. one per participant) are simulated side by side.
* ``fit_feddbn_lean``: the same algorithm as ``core.fit_feddbn`` (FedAvg of masked, Jacobi-
  preconditioned Nesterov steps, data-free projection onto a topological order on the server,
  best epoch by the clients' reported losses), for any torch device and dtype, with in-place
  updates (six m x d buffers in all) and, per client, the cheaper of the two gradient forms:
  the Gram form S V - b (2 m^2 d flops per step) or the raw-data form Z^T (Z V - X) / n_k
  (4 n_k m d flops).  Participation, staleness and failures are not supported here.
* ``fit_feddbn_fast``: the same iterations again, for clients with fewer rows than regressors
  (n_k < m), computed in each client's sample space: a local iterate is base + mask o (P o Z^T C)
  with C of size n_k x d, and a step costs 2 n_k^2 d flops (plus a within-block correction) with
  n_k x n_k kernels instead of 4 n_k m d.  After a projection the model is kept in the order's
  positions, where W is strictly upper triangular, which halves the W part of the two products
  per round (Z base, Z^T C).  Matches ``fit_feddbn_lean`` to 1e-15 in float64.
* ``evaluate_sparse``: the SHD and F1 of ``metrics.evaluate`` (ExDBN's conventions, oracle
  threshold on a quantile grid) from histograms, with the true graph given as edge lists.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from .core import FedDBNConfig, order_mask, projection_order


# ----------------------------------------------------------------------------------- generator
def _er_dag(d, degree, rng):
    """ER DAG: every pair (u, v) with u before v in a random order is an edge w.p. degree/(d-1)."""
    p = min(1.0, degree / max(d - 1, 1))
    perm = rng.permutation(d)
    counts = rng.binomial(np.arange(d), p)
    rows, cols = [], []
    for b in np.nonzero(counts)[0]:
        parents = rng.choice(b, size=counts[b], replace=False)
        rows.append(perm[parents])
        cols.append(np.full(counts[b], perm[b]))
    if not rows:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(rows), np.concatenate(cols)


def _sf_dag(d, degree, rng, hubs="out"):
    """Barabasi-Albert DAG (igraph; m = degree/2 edges per new node).

    hubs="out": the early, highly connected nodes are causes (edges old -> new);
    hubs="in": they are effects with many parents (edges new -> old, as in psiDAG's generator).
    """
    import random
    import igraph as ig
    random.seed(int(rng.integers(2**31)))   # igraph draws from Python's random module
    m = max(1, int(round(degree / 2)))
    el = np.array(ig.Graph.Barabasi(n=d, m=m, directed=True).get_edgelist())   # new -> old
    src, dst = el[:, 0], el[:, 1]
    if hubs == "out":
        src, dst = dst, src
    perm = rng.permutation(d)
    return perm[src], perm[dst]


def _signed(rng, size, lo, hi):
    return rng.uniform(lo, hi, size) * rng.choice([-1.0, 1.0], size)


@dataclass
class SparseDBN:
    X: np.ndarray                  # n x d
    Y: List[np.ndarray]            # p arrays, n x d (Y[k] = lag k+1)
    W_edges: tuple                 # (rows, cols, weights) of the intra-slice DAG
    A_edges: List[tuple]           # per lag
    d: int
    p: int
    rho: float                     # spectral radius of the reduced-form VAR (after rescaling)
    varsort: float                 # fraction of intra-slice edges i->j with Var(x_j) > Var(x_i), raw scale
    standardised: bool
    info: dict = field(default_factory=dict)


def simulate_dbn_sparse(d, n, p=1, graph="ER", intra_degree=2.0, w_intra=(0.5, 1.0),
                        lag_degree=1.0, w_inter=(0.2, 0.4), decay=1.1, rho_max=0.9,
                        n_series=64, burn_in=200, standardise=True, dtype=np.float32, seed=0):
    """Linear Gaussian DBN x_t = x_t W + sum_k x_{t-k} A_k + z_t, z_t ~ N(0, I).

    graph: "ER", "SF-out" or "SF-in"; intra_degree: expected number of intra-slice edges per node
    times two (as in psiDAG's generator, ER2 = d edges); lag_degree: lag edges per node and lag
    (d * lag_degree edges per lag, self-lags allowed); weights uniform in +-[lo, hi]; A is
    rescaled if the VAR's spectral radius exceeds rho_max.  n rows are taken from n_series
    independent series of equal length (after burn_in steps each), concatenated series by
    series, so that a contiguous split gives each site whole series.  standardise=True z-scores
    every variable (the lags with the same mean and scale), so that the marginal variances carry
    no information about the causal order.
    """
    rng = np.random.default_rng(seed)
    if graph == "ER":
        wr, wc = _er_dag(d, intra_degree, rng)
    elif graph.startswith("SF"):
        wr, wc = _sf_dag(d, intra_degree, rng, hubs=graph.split("-")[1] if "-" in graph else "in")
    else:
        raise ValueError(graph)
    ww = _signed(rng, len(wr), *w_intra)
    W = sp.csr_matrix((ww, (wr, wc)), shape=(d, d))
    A_edges = []
    for k in range(p):
        ne = int(round(lag_degree * d))
        flat = rng.choice(d * d, size=ne, replace=False)
        ar, ac = np.divmod(flat, d)
        aw = _signed(rng, ne, *w_inter) / decay ** k
        A_edges.append([ar, ac, aw])

    # x (I - W) = u  <=>  (I - W)^T x^T = u^T ; I - W is triangular up to a permutation (no fill-in)
    ImWT = (sp.identity(d, format="csc") - W.T.tocsc()).tocsc()
    lu = spla.splu(ImWT, permc_spec="NATURAL" if d < 3 else "COLAMD")

    def As(scale=1.0):
        return [sp.csr_matrix((aw * scale, (ar, ac)), shape=(d, d)) for ar, ac, aw in A_edges]

    def comp_matvec(v, Am):
        v = np.asarray(v).ravel()
        y = sum(Am[k].T @ v[k * d:(k + 1) * d] for k in range(p))  # row vector (sum_k v_k A_k)
        out = np.empty_like(v)
        out[:d] = lu.solve(np.real_if_close(y)) if np.isrealobj(y) else (
            lu.solve(y.real) + 1j * lu.solve(y.imag))
        out[d:] = v[:-d]
        return out

    def radius(Am):
        op = spla.LinearOperator((p * d, p * d), matvec=lambda v: comp_matvec(v, Am), dtype=float)
        try:
            vals = spla.eigs(op, k=1, which="LM", tol=1e-4, maxiter=5000,
                             return_eigenvectors=False)
            return float(np.abs(vals).max())
        except spla.ArpackNoConvergence as e:
            return float(np.abs(e.eigenvalues).max()) if len(e.eigenvalues) else np.nan

    rho = radius(As())
    rho_raw = rho
    if rho > rho_max:
        for e in A_edges:
            e[2] = e[2] * rho_max / rho
        rho = radius(As())
    Am = As()

    R = n_series
    L = int(math.ceil(n / R)) + p          # rows per series incl. the p initial lags
    T = burn_in + L
    hist = [np.zeros((R, d)) for _ in range(p)]   # x_{t-1}, ..., x_{t-p}
    # series r, time t at keep[r, t]; float32 storage only for very large instances (host memory)
    keep = np.empty((R, L, d), dtype=np.float64 if R * L * d <= 2.5e8 else np.float32)
    for t in range(T):
        U = rng.standard_normal((R, d))
        for k in range(p):
            U += (Am[k].T @ hist[k].T).T
        Xt = lu.solve(U.T).T if R > 1 else lu.solve(U.ravel())[None]
        hist = [Xt] + hist[:-1]
        if t >= burn_in:
            keep[:, t - burn_in] = Xt
    series = keep                                  # R x L x d
    var = series.reshape(-1, d).var(0, dtype=np.float64)
    varsort = float(np.mean(var[wc] > var[wr])) if len(wr) else np.nan
    if standardise:
        mu = series.reshape(-1, d).mean(0, dtype=np.float64)
        sd = np.sqrt(var).clip(1e-12)
        series -= mu.astype(series.dtype)
        series /= sd.astype(series.dtype)
    X = series[:, p:, :].reshape(-1, d)[:n].astype(dtype)
    Y = [series[:, p - k - 1: L - k - 1, :].reshape(-1, d)[:n].astype(dtype) for k in range(p)]
    return SparseDBN(X=X, Y=Y, W_edges=(wr, wc, ww), A_edges=[tuple(e) for e in A_edges], d=d,
                     p=p, rho=rho, varsort=varsort, standardised=standardise,
                     info=dict(rho_before_rescaling=rho_raw, n_series=R, burn_in=burn_in,
                               n_intra=len(wr), n_lag=[len(e[0]) for e in A_edges]))


def dense_truth(g: SparseDBN):
    """Dense W_true, A_true (for the reference metrics at small d)."""
    W = np.zeros((g.d, g.d))
    W[g.W_edges[0], g.W_edges[1]] = g.W_edges[2]
    A = []
    for ar, ac, aw in g.A_edges:
        a = np.zeros((g.d, g.d))
        a[ar, ac] = aw
        A.append(a)
    return W, A


# ------------------------------------------------------------------------------- lean fedDBN
def _sum(t):
    """Sum as a Python float, accumulated in float64 where the device has it (not on MPS)."""
    return float(t.sum()) if t.device.type == "mps" else float(t.double().sum())


MAX_KERNEL_FLOPS = 4e11   # split matrix products so that no GPU kernel runs for much over 0.1 s:
                          # macOS aborts long command buffers on a GPU that also drives the display


def _mm(A, B, out):
    """out = A @ B in row blocks of at most MAX_KERNEL_FLOPS each."""
    rows = A.shape[0]
    fl = 2.0 * rows * A.shape[1] * B.shape[1]
    if A.device.type == "cpu" or fl <= MAX_KERNEL_FLOPS:
        return torch.mm(A, B, out=out)
    rc = max(16, int(rows * MAX_KERNEL_FLOPS / fl))
    for i in range(0, rows, rc):
        torch.mm(A[i:i + rc], B, out=out[i:i + rc])
    return out


def _sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


class LeanClient:
    """A data holder on `device`.  mode: "gram", "raw" or "auto" (the cheaper per local step)."""

    def __init__(self, X, Y, device="cpu", dtype=torch.float64, mode="auto", precondition=True,
                 keep_data=True):
        Z = torch.cat([torch.as_tensor(np.asarray(X)), *[torch.as_tensor(np.asarray(y)) for y in Y]],
                      dim=1)
        self.d = X.shape[1]
        self.n, self.m = Z.shape
        reference = str(device) == "cpu" and dtype == torch.float64
        # preconditioner and smoothness: in float64 on the CPU exactly as in core.Client when
        # device = cpu and dtype = float64; otherwise on the device (L only sets the step size and
        # carries a 5% margin)
        Zc = Z.to(torch.float64) if reference else Z.to(device=device, dtype=dtype)
        h = (Zc ** 2).mean(0).clamp_min(1e-12)
        P = (1.0 / h) if precondition else torch.ones(self.m, dtype=Zc.dtype, device=Zc.device)
        s = P.sqrt()
        g = torch.Generator().manual_seed(12345)
        v = torch.randn(self.m, generator=g, dtype=torch.float64).to(dtype=Zc.dtype, device=Zc.device)
        v /= v.norm()
        lam = 0.0
        for _ in range(100):
            w_ = s * (Zc.T @ (Zc @ (s * v))) / self.n
            lam = float(w_.norm())
            v = w_ / lam
        self.L = 1.05 * lam
        self.device, self.dtype = device, dtype
        self.P = P.to(device=device, dtype=dtype)
        self.gram = mode == "gram" or (mode == "auto" and self.m < 2 * self.n)
        Zd = Zc if not reference else Z.to(device=device, dtype=dtype)
        del Zc, Z
        if self.gram:
            self.S = torch.empty(self.m, self.m, device=device, dtype=dtype)
            _mm(Zd.T, Zd, self.S)
            self.S.div_(self.n)
            self.b = (Zd.T @ Zd[:, :self.d]) / self.n
            self.xx = _sum(Zd[:, :self.d] ** 2) / self.n
            self.Z = Zd if keep_data else None
        else:
            self.Z = Zd
        self.X = self.Z[:, :self.d] if self.Z is not None else None
        self.ZT = self.Z.T if self.Z is not None else None

    def flops_per_step(self):
        return 2 * self.m * self.m * self.d if self.gram else 4 * self.n * self.m * self.d

    def loss(self, Theta):
        if self.Z is not None and not (self.gram and self.n > self.m):
            R = torch.empty(self.n, Theta.shape[1], device=Theta.device, dtype=Theta.dtype)
            _mm(self.Z, Theta, R)
            R.sub_(self.X)
            return 0.5 * _sum(R ** 2) / self.n
        ST = torch.empty_like(Theta)
        _mm(self.S, Theta, ST)
        return 0.5 * (_sum(Theta * ST) - 2 * _sum(Theta * self.b) + self.xx)


def fit_feddbn_lean(clients: Sequence[LeanClient], d: int, p: int, cfg: FedDBNConfig,
                    time_limit: Optional[float] = None, verbose: bool = False, callback=None):
    """Same iterations as core.fit_feddbn (participation = 1, no staleness).

    callback(epoch, Theta, history_entry): called after every epoch, outside the timed part (e.g.
    to record the accuracy over time); its return value (a dict) is merged into the history entry.
    Returns a dict with W, A (torch tensors on the device), the order, the losses, the number of
    rounds, the floats communicated, the parallel time (slowest client per round + server) and
    the sequential time (all clients one after another, as on one machine).
    """
    assert cfg.participation == 1.0 and cfg.max_staleness == 0 and cfg.batch_size is None
    dev, dt = clients[0].device, clients[0].dtype
    m = d + p * d
    N = sum(c.n for c in clients)
    w = [c.n / N for c in clients]
    kw = dict(device=dev, dtype=dt)
    Theta = torch.zeros(m, d, **kw)
    acc = torch.empty(m, d, **kw)
    best = torch.empty(m, d, **kw)
    bufA = torch.empty(m, d, **kw)
    bufB = torch.empty(m, d, **kw)
    G = torch.empty(m, d, **kw)
    nmax = max(c.n for c in clients if not c.gram) if any(not c.gram for c in clients) else 0
    Rbuf = torch.empty(nmax, d, **kw) if nmax else None
    mask0 = ~torch.eye(d, dtype=torch.bool, device=dev)
    steps = [((cfg.lr / c.L) * c.P)[:, None] for c in clients]

    def local(k, base, maskW):
        c = clients[k]
        A_, B_ = bufA, bufB
        A_.copy_(base)
        B_.copy_(base)
        st = steps[k]
        for _ in range(cfg.local_steps):
            if cfg.momentum > 0:
                B_.mul_(-cfg.momentum).add_(A_, alpha=1.0 + cfg.momentum)    # V
            else:
                B_.copy_(A_)
            if c.gram:
                _mm(c.S, B_, G)
                G.sub_(c.b)
            else:
                R = Rbuf[:c.n]
                _mm(c.Z, B_, R)
                R.sub_(c.X)
                _mm(c.ZT, R, G)
                G.div_(c.n)
            B_.addcmul_(st, G, value=-1.0)
            if cfg.l1 > 0:
                thr = st * cfg.l1
                B_.copy_(torch.sign(B_) * torch.clamp(B_.abs() - thr, min=0.0))
            B_[:d].mul_(maskW)
            A_, B_ = B_, A_
        return A_

    t_seq = t_par = 0.0
    rounds = 0
    t_start = time.perf_counter()

    def fed_round(Theta, maskW):
        nonlocal t_seq, t_par, rounds, acc
        acc.zero_()
        slowest = 0.0
        for k in range(len(clients)):
            _sync(dev)
            t0 = time.perf_counter()
            Th_k = local(k, Theta, maskW)
            acc.add_(Th_k, alpha=w[k])
            _sync(dev)
            dt_ = time.perf_counter() - t0
            t_seq += dt_
            slowest = max(slowest, dt_)
        t_par += slowest
        rounds += 1
        acc[:d].mul_(maskW)
        Theta, acc = acc, Theta
        return Theta

    best_loss, best_order = np.inf, None
    losses, history = [], []
    stopped = False
    for epoch in range(cfg.epochs):
        for _ in range(cfg.rounds_unconstrained):
            Theta = fed_round(Theta, mask0)
        t0 = time.perf_counter()
        Wcpu = Theta[:d].cpu().double()
        order = projection_order(Wcpu)
        del Wcpu
        maskW = order_mask(order, d).to(device=dev)
        Theta[:d].mul_(maskW)
        _sync(dev)
        dt_ = time.perf_counter() - t0
        t_seq += dt_
        t_par += dt_
        for _ in range(cfg.rounds_constrained):
            Theta = fed_round(Theta, maskW)
        loss = sum(wk * c.loss(Theta) for wk, c in zip(w, clients))
        losses.append(loss)
        el = time.perf_counter() - t_start
        history.append(dict(epoch=epoch, loss=loss, rounds=rounds, time_parallel=t_par,
                            time_sequential=t_seq, wall=el))
        if verbose:
            print(f"  epoch {epoch}: loss {loss:.5f} rounds {rounds} wall {el:.1f}s "
                  f"par {t_par:.1f}s", flush=True)
        if callback is not None:
            tc = time.perf_counter()
            history[-1].update(callback(epoch, Theta, history[-1]) or {})
            t_start += time.perf_counter() - tc      # the callback is not part of the run time
        if loss < best_loss:
            best_loss, best_order = loss, order.clone()
            best.copy_(Theta)
        if time_limit is not None and el > time_limit and epoch < cfg.epochs - 1:
            stopped = True
            break
    floats = 2 * len(clients) * rounds * m * d
    return dict(Theta=best, W=best[:d], A=[best[d + k * d: d + (k + 1) * d] for k in range(p)],
                order=best_order.numpy(), losses=losses, history=history, rounds=rounds,
                floats=floats, time_parallel=t_par, time_sequential=t_seq,
                epochs_done=len(losses), stopped_early=stopped)


def _addmm_into(out, inp, A, B, alpha=1.0):
    """out = inp + alpha A @ B (inp may be out), in row blocks of at most MAX_KERNEL_FLOPS."""
    rows = A.shape[0]
    fl = 2.0 * rows * A.shape[1] * B.shape[1]
    rc = rows if (A.device.type == "cpu" or fl <= MAX_KERNEL_FLOPS) else max(16, int(rows * MAX_KERNEL_FLOPS / fl))
    for i in range(0, rows, rc):
        if inp is out:
            out[i:i + rc].addmm_(A[i:i + rc], B, alpha=alpha)
        else:
            torch.addmm(inp[i:i + rc], A[i:i + rc], B, alpha=alpha, out=out[i:i + rc])
    return out


def _bmm_into(out, A, B, inp=None):
    """out = [inp +] A @ B for batches (inp may be out), split along the batch so that no kernel
    exceeds MAX_KERNEL_FLOPS."""
    nb = A.shape[0]
    fl = 2.0 * nb * A.shape[1] * A.shape[2] * B.shape[2]
    st = nb if (A.device.type == "cpu" or fl <= MAX_KERNEL_FLOPS) else max(1, int(nb * MAX_KERNEL_FLOPS / fl))
    cpu = A.device.type == "cpu"
    for i in range(0, nb, st):
        j = i + st
        if inp is None:
            torch.bmm(A[i:j], B[i:j], out=out[i:j])
        elif cpu:                     # (b)addbmm on the CPU loops over the batch matrix by matrix
            if inp is out:
                out[i:j].add_(torch.bmm(A[i:j], B[i:j]))
            else:
                torch.bmm(A[i:j], B[i:j], out=out[i:j])
                out[i:j].add_(inp[i:j])
        elif inp is out:
            out[i:j].baddbmm_(A[i:j], B[i:j])
        else:
            torch.baddbmm(inp[i:j], A[i:j], B[i:j], out=out[i:j])
    return out


def default_block(n, d):
    """Block length (positions of the order) for the sample-space steps: the within-block
    correction costs 4 n b d flops per step against 2 n^2 d for the block kernels, which take
    d n^2 / b numbers."""
    b = max(64, 64 * int(round(n / 8 / 64)))    # multiples of 64: other lengths run up to 1.5x
    return int(min(d, b))                         # slower on the M2 GPU (n = 2500: b = 320)


def _addmm_scaledT(out, Z, P, C, alpha=1.0, chunk_bytes=2.5e8):
    """out += alpha diag(P) Z^T C without forming Z diag(P): the columns of Z are scaled a chunk
    at a time (n x chunk temporaries)."""
    n, mz = Z.shape
    ch = max(64, int(chunk_bytes / max(1, n * Z.element_size())))
    for r0 in range(0, mz, ch):
        r1 = min(mz, r0 + ch)
        T = Z[:, r0:r1] * P[r0:r1]
        o = out[r0:r1]
        _addmm_into(o, o, T.T, C, alpha=alpha)
        del T


def _release(dev):
    """Return the caching allocator's free blocks to the system (MPS only).  Between phases the
    block sizes change, and without this the pool grows to about twice the live memory."""
    if torch.device(dev).type == "mps":
        torch.mps.empty_cache()


def _addmm_scaled_inner(out, A, P, B, chunk_bytes=2.5e8):
    """out += A diag(P) B, the inner dimension a chunk at a time (no copy of A diag(P))."""
    n, k = A.shape
    ch = max(64, int(chunk_bytes / max(1, n * A.element_size())))
    for c0 in range(0, k, ch):
        c1 = min(k, c0 + ch)
        T = A[:, c0:c1] * P[c0:c1]
        _addmm_into(out, out, T, B[c0:c1])
        del T


class _KernelState:
    """Per-client quantities of the sample-space steps (built on first use, on the device)."""

    def __init__(self, c, d):
        self.n = c.n
        self.X = c.Z[:, :d]
        self.Y = c.Z[:, d:]
        self.P = c.P
        self.PX = c.P[:d]
        self.PY = c.P[d:]
        # K = Y diag(P_Y) Y^T (+ X diag(P_X) X^T), built from n x chunk temporaries
        self.Klag = torch.zeros(c.n, c.n, device=c.Z.device, dtype=c.Z.dtype)
        _addmm_scaled_inner(self.Klag, self.Y, self.PY, self.Y.T)
        self.Kfull = self.Klag.clone()
        _addmm_scaled_inner(self.Kfull, self.X, self.PX, self.X.T)
        self.order_key, self.cache = None, None

    def order_data(self, info, keep):
        """Block data of the current order: X and X diag(P) in position order (padded),
        X in blocks, the within-block masks and the cumulative block kernels."""
        if self.cache is not None and self.order_key == info["key"]:
            return self.cache
        n, d, Bn, b, Dp = self.n, self.X.shape[1], info["B"], info["b"], info["Dp"]
        kw = dict(device=self.X.device, dtype=self.X.dtype)
        Xpi = torch.zeros(n, Dp, **kw)
        Xpi[:, :d] = torch.index_select(self.X, 1, info["perm"])   # (out= a strided view is wrong on MPS)
        Pb = torch.zeros(Dp, **kw)
        Pb[:d] = self.PX[info["perm"]]
        XPpi = Xpi * Pb                                            # X diag(P_X), position order
        Xb = Xpi.view(n, Bn, b).permute(1, 0, 2).contiguous()      # (B, n, b)
        XbT = Xb.transpose(1, 2).contiguous()                      # (B, b, n)
        M = info["tri"][None].to(self.X.dtype) * Pb.view(Bn, b)[:, :, None]   # (B, b, b)
        Kc = torch.empty(Bn, n, n, **kw)                           # Kc_J = Klag + sum_{I<J} K_I
        Kc[0].copy_(self.Klag)
        if Bn > 1:
            XPb = XPpi.view(n, Bn, b).permute(1, 0, 2)[:-1].contiguous()
            _bmm_into(Kc[1:], XPb, XbT[:-1])
            del XPb
            Kc.cumsum_(0)
        data = dict(Xpi=Xpi, XPpiT=XPpi.T, Xb=Xb, XbT=XbT, M=M, Kc=Kc)
        if keep:
            self.order_key, self.cache = info["key"], data
        else:
            self.order_key, self.cache = None, None
        return data


@dataclass
class Comm:
    """How the sites and the server encode their messages in fit_feddbn_fast.

    Messages are model changes (deltas): the sites hold the last global model, so a round sends each
    site's change up and the aggregated change down; after a projection the server sends the order
    (d integers) and every site applies the order's mask itself.
    up:       'dense' or 'topk' (the k_up * d entries of largest magnitude, chosen by a threshold
              estimated from a random sample of 2^20 entries; indices are sent with the values)
    down:     'dense', 'sparse' (the aggregate of the sites' sparse deltas, with indices) or 'topk'
              (its k_down * d largest entries)
    bits:     32, 16 (half precision) or 8 (per-column scale, rounding to 255 levels)
    ef:       error feedback: what a message leaves out (sparsification and rounding) is added to
              the next message of the same sender (sites and server each keep one residual)
    support:  None, or s: at the projection the server fixes a common support of the s * d largest
              entries of the masked global model and sends it once; later rounds exchange only the
              values on it, without indices (compatible with secure aggregation)
    tri:      count dense messages after a projection by the order's free entries only
              (d(d-1)/2 + p d^2 instead of m d)
    """
    up: str = "dense"
    k_up: float = 16.0
    down: str = "dense"
    k_down: Optional[float] = None
    bits: int = 32
    ef: bool = False
    support: Optional[float] = None
    tri: bool = True
    idx_bytes: int = 4


def _abs_threshold(parts, k, gen, nsample=1 << 20):
    """A threshold tau with about k entries of |parts| >= tau (exact if all entries fit the sample)."""
    N = sum(p.numel() for p in parts)
    if k >= N:
        return 0.0
    if N <= nsample:
        a = torch.cat([p.reshape(-1).abs().float().cpu() for p in parts])
        kk = int(k)
    else:
        al = []
        for p in parts:
            cnt = max(1, int(round(nsample * p.numel() / N)))
            idx = torch.randint(0, p.numel(), (cnt,), generator=gen).to(p.device)
            al.append(p.reshape(-1)[idx].abs().float().cpu())
        a = torch.cat(al)
        kk = max(1, int(round(a.numel() * k / N)))
    return float(torch.topk(a, kk, sorted=False).values.min())


def _rows_chunks(p, max_elems=1 << 26):
    ch = max(1, max_elems // max(1, p.shape[-1]))
    for r0 in range(0, p.shape[0], ch):
        yield p[r0:r0 + ch]


def _sparsify_(parts, tau):
    """Zero the entries below tau in magnitude; return the number kept (non-zero)."""
    nnz = 0
    for p in parts:
        for q in _rows_chunks(p):
            msk = (q.abs() >= tau) if tau > 0 else (q != 0)
            if tau > 0:
                msk &= q != 0
            nnz += int(msk.sum())
            q.mul_(msk)
    return nnz


def _count_nonzero(parts):
    return sum(int((q != 0).sum()) for p in parts for q in _rows_chunks(p))


def _quantize_(parts, bits):
    """Round in place to the given precision; return the bytes of side information (scales)."""
    if bits >= 32:
        return 0
    if bits == 16:
        for p in parts:
            for q in _rows_chunks(p):
                q.copy_(q.to(torch.float16))
        return 0
    if bits != 8:
        raise ValueError(bits)
    sc = None
    for p in parts:                                     # one scale per column (target variable)
        cm = p.abs().amax(0)
        sc = cm if sc is None else torch.maximum(sc, cm)
    sc = sc / 127.0
    sc[sc == 0] = 1.0
    for p in parts:
        for q in _rows_chunks(p):
            q.div_(sc).round_().mul_(sc)
    return 4 * sc.numel()


def _message_bytes(nnz, n_entries, vbytes, indexed, idx_bytes=4):
    """Bytes of a message with nnz values among n_entries: dense values, values with indices, or
    values with a bitmap of the support (whichever is smaller)."""
    if not indexed:
        return nnz * vbytes
    return min(nnz * (idx_bytes + vbytes), n_entries / 8 + nnz * vbytes)


def comm_time(log, latency, bandwidth):
    """Modelled communication time [s] of a run's message log for a network with one-way latency
    [s] and bandwidth [bytes/s]: per round, the slowest upload and the broadcast, each with its
    latency; plus the one-off broadcasts (order, support)."""
    t = 0.0
    for e in log:
        if e["kind"] == "round":
            t += 2 * latency + (e["up_max"] + e["down"]) / bandwidth
        else:
            t += latency + e["down"] / bandwidth
    return t


def fit_feddbn_fast(clients: Sequence[LeanClient], d: int, p: int, cfg: FedDBNConfig,
                    time_limit: Optional[float] = None, verbose: bool = False, callback=None,
                    block: Optional[int] = None, cache_gb: float = 2.0, comm: Optional[Comm] = None):
    """The iterations of fit_feddbn_lean (and core.fit_feddbn), computed in the clients' sample space.

    A client with fewer rows than regressors keeps its local iterates in the form
        V = base + mask o (P o (Z^T C)),   C in R^{n_k x d},
    which every masked, preconditioned Nesterov step preserves.  With eta = lr / (L_k n_k),
        C_V = (1 + mu) C_A - mu C_B,   R_V = Z V - X = R_0 + Kop(C_V),   C_new = C_V - eta R_V,
    where R_0 = Z base - X and Kop(C) = Z (mask o (P o (Z^T C))).  Without self-loops (the
    unconstrained rounds) Kop(C) = K C - X diag(P_X) diag(X^T C), with K = Z diag(P) Z^T of size
    n_k x n_k.  For a topological order the mask is strictly upper triangular in the order; with the
    order cut into blocks of b positions,
        Kop(C)_J = Kc_J C_J + X_J triu(P_J o (X_J^T C_J)),
        Kc_J = Y diag(P_Y) Y^T + sum_{I<J} X_I diag(P_I) X_I^T.
    A local step then costs 2 n_k^2 d + 4 n_k b d flops instead of 4 n_k m d.  In the rounds after a
    projection the model is kept in the order's positions, where W is strictly upper triangular:
    R_0 = Z base - X and the client's model base + mask o (P o (Z^T C)) then cost about
    (2p + 1) n_k d^2 flops each instead of 2 (p + 1) n_k d^2, and no mask is applied.  The client
    still returns its full local model, so the messages are unchanged.  The block data of an order
    are kept across rounds if all clients' fit in cache_gb.

    Clients may live on different devices (e.g. some on the GPU and some on the CPU of the same
    machine): the server's model stays on the device of the first client, every other device gets
    a copy of it in each round, and the devices run their clients concurrently, one thread each.
    The parallel time then counts only the clients on the first client's device.  Falls back to
    fit_feddbn_lean if l1 > 0 or a client has n_k >= m (or the Gram form).

    comm: None runs the iterations above and logs dense messages of m d numbers each way per round
    (the convention of the communication model in the report).  A Comm compresses the messages
    (see Comm); the iterations then change, and the result's 'comm_log' holds the bytes sent per
    round (see comm_time).  Compression runs on one device only.
    """
    assert cfg.participation == 1.0 and cfg.max_staleness == 0 and cfg.batch_size is None
    m = d + p * d
    if cfg.l1 > 0 or not all((not c.gram) and c.Z is not None and c.n < m for c in clients):
        if comm is not None:
            raise ValueError("comm needs sites with n_k < m and l1 = 0")
        return fit_feddbn_lean(clients, d, p, cfg, time_limit, verbose, callback)
    import threading
    dt = clients[0].dtype
    main = clients[0].Z.device
    devs = []                                            # distinct devices, the server's first
    for c in clients:
        if c.Z.device not in devs:
            devs.append(c.Z.device)
    by_dev = {dv: [k for k, c in enumerate(clients) if c.Z.device == dv] for dv in devs}
    pd = p * d
    N = sum(c.n for c in clients)
    w = [c.n / N for c in clients]
    kw = dict(device=main, dtype=dt)
    esz = torch.empty(0, dtype=dt).element_size()
    Theta = torch.zeros(m, d, **kw)                      # variable order (unconstrained rounds)
    acc = torch.empty(m, d, **kw)
    best = None
    states = [None] * len(clients)
    mu = cfg.momentum
    mask0 = ~torch.eye(d, dtype=torch.bool, device=main)
    nkey = [0]

    def order_setup(order):
        b = block or default_block(min(c.n for c in clients), d)
        B = (d + b - 1) // b
        perm = order.long()
        rank = torch.empty(d, dtype=torch.long)
        rank[perm] = torch.arange(d)
        nkey[0] += 1
        per_client = sum((B * c.n * c.n + 4 * c.n * B * b + B * b * b) for c in clients) * esz / 1e9
        # column groups for the block-triangular products Z Theta and Z^T C: one product per group;
        # more groups skip more zeros of W but launch more kernels (worth it from ~2 GFLOP each)
        G = int(min(B, max(1, 2.0 * max(c.n for c in clients) * (B * b) ** 2 / 2e9)))
        cuts = [int(round(g * B / G)) * b for g in range(G + 1)]
        groups = [(cuts[g], cuts[g + 1]) for g in range(G) if cuts[g + 1] > cuts[g]]
        base = dict(b=b, B=B, Dp=B * b, key=nkey[0], keep=per_client <= cache_gb, groups=groups)
        return {dv: dict(base, perm=perm.to(dv), rank=rank.to(dv),
                         tri=torch.ones(b, b, dtype=torch.bool, device=dv).triu(1)) for dv in devs}

    def to_layout(Th, info):
        """(m, d) in variable order -> W (Dp, Dp) and A (pd, Dp) in the order's positions (padded),
        W strictly upper triangular (the order's mask)."""
        Dp = info["Dp"]
        Wp = torch.zeros(Dp, Dp, **kw)
        Wp[:d, :d] = Th[:d].index_select(0, info["perm"]).index_select(1, info["perm"])
        Wp.triu_(1)
        Ap = torch.zeros(pd, Dp, **kw)
        Ap[:, :d] = Th[d:].index_select(1, info["perm"])
        return Wp, Ap

    def from_layout(Wp, Ap, info, out):
        out[:d] = Wp[:d, :d].index_select(0, info["rank"]).index_select(1, info["rank"])
        out[d:] = Ap[:, :d].index_select(1, info["rank"])
        return out

    def state(k):
        if states[k] is None:
            states[k] = _KernelState(clients[k], d)
        return states[k]

    def steps_full(S_, R0, eta, kwc):
        n = S_.n
        CA = torch.zeros(n, d, **kwc)
        CB = torch.zeros(n, d, **kwc)
        R = torch.empty(n, d, **kwc)
        tq = torch.empty(n, d, **kwc)
        sv = torch.empty(d, **kwc)
        for _ in range(cfg.local_steps):
            CB.lerp_(CA, 1.0 + mu)                              # (1 + mu) C_A - mu C_B
            _addmm_into(R, R0, S_.Kfull, CB)
            torch.mul(S_.X, CB, out=tq)
            torch.sum(tq, 0, out=sv)
            sv.mul_(S_.PX)
            R.addcmul_(S_.X, sv[None, :], value=-1.0)
            CB.add_(R, alpha=-eta)
            CA, CB = CB, CA
        return CA

    def local_unconstrained(k, base, zero_base, acc_t, alpha=None):
        c = clients[k]
        kwc = dict(device=c.Z.device, dtype=dt)
        S_ = state(k)
        if zero_base:                                           # first round: Z 0 - X
            R0 = -S_.X
        else:
            R0 = torch.empty(c.n, d, **kwc)
            _mm(c.Z, base, R0)
            R0.sub_(S_.X)
        C = steps_full(S_, R0, cfg.lr / (c.L * c.n), kwc)
        del R0
        _addmm_scaledT(acc_t, c.Z, S_.P, C, alpha=w[k] if alpha is None else alpha)

    def residual_blocks(S_, D, Wp, Ap, info):
        """Z Theta - X in block layout (B, n, b), for Theta in the order's layout."""
        n, Bn, b, Dp = S_.n, info["B"], info["b"], info["Dp"]
        R = torch.empty(n, Dp, device=Wp.device, dtype=dt)
        _mm(S_.Y, Ap, R)                                        # lag part
        Xpi = D["Xpi"]
        for c0, c1 in info["groups"]:                           # W: rows above the group's columns
            Rg = R[:, c0:c1]
            _addmm_into(Rg, Rg, Xpi[:, :c1], Wp[:c1, c0:c1])
        R.sub_(Xpi)
        Rb = R.view(n, Bn, b).permute(1, 0, 2).contiguous()
        return Rb

    def local_constrained(k, info, Wp, Ap, accW, accA, alpha=None):
        c = clients[k]
        kwc = dict(device=c.Z.device, dtype=dt)
        S_ = state(k)
        D = S_.order_data(info, info["keep"])
        n, Bn, b = c.n, info["B"], info["b"]
        eta = cfg.lr / (c.L * n)
        R0b = residual_blocks(S_, D, Wp, Ap, info)
        Xb, XbT, M, Kc = D["Xb"], D["XbT"], D["M"], D["Kc"]
        CA = torch.zeros(Bn, n, b, **kwc)
        CB = torch.zeros(Bn, n, b, **kwc)
        R = torch.empty(Bn, n, b, **kwc)
        R2 = torch.empty(Bn, n, b, **kwc)
        T1 = torch.empty(Bn, b, b, **kwc)
        for _ in range(cfg.local_steps):
            CB.lerp_(CA, 1.0 + mu)                              # (1 + mu) C_A - mu C_B
            _bmm_into(R, Kc, CB, inp=R0b)                       # R0 + Kc_J C_J
            _bmm_into(T1, XbT, CB)
            T1.mul_(M)                                          # triu(P_J o X_J^T C_J)
            _bmm_into(R2, Xb, T1, inp=R)
            CB.add_(R2, alpha=-eta)
            CA, CB = CB, CA
        del R, R2, T1, R0b, CB
        Cflat = CA.permute(1, 0, 2).reshape(n, info["Dp"])
        a_ = w[k] if alpha is None else alpha
        _addmm_scaledT(accA, S_.Y, S_.PY, Cflat, alpha=a_)      # lag rows: all
        XPT = D["XPpiT"]
        for c0, c1 in info["groups"]:                           # W rows: positions < c1
            Ag = accW[:c1, c0:c1]
            _addmm_into(Ag, Ag, XPT[:c1], Cflat[:, c0:c1], alpha=a_)
        if not info["keep"]:
            S_.order_key, S_.cache = None, None

    t_seq = t_par = 0.0
    rounds = 0
    t_start = time.perf_counter()

    # ---- messages: the log and, with comm, the compression state
    n_unc = m * d - d                                    # free entries before a projection
    n_con = d * (d - 1) // 2 + pd * d                   # ... and after one
    comm_log = []
    cst = dict(supp=None, supp_n=0)
    if comm is not None:
        if len(devs) > 1:
            raise ValueError("comm runs on one device")
        vb = comm.bits // 8
        gen = torch.Generator().manual_seed(0)
        ef_site = [None] * len(clients)
        ef_srv = [None]

    def encode_(parts, ebuf, mode, kk, n_ent):
        """Compress one message in place (comm mode); return its size in bytes."""
        supp = cst["supp"]
        if ebuf is not None:
            for x, e in zip(parts, ebuf):
                x.add_(e)
                e.copy_(x)
        if supp is not None:
            for x, sm in zip(parts, supp):
                x.mul_(sm)
            nnz, indexed = cst["supp_n"], False
        elif mode == "topk":
            nnz, indexed = _sparsify_(parts, _abs_threshold(parts, kk * d, gen)), True
        elif mode == "sparse":
            nnz, indexed = _count_nonzero(parts), True
        else:
            nnz, indexed = n_ent, False
        extra = _quantize_(parts, comm.bits)
        if ebuf is not None:
            for i, (x, e) in enumerate(zip(parts, ebuf)):
                e.sub_(x)                                       # what this message left out
                if supp is not None:
                    e.mul_(supp[i])                             # off the support: never sent
        return _message_bytes(nnz, n_ent, vb, indexed, comm.idx_bytes) + extra

    def run_clients(fn):
        """fn(k, dv) for every client, the devices concurrently; returns the per-client times."""
        times = {}

        def worker(dv):
            for k in by_dev[dv]:
                _sync(dv)
                t0 = time.perf_counter()
                fn(k, dv)
                _sync(dv)
                times[k] = time.perf_counter() - t0

        if len(devs) == 1:
            worker(main)
        else:
            errs = []

            def guarded(dv):
                try:
                    worker(dv)
                except BaseException as e:                      # re-raised below
                    errs.append(e)

            ths = [threading.Thread(target=guarded, args=(dv,)) for dv in devs[1:]]
            for th in ths:
                th.start()
            guarded(main)
            for th in ths:
                th.join()
            if errs:
                raise errs[0]
        return times

    def account(times):
        nonlocal t_seq, t_par, rounds
        t_seq += sum(times.values())
        t_par += max(times[k] for k in by_dev[main])
        rounds += 1

    best_loss, best_order = np.inf, None
    losses, history = [], []
    stopped = False
    others = devs[1:]
    for epoch in range(cfg.epochs):
        for _ in range(cfg.rounds_unconstrained):
            zb = rounds == 0                                    # Theta = 0 before the first round
            if comm is None:
                acc.copy_(Theta)
                base = {main: Theta, **{dv: Theta.to(dv) for dv in others}}
                acc_d = {main: acc, **{dv: torch.zeros(m, d, device=dv, dtype=dt) for dv in others}}
                account(run_clients(lambda k, dv: local_unconstrained(k, base[dv], zb, acc_d[dv])))
                for dv in others:
                    acc.add_(acc_d[dv].to(main))
                del base, acc_d
                acc[:d].mul_(mask0)
                Theta, acc = acc, Theta
                comm_log.append(dict(kind="round", phase="u", up_max=esz * m * d, down=esz * m * d))
                continue
            acc.zero_()                                         # the aggregated change
            if cst.get("dbuf") is None:
                cst["dbuf"] = torch.empty(m, d, **kw)
            ups = {}

            def site_u(k, dv):
                Dk = cst["dbuf"]
                Dk.zero_()
                local_unconstrained(k, Theta, zb, Dk, 1.0)       # the site's change
                Dk[:d].mul_(mask0)
                if comm.ef and ef_site[k] is None:
                    ef_site[k] = [torch.zeros(m, d, **kw)]
                ups[k] = encode_([Dk], ef_site[k] if comm.ef else None, comm.up, comm.k_up,
                                 n_unc if comm.tri else m * d)
                acc.add_(Dk, alpha=w[k])

            account(run_clients(site_u))
            t0 = time.perf_counter()
            lossy_down = comm.down == "topk" or comm.bits < 32
            if comm.ef and lossy_down and ef_srv[0] is None:
                ef_srv[0] = [torch.zeros(m, d, **kw)]
            down = encode_([acc], ef_srv[0] if (comm.ef and lossy_down) else None, comm.down,
                           comm.k_down or comm.k_up, n_unc if comm.tri else m * d)
            Theta.add_(acc)
            _sync(main)
            dt_ = time.perf_counter() - t0
            t_seq += dt_
            t_par += dt_
            comm_log.append(dict(kind="round", phase="u", up_max=max(ups.values()),
                                 up_mean=float(np.mean(list(ups.values()))), down=down))
        t0 = time.perf_counter()
        Wcpu = Theta[:d].cpu().double()
        order = projection_order(Wcpu)
        del Wcpu
        info = order_setup(order)
        im = info[main]
        Wp, Ap = to_layout(Theta, im)                           # the masked model, in the order
        del Theta, acc                                          # not needed until the epoch ends
        if comm is not None:
            cst["dbuf"] = None
            comm_log.append(dict(kind="bcast", what="order", down=4 * d))
            for k in range(len(clients)):                        # residuals into the order's layout
                if ef_site[k] is not None:
                    ef_site[k] = list(to_layout(ef_site[k][0], im))
            if ef_srv[0] is not None:
                ef_srv[0] = list(to_layout(ef_srv[0][0], im))
            if comm.support:
                tau = _abs_threshold([Wp, Ap], comm.support * d, gen)
                sw = (Wp.abs() >= tau) & (Wp != 0)
                sa = (Ap.abs() >= tau) & (Ap != 0)
                cst["supp"] = [sw, sa]
                cst["supp_n"] = int(sw.sum()) + int(sa.sum())
                comm_log.append(dict(kind="bcast", what="support",
                                     down=_message_bytes(cst["supp_n"], n_con, 0, True, comm.idx_bytes)))
        _sync(main)
        for dv in devs:
            _release(dv)
        dt_ = time.perf_counter() - t0
        t_seq += dt_
        t_par += dt_
        accW, accA = torch.empty_like(Wp), torch.empty_like(Ap)
        for _ in range(cfg.rounds_constrained):
            if comm is None:
                accW.copy_(Wp)
                accA.copy_(Ap)
                WA = {main: (Wp, Ap, accW, accA)}
                for dv in others:
                    WA[dv] = (Wp.to(dv), Ap.to(dv), torch.zeros_like(Wp, device=dv),
                              torch.zeros_like(Ap, device=dv))
                account(run_clients(lambda k, dv: local_constrained(k, info[dv], *WA[dv])))
                for dv in others:
                    accW.add_(WA[dv][2].to(main))
                    accA.add_(WA[dv][3].to(main))
                del WA
                accW.triu_(1)                                   # the order's mask
                Wp, accW = accW, Wp
                Ap, accA = accA, Ap
                comm_log.append(dict(kind="round", phase="c", up_max=esz * m * d, down=esz * m * d))
            else:
                accW.zero_()
                accA.zero_()
                if cst.get("dW") is None:
                    cst["dW"], cst["dA"] = torch.empty_like(Wp), torch.empty_like(Ap)
                ups = {}
                n_msg = n_con if comm.tri else m * d

                def site_c(k, dv):
                    DW, DA = cst["dW"], cst["dA"]
                    DW.zero_()
                    DA.zero_()
                    local_constrained(k, im, Wp, Ap, DW, DA, 1.0)
                    DW.triu_(1)                                 # the order's mask
                    if comm.ef and ef_site[k] is None:
                        ef_site[k] = [torch.zeros_like(Wp), torch.zeros_like(Ap)]
                    ups[k] = encode_([DW, DA], ef_site[k] if comm.ef else None, comm.up, comm.k_up,
                                     n_msg)
                    accW.add_(DW, alpha=w[k])
                    accA.add_(DA, alpha=w[k])

                account(run_clients(site_c))
                t0 = time.perf_counter()
                lossy_down = comm.down == "topk" or comm.bits < 32
                if comm.ef and lossy_down and ef_srv[0] is None:
                    ef_srv[0] = [torch.zeros_like(Wp), torch.zeros_like(Ap)]
                down = encode_([accW, accA], ef_srv[0] if (comm.ef and lossy_down) else None,
                               comm.down, comm.k_down or comm.k_up, n_msg)
                Wp.add_(accW)
                Ap.add_(accA)
                _sync(main)
                dt_ = time.perf_counter() - t0
                t_seq += dt_
                t_par += dt_
                comm_log.append(dict(kind="round", phase="c", up_max=max(ups.values()),
                                     up_mean=float(np.mean(list(ups.values()))), down=down))
            if not im["keep"]:                                  # the block data were freed
                for dv in devs:
                    _release(dv)
        del accW, accA
        loss = 0.0                                              # sum_k w_k ||Z_k Theta - X_k||^2 / (2 n_k)
        WA = {main: (Wp, Ap), **{dv: (Wp.to(dv), Ap.to(dv)) for dv in others}}
        for k, c in enumerate(clients):
            dv = c.Z.device
            S_ = state(k)
            Rb = residual_blocks(S_, S_.order_data(info[dv], info[dv]["keep"]), *WA[dv], info[dv])
            loss += w[k] * 0.5 * _sum(Rb ** 2) / c.n
            del Rb
        del WA
        for st_ in states:
            if st_ is not None:
                st_.order_key, st_.cache = None, None
        Theta = torch.empty(m, d, **kw)
        from_layout(Wp, Ap, im, Theta)
        del Wp, Ap
        acc = torch.empty(m, d, **kw)
        if comm is not None:                                    # back to the variable order
            cst["dW"] = cst["dA"] = None
            cst["supp"], cst["supp_n"] = None, 0
            for k in range(len(clients)):
                if ef_site[k] is not None:
                    E = torch.empty(m, d, **kw)
                    ef_site[k] = [from_layout(*ef_site[k], im, E)]
            if ef_srv[0] is not None:
                E = torch.empty(m, d, **kw)
                ef_srv[0] = [from_layout(*ef_srv[0], im, E)]
        losses.append(loss)
        el = time.perf_counter() - t_start
        history.append(dict(epoch=epoch, loss=loss, rounds=rounds, time_parallel=t_par,
                            time_sequential=t_seq, wall=el))
        if verbose:
            print(f"  epoch {epoch}: loss {loss:.5f} rounds {rounds} wall {el:.1f}s "
                  f"par {t_par:.1f}s", flush=True)
        if callback is not None:
            tc = time.perf_counter()
            history[-1].update(callback(epoch, Theta, history[-1]) or {})
            t_start += time.perf_counter() - tc
        last = epoch == cfg.epochs - 1 or (time_limit is not None and el > time_limit)
        if loss < best_loss:
            best_loss, best_order = loss, order.clone()
            if last:
                best = Theta                                    # no further rounds: no copy
            else:
                if best is None or best is Theta:
                    best = torch.empty(m, d, **kw)
                best.copy_(Theta)
        if last and epoch < cfg.epochs - 1:
            stopped = True
            break
    floats = 2 * len(clients) * rounds * m * d
    return dict(Theta=best, W=best[:d], A=[best[d + k * d: d + (k + 1) * d] for k in range(p)],
                order=best_order.numpy(), losses=losses, history=history, rounds=rounds,
                floats=floats, time_parallel=t_par, time_sequential=t_seq,
                epochs_done=len(losses), stopped_early=stopped, comm_log=comm_log)


def refit_on_support(clients: Sequence[LeanClient], d: int, p: int, Theta: torch.Tensor,
                     order, s: int, ridge: float = 1e-6, chunk: int = 512, value_bytes: int = 4,
                     idx_bytes: int = 4):
    """One round of exact federated least squares on a support (replaces the constrained rounds).

    The server picks, for every variable j, the s regressors of largest |Theta| that the order
    allows (earlier variables at lag 0, any variable at a lag) and broadcasts these supports; every
    site sends, for every j, the Gram block Z_S^T Z_S and Z_S^T x_j of its own rows (s(s+1)/2 + s
    numbers per variable, summed by secure aggregation); the server solves the d small ridge-
    regularised systems and broadcasts the s d weights.  Returns Theta (m x d, zero off the support),
    the message log (as fit_feddbn_fast's) and the compute times (slowest site, server).
    """
    m = d + p * d
    dev = Theta.device
    t0 = time.perf_counter()
    pos = torch.empty(d, dtype=torch.long)
    pos[torch.as_tensor(np.asarray(order), dtype=torch.long)] = torch.arange(d)
    score = Theta.abs().float().cpu()
    allowed_w = pos[:, None] < pos[None, :]                       # i before j in the order
    score[:d][~allowed_w] = -1.0
    s_ = min(s, m)
    idx = torch.topk(score, s_, dim=0).indices                     # (s, d): rows of Theta
    valid = torch.gather(score, 0, idx) >= 0                       # fewer than s allowed: drop
    t_server = time.perf_counter() - t0
    idx_dev = idx.to(dev)
    G = torch.zeros(d, s_, s_, dtype=torch.float64)
    h = torch.zeros(d, s_, dtype=torch.float64)
    t_sites = []
    for c in clients:
        _sync(dev)
        t1 = time.perf_counter()
        Gk = torch.empty(d, s_, s_, device=dev, dtype=c.Z.dtype)
        hk = torch.empty(d, s_, device=dev, dtype=c.Z.dtype)
        for j0 in range(0, d, chunk):
            j1 = min(d, j0 + chunk)
            A = c.Z[:, idx_dev[:, j0:j1].T.reshape(-1)].view(c.n, j1 - j0, s_).permute(1, 0, 2)
            Gk[j0:j1] = torch.bmm(A.transpose(1, 2), A)
            xj = c.Z[:, j0:j1].T.unsqueeze(2)                     # (J, n, 1): targets x_j
            hk[j0:j1] = torch.bmm(A.transpose(1, 2), xj).squeeze(2)
        _sync(dev)
        t_sites.append(time.perf_counter() - t1)
        G += Gk.cpu().double()
        h += hk.cpu().double()
        del Gk, hk
    t1 = time.perf_counter()
    vm = valid.T.double()                                          # (d, s)
    G = G * vm[:, :, None] * vm[:, None, :]
    h = h * vm
    tr = torch.diagonal(G, dim1=1, dim2=2).sum(1).clamp_min(1e-12) / s_
    eye = torch.eye(s_, dtype=torch.float64)
    G += (ridge * tr)[:, None, None] * eye + (1.0 - vm)[:, :, None] * eye   # invalid: beta = 0
    beta = torch.linalg.solve(G, h.unsqueeze(2)).squeeze(2) * vm  # (d, s)
    out = torch.zeros(m, d, dtype=Theta.dtype)
    out.scatter_(0, idx, beta.T.to(Theta.dtype))
    t_server += time.perf_counter() - t1
    n_supp = int(valid.sum())
    log = [dict(kind="bcast", what="refit support",
                down=_message_bytes(n_supp, m * d, 0, True, idx_bytes)),
           dict(kind="round", phase="refit", up_max=d * (s_ * (s_ + 1) // 2 + s_) * value_bytes,
                down=n_supp * value_bytes)]
    return dict(Theta=out.to(dev), comm_log=log, time_site=max(t_sites), time_server=t_server,
                support=idx, valid=valid)


def split_rows_n(n, K):
    b = np.linspace(0, n, K + 1).astype(int)
    return list(zip(b[:-1], b[1:]))


# -------------------------------------------------------------------------------- evaluation
def quantile_grid(blocks, max_thresholds=400, sample=4_000_000, seed=0, exact=False, n_true=None):
    """The oracle-threshold grid of metrics.evaluate: quantiles of the distinct nonzero |weights|
    (exact=True: as in metrics.evaluate; else from a random sample of the nonzero entries).

    n_true: also add the values of rank k (largest first) for max_thresholds values of k spaced
    geometrically from 1 to 30 n_true.  With m d >> n_true entries, the top quantile interval alone
    holds more entries than there are true edges, so the quantile grid cannot select about n_true
    edges; the rank grid can.  (It uses only the number of true edges; the oracle threshold
    uses the truth in any case.)
    """
    if n_true:
        base = quantile_grid(blocks, max_thresholds, sample, seed, exact)
        flat = torch.cat([b.detach().cpu().reshape(-1).abs().float() for b in blocks])
        nz = int((flat > 0).sum())
        kmax = int(min(nz, 30 * n_true))
        top = torch.topk(flat, kmax, sorted=True).values.double().numpy()
        del flat
        ks = np.unique(np.geomspace(1, kmax, max_thresholds).astype(int)) - 1
        return np.unique(np.concatenate([base, top[ks]]))
    blocks = [b.detach().cpu() for b in blocks]
    if exact:
        vals = np.abs(np.concatenate([np.asarray(b.detach().cpu()).ravel() for b in blocks]))
        vals = np.unique(vals[vals > 0])
        if len(vals) > max_thresholds:
            vals = np.quantile(vals, np.linspace(0, 1, max_thresholds))
        return vals if len(vals) else np.array([0.0])
    g = torch.Generator().manual_seed(seed)
    parts = []
    tot = sum(b.numel() for b in blocks)
    for b in blocks:
        k = max(1, int(sample * b.numel() / tot))
        idx = torch.randint(b.numel(), (k,), generator=g).to(b.device)
        parts.append(b.reshape(-1)[idx].abs().cpu().double())
    v = torch.cat(parts).numpy()
    v = np.unique(v[v > 0])
    if len(v) == 0:
        return np.array([0.0])
    return np.quantile(v, np.linspace(0, 1, min(max_thresholds, len(v))))


def _count_ge(vals, thr):
    """count_ge[g] = #(vals >= thr[g]) for ascending thr (vals: 1-D tensor)."""
    try:
        idx = torch.bucketize(vals, thr, right=True)        # number of thresholds <= value
        hist = torch.bincount(idx, minlength=len(thr) + 1).cpu().double()
    except (RuntimeError, NotImplementedError):
        idx = torch.bucketize(vals.cpu(), thr.cpu(), right=True)
        hist = torch.bincount(idx, minlength=len(thr) + 1).double()
    return torch.flip(torch.cumsum(torch.flip(hist, [0]), 0), [0])[1:].numpy()


def evaluate_sparse(W_est, A_est, W_edges, A_edges, grid, fixed=(0.1,), chunk=2048):
    """SHD (pairs, ExDBN convention) and entrywise F1 for every threshold in `grid` (+ fixed).

    W_est, A_est: torch tensors (any device); W_edges, A_edges: (rows, cols, ...) of the truth.
    Returns the same keys as metrics.evaluate, plus f1 of the intra-slice and the lag parts.
    """
    W_est = W_est.detach().cpu()        # on the CPU: long bucketize kernels trip the GPU watchdog
    A_est = [a.detach().cpu() for a in A_est]
    dev = W_est.device
    d = W_est.shape[0]
    thr_np = np.concatenate([np.asarray(grid, float), np.asarray(fixed, float)])
    srt = np.argsort(thr_np, kind="stable")
    inv = np.empty_like(srt)
    inv[srt] = np.arange(len(srt))
    thr = torch.as_tensor(thr_np[srt], dtype=W_est.dtype, device=dev)   # ascending
    G = len(thr_np)
    shd = np.zeros(G)
    tp = {"W": np.zeros(G), "A": np.zeros(G)}
    est = {"W": np.zeros(G), "A": np.zeros(G)}
    ntrue = {"W": 0, "A": 0}
    for name, E, edges in [("W", W_est, W_edges)] + [("A", a, e) for a, e in zip(A_est, A_edges)]:
        r, c = np.asarray(edges[0]), np.asarray(edges[1])
        ntrue[name] += len(r)
        # entrywise counts for F1
        for s in range(0, d, chunk):
            est[name] += _count_ge(E[s:s + chunk].abs().reshape(-1), thr)
        if len(r):
            ev = E[torch.as_tensor(r, device=dev), torch.as_tensor(c, device=dev)].abs()
            tp[name] += (ev[:, None] >= thr[None, :]).sum(0).cpu().double().numpy()
        # SHD on unordered pairs i > j: pairs without a true edge cost 1 if either entry >= t
        allp = np.zeros(G)
        for s in range(0, d, chunk):
            blk = torch.maximum(E[s:s + chunk].abs(), E[:, s:s + chunk].abs().T)   # rows s.., all cols
            rows = torch.arange(s, min(s + chunk, d), device=dev)[:, None]
            cols = torch.arange(d, device=dev)[None, :]
            allp += _count_ge(blk[rows > cols], thr)
        if len(r):
            a_, b_ = np.maximum(r, c), np.minimum(r, c)
            keep = a_ != b_
            a_, b_ = a_[keep], b_[keep]
            truth = set(zip(r.tolist(), c.tolist()))
            pairs = sorted(set(zip(a_.tolist(), b_.tolist())))
            if pairs:
                pa = np.array([q[0] for q in pairs])
                pb = np.array([q[1] for q in pairs])
                t_ab = np.array([(i, j) in truth for i, j in pairs])
                t_ba = np.array([(j, i) in truth for i, j in pairs])
                ta = torch.as_tensor(pa, device=dev)
                tb = torch.as_tensor(pb, device=dev)
                e_ab = (E[ta, tb].abs()[:, None] >= thr[None, :]).cpu().numpy()
                e_ba = (E[tb, ta].abs()[:, None] >= thr[None, :]).cpu().numpy()
                anyest = (e_ab | e_ba).sum(0)
                both = t_ab & t_ba
                fwd = np.where(t_ab[:, None], e_ab, e_ba)       # estimate in the true direction
                bwd = np.where(t_ab[:, None], e_ba, e_ab)
                cost_one = np.where(fwd & ~bwd, 0.0, np.where(~fwd & bwd, 0.5, 1.0))
                cost_both = np.where(e_ab & e_ba, 0.0, 1.0)
                cost = np.where(both[:, None], cost_both, cost_one).sum(0)
                allp = allp - anyest + cost
        shd += allp
    for q in ("W", "A"):            # back from the ascending order to grid + fixed
        tp[q], est[q] = tp[q][inv], est[q][inv]
    shd = shd[inv]
    gi = len(grid)
    bi = int(np.argmin(shd[:gi]))
    nt = ntrue["W"] + ntrue["A"]

    def f1_at(i, parts=("W", "A")):
        tp_ = sum(tp[q][i] for q in parts)
        e_ = sum(est[q][i] for q in parts)
        n_ = sum(ntrue[q] for q in parts)
        return float(2 * tp_ / max(e_ + n_, 1))

    out = {"threshold_best": float(thr_np[bi]), "shd_best": float(shd[bi]), "f1_best": f1_at(bi),
           "f1W_best": f1_at(bi, ("W",)), "f1A_best": f1_at(bi, ("A",)),
           "prec_best": float((tp["W"][bi] + tp["A"][bi]) / max(est["W"][bi] + est["A"][bi], 1)),
           "rec_best": float((tp["W"][bi] + tp["A"][bi]) / max(nt, 1))}
    for j, t in enumerate(fixed):
        i = gi + j
        out[f"shd_t{t}"] = float(shd[i])
        out[f"f1_t{t}"] = f1_at(i)
    out["n_true_edges"] = int(nt)
    out["n_true_intra"] = int(ntrue["W"])
    return out
