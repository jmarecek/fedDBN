"""Scalability of fedDBN on one laptop (Apple M2 Pro, 32 GB; torch MPS in float32).

Instances: feddbn.scalable.simulate_dbn_sparse (sparse ER/SF intra-slice DAG, sparse lag
matrices, n rows from 64 independent series, z-scored by default).  Every site holds whole
series.  Modes:
    fed     K sites, FedAvg (fedDBN)
    pooled  all data at one site (K = 1, centralised psiDBN)
    local   the first site's data alone (K = 1): what a site could learn without federation

    python experiments/run_scaling_large.py --part pilot   --d 1000
    python experiments/run_scaling_large.py --part config  --ens flattering --ds 1000,3000
    python experiments/run_scaling_large.py --part sweep   --ens flattering --ds 100,300,1000,3000
    python experiments/run_scaling_large.py --part max     --ens flattering --ds 10000 --seeds 0,1,2
    python experiments/run_scaling_large.py --part save    --ens flattering --ds 10,20,50,100
Results: experiments/results/scaling_large_<part><suffix>.csv (one row per run, appended).
"""
import argparse
import functools
import itertools
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "results"
DATA = HERE / "data_scaling_large"

import torch  # noqa: E402

from feddbn import FedDBNConfig  # noqa: E402
from feddbn import scalable as S  # noqa: E402

# weights: "psidag" = +-[0.05, 1] (psiDAG's generator, used in the earlier scaling runs), "strong" =
# +-[0.5, 1], "exdbn" = +-[0.5, 2] (ExDBN's intra-slice range)
W_RANGES = {"psidag": (0.05, 1.0), "strong": (0.5, 1.0), "exdbn": (0.5, 2.0)}
BASE = dict(graph="ER", intra_degree=2.0, w_intra="psidag", lag_degree=1.0, w_inter=(0.2, 0.4),
            standardise=True)
ENSEMBLES = {
    "base": BASE,                                                       # as run_scaling.py, z-scored
    # chosen after the pilot (see the README section on this experiment)
    # sparse contemporaneous DAG (d/4 edges), three lagged parents per variable, z-scored:
    # the best of the 48 ensembles of the two pilots at d = 1000 that does not rely on raw scales
    "flattering": dict(BASE, intra_degree=0.5, w_intra="psidag", lag_degree=3.0),
}

CONFIGS = {
    "default": FedDBNConfig(),          # the paper's defaults: 30 epochs, 390 rounds, 39000 local steps
    "ref": FedDBNConfig(epochs=10, local_steps=20),                       # run_scaling.py: 2600 steps
    "c400": FedDBNConfig(epochs=5, rounds_constrained=5, local_steps=10),  # 40 rounds, 400 steps
    "c390": FedDBNConfig(epochs=3, rounds_constrained=10, local_steps=10),
    "c300": FedDBNConfig(epochs=10, rounds_constrained=3, local_steps=5),  # 60 rounds
    "c420": FedDBNConfig(epochs=6, rounds_constrained=4, local_steps=10),
    "c540": FedDBNConfig(epochs=4, rounds_constrained=6, local_steps=15),
    "c260": FedDBNConfig(epochs=2, rounds_constrained=10, local_steps=10),  # 26 rounds
    "c160": FedDBNConfig(epochs=2, rounds_constrained=5, local_steps=10),   # 16 rounds
    "c130": FedDBNConfig(epochs=1, rounds_constrained=10, local_steps=10),  # 13 rounds
    "c80": FedDBNConfig(epochs=1, rounds_constrained=5, local_steps=10),    # 8 rounds (pooled)
    "c40": FedDBNConfig(epochs=1, rounds_constrained=1, local_steps=10),    # 4 rounds (pooled)
    "probe": FedDBNConfig(epochs=1, rounds_unconstrained=1, rounds_constrained=1, local_steps=1),
}


def ens_params(spec):
    p = dict(spec)
    p["w_intra"] = W_RANGES[p["w_intra"]] if isinstance(p["w_intra"], str) else p["w_intra"]
    return p


N_MIN = 1000   # at least 1000 rows (125 per site for K = 8), as in run_scaling.py


def make(d, seed, spec, nm=1.0, p=1):
    n = max(N_MIN, int(round(nm * (p + 1) * d)))
    t0 = time.perf_counter()
    g = S.simulate_dbn_sparse(d, n, p=p, seed=seed, **ens_params(spec))
    return g, time.perf_counter() - t0


def mem_gb():
    return torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else np.nan


def run_one(g, K, mode, cfg, device, dtype, time_limit=None, track=False, verbose=False, impl="fast",
            cache_gb=2.0):
    n, d, p = g.X.shape[0], g.d, g.p
    bounds = S.split_rows_n(n, K)
    if mode == "fed":
        parts = [(g.X[a:b], [y[a:b] for y in g.Y]) for a, b in bounds]
    elif mode == "pooled":
        parts = [(g.X, g.Y)]
    elif mode == "local":
        a, b = bounds[0]
        parts = [(g.X[a:b], [y[a:b] for y in g.Y])]
    else:
        raise ValueError(mode)
    t0 = time.perf_counter()
    clients = [S.LeanClient(Xk, Yk, device, dtype, keep_data=(mode != "pooled")) for Xk, Yk in parts]
    S._sync(device)
    setup = time.perf_counter() - t0
    del parts
    n_true = g.info["n_intra"] + sum(g.info["n_lag"])
    W_edges, A_edges = g.W_edges[:2], [e[:2] for e in g.A_edges]

    def cb(epoch, Theta, h):
        Wt, At = Theta[:d], [Theta[d + k * d: d + (k + 1) * d] for k in range(p)]
        grid = S.quantile_grid([Wt, *At], n_true=n_true)
        ev = S.evaluate_sparse(Wt, At, W_edges, A_edges, grid)
        return {k: ev[k] for k in ("f1_best", "shd_best", "f1_t0.1")}

    t0 = time.perf_counter()
    if impl == "fast":
        fit = functools.partial(S.fit_feddbn_fast, cache_gb=cache_gb)
    else:
        fit = S.fit_feddbn_lean
    r = fit(clients, d, p, cfg, time_limit=time_limit, verbose=verbose,
                          callback=cb if track else None)
    wall = time.perf_counter() - t0
    peak = mem_gb()
    if not torch.isfinite(r["Theta"]).all():
        raise FloatingPointError("non-finite estimate")
    t0 = time.perf_counter()
    grid = S.quantile_grid([r["W"], *r["A"]], n_true=n_true)
    ev = S.evaluate_sparse(r["W"], r["A"], W_edges, A_edges, grid, fixed=(0.1, 0.2, 0.3))
    t_eval = time.perf_counter() - t0
    row = dict(impl=impl, cache_gb=cache_gb if impl == "fast" else None, torch=torch.__version__, K=len(clients) if mode == "fed" else 1, mode=mode,
               n=n, n_site=clients[0].n,
               gram=clients[0].gram, rounds=r["rounds"], local_steps_total=r["rounds"] * cfg.local_steps,
               epochs_done=r["epochs_done"], stopped_early=r["stopped_early"],
               best_epoch=int(np.argmin(r["losses"])), loss=float(min(r["losses"])),
               floats=r["floats"], time_parallel=r["time_parallel"], time_sequential=r["time_sequential"],
               wall=wall, setup=setup, t_eval=t_eval, peak_mem_gb=peak,
               flops_step_all=sum(c.flops_per_step() for c in clients), **ev)
    if track:
        row["history"] = json.dumps([{k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                      for k, v in h.items()} for h in r["history"]])
    del clients, r
    if device == "mps":
        torch.mps.empty_cache()
    return row


def append(rows, out):
    pd.DataFrame(rows).to_csv(out, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["pilot", "config", "sweep", "max", "save"], required=True)
    ap.add_argument("--ens", default="flattering")
    ap.add_argument("--ds", default="1000")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--nm", type=float, default=1.0, help="n / m, m = (p+1) d regressors per equation")
    ap.add_argument("--cfg", default="c400")
    ap.add_argument("--cfgs", default="ref,c400,c390,c300,c420,c540,c260")
    ap.add_argument("--modes", default="fed,pooled,local")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--track", action="store_true", help="evaluate after every epoch")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--levels", default=None, help="pilot: JSON dict of factor levels (overrides)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--impl", choices=["fast", "lean"], default="fast",
                    help="fast: sample-space steps (feddbn.scalable.fit_feddbn_fast); lean: weight-space "
                         "steps (fit_feddbn_lean, used for the results up to 2026-12-19); same iterations")
    ap.add_argument("--cache-gb", type=float, default=2.0,
                    help="fast: keep each order's block kernels across rounds if all sites' fit in this "
                         "many GB (0: rebuild them every round, which needs less memory)")
    a = ap.parse_args()
    ds = [int(x) for x in a.ds.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    dtype = getattr(torch, a.dtype)
    OUT.mkdir(exist_ok=True)
    out = OUT / f"scaling_large_{a.part}{a.suffix}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r.get("ens"), r.get("d"), r.get("seed"), r.get("mode"), r.get("cfg"), r.get("nm"))
            for r in rows}

    if a.part == "save":
        DATA.mkdir(exist_ok=True)
        for d, s in itertools.product(ds, seeds):
            g, _ = make(d, s, ENSEMBLES[a.ens], a.nm)
            Wt, At = S.dense_truth(g)
            f = DATA / f"{a.ens}_d{d}_nm{a.nm:g}_s{s}.npz"
            np.savez(f, X=g.X.astype(np.float64), Y=np.stack(g.Y).astype(np.float64), W_true=Wt,
                     A_true=np.stack(At), rho=g.rho, varsort=g.varsort)
            print("wrote", f.name, flush=True)
        return

    if a.part == "pilot":
        levels = dict(intra_degree=[1.0, 2.0, 4.0], w_intra=["psidag", "strong", "exdbn"],
                      lag_degree=[1.0, 2.0], standardise=[True, False])
        if a.levels:
            levels.update({k: [tuple(x) if isinstance(x, list) else x for x in v]
                           for k, v in json.loads(a.levels).items()})
        specs = []
        for vals in itertools.product(*levels.values()):
            spec = dict(BASE, **dict(zip(levels.keys(), vals)))
            name = "ER{:g}-{}-lag{:g}-{}".format(spec["intra_degree"], spec["w_intra"],
                                                 spec["lag_degree"], "z" if spec["standardise"] else "raw")
            if tuple(spec["w_inter"]) != (0.2, 0.4):
                name += "-li{:g}".format(spec["w_inter"][1])
            specs.append((name, spec))
        jobs = [(name, spec, d, s, mode, a.cfg) for (name, spec) in specs for d in ds for s in seeds
                for mode in a.modes.split(",")]
    elif a.part == "config":
        jobs = [(a.ens, ENSEMBLES[a.ens], d, s, mode, c) for d in ds for s in seeds
                for c in a.cfgs.split(",") for mode in a.modes.split(",")]
    else:   # sweep, max
        jobs = [(a.ens, ENSEMBLES[a.ens], d, s, mode, a.cfg) for d in ds for s in seeds
                for mode in a.modes.split(",")]

    cache = {}
    for name, spec, d, s, mode, cname in jobs:
        if (name, d, s, mode, cname, a.nm) in done:
            continue
        key = (name, d, s)
        if key not in cache:
            cache.clear()
            cache[key] = make(d, s, spec, a.nm)
        g, t_gen = cache[key]
        cfg = CONFIGS[cname]
        try:
            row = run_one(g, a.K, mode, cfg, a.device, dtype, a.time_limit, a.track, a.verbose, a.impl,
                          a.cache_gb)
        except Exception as e:  # noqa: BLE001  (record and continue)
            row = dict(mode=mode, error=repr(e)[:300])
        row = dict(part=a.part, ens=name, d=d, seed=s, cfg=cname, nm=a.nm, device=a.device,
                   dtype=a.dtype, t_gen=t_gen, rho=g.rho, varsort=g.varsort,
                   n_intra=g.info["n_intra"], **row)
        rows.append(row)
        append(rows, out)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
               if k in ("ens", "d", "seed", "mode", "cfg", "f1_best", "f1W_best", "f1A_best",
                        "shd_best", "wall", "time_parallel", "peak_mem_gb", "error")}, flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
