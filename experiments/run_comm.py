"""Communication-reducing variants of fedDBN on the laptop-scaling instances.

Each variant is a feddbn.scalable.Comm (message encoding) and a FedDBNConfig (rounds and local
steps). For every run we record the accuracy (F1 with the oracle threshold, as in
run_scaling_large.py), the bytes each site sends and receives, the measured parallel compute time
(slowest site per round plus the server), and the modelled total time for the four networks of the
report's communication table:

    total = compute + sum over rounds (2 latency + (slowest upload + broadcast) / bandwidth)
                    + one-off broadcasts (order, support).

Usage (development at d = 1000, validation at d = 10^4):
    python experiments/run_comm.py --ds 1000 --seeds 0,1,2
    python experiments/run_comm.py --ds 10000 --seeds 0,1,2 --variants dense,top16ef_s32 --suffix _1e4
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import run_scaling_large as RS  # noqa: E402
from feddbn import scalable as S  # noqa: E402
from feddbn.scalable import Comm  # noqa: E402

NETWORKS = {  # (one-way latency [s], bandwidth [bytes/s]), as in the report's communication table
    "datacentre": (1e-4, 10e9 / 8),
    "lan": (1e-3, 1e9 / 8),
    "wan": (50e-3, 100e6 / 8),
    "intercont": (150e-3, 20e6 / 8),
}

C130 = RS.CONFIGS["c130"]
VARIANTS = {
    # name: (Comm or None, FedDBNConfig)
    "dense": (None, C130),                                              # the report's baseline
    "delta32": (Comm(), C130),                                          # lossless: no diagonal, triangle after the projection
    "delta16": (Comm(bits=16), C130),
    "delta8ef": (Comm(bits=8, ef=True), C130),
    "top16": (Comm(up="topk", k_up=16, down="sparse"), C130),
    "top16ef": (Comm(up="topk", k_up=16, down="sparse", ef=True), C130),
    "top4ef": (Comm(up="topk", k_up=4, down="sparse", ef=True), C130),
    "top64ef": (Comm(up="topk", k_up=64, down="sparse", ef=True), C130),
    "top16ef_b16": (Comm(up="topk", k_up=16, down="sparse", ef=True, bits=16), C130),
    "top16ef_b8": (Comm(up="topk", k_up=16, down="sparse", ef=True, bits=8), C130),
    "top16ef_d16": (Comm(up="topk", k_up=16, down="topk", k_down=16, ef=True), C130),
    "top16ef_s16": (Comm(up="topk", k_up=16, down="sparse", ef=True, support=16), C130),
    "top16ef_s32": (Comm(up="topk", k_up=16, down="sparse", ef=True, support=32), C130),
    "top16ef_s64": (Comm(up="topk", k_up=16, down="sparse", ef=True, support=64), C130),
    "top16ef_s32_b8": (Comm(up="topk", k_up=16, down="sparse", ef=True, support=32, bits=8), C130),
}


def fewer_rounds(cfg, ru, rc, ls):
    return replace(cfg, rounds_unconstrained=ru, rounds_constrained=rc, local_steps=ls)


# one round of exact least squares on a support of s candidate parents per variable, after the
# unconstrained rounds and the projection (no constrained rounds)
NOCON = replace(C130, rounds_constrained=0)
REFIT = {}
for _s in (16, 32):
    VARIANTS[f"dense_refit{_s}"] = (None, NOCON)
    VARIANTS[f"top16ef_refit{_s}"] = (Comm(up="topk", k_up=16, down="sparse", ef=True), NOCON)
    REFIT[f"dense_refit{_s}"] = REFIT[f"top16ef_refit{_s}"] = _s
VARIANTS["top16ef_r2_refit32"] = (Comm(up="topk", k_up=16, down="sparse", ef=True),
                                  replace(NOCON, rounds_unconstrained=2))
REFIT["top16ef_r2_refit32"] = 32
VARIANTS["top16ef_r2x20_refit32"] = (Comm(up="topk", k_up=16, down="sparse", ef=True),
                                     replace(NOCON, rounds_unconstrained=2, local_steps=20))
REFIT["top16ef_r2x20_refit32"] = 32

# fewer rounds with more local steps (same number of local steps in all, 130)
for _name, (_ru, _rc, _ls) in {"r2+4x22": (2, 4, 22), "r1+3x33": (1, 3, 33), "r2+2x33": (2, 2, 33)}.items():
    VARIANTS["dense_" + _name] = (None, fewer_rounds(C130, _ru, _rc, _ls))
    VARIANTS["top16ef_s32_" + _name] = (Comm(up="topk", k_up=16, down="sparse", ef=True, support=32),
                                        fewer_rounds(C130, _ru, _rc, _ls))


def run(g, K, variant, device, dtype):
    comm, cfg = VARIANTS[variant]
    n, d, p = g.X.shape[0], g.d, g.p
    parts = [(g.X[a:b], [y[a:b] for y in g.Y]) for a, b in S.split_rows_n(n, K)]
    clients = [S.LeanClient(Xk, Yk, device, dtype, keep_data=True) for Xk, Yk in parts]
    del parts
    S._sync(device)
    t0 = time.perf_counter()
    r = S.fit_feddbn_fast(clients, d, p, cfg, comm=comm)
    S._sync(device)
    if variant in REFIT:
        rf = S.refit_on_support(clients, d, p, r["Theta"], r["order"], REFIT[variant])
        r["Theta"] = rf["Theta"]
        r["comm_log"] = r["comm_log"] + rf["comm_log"]
        r["time_parallel"] += rf["time_site"] + rf["time_server"]
        r["rounds"] += 1
    wall = time.perf_counter() - t0
    n_true = g.info["n_intra"] + sum(g.info["n_lag"])
    Wt, At = r["Theta"][:d], [r["Theta"][d + k * d: d + (k + 1) * d] for k in range(p)]
    ev = S.evaluate_sparse(Wt, At, g.W_edges[:2], [e[:2] for e in g.A_edges],
                           S.quantile_grid([Wt, *At], n_true=n_true))
    log = r["comm_log"]
    rounds_ = [e for e in log if e["kind"] == "round"]
    row = dict(variant=variant, d=d, K=K, rounds=r["rounds"], local_steps=cfg.local_steps,
               comm=None if comm is None else str(asdict(comm)),
               wall=wall, time_parallel=r["time_parallel"], loss=r["losses"][-1],
               bytes_up=sum(e["up_max"] for e in rounds_),
               bytes_down=sum(e["down"] for e in log),
               f1_best=ev["f1_best"], f1W_best=ev["f1W_best"], f1A_best=ev.get("f1A_best"),
               shd_best=ev["shd_best"], peak_mem_gb=RS.mem_gb())
    row["bytes_total"] = row["bytes_up"] + row["bytes_down"]
    for net, (lat, bw) in NETWORKS.items():
        row[f"comm_{net}"] = S.comm_time(log, lat, bw)
        row[f"total_{net}"] = row["time_parallel"] + row[f"comm_{net}"]
    del clients, r
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="1000")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    dtype = getattr(torch, a.dtype)
    out = HERE / "results" / f"comm_compression{a.suffix}.csv"
    rows = []
    if out.exists():
        rows = pd.read_csv(out).to_dict("records")
    done = {(r["variant"], r["d"], r["seed"]) for r in rows}
    for d in [int(x) for x in a.ds.split(",")]:
        for s in [int(x) for x in a.seeds.split(",")]:
            g = None
            for v in a.variants.split(","):
                if (v, d, s) in done:
                    continue
                if g is None:
                    g, _ = RS.make(d, s, RS.ENSEMBLES["flattering"])
                row = dict(seed=s, **run(g, a.K, v, a.device, dtype))
                rows.append(row)
                print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()
                       if k in ("variant", "d", "seed", "f1_best", "f1W_best", "shd_best", "time_parallel",
                                "bytes_total", "total_wan", "total_lan")}, flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
