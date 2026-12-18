"""Summaries of the second-round experiments (run_round2.py, run_fdbnl.py, run_privacy.py,
run_column_parallel.py).  Prints plain-text tables; missing result files are skipped.

    python experiments/analyse_round2.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
pd.set_option("display.width", 200)


def grp(d):
    return np.where(d <= 10, "d<=10", np.where(d <= 15, "d=15", "d>=20"))


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def paired(df, keys, by, base, col):
    """Mean of col and paired difference against the base setting, per instance (averaged over seeds)."""
    inst = ["config", "d", "n", "seed"]
    m = df.groupby(inst + keys)[col].mean().reset_index()
    b = m
    for k, v in base.items():
        b = b[b[k] == v]
    b = b.drop(columns=list(base)).rename(columns={col: "base"})
    on = inst + [k for k in keys if k not in base]
    m = m.merge(b, on=on)
    m["delta"] = m[col] - m["base"]
    m["grp"] = grp(m.d)
    return m.groupby(by).agg(mean=(col, "mean"), delta=("delta", "mean"), se=("delta", se),
                             n=("delta", "size")).round(2)


def section(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


f = R / "round2_staleness.csv"
if f.exists():
    section("Staleness (K in {4, 8}; paired against S = 0 of the same K)")
    d = pd.read_csv(f)
    d["grp"] = grp(d.d)
    for col in ("shd_best", "shd_t0.1", "shd_bic"):
        print(f"\n{col}")
        print(paired(d, ["K", "staleness"], ["K", "grp", "staleness"], {"staleness": 0}, col).unstack("staleness"))

f = R / "round2_hetero.csv"
if f.exists():
    section("Heterogeneous sites and bursty failures (K = 8, q = 0.6; paired against q = 1 of the same h)")
    d = pd.read_csv(f)
    d["grp"] = grp(d.d)
    d["rel_bic"] = d.shd_bic / d.n_true_edges
    d["rel_best"] = d.shd_best / d.n_true_edges
    d["setting"] = np.where(d.participation == 1, "all", np.where(d.burst > 1, "bursty", "indep"))
    for col in ("shd_best", "shd_bic", "rel_best", "rel_bic"):
        print(f"\n{col}")
        print(paired(d, ["h", "setting"], ["h", "setting"], {"setting": "all"}, col))
    print("\nby d group, shd_bic")
    print(paired(d, ["h", "setting"], ["h", "grp", "setting"], {"setting": "all"}, "shd_bic").unstack("setting"))
    print("\nh = 0.5 vs h = 0 with all workers (fresh simulations; not the same data)")
    print(d[d.setting == "all"].groupby(["h", "grp"])[["shd_best", "shd_bic", "rel_bic"]].mean().round(2))

f = R / "round2_bic.csv"
if f.exists():
    section("Thresholds chosen from the data (BIC, CV) vs the oracle threshold")
    d = pd.read_csv(f)
    d["grp"] = grp(d.d)
    d["m"] = d.method + np.where(d.K > 0, d.K.astype(str), "")
    cols = ["shd_best", "shd_t0.1", "shd_bic", "shd_cv"]
    print(d.groupby("m")[cols + ["f1_best", "f1_bic"]].mean().round(2))
    for col in ("shd_best", "shd_bic"):
        print(f"\n{col} by n and d group")
        print(d.pivot_table(index=["n", "grp"], columns="m", values=col, aggfunc="mean").round(1))
    w = d.pivot_table(index=["config", "d", "n", "seed"], columns="m", values="shd_bic")
    w2 = d.pivot_table(index=["config", "d", "n", "seed"], columns="m", values="shd_best")
    for name, ww in (("bic", w), ("oracle", w2)):
        dfed = ww["fedDBN8"] - ww["fedDBN1"]
        dord = ww["order8"] - ww["order1"]
        print(f"\n[{name}] fedDBN8 - fedDBN1: {dfed.mean():.2f} +- {se(dfed):.2f};  order8 - order1: "
              f"{dord.mean():.2f} +- {se(dord):.2f}")
        for n_ in (250, 1000):
            idx = ww.index.get_level_values("n") == n_
            print(f"    n={n_}: fed {dfed[idx].mean():.2f} +- {se(dfed[idx]):.2f}; order {dord[idx].mean():.2f}")
    print("\nBIC threshold relative to the oracle threshold (median ratio):",
          (d.threshold_bic / d.threshold_best).groupby(d.m).median().round(2).to_dict())

f = R / "fdbnl.csv"
g = R / "round2_bic.csv"
if f.exists() and g.exists():
    section("Federated baseline FDBNL vs fedDBN (same instances, same metrics)")
    a = pd.read_csv(f)
    b = pd.read_csv(g)
    b = b[b.method.isin(["fedDBN", "ExDBN"])]
    d = pd.concat([a, b], ignore_index=True)
    d["grp"] = grp(d.d)
    d["m"] = d.method + np.where(d.K > 0, d.K.astype(str), "")
    print(d.groupby("m")[["shd_best", "shd_t0.1", "shd_bic", "f1_best", "f1_bic"]].mean().round(2))
    for col in ("shd_best", "shd_bic"):
        print(f"\n{col}")
        print(d.pivot_table(index=["n", "grp"], columns="m", values=col, aggfunc="mean").round(1))
    print("\nFDBNL time (s) by d, K=8:", a[a.K == 8].groupby("d").time.median().round(1).to_dict(),
          " converged:", a.converged.mean().round(2))
    # FDBNL's stopping rule (h <= h_tol, no consensus check) stops K = 1 after one ADMM iteration;
    # only K = 8, the federated setting it was designed for, is compared.
    print("FDBNL K=1 median iterations-time (s):", a[a.K == 1].time.median().round(2))
    for col in ("shd_best", "shd_t0.1", "shd_bic"):
        w = d.pivot_table(index=["config", "d", "n", "seed"], columns="m", values=col)
        x = (w["FDBNL8"] - w["fedDBN8"]).dropna()
        print(f"FDBNL8 - fedDBN8 ({col}): {x.mean():.2f} +- {se(x):.2f}; fedDBN better on "
              f"{(x > 0).sum()} / {len(x)}, worse on {(x < 0).sum()}")
        for g_ in ("d<=10", "d=15", "d>=20"):
            idx = grp(x.index.get_level_values("d")) == g_
            print(f"     {g_}: {x[idx].mean():.2f} +- {se(x[idx]):.2f} ({idx.sum()})")

f = R / "round2_personal.csv"
if f.exists():
    section("Personalised fedDBN (shared W, site-specific lag matrices); held-out R^2 per site")
    d = pd.read_csv(f)
    print(d.pivot_table(index="hA", columns="method", values="r2_mean", aggfunc="mean").round(3))
    print(d.pivot_table(index="hA", columns="method", values="r2_min", aggfunc="mean").round(3))
    w = d.pivot_table(index=["config", "d", "seed", "hA"], columns="method", values="r2_mean")
    for a_, b_ in (("personalised", "global"), ("personalised", "local"), ("personalised", "pooled")):
        x = (w[a_] - w[b_]).groupby("hA")
        print(a_, "-", b_, {k: f"{v.mean():+.3f} +- {se(v):.3f}" for k, v in x})

f = R / "privacy_attack.csv"
if f.exists():
    section("Reconstruction of a site's second moments from its messages")
    d = pd.read_csv(f)
    print(d.groupby(["threat", "rounds_observed"])[["rel_err_S", "rel_err_XX", "max_rel_err_ratio"]]
          .agg(["median", "min", "max"]).round(4))

f = R / "privacy_dp.csv"
if f.exists():
    section("Participant-level differential privacy of the Gram matrix (true order, BIC threshold)")
    d = pd.read_csv(f)
    print(d.pivot_table(index=["d", "rows_per_participant"], columns="eps",
                        values=["shd_true", "rel_err_G"], aggfunc="mean").round(2))
    print("non-private SHD:", d.groupby("d").shd_true_nonprivate.mean().round(2).to_dict(),
          "true edges:", d.groupby("d").n_true_edges.mean().round(1).to_dict())

f = R / "column_parallel.csv"
if f.exists():
    section("Column parallelism: wall-clock time of 100 local steps on all d columns")
    d = pd.read_csv(f)
    t = d.groupby(["d", "workers"])[["wall", "max_compute"]].median()
    t["speedup"] = t.groupby(level="d").wall.transform(lambda x: x.iloc[0] / x)
    print(t.round(2))
