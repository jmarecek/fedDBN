"""Tables and figure for run_scaling_large.py and run_competitors_large.py.

    python experiments/analyse_scaling_large.py [--png DIR]
Writes results/scaling_large_summary.csv and results/fig_scaling_large.pdf.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
# reference palette of the dataviz skill (light mode), categorical slots 1-5 in order
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = {"fed": "#257de0", "pooled": "#f47230", "local": "#00b894", "FDBNL": "#f2a600", "ExDBN-Gram": "#ee7fac"}
MK = {"fed": "o", "pooled": "s", "local": "v", "FDBNL": "D", "ExDBN-Gram": "^"}
LAB = {"fed": "fedDBN, 8 sites", "pooled": "fedDBN on pooled data", "local": "one site alone",
       "FDBNL": "FDBNL, 8 sites", "ExDBN-Gram": "ExDBN (300 s limit)"}


def load(name):
    f = RES / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def summary():
    sw = load("scaling_large_sweep.csv")
    mx = load("scaling_large_max.csv")
    df = pd.concat([sw, mx], ignore_index=True)
    if "error" in df:
        df = df[df["error"].isna()]
    df = df[df.ens == "flattering"]
    rows = []
    for (d, mode), g in df.groupby(["d", "mode"]):
        if mode == "pooled":   # pooled at its better iteration budget (by mean F1): favours pooled
            best = g.groupby("cfg").f1_best.mean().idxmax()
            g = g[g.cfg == best]
        else:
            g = g[g.cfg == "c130"]
        if g.empty:
            continue
        rows.append(dict(method=mode, d=d, n=int(g.n.iloc[0]), cfg=g.cfg.iloc[0], seeds=len(g),
                         f1=g.f1_best.mean(), f1_min=g.f1_best.min(), f1_max=g.f1_best.max(),
                         f1W=g.f1W_best.mean(), f1W_min=g.f1W_best.min(), f1W_max=g.f1W_best.max(),
                         f1A=g.f1A_best.mean(), shd=g.shd_best.mean(), f1_t01=g["f1_t0.1"].mean(),
                         time=g.wall.mean(), time_min=g.wall.min(), time_max=g.wall.max(),
                         time_site=g.time_parallel.mean(), mem_gb=g.peak_mem_gb.max(),
                         rounds=g.rounds.mean(), floats=g.floats.mean()))
    for name, meth in [("scaling_large_competitors_fdbnl.csv", "FDBNL"),
                       ("scaling_large_competitors_exdbn.csv", "ExDBN-Gram")]:
        c = load(name)
        if c.empty:
            continue
        c = c[c.ens == "flattering"]
        for d, g in c.groupby("d"):
            ok = g[g.failed != True]  # noqa: E712
            rows.append(dict(method=meth, d=d, n=1000, cfg="", seeds=len(ok),
                             f1=ok.f1_best.mean(), f1_min=ok.f1_best.min(), f1_max=ok.f1_best.max(),
                             f1W=ok.f1W_best.mean(), f1W_min=ok.f1W_best.min(), f1W_max=ok.f1W_best.max(),
                             f1A=ok.f1A_best.mean(), shd=ok.shd_best.mean(), f1_t01=ok["f1_t0.1"].mean(),
                             time=g.time.mean(), time_min=g.time.min(), time_max=g.time.max(),
                             time_site=np.nan, mem_gb=np.nan, rounds=np.nan, floats=np.nan,
                             gap=ok.gap.mean() if "gap" in ok else np.nan,
                             timeouts=int(g.get("timeout", pd.Series(dtype=bool)).fillna(False).sum())))
    s = pd.DataFrame(rows).sort_values(["method", "d"])
    s.to_csv(RES / "scaling_large_summary.csv", index=False)
    return s


def errbar(ax, g, col, lo, hi, key, label, **kw):
    y = g[col].values
    yerr = np.vstack([y - g[lo].values, g[hi].values - y])
    ax.errorbar(g.d, y, yerr=yerr, color=C[key], marker=MK[key], ms=5, lw=2, capsize=0,
                elinewidth=1.2, markeredgecolor="white", markeredgewidth=0.8, label=label, **kw)


def figure(s, png=None):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.35), constrained_layout=True)
    order = ["fed", "pooled", "local", "FDBNL", "ExDBN-Gram"]
    for key in order:
        g = s[s.method == key].sort_values("d")
        if g.empty:
            continue
        if key != "local":
            errbar(axs[0], g, "time", "time_min", "time_max", key, LAB[key])
        if key == "fed":
            axs[0].plot(g.d, g.time_site, color=C[key], ls=(0, (3, 2)), lw=1.5,
                        label="fedDBN, per site (sites in parallel)")
        errbar(axs[1], g, "f1", "f1_min", "f1_max", key, LAB[key])
        errbar(axs[2], g, "f1W", "f1W_min", "f1W_max", key, LAB[key])
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("variables $d$")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    pr = load("scaling_large_max_probe.csv")
    if not pr.empty:      # largest d whose first rounds ran (fits in the GPU's memory)
        dmax = int(pr[pr.get("error", pd.Series(index=pr.index, dtype=object)).isna()].d.max())
        for ax in axs:
            ax.axvline(dmax, color=INK2, lw=0.8, ls=":")
        axs[0].text(dmax * 0.9, 0.03, "memory limit", transform=axs[0].get_xaxis_transform(),
                    ha="right", va="bottom", rotation=90, fontsize=6, color=INK2)
    axs[0].set_yscale("log")
    axs[0].set_ylabel("run time on one laptop (s)")
    axs[0].set_title("(a) run time", loc="left", fontsize=8)
    axs[1].set_ylabel("F1, all edges (oracle threshold)")
    axs[1].set_title("(b) accuracy, all edges", loc="left", fontsize=8)
    axs[2].set_ylabel("F1, contemporaneous edges")
    axs[2].set_title("(c) contemporaneous edges only", loc="left", fontsize=8)
    for ax in axs[1:]:
        ax.set_ylim(-0.02, 1.02)
    h, l = axs[1].get_legend_handles_labels()
    h0, l0 = axs[0].get_legend_handles_labels()
    extra = [(hh, ll) for hh, ll in zip(h0, l0) if ll.startswith("fedDBN, per site")]
    fig.legend(h + [e[0] for e in extra], l + [e[1] for e in extra], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17), fontsize=7)
    out = RES / "fig_scaling_large.pdf"
    fig.savefig(out, bbox_inches="tight")
    if png:
        fig.savefig(Path(png) / "fig_scaling_large.png", dpi=160, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    s = summary()
    with pd.option_context("display.width", 200):
        print(s[["method", "d", "n", "cfg", "seeds", "f1", "f1W", "f1A", "time", "time_site",
                 "mem_gb"]].round(3).to_string(index=False))
    figure(s, a.png)
