"""Decomposition of the price of federation in every order of its terms (results/round2_bic.csv and
results/round2_trueorder.csv).  Three factors, from the baseline LS(pi*) (true order, exact least
squares, one site): the learned order (a), first-order optimisation (b) and federation over K = 8
sites (c).  Exact least squares is the same for every K (it needs only the pooled Gram matrix), so
v(c) = v(empty) and v(ac) = LS(pi_hat_8).  Reports the marginal contribution of each factor in each of
the 6 orders and the Shapley value (their average), with standard errors over instances."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
keys = ["config", "d", "n", "seed"]
b = pd.read_csv(R / "round2_bic.csv")
t = pd.read_csv(R / "round2_trueorder.csv")
d = pd.concat([b, t], ignore_index=True)
d["cell"] = d.method + d.K.astype(str)
for metric in ("shd_best", "shd_bic"):
    w = d.pivot_table(index=keys, columns="cell", values=metric).dropna(
        subset=["oracle0", "order1", "order8", "fedDBN1", "fedDBN8", "fo_true1", "fo_true8"])
    v = {frozenset(): w.oracle0, frozenset("a"): w.order1, frozenset("b"): w.fo_true1,
         frozenset("c"): w.oracle0, frozenset("ab"): w.fedDBN1, frozenset("ac"): w.order8,
         frozenset("bc"): w.fo_true8, frozenset("abc"): w.fedDBN8}
    names = dict(a="order", b="optimisation", c="federation")
    rows = []
    for perm in itertools.permutations("abc"):
        S = frozenset()
        for f in perm:
            m = v[S | {f}] - v[S]
            rows.append(dict(order="-".join(names[x] for x in perm), factor=names[f],
                             mean=m.mean(), se=m.std() / np.sqrt(len(m))))
            S = S | {f}
    r = pd.DataFrame(rows)
    print(f"\n=== {metric}: {len(w)} instances; total fed8 - LS(pi*) = {(w.fedDBN8 - w.oracle0).mean():.2f}")
    print(r.pivot_table(index="order", columns="factor", values="mean").round(1).to_string())
    # exact Shapley weights for 3 players: |S|=0: 1/3, |S|=1: 1/6, |S|=2: 1/3
    def shapley(f):
        others = [x for x in "abc" if x != f]
        tot = (v[frozenset(f)] - v[frozenset()]) / 3
        for o in others:
            tot = tot + (v[frozenset({o, f})] - v[frozenset({o})]) / 6
        tot = tot + (v[frozenset("abc")] - v[frozenset(others)]) / 3
        return tot
    for f in "abc":
        s = shapley(f)
        print(f"Shapley {names[f]:13s} {s.mean():6.2f} +- {s.std() / np.sqrt(len(s)):.2f}   "
              f"range over orders {r[r.factor == names[f]]['mean'].min():.1f} .. {r[r.factor == names[f]]['mean'].max():.1f}")
    for lab, x in [("federation | true order, first-order", w.fo_true8 - w.fo_true1),
                   ("federation | learned order, first-order", w.fedDBN8 - w.fedDBN1),
                   ("federation | learned order, exact refit", w.order8 - w.order1)]:
        print(f"{lab:42s} {x.mean():6.2f} +- {x.std() / np.sqrt(len(x)):.2f}")
    print("cells:", {k: round(float(c.mean()), 1) for k, c in
                     [("LS(pi*)", w.oracle0), ("LS(pi1)", w.order1), ("LS(pi8)", w.order8), ("FO(pi*,1)", w.fo_true1),
                      ("FO(pi*,8)", w.fo_true8), ("fed1", w.fedDBN1), ("fed8", w.fedDBN8)]})
