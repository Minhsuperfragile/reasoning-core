"""Paired comparison of finders: RCI(kappa) - RCI(other), and how much more knowledge is lost without K than without a random set.

python -m experiments.rci.compare_rci granite|olmoe      Same resampled questions for every finder. Added after seeing the results (exploratory).
"""
import json
import sys

import numpy as np

from experiments.rci.analyze_rci import OUT
from rcore.skills import CLUSTERS, KNOW, items

B = 4000
name = sys.argv[1]
H, I = json.loads((OUT / f"{name}_hits.json").read_text()), items(200)
hid = [h for h in CLUSTERS if f"full|{h}" in H]
finders = list(dict.fromkeys(k.split("|")[0] for k in H if "|K|only" in k))


def draws(h, fams, seed):
    g, out = np.random.default_rng(seed), {}
    for x in fams:
        ok = np.flatnonzero(np.array(H[f"full|{h}"][x]) == 1)
        out[x] = np.vstack([ok, ok[g.integers(len(ok), size=(B, len(ok)))]])
    return out


def G(f, h, frac, tag, x, ix):
    c = np.array([1 / len(o) for _, o, _ in I[x]])[ix]
    o, w = (np.array(H[f"{f}|{h}|{frac}|{tag}|{s}"][x])[ix] for s in ("only", "without"))
    return np.minimum.reduce([((o - c) * (1 - w) / (1 - c) ** 2).mean(1), ((o - c) / (1 - c)).mean(1), ((1 - w) / (1 - c)).mean(1)])


def index(f, frac):
    per = []
    for j, h in enumerate(hid):
        F = [x for x in H[f"full|{h}"] if x in CLUSTERS[h]]
        D = draws(h, F, 50 + j)
        R = [f"R{i}" for i in range(5) if f"{f}|{h}|{frac}|R{i}|only" in H] or sorted({k.split("|")[3] for k in H if k.startswith(f"{f}|{h}|{frac}|R")})
        val = lambda t: sum(G(f, h, frac, t, x, D[x]) for x in F) / len(F)
        r = np.stack([val(t) for t in R])
        pick = np.vstack([np.arange(len(R)), np.random.default_rng(90 + j).integers(len(R), size=(B, len(R)))])
        per.append(val("K") - np.take_along_axis(r.T, pick, 1).mean(1))
    return np.min(per, 0)


def know(f, frac, side):  # chance-corrected knowledge left, averaged over hidden skills: (K, random)
    def one(h, t):
        v = []
        for x in KNOW:
            ok = np.array(H[f"full|{h}"][x]) == 1
            c = np.array([1 / len(o) for _, o, _ in I[x]])[ok]
            v.append(((np.array(H[f"{f}|{h}|{frac}|{t}|{side}"][x])[ok] - c) / (1 - c)).mean())
        return np.mean(v)
    tags = sorted({k.split("|")[3] for k in H if k.startswith(f"{f}|{hid[0]}|{frac}|R")})
    return np.mean([one(h, "K") for h in hid]), np.mean([one(h, t) for h in hid for t in tags])


for frac in ("0.5", "0.25"):
    X = {f: index(f, frac) for f in finders}
    for f in finders:
        d = X["kappa"] - X[f]
        o, w = know(f, frac, "only"), know(f, frac, "without")
        print(f"keep {frac} {f:7s} RCI {X[f][0]:+.2f} | kappa minus it {d[0]:+.2f} [{np.quantile(d[1:], .025):+.2f},{np.quantile(d[1:], .975):+.2f}]"
              f" | knowledge left: only K {o[0]:.2f} (random {o[1]:.2f}), without K {w[0]:.2f} (random {w[1]:.2f})")
