"""Tables for the split removal. python -m experiments.rci.analyze_rci_split olmoe      Harm = 1 - accuracy left (0 untouched, 1 guessing). Intervals: t over seeds."""
import json
import sys

import numpy as np
import torch

from experiments.rci import run_rci as R
from experiments.rci.run_rci_split import DOSES, LEVELS, NRAND, OUT, SEEDS, SIDES, left, pieces
from rcore.skills import CLUSTERS, KNOW, items
from scipy.stats import t as student

name = sys.argv[1]
H, full, I = json.loads((OUT / f"{name}_hits.json").read_text()), json.loads((R.OUT / f"{name}_hits.json").read_text()), items(200)
D = json.loads((OUT / f"{name}_dose.json").read_text())
SEEDS = [s for s in SEEDS if any(k.startswith(f"{s}|") and k.endswith("|R0") for k in H)]
hid = [h for h in CLUSTERS if f"full|{h}" in full]
own = {h: [x for x in full[f"full|{h}"] if x in CLUSTERS[h]] for h in hid}
num = lambda q: next(x for x in DOSES if x == q)


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), student.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


show = lambda x: "{:+.2f} [{:+.2f},{:+.2f}]".format(ci(x)[0], ci(x)[0] - ci(x)[1], ci(x)[0] + ci(x)[1])


def harm(f, lv, q, x, what, tag=""):
    """(hidden, seeds): what = 'skill' or a tuple of knowledge families."""
    return np.array([[1 - left(H, full[f"full|{h}"], f"{s}|{f}|{h}|{lv}|{num(q)}|{x}{tag}", own[h] if what == "skill" else what, I) for s in SEEDS] for h in hid])


print("pilot (seed 901) mean harm", {k: round(v, 2) for k, v in D["harm"].items()}, "-> dose", D["dose"], "| seeds", SEEDS)
lv0, q0 = D["dose"]
for f in ("kappa", "energy"):
    A = {(x, w): harm(f, lv0, q0, x, W) for x in (*SIDES, "both") for w, W in (("skill", "skill"), ("know", KNOW), *((k, (k,)) for k in KNOW))}
    Z = {(x, w): np.mean([harm(f, lv0, q0, x, W, f"|R{i}") for i in range(NRAND)], 0) for x in SIDES for w, W in (("skill", "skill"), ("know", KNOW))}
    print(f"\n{'main' if f == 'kappa' else 'secondary'} pair: {f}, sets of {lv0}, dose {q0}")
    print("harm of removing     " + " ".join(f"{h:>8s}" for h in hid) + "  knowledge   capital  sciq")
    for x in (*SIDES, "both"):
        print(f"{x:20s} " + " ".join(f"{v:8.2f}" for v in A[x, "skill"].mean(1)) + f" {A[x, 'know'].mean():10.2f} {A[x, 'capital'].mean():9.2f} {A[x, 'sciq_closed'].mean():5.2f}")
        if x != "both":
            print(f"  random, same layers " + " ".join(f"{v:7.2f} " for v in Z[x, "skill"].mean(1)) + f" {Z[x, 'know'].mean():9.2f}")
    a, b = A["K-F", "skill"] - A["F-K", "skill"], (A["F-K", "know"] - A["K-F", "know"]).mean(0)
    print("skills hurt more by K-F than F-K: " + ", ".join(f"{h} {show(v)}" for h, v in zip(hid, a)))
    print("knowledge hurt more by F-K than K-F: " + show(b))
    c, d = A["K-F", "skill"] - Z["K-F", "skill"], (A["K-F", "know"] - Z["K-F", "know"]).mean(0)
    print("K-F minus random, skills: " + ", ".join(f"{h} {show(v)}" for h, v in zip(hid, c)) + " | knowledge " + show(d))
    e, g = A["F-K", "skill"] - Z["F-K", "skill"], (A["F-K", "know"] - Z["F-K", "know"]).mean(0)
    print("F-K minus random, skills: " + ", ".join(f"{h} {show(v)}" for h, v in zip(hid, e)) + " | knowledge " + show(g))
    low = lambda x: ci(x)[0] - ci(x)[1]
    double = all(low(v) > 0 for v in a) and low(b) > 0
    print(f"double dissociation: {double} | specific part: {bool(double and all(low(v) > 0 for v in c) and sum(ci(d)) < .10)}")

print("\nevery dose, mean over seeds: harm to skills (each hidden) / knowledge; last column: both differences, mean over skills")
for f in ("kappa", "energy"):
    for lv in LEVELS:
        for q in DOSES:
            S = {x: (harm(f, lv, q, x, "skill"), harm(f, lv, q, x, KNOW)) for x in SIDES}
            print(f"{f:7s} {lv} dose {q:<4} " + " | ".join(f"{x}: " + " ".join(f"{v:.2f}" for v in S[x][0].mean(1)) + f" / {S[x][1].mean():.2f}" for x in SIDES)
                  + f" | skills {show((S['K-F'][0] - S['F-K'][0]).mean(0))} knowledge {show((S['F-K'][1] - S['K-F'][1]).mean(0))}")

kf = torch.load(OUT / f"{name}_masks.pt")
P = {s: pieces(name, s, kf) for s in SEEDS}
N = next(iter(P[SEEDS[0]].values())).numel()
print("\nsize of the removed part at the main dose, share of all neurons; and where it lies (share of the part in each layer)")
for f in ("kappa", "energy"):
    for x in SIDES:
        m = np.mean([[P[s][f, h, lv0, num(q0), x].flatten(1).sum(1).double().numpy() for h in hid] for s in SEEDS], (0, 1))
        print(f"{f:7s} {x}: {m.sum() / N:.3f}  layers " + " ".join(f"{v:.2f}" for v in m / m.sum()))
    same = lambda a, b: float((a & b).sum() / a.sum())
    G = {s: torch.load(R.OUT / f"repeat/{name}_{s}_masks.pt") for s in SEEDS}
    print(f"{f:7s} K and F in common: " + ", ".join(f"{lv}: {np.mean([same(G[s][f, h]['done'][lv], kf[s][lv] if f == 'kappa' else G[s]['facts', h]['done'][lv]) for s in SEEDS for h in hid]):.2f}" for lv in LEVELS))
