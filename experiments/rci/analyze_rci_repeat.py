"""Tables for the repeated choices. python -m experiments.rci.analyze_rci_repeat olmoe [SEED...]      Intervals: t over the seeds (criteria in docs/prereg/PREREG_RCI.md)."""
import contextlib
import io
import json
import sys

import numpy as np
import torch
from scipy.stats import t as student

from experiments.rci.analyze_rci import OUT, test
from rcore.rci import parts
from rcore.skills import CLUSTERS, KNOW, items

name = sys.argv[1]
SEEDS = [int(x) for x in sys.argv[2:]] or [1901, 2901, 3901, 4901, 5901]
D, I = OUT / "repeat", items(200)
FIND, FRAC = ("kappa", "energy", "facts"), ("0.5", "0.25")


def ci(x):
    x = np.asarray(x, float)
    h = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return f"{x.mean():+.2f} [{x.mean() - h:+.2f},{x.mean() + h:+.2f}]"


def left(H, f, h, frac, tag, side, fams):
    """Chance-corrected accuracy (0 guessing, 1 untouched) on questions the untouched model gets right."""
    v = []
    for x in fams:
        ok = np.array(H[f"full|{h}"][x]) == 1
        c = np.array([1 / len(o) for _, o, _ in I[x]])[ok]
        v.append(((np.array(H[f"{f}|{h}|{frac}|{tag}|{side}"][x])[ok] - c) / (1 - c)).mean())
    return np.mean(v)


def rand(H, f, h, frac, side, fams):
    T = sorted({k.split("|")[3] for k in H if k.startswith(f"{f}|{h}|{frac}|R")})
    return np.mean([left(H, f, h, frac, r, side, fams) for r in T])


def load(path):
    with contextlib.redirect_stdout(io.StringIO()):
        test(path)
    return json.loads((OUT / f"{path}_rci.json").read_text()), json.loads((OUT / f"{path}_hits.json").read_text())


first = load(name)
runs = [load(f"repeat/{name}_{s}") for s in SEEDS]
hid = [h for h in CLUSTERS if f"full|{h}" in first[1]]
own = {h: [x for x in first[1][f"full|{h}"] if x in CLUSTERS[h]] for h in hid}

print(f"seeds {SEEDS}; (first choice, seed 901, in brackets, not in the averages)")
for frac in FRAC:
    print(f"\nkeep {frac}\nfinder   RCI per seed" + " " * 7 * (len(SEEDS) - 2) + " | mean [95%] | shared selective knowledge-ok all three")
    for f in FIND:
        k = f"{f}|{frac}"
        v = [r[0][k] for r in runs]
        n = lambda q: f"{sum(map(q, v))}/{len(v)}"
        print(f"{f:8s} ({first[0][k]['rci']:+.2f}) " + " ".join(f"{x['rci']:+.2f}" for x in v) + f" | {ci([x['rci'] for x in v])} | {n(lambda x: x['core'])} {n(lambda x: x['selective'])} {n(lambda x: not x['knowledge_hit'])} {n(lambda x: x['claim'])}"
              f" | worst: {' '.join(x['worst'] for x in v)}")
    for f in FIND[1:]:
        print(f"  kappa - {f}: {ci([r[0][f'kappa|{frac}']['rci'] - r[0][f'{f}|{frac}']['rci'] for r in runs])}")
    for f in FIND:
        print(f"{f}: excess over random per hidden skill: " + ", ".join(f"{h} {ci([r[0][f'{f}|{frac}']['per_skill'][h] for r in runs])}" for h in hid))
        for side, word in (("only", "only K active"), ("without", "K removed")):
            K = {h: np.array([left(r[1], f, h, frac, "K", side, own[h]) for r in runs]) for h in hid}
            R = {h: np.array([rand(r[1], f, h, frac, side, own[h]) for r in runs]) for h in hid}
            kn = {h: np.array([left(r[1], f, h, frac, "K", side, KNOW) for r in runs]) for h in hid}
            kr = {h: np.array([rand(r[1], f, h, frac, side, KNOW) for r in runs]) for h in hid}
            m = lambda d: np.mean([d[h] for h in hid], 0)
            print(f"  {word}: " + ", ".join(f"{h} {K[h].mean():.2f} (range {K[h].min():.2f} to {K[h].max():.2f}, random {R[h].mean():.2f})" for h in hid))
            print(f"     knowledge {m(kn).mean():.2f} (random {m(kr).mean():.2f}), K - random {ci(m(kn) - m(kr))}; skill - knowledge: " + ", ".join(f"{h} {ci(K[h] - kn[h])}" for h in hid))

M = {s: torch.load(D / f"{name}_{s}_masks.pt") for s in SEEDS}


def same(a, b):
    """Share of neurons in common, and the share expected by chance with the same number in every layer."""
    na, nb = (x.flatten(1).sum(1).double() for x in (a, b))
    return float((a & b).sum() / a.sum()), float((na * nb / a[0].numel()).sum() / a.sum())


print("\noverlap: share of neurons in common (expected by chance)")
for frac in (0.5, 0.25):
    g = lambda f, s, h: M[s][f, h]["done"][frac]
    show = lambda P: "{:.2f} ({:.2f})".format(*np.mean([same(a, b) for a, b in P], 0))
    two = [(a, b) for a in SEEDS for b in SEEDS if a < b]
    for f in FIND:
        print(f"keep {frac} {f:7s} two seeds, same hidden skill {show([(g(f, a, h), g(f, b, h)) for a, b in two for h in hid]) if two else '-'}"
              f" | same seed, two hidden skills {show([(g(f, s, a), g(f, s, b)) for s in SEEDS for a in hid for b in hid if a < b])}"
              f" | with facts, same seed {show([(g(f, s, h), g('facts', s, h)) for s in SEEDS for h in hid])}")
    print(f"keep {frac} kappa with energy, same seed {show([(g('kappa', s, h), g('energy', s, h)) for s in SEEDS for h in hid])}")
