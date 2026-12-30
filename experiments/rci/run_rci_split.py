"""Remove only what the skill set K and the knowledge set F do not share. Is K-F specific to skills and F-K to knowledge?

python -m experiments.rci.run_rci_split olmoe [--hold GB]     -> results/rci/split/MODEL_{masks.pt,hits.json,dose.json}
K and F of a pair are chosen with the same score (kappa with kappa, energy with energy). Seed 901 only fixes the dose.
Resumable. Needs run_rci.py and run_rci_repeat.py results. Criteria: docs/prereg/PREREG_RCI.md. Tables: analyze_rci_split.py.
"""
import json
import sys

import numpy as np
import torch

from experiments.rci import run_rci as R
from rcore.causal import Items
from rcore.flow import at_src
from rcore.rci import like
from rcore.skills import CLUSTERS, KNOW, items

OUT = R.OUT / "split"
PILOT, SEEDS = 901, (1901, 2901, 3901, 4901, 5901)
LEVELS, DOSES, NRAND, SIDES = (0.5, 0.25), (1, .5, .25), 3, ("K-F", "F-K")


def build(lab, name):
    """Knowledge sets chosen with kappa, one per seed, same questions as the energy version."""
    p, M = OUT / f"{name}_masks.pt", lab.M
    d = torch.load(p) if p.exists() else {}
    N = M.L * M.E * M.C
    for s in (PILOT, *SEEDS):
        if s in d:
            continue
        B, names = lab.kl_rows((R.FACT,), 200, s, 6000)
        teacher = M.run(B, [None], take=at_src)[0]
        k, done = torch.ones(M.L, M.E, M.C, dtype=torch.bool), {}
        torch.manual_seed(s)
        for frac in LEVELS:
            while int(k.sum()) > int(frac * N):
                r = M.score(B, [k], 1, "kl", teacher)[0]
                k = R.cut((r["abs"] + r["second"])[0], k, max(int(k.sum() * (1 - R.RATE)), int(frac * N)))
            done[frac] = k.clone()
        d[s] = done
        R.save(d, p)
        lab.lap(f"seed {s}: knowledge set chosen with kappa")


def some(m, n, seed):
    """n random members of m; a smaller n gives a subset of a larger one."""
    at = m.flatten().nonzero()[:, 0]
    out = torch.zeros_like(m)
    out.view(-1)[at[torch.randperm(len(at), generator=torch.Generator().manual_seed(seed))[:n]]] = True
    return out


def pieces(name, s, kf):
    """{(finder, hidden, level, dose, side): neurons to remove}"""
    m = torch.load(R.OUT / f"{name}_masks.pt" if s == PILOT else R.OUT / f"repeat/{name}_{s}_masks.pt")
    out = {}
    for f in ("kappa", "energy"):
        for h in [h for (g, h) in m if g == "kappa"]:
            for lv in LEVELS:
                K, F = m[f, h]["done"][lv], kf[s][lv] if f == "kappa" else m["facts", h]["done"][lv]
                D = {"K-F": K & ~F, "F-K": F & ~K, "both": K & F}
                n = min(int(D[x].sum()) for x in SIDES)
                for q in DOSES:
                    for i, (x, v) in enumerate(D.items()):
                        out[f, h, lv, q, x] = some(v, min(int(n * q), int(v.sum())), s * 10 + i)
    return out


def left(H, full, key, fams, I):
    v = []
    for x in fams:
        ok = np.array(full[x]) == 1
        c = np.array([1 / len(o) for _, o, _ in I[x]])[ok]
        v.append(((np.array(H[key][x])[ok] - c) / (1 - c)).mean())
    return float(np.mean(v))


def test(lab, name, s, dose=None):
    """dose None: the pilot, every dose, no random sets."""
    p, M = OUT / f"{name}_hits.json", lab.M
    H, I = json.loads(p.read_text()) if p.exists() else {}, items(200)
    P = pieces(name, s, torch.load(OUT / f"{name}_masks.pt"))
    for hn, (hid, fams) in enumerate(lab.cl.items()):
        T = Items(M.tok, {f: I[f] for f in fams + KNOW}, 12000)
        todo = {}
        for (f, h, lv, q, x), m in P.items():
            main = dose is not None and [lv, q] == list(dose)
            if h != hid or (x == "both" and not main) or (dose is None and f != "kappa"):
                continue
            key = f"{s}|{f}|{h}|{lv}|{q}|{x}"
            todo[key] = ~m
            if main and x != "both":
                for i in range(NRAND):
                    todo[f"{key}|R{i}"] = ~like(m, s * 1000 + hn * 100 + (f == "energy") * 50 + SIDES.index(x) * 10 + i)
        todo = [(k, v) for k, v in todo.items() if k not in H]
        step = max(1, int(5e9 // (sum(b["ids"].numel() for b in T.batches) * M.cfg.hidden_size * 2)))
        for i in range(0, len(todo), step):
            part = todo[i:i + step]
            res = M.run(T.batches, [v for _, v in part], take=lambda b, h: M.totals(b, at_src(b, h)).argmax(1).tolist())
            for (k, _), r1 in zip(part, res):
                h = {f: [0] * len(v) for f, v in T.items.items()}
                for b, r in zip(T.batches, r1):
                    for (f, j, _), a in zip(b["key"], r):
                        h[f][j] = int(a == T.items[f][j][2])
                H[k] = h
            R.save(H, p, lambda o, q: q.write_text(json.dumps(o)))
        lab.lap(f"seed {s}, hidden {hid}: {len(todo)} cuts tested")


def choose(name, cl):
    p = OUT / f"{name}_dose.json"
    H, full, I = json.loads((OUT / f"{name}_hits.json").read_text()), json.loads((R.OUT / f"{name}_hits.json").read_text()), items(200)
    harm = {}
    for lv in LEVELS:
        for q in DOSES:
            harm[f"{lv}|{q}"] = float(np.mean([1 - left(H, full[f"full|{h}"], f"{PILOT}|kappa|{h}|{lv}|{q}|{x}", F, I) for h, v in cl.items() for x in SIDES for F in (v, KNOW)]))
    best = min(harm, key=lambda k: abs(harm[k] - .5))
    p.write_text(json.dumps(dict(harm=harm, dose=[float(x) for x in best.split("|")]), indent=1))
    print("mean harm in the pilot", {k: round(v, 2) for k, v in harm.items()}, "-> main dose", best, flush=True)
    return [float(x) for x in best.split("|")]


if __name__ == "__main__":
    a = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    lab = R.Lab(a[0], float(a[a.index("--hold") + 1]) if "--hold" in a else 8.0)
    build(lab, a[0])
    test(lab, a[0], PILOT)
    dose = choose(a[0], lab.cl)
    for s in SEEDS:
        test(lab, a[0], s, dose)
