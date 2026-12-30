"""Tables for RCI. python -m experiments.rci.analyze_rci toy | granite | olmoe      (valid and test parts are printed if present)"""
import json
import sys

import numpy as np
import torch
from scipy.stats import rankdata

from rcore.rci import excess, g_draws, parts, rci, selective
from rcore.paths import RESULTS
from rcore.skills import CLUSTERS, KNOW, items

OUT = RESULTS / "rci"
show = lambda v: f"{v:+.2f}"


def toy():
    print("network    finder    core   shared  blocked by knowledge  selective  median RCI")
    for kind in ("core", "separate", "copies", "generic"):
        R = [json.loads(x) for x in open(OUT / f"toy3_{kind}.jsonl")]
        for f in ("planted", "bound", "mean", "min"):
            print(f"{kind:10s} {f:8s} {sum(r[f]['core'] for r in R):3d}/{len(R)} {sum(r[f]['shared'] for r in R):5d}/{len(R)} {sum(r[f]['generic'] for r in R):8d}/{len(R)} {sum(r[f]['selective'] for r in R):12d}/{len(R)} {np.median([r[f]['rci'] for r in R]):+17.2f}")


def corr(a, b):  # rank correlation over the last axis
    a, b = (rankdata(x, axis=-1) for x in (a, b))
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1)).clip(1e-12)


def valid(name, B=2000):
    d = torch.load(OUT / f"{name}_valid.pt")
    P = ("C", "first", "fish", "old", "energy", "C_intact", "old_intact")
    print("already cut    KL    groups | " + " ".join(f"{p:>10s}" for p in P) + " | C - old              C - energy")
    for which in ("short + worked", "short only"):
        print(which)
        for key, r in d.items():
            if key == "intact":
                continue
            use = [i for i, (f, k) in enumerate(r["names"]) if which != "short only" or k == 0]
            F = r["fams"]
            pool = lambda v: np.stack([v[:, [i for i in use if r["names"][i][0] == f]].sum(1).numpy() for f in F])  # families, groups
            real = pool(r["real"])
            get = {p: pool(r["pred"][p]) if p in ("C", "first", "fish", "energy") else r["pred"]["old"].T.numpy() if p == "old"
                   else pool(r["intact"]["C"]) if p == "C_intact" else r["intact"]["old"].T.numpy() for p in P}
            obs = {p: corr(v, real).mean() for p, v in get.items()}
            g = np.random.default_rng(0); n = real.shape[1]
            ix = g.integers(n, size=(B, n))
            bs = {p: np.array([corr(get[p][:, i], real[:, i]).mean() for i in ix]) for p in ("C", "old", "energy")}
            dif = lambda q: f"{obs['C'] - obs[q]:+.2f} [{np.quantile(bs['C'] - bs[q], .025):+.2f},{np.quantile(bs['C'] - bs[q], .975):+.2f}]"
            print(f"{key[0]:7s}{key[1]:4.0%} {float(r['base'].mean()):7.3f} {n:6d}   | " + " ".join(f"{obs[p]:+10.2f}" for p in P) + f" | {dif('old')}   {dif('energy')}")


def families(name, frac="0.5"):
    """Chance-corrected accuracy on every hidden family with only K active, and the RCI when a random set below guessing counts as 0."""
    H, I = json.loads((OUT / f"{name}_hits.json").read_text()), items(200)
    F = [(h, f) for h in CLUSTERS if f"full|{h}" in H for f in H[f"full|{h}"] if f in CLUSTERS[h]]
    print(f"only K active, keep {frac} (0 guessing, 1 untouched), questions the untouched model gets right; cautious RCI = min over skills of G(K) - max(0, G(random))")
    print("finder   " + " ".join(f"{f:>7s}" for _, f in F) + "   cautious RCI [95%]")
    for f in dict.fromkeys(k.split("|")[0] for k in H if "|K|" in k):
        def suf(h, x, tag):
            ok = np.array(H[f"full|{h}"][x]) == 1
            c = np.array([1 / len(o) for _, o, _ in I[x]])[ok]
            return parts(np.array(H[f"{f}|{h}|{frac}|{tag}|only"][x])[ok], np.array(H[f"{f}|{h}|{frac}|{tag}|without"][x])[ok], c)[1]
        res = []
        for h in dict.fromkeys(h for h, _ in F):
            fam = [x for x in H[f"full|{h}"] if x in CLUSTERS[h]]
            g = np.random.default_rng(3)
            R = sorted({k.split("|")[3] for k in H if k.startswith(f"{f}|{h}|{frac}|R")})
            Gk, Gr = np.zeros(2001), np.zeros((len(R), 2001))
            for x in fam:
                ok = np.flatnonzero(np.array(H[f"full|{h}"][x]) == 1)
                c = np.array([1 / len(o) for _, o, _ in I[x]])
                ix = np.vstack([ok, ok[g.integers(len(ok), size=(2000, len(ok)))]])
                val = lambda t: np.minimum.reduce(parts(np.array(H[f"{f}|{h}|{frac}|{t}|only"][x])[ix], np.array(H[f"{f}|{h}|{frac}|{t}|without"][x])[ix], c[ix])) / len(fam)
                Gk += val("K")
                Gr += np.stack([val(r) for r in R])
            pick = np.vstack([np.arange(len(R)), g.integers(len(R), size=(2000, len(R)))])
            res.append(Gk - np.maximum(0, np.take_along_axis(Gr.T, pick, 1).mean(1)))
        m = np.min(res, 0)
        print(f"{f:8s} " + " ".join(f"{suf(h, x, 'K'):7.2f}" for h, x in F) + f"   {m[0]:+.2f} [{np.quantile(m[1:], .025):+.2f},{np.quantile(m[1:], .975):+.2f}]")


def test(name):
    H, I = json.loads((OUT / f"{name}_hits.json").read_text()), items(200)
    keys = [k.split("|") for k in H if "|K|only" in k]
    finders, fracs = list(dict.fromkeys(k[0] for k in keys)), sorted({k[2] for k in keys}, reverse=True)
    out = {}
    for frac in fracs:
        for f in finders:
            res, spec, sel, line = {}, {}, {}, []
            for h in [c for c in CLUSTERS if f"{f}|{c}|{frac}|K|only" in H]:
                full = H[f"full|{h}"]
                at = lambda tag, side, F: np.concatenate([np.array(H[f"{f}|{h}|{frac}|{tag}|{side}"][x])[np.array(full[x]) == 1] for x in F])
                opt = lambda F: np.concatenate([np.array([1 / len(o) for _, o, _ in I[x]])[np.array(full[x]) == 1] for x in F])
                num = lambda F: np.concatenate([np.full(sum(full[x]), i) for i, x in enumerate(F)])
                F = [x for x in full if x in CLUSTERS[h]]
                R = sorted({k.split("|")[3] for k in H if k.startswith(f"{f}|{h}|{frac}|R")})
                pair = lambda t, F: (at(t, "only", F), at(t, "without", F))
                c, fam = opt(F), num(F)
                res[h] = excess(pair("K", F), [pair(r, F) for r in R], c, fam, seed=len(res))
                sel[h] = selective(g_draws(pair("K", F), c, fam, seed=9), g_draws(pair("K", KNOW), opt(KNOW), num(KNOW), seed=10))
                by = lambda t, F: np.mean([parts(*(x[num(F) == i] for x in pair(t, F)), opt(F)[num(F) == i]) for i in range(len(F))], 0)
                k, r = by("K", F), np.mean([by(r, F) for r in R], 0)
                kn, rn = by("K", KNOW), np.mean([by(r, KNOW) for r in R], 0)
                g, cn, fn = np.random.default_rng(1), opt(KNOW), num(KNOW)
                loss = np.zeros(2000)
                for i in range(len(KNOW)):
                    q = np.flatnonzero(fn == i); ix = q[g.integers(len(q), size=(2000, len(q)))]
                    one = lambda t: ((1 - at(t, "without", KNOW)) / (1 - cn))[ix].mean(1)
                    loss += (one("K") - np.mean([one(r) for r in R], 0)) / len(KNOW)
                spec[h] = float(np.quantile(loss, .05))
                line.append(f"    {h:7s} excess {show(res[h][0])} low {show(np.quantile(res[h][1], .05))} | only K {k[1]:.2f} random {r[1]:.2f} | lost without K {k[2]:.2f} random {r[2]:.2f}"
                            f" | knowledge: only K {kn[1]:.2f}, lost without K {kn[2]:.2f} random {rn[2]:.2f} | more than knowledge {show(sel[h][0])} low {show(sel[h][1])}")
            r = rci(res)
            pick = all(v[1] > 0 for v in sel.values())
            claim = r["core"] and pick and not any(v > 0 for v in spec.values())
            gen = any(v > 0 for v in spec.values())
            out[f"{f}|{frac}"] = dict(r, knowledge_hit=gen, selective=pick, claim=claim, per_skill={h: float(v[0]) for h, v in res.items()})
            print(f"keep {frac} {f:7s} RCI {show(r['rci'])} [{show(r['ci'][0])},{show(r['ci'][1])}] worst {r['worst']:7s} shared={r['core']} knowledge hurt more than random={gen} selective={pick} CORE={claim}")
            print("\n".join(line))
    (OUT / f"{name}_rci.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "toy":
        toy()
    else:
        if (OUT / f"{a}_valid.pt").exists():
            valid(a)
        if (OUT / f"{a}_hits.json").exists():
            test(a)
            families(a, "0.5"); families(a, "0.25")
