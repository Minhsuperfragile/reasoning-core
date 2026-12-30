"""Step 2: is there a shared reasoning core? Cut step by step while one skill is hidden, then test on that skill.

python -m experiments.core.run_core build    masks -> results/core/masks.pt   (finished masks are skipped)
python -m experiments.core.run_core test     answers -> results/core/hits.json (finished arms are skipped)
"""
import json
import os
import sys
import time

import torch

from rcore.causal import CLUSTERS, Items, Model, calib_items, shrink, test_items, top_per_layer
from experiments.core.run_core_scores import OUT, REPO

KEEP = (0.5, 0.25)
ALL = tuple(CLUSTERS)
SETS = {"all": ALL, "facts": None, **{f"no_{c}": tuple(x for x in ALL if x != c) for c in ALL},
        # built from skills that do not overlap; `half1_again` repeats half1 on new questions (noise level)
        "half1": ("logic", "lookup"), "half2": ("maths", "state", "count"), "half1_again": ("logic", "lookup")}
FACTS = ("capital", "sciq_closed")


def save(obj, path, f):
    tmp = path.with_suffix(".tmp")
    f(obj, tmp)
    os.replace(tmp, path)


def like(mask, out_of, seed):
    """Random neurons from `out_of`, the same number per layer as `mask`."""
    g = torch.Generator().manual_seed(seed)
    r = torch.zeros_like(mask)
    for l in range(len(mask)):
        ix = out_of[l].nonzero()[:, 0]
        n = int(mask[l].sum())
        assert n <= len(ix)
        r[l, ix[torch.randperm(len(ix), generator=g)[:n]]] = True
    return r


def main(step):
    torch.cuda.set_per_process_memory_fraction(0.8)
    t0 = time.time()
    lap = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)
    M = Model(REPO)
    d = torch.load(OUT / "scores.pt")
    for m, x in zip(M.mlps, d["mu"]):
        m.mu = x.cuda()
    pm, ph = OUT / "masks.pt", OUT / "hits.json"
    masks = torch.load(pm) if pm.exists() else {}
    if step == "build":
        for name, cl in SETS.items():
            if name in masks:
                continue
            seed = 555 if name == "half1_again" else 901
            if cl is None:
                fams, groups = {"sciq_closed": calib_items(216, seed)["sciq_closed"]}, [("sciq_closed",)]
            else:
                c = calib_items(48, seed)
                groups = [CLUSTERS[x] for x in cl]
                fams = {f: c[f][:24] for g in groups for f in g}
            masks[name] = shrink(M, Items(M.tok, fams, 1100), groups, "mean", KEEP)
            save(masks, pm, torch.save)
            lap(f"{name}: {sum(map(len, fams.values()))} questions")
        return
    hits = json.loads(ph.read_text()) if ph.exists() else {}
    items = test_items()
    cache = {}

    def run(name, keep, fams):
        if name in hits:
            return
        fams = tuple(fams)
        if fams not in cache:
            cache[fams] = Items(M.tok, {f: items[f] for f in fams}, 8000)
        hits[name] = M.test(cache[fams], keep)
        save(hits, ph, lambda o, p: p.write_text(json.dumps(o)))
        lap(f"{name:28s}" + " ".join(f"{f}={sum(v) / len(v):.2f}" for f, v in hits[name].items()))

    every = tuple(items)
    run("full", None, every)
    g = torch.Generator().manual_seed(0)
    for k in KEEP:
        S = {n: m[k] for n, m in masks.items()}
        K = S["facts"]
        for c in ALL:  # hidden skill c
            fams = CLUSTERS[c] + FACTS
            s = S[f"no_{c}"]
            shared = s & K
            run(f"{k}|no_{c}", s, fams)
            for seed in (0, 1):
                run(f"{k}|no_{c}:shared+random{seed}", shared | like(s & ~K, ~shared, seed), fams)
        for n in ("all", "facts", "half1", "half2"):
            run(f"{k}|{n}", S[n], every)
        run(f"{k}|energy", top_per_layer(d["energy"], k), every)
        run(f"{k}|random", top_per_layer(torch.rand(K.shape, generator=g), k), every)
    k = 0.5  # removal from the untouched model
    S = {n: m[k] for n, m in masks.items()}
    K = S["facts"]
    r, f = S["all"] & ~K, K & ~S["all"]
    run("cut|reasoning-only", ~r, every)
    run("cut|facts-only", ~f, every)
    for seed in (0, 1):
        run(f"cut|random{seed}", ~like(r, torch.ones_like(r), seed), every)
    for c in ALL:
        r = S[f"no_{c}"] & ~K
        run(f"cut|no_{c}", ~r, CLUSTERS[c] + FACTS)
        run(f"cut|no_{c}:random", ~like(r, torch.ones_like(r), 0), CLUSTERS[c] + FACTS)


if __name__ == "__main__":
    main(sys.argv[1])
