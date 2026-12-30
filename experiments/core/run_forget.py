"""Remove knowledge step by step while protecting skills and writing.

Each step drops 4% of all neurons: those that rank high for knowledge and low for both skills and text.
python -m experiments.core.run_forget check   gradient with recomputation equals the direct one; memory use
python -m experiments.core.run_forget build   removal masks -> results/core/forget_masks.pt
python -m experiments.core.run_forget test    answers       -> results/core/forget_hits.json
"""
import json
import re
import sys
import time

import torch

from rcore.causal import CLUSTERS, Items, Model, calib_items, cluster_rank, pct, test_items, text_rows, top
from rcore.stream import qa
from experiments.core.run_core import ALL, FACTS, like, save
from experiments.core.run_core_scores import OUT, REPO

STEP, LAST = 0.04, 10
TEST_AT = (2, 4, 6, 8, 10)  # steps, i.e. 8% ... 40% removed
SETS = {"all": ALL, "half1": ("logic", "lookup"), "half2": ("maths", "state", "count")}
GEN = ("capital", "order", "hop", "arith", "word", "count")
CELLS = 1200


def said(text, gold):
    return bool(re.search(rf"(?<!\w){re.escape(gold.lower())}(?!\w)", text.lower().split("question:")[0]))


def main(step):
    torch.cuda.set_per_process_memory_fraction(0.45)  # other programs share this GPU
    t0 = time.time()
    lap = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)
    M = Model(REPO)
    for m, x in zip(M.mlps, torch.load(OUT / "scores.pt")["mu"]):
        m.mu = x.cuda()
    N = M.L * M.C
    cal = calib_items(108, 901)
    if step == "check":
        import rcore.causal as rc
        T = Items(M.tok, {f: cal[f][:2] for f in ("arith", "sciq_closed")}, 300)
        a = M.attribute(T, (1.0,))
        rc.checkpoint = lambda f, x, use_reentrant: f(x)
        b = M.attribute(T, (1.0,))
        lap(f"largest relative difference {max(float((a[f][1] - b[f][1]).abs().max() / b[f][1].max()) for f in a):.1e}")
        return
    pm, ph = OUT / "forget_masks.pt", OUT / "forget_hits.json"
    masks = torch.load(pm) if pm.exists() else {}
    if step == "build":
        text = {c: text_rows(M.tok, c, "A", 128)[:64] for c in ("reason", "facts")}
        for name, cl in SETS.items():
            if len(masks.get(name, [])) == LAST:
                continue
            groups = [CLUSTERS[c] for c in cl]
            T = Items(M.tok, {f: cal[f][:24] for g in groups for f in g} | {"sciq_closed": cal["sciq_closed"]}, CELLS)
            gone = torch.zeros(M.L, M.C, dtype=torch.bool)
            masks[name] = []
            for i in range(LAST):
                M.set_keep(~gone)
                att = M.attribute(T, (1.0,))
                tx = {c: pct(M.attribute_text(r)) for c, r in text.items()}
                skill = pct(sum(cluster_rank(att, g, 1) for g in groups))
                know = pct(pct(att["sciq_closed"][1]) + tx["facts"])
                d = (know - torch.maximum(skill, tx["reason"])).masked_fill(gone, -9.0)
                gone = gone | top(d, round((i + 1) * STEP * N) - int(gone.sum()))
                masks[name].append(gone.clone())
                lap(f"{name}: step {i + 1}, removed {float(gone.float().mean()):.2f}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            save(masks, pm, torch.save)
        return
    hits = json.loads(ph.read_text()) if ph.exists() else {}
    items = {f: v if f in FACTS else v[:100] for f, v in test_items().items()}
    text = {c: text_rows(M.tok, c, "C", 128)[:48] for c in ("reason", "facts")}
    gen = [(f, qa(q), o[g]) for f in GEN for q, o, g in items[f][:32]]
    gen.sort(key=lambda x: len(x[1]))
    enc = [M.tok(q, add_special_tokens=False)["input_ids"] for _, q, _ in gen]
    cache = {}

    def run(name, gone, fams, full=True):
        if name in hits:
            return
        if fams not in cache:
            cache[fams] = Items(M.tok, {f: items[f] for f in fams}, 6000)
        keep = None if gone is None else ~gone
        r = dict(hit=M.test(cache[fams], keep))
        if full:
            r["loss"] = {c: M.text_loss(x, keep) for c, x in text.items()}
            r["wrote"] = {f: [] for f in GEN}
            for (f, _, g), a in zip(gen, M.write(enc, keep)):
                r["wrote"][f].append([int(said(a, g)), a])
        hits[name] = r
        save(hits, ph, lambda o, p: p.write_text(json.dumps(o)))
        lap(f"{name:14s}" + " ".join(f"{f}={sum(v) / len(v):.2f}" for f, v in r["hit"].items()))
        if full:
            print("      writes " + " ".join(f"{f}={sum(x[0] for x in v) / len(v):.2f}" for f, v in r["wrote"].items()), {c: round(x, 2) for c, x in r["loss"].items()}, flush=True)

    every = tuple(items)
    run("full", None, every)
    for i in TEST_AT:
        run(f"all|{i}", masks["all"][i - 1], every)
    for i in TEST_AT:
        run(f"random0|{i}", like(masks["all"][i - 1], torch.ones_like(masks["all"][0]), 0), every)
    for h, other in (("half1", "half2"), ("half2", "half1")):  # score only the skills that were NOT protected
        for i in TEST_AT:
            run(f"{h}|{i}", masks[h][i - 1], tuple(f for c in SETS[other] for f in CLUSTERS[c]) + FACTS, False)
    for i in TEST_AT:
        run(f"random1|{i}", like(masks["all"][i - 1], torch.ones_like(masks["all"][0]), 1), every)


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    main(sys.argv[1])
