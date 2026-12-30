"""Small transformers with a planted reasoning core, without one, and trained normally: does RCI tell them apart?
Criteria: docs/prereg/PREREG_TCORE.md. Report: docs/REPORT.md, section 11.

python -m experiments.tiny.run_tcore train   KIND[,KIND...] SEED...   [--leak 0.01] [--device cuda]   -> models/tcore/LABEL_SEED.pt
python -m experiments.tiny.run_tcore measure KIND[,KIND...] SEED...                                   -> results/tcore/LABEL_SEED.json (+ _masks.pt)
python -m experiments.tiny.run_tcore all     KIND[,KIND...] SEED...   train, then measure
python -m experiments.tiny.run_tcore overlap KIND[,KIND...] SEED...   do two skills need the same neurons?   -> results/tcore/overlap/LABEL_SEED.json
python -m experiments.tiny.run_tcore show    [--first 10]                                             -> results/tcore/tables.txt
KIND: routed, shared, split, plain. LABEL = KIND, KIND-same, KIND-half or KIND-diff with --suite (then -dX with --direct, -lX with --lookup), KIND-pX with --p (width of the planted region, default 0.25), KIND-leakX with --leak. A model or result that exists is not redone.
"""
import argparse
import json
import time

import numpy as np
import torch

from rcore.paths import ROOT
from tcore.data import DEEP, DEEP_SKILLS, GRID, SHALLOW, SKILLS, TASKS, make_world
from tcore.find import CELLS, KEEP, choose, grid_score, mean_acts, overlap, overlap_summary, right, score, teacher, verdict
from tcore.model import load, save
from tcore.train import KINDS, label, planted, train

MODELS, OUT = ROOT / "models/tcore", ROOT / "results/tcore"
MIN_ACC = 0.9  # a model below this on any task did not learn and is left out (docs/prereg/PREREG_TCORE.md)


def do_train(kind, seed, a):
    p = MODELS / f"{label(kind, a.leak, a.p, a.suite, a.direct, a.lookup)}_{seed}.pt"
    if p.exists():
        return print(f"{p.name} exists")
    MODELS.mkdir(parents=True, exist_ok=True)
    net, meta = train(kind, seed, a.device, p=a.p, leak=a.leak, max_steps=a.steps, workers=a.workers, suite=a.suite, direct=a.direct, lookup=a.lookup)
    save(p, net, **meta)


def do_measure(kind, seed, a):
    name = f"{label(kind, a.leak, a.p, a.suite, a.direct, a.lookup)}_{seed}"
    out = OUT / f"{name}.json"
    if out.exists():
        return print(f"{out.name} exists")
    t0, dev = time.time(), a.device
    net, meta = load(MODELS / f"{name}.pt", dev)
    for prm in net.parameters():
        prm.requires_grad_(False)
    world = make_world(a.suite)
    test = world.batch(world.items(400, 777, "test"))  # facts: every fact once
    cal = world.batch(world.items(256, 901, "train", world.skills))
    mu = mean_acts(net, world.batch(world.items(200, 555, "train")), dev)
    p0 = teacher(net, cal, dev)
    L, C = net.c.layers, net.c.C
    every = torch.ones(L, C, dtype=torch.bool, device=dev)
    right_of = lambda m: right(net, test, m, mu, dev)
    full, task, kind_ = right_of(every), test["task"].numpy(), test["kind"].numpy()
    acc = [round(float(full[task == t].mean()), 3) for t in range(len(TASKS))]
    res = dict(label=label(kind, a.leak, a.p, a.suite, a.direct, a.lookup), kind=kind, seed=seed, p=a.p, leak=a.leak, acc=acc, steps=meta["steps"], trained=min(acc) >= MIN_ACC)
    frozen = right_of(~every)
    res["lost_without_mlp"] = [round(float(1 - (frozen[(task == t) & (full == 1)].mean() - .25) / .75), 3) for t in range(len(TASKS))]
    if not a.suite:
        # accuracy per depth; 3-4 were never trained. Reported only: it does not decide whether a model is used
        deep = world.batch(world.items(400, 778, "deep", DEEP_SKILLS))
        fd, by = right(net, deep, every, mu, dev), {}
        for s in DEEP_SKILLS:
            for b, f, ds in ((test, full, SHALLOW), (deep, fd, DEEP)):
                for d in ds:
                    q = (b["task"].numpy() == TASKS.index(s)) & (b["depth"].numpy() == d)
                    by.setdefault(s, {})[d] = round(float(f[q].mean()), 3) if q.any() else None
        res["acc_depth"] = by
        items = world.grid(300, 779)
        grid, cell = world.batch(items), np.arange(len(items)) // (len(items) // len(GRID))
        right_grid = lambda m: right(net, grid, m, mu, dev)
        fg = right_grid(every)
        res["grid_acc"] = [round(float(fg[cell == c].mean()), 3) for c in range(len(GRID))]
    masks = {}
    if res["trained"]:
        for how in ("planted", "kappa", "energy"):
            per = {}
            for s in range(len(SKILLS)):
                vis = [v for v in range(len(SKILLS)) if v != s]
                P = planted(kind, L, C, s, a.p).to(dev)
                sets = {"P": P} if how == "planted" else choose(net, cal, mu, p0, vis, how, dev)
                for frac, k in sets.items():
                    masks[how, frac, s] = k.cpu()
                    per.setdefault(frac, {})[s] = score(right_of, k, full, task, kind_, P, s)
                    if world.skills[s] == "hop":  # the grid is made of hop questions, so only the set chosen without hop is fair
                        res[f"grid|{how}|{frac}"] = grid_score(right_grid, k, fg, cell, len(GRID), MIN_ACC, s)
                print(f"{name} {how} hidden {world.skills[s]} {time.time() - t0:.0f}s", flush=True)
            for frac, v in per.items():
                res[f"{how}|{frac}"] = verdict(v, world.skills)
    res["sec"] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(masks, OUT / f"{name}_masks.pt")
    out.write_text(json.dumps(res, indent=1))
    print(name, "acc", acc, *(f"| {k} RCI {v['rci']:+.2f} {v['ok']}" for k, v in res.items() if "|" in k and not k.startswith("grid")), flush=True)


def do_overlap(kind, seed, a):
    name = f"{label(kind, a.leak, a.p, a.suite, a.direct, a.lookup)}_{seed}"
    out = OUT / "overlap" / f"{name}.json"
    if out.exists():
        return print(f"{name} overlap exists")
    t0 = time.time()
    net, _ = load(MODELS / f"{name}.pt", a.device)
    for prm in net.parameters():
        prm.requires_grad_(False)
    world = make_world(a.suite)
    mu = mean_acts(net, world.batch(world.items(200, 555, "train")), a.device)
    torch.manual_seed(0)
    res = dict(label=label(kind, a.leak, a.p, a.suite, a.direct, a.lookup), seed=seed, N=net.c.layers * net.c.C, cells=getattr(world, "cells", CELLS),
               **{h: overlap(net, world, mu, h, a.device, cells=getattr(world, "cells", CELLS)) for h in ("kappa", "energy")})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"{name} overlap done {time.time() - t0:.0f}s", flush=True)


def overlap_lines(first, labels):
    R = [json.loads(p.read_text()) for p in sorted((OUT / "overlap").glob("*.json"))]
    R = [r for r in R if r["seed"] >= first]
    lines = ["", "Overlap: remove just enough top neurons of one skill to lose half of it. Loss elsewhere / own loss, minus random sets. 1 = same neurons, 0 = not.",
             "label            chosen by | same skill, other symbols | other skills mean (highest) | cells that could be judged"] if R else []
    for lab in labels:
        for how in ("kappa", "energy"):
            v = [x for r in R if r["label"] == lab for x in overlap_summary(r[how], r["N"], r.get("cells", CELLS))]
            total = sum(len(r[how]) for r in R if r["label"] == lab)
            tw = [x["twin"] for x in v if x["twin"] is not None]
            if v:
                lines.append(f"{lab:16s} {how:9s} | {np.mean(tw) if tw else float('nan'):25.2f} | {np.mean([x['others'] for x in v]):18.2f} ({max(x['others'] for x in v):.2f})   | {len(v)}/{total}")
    return lines


def welch(a, b):
    from scipy.stats import ttest_ind
    ci = ttest_ind(a, b, equal_var=False).confidence_interval(.95)
    return float(np.mean(a) - np.mean(b)), float(ci.low), float(ci.high)


def interval(x):
    from scipy.stats import t
    x = np.asarray(x, float)
    h = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def grid_lines(R, labels):
    """Criterion 4 of docs/prereg/PREREG_TCORE.md: does the set matter more for several steps than for one, and more than for memory?"""
    names = ["context 1", "context 2", "weights 1", "weights 2"]
    lines = ["", "2 x 2 grid, hop questions with a subject as answer; set chosen without hop. lost = lost without the set, minus random sets.",
             f"label            set           " + " ".join(f"{n:>12s}" for n in names) + "   steps: context 2 minus context 1 | source: context 2 minus weights 1"]
    for lab in labels:
        ok = [r for r in R if r["label"] == lab and r["trained"]]
        for key in ["planted|P"] + [f"{h}|{f}" for f in KEEP for h in ("kappa", "energy")]:
            v = [r[f"grid|{key}"] for r in ok if f"grid|{key}" in r]
            if not v:
                continue
            col = [[x[c]["lost_x"] for x in v if x[c]] for c in range(len(GRID))]
            out = []
            for other in (0, 2):
                d = [x[1]["lost_x"] - x[other]["lost_x"] for x in v if x[1] and x[other]]
                raw = [min(x[1]["lost"], x[other]["lost"]) for x in v if x[1] and x[other]]
                if len(d) < 2:
                    out.append("too few models")
                    continue
                m, lo, hi = interval(d)
                out.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + (" saturated" if np.mean(raw) >= .9 else " yes" if lo > 0 else " no"))
            lines.append(f"{lab:16s} {key:13s} " + " ".join(f"{np.mean(c):12.2f}" if c else f"{'-':>12s}" for c in col) + "   " + " | ".join(out))
    lines += ["", "Accuracy per depth (3 and 4 never trained; guessing 0.25), then per grid cell (" + ", ".join(names) + ")"]
    for lab in labels:
        ok = [r for r in R if r["label"] == lab and r["trained"] and r.get("acc_depth")]
        if ok:
            f = lambda s, d: np.mean([r["acc_depth"][s][str(d)] for r in ok if r["acc_depth"][s][str(d)] is not None] or [np.nan])
            lines.append(f"  {lab:16s} " + "  ".join(s + " " + " ".join(f"{f(s, d):.2f}" for d in SHALLOW + DEEP) for s in DEEP_SKILLS)
                         + "  grid " + " ".join(f"{x:.2f}" for x in np.mean([r["grid_acc"] for r in ok], 0)))
    return lines


def show(a):
    R = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    R = [r for r in R if r["seed"] >= a.first]
    labels = sorted({r["label"] for r in R}, key=lambda x: (KINDS.index(x.split("-")[0]), x))
    lines = [f"seeds >= {a.first}. core = all three conditions; conditions: 1 shared, 2 selective, 3 spares knowledge.",
             "only K / K removed: chance-corrected (0 guessing, 1 untouched). found = share of the planted set inside K.", "",
             "label            set           core | 1  2  3 | RCI med | only K: skill fact | removed, lost: skill fact | found  | not trained"]
    for lab in labels:
        rs = [r for r in R if r["label"] == lab]
        ok = [r for r in rs if r["trained"]]
        for key in ["planted|P"] + [f"{h}|{f}" for f in KEEP for h in ("kappa", "energy")]:
            v = [r[key] for r in ok if key in r]
            if not v:
                continue
            m = lambda k: np.mean([x[k] for x in v])
            n = [sum(x["ok"][i] for x in v) for i in range(3)]
            lines.append(f"{lab:16s} {key:13s} {sum(x['core'] for x in v):2d}/{len(v):<2d} | {n[0]} {n[1]} {n[2]} | {np.median([x['rci'] for x in v]):+.2f}   |"
                         f" {m('only_skill'):13.2f} {m('only_fact'):4.2f} | {m('lost_skill'):20.2f} {m('lost_fact'):4.2f} | {m('found'):.2f}   | {len(rs) - len(ok)}/{len(rs)}")
    lines += ["", "Preregistered comparison: plain - routed, knowledge left with only K (kappa), Welch 95% CI over seeds"]
    for frac in KEEP:
        get = lambda lab: [r[f"kappa|{frac}"]["only_fact"] for r in R if r["label"] == lab and r["trained"] and f"kappa|{frac}" in r]
        if len(get("plain")) > 1 and len(get("routed")) > 1:
            d, lo, hi = welch(get("plain"), get("routed"))
            word = "as separated as the planted core" if hi < .10 else "less separated than the planted core" if lo > 0 else "undecided"
            lines.append(f"  keep {frac}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {word}")
    lines += ["", "Accuracy of the untouched models (mean over trained seeds): " + " ".join(TASKS),
              "  (labels with -same or -diff: look back mix both place pick fact)"]
    for lab in labels:
        ok = [r["acc"] for r in R if r["label"] == lab and r["trained"]]
        if ok:
            lines.append(f"  {lab:16s} " + " ".join(f"{x:.2f}" for x in np.mean(ok, 0)) + f"   steps {np.mean([r['steps'] for r in R if r['label'] == lab]):.0f}")
    lines += grid_lines(R, labels)
    lines += overlap_lines(a.first, labels)
    text = "\n".join(lines)
    print(text)
    (OUT / "tables.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("train", "measure", "all", "overlap", "show"))
    ap.add_argument("kinds", nargs="?", default="")
    ap.add_argument("seeds", nargs="*", type=int)
    ap.add_argument("--leak", type=float, default=0.0)
    ap.add_argument("--p", type=float, default=0.25, help="routed, shared: share of each layer in the planted region")
    ap.add_argument("--suite", choices=("same", "half", "diff"), help="six ways to find two digits, then one shared operation table, one for three skills, or one per skill")
    ap.add_argument("--direct", type=float, default=0.0, help="with --suite: share of the skill questions in training that state the two operands")
    ap.add_argument("--lookup", type=float, default=0.0, help="with --suite: share that asks for one digit only; without it the suites hardly learn")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--first", type=int, default=10)
    a = ap.parse_args()
    assert a.suite or not (a.direct or a.lookup), "--direct and --lookup need --suite"
    if a.what == "show":
        show(a)
    else:
        for seed in a.seeds:
            for kind in a.kinds.split(","):
                assert kind in KINDS, kind
                if a.what in ("train", "all"):
                    do_train(kind, seed, a)
                if a.what in ("measure", "all"):
                    do_measure(kind, seed, a)
                if a.what == "overlap":
                    do_overlap(kind, seed, a)
