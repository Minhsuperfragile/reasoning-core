"""Small transformers with a planted reasoning core, without one, and trained normally: does RCI tell them apart?
Criteria: PREREG_TCORE.md. Report: README section 11.

python run_tcore.py train   KIND[,KIND...] SEED...   [--leak 0.01] [--device cuda]   -> models/tcore/LABEL_SEED.pt
python run_tcore.py measure KIND[,KIND...] SEED...                                   -> results/tcore/LABEL_SEED.json (+ _masks.pt)
python run_tcore.py all     KIND[,KIND...] SEED...   train, then measure
python run_tcore.py show    [--first 10]                                             -> results/tcore/tables.txt
KIND: routed, shared, split, plain. LABEL = KIND, or KIND-leakX with --leak. A model or result that exists is not redone.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tcore.data import SKILLS, TASKS, World
from tcore.find import KEEP, choose, mean_acts, right, score, teacher, verdict
from tcore.model import load, save
from tcore.train import KINDS, label, planted, train

ROOT = Path(__file__).parent
MODELS, OUT = ROOT / "models/tcore", ROOT / "results/tcore"
MIN_ACC = 0.9  # a model below this on any task did not learn and is left out (PREREG_TCORE.md)


def do_train(kind, seed, a):
    p = MODELS / f"{label(kind, a.leak)}_{seed}.pt"
    if p.exists():
        return print(f"{p.name} exists")
    MODELS.mkdir(parents=True, exist_ok=True)
    net, meta = train(kind, seed, a.device, leak=a.leak, max_steps=a.steps, workers=a.workers)
    save(p, net, **meta)


def do_measure(kind, seed, a):
    name = f"{label(kind, a.leak)}_{seed}"
    out = OUT / f"{name}.json"
    if out.exists():
        return print(f"{out.name} exists")
    t0, dev = time.time(), a.device
    net, meta = load(MODELS / f"{name}.pt", dev)
    for prm in net.parameters():
        prm.requires_grad_(False)
    world = World()
    test = world.batch(world.items(400, 777, "test"))  # facts: every fact once
    cal = world.batch(world.items(256, 901, "train", SKILLS))
    mu = mean_acts(net, world.batch(world.items(200, 555, "train")), dev)
    p0 = teacher(net, cal, dev)
    L, C = net.c.layers, net.c.C
    every = torch.ones(L, C, dtype=torch.bool, device=dev)
    right_of = lambda m: right(net, test, m, mu, dev)
    full, task, kind_ = right_of(every), test["task"].numpy(), test["kind"].numpy()
    acc = [round(float(full[task == t].mean()), 3) for t in range(len(TASKS))]
    res = dict(label=label(kind, a.leak), kind=kind, seed=seed, leak=a.leak, acc=acc, steps=meta["steps"], trained=min(acc) >= MIN_ACC)
    masks = {}
    if res["trained"]:
        for how in ("planted", "kappa", "energy"):
            per = {}
            for s in range(len(SKILLS)):
                vis = [v for v in range(len(SKILLS)) if v != s]
                P = planted(kind, L, C, s).to(dev)
                sets = {"P": P} if how == "planted" else choose(net, cal, mu, p0, vis, how, dev)
                for frac, k in sets.items():
                    masks[how, frac, s] = k.cpu()
                    per.setdefault(frac, {})[s] = score(right_of, k, full, task, kind_, P, s)
                print(f"{name} {how} hidden {SKILLS[s]} {time.time() - t0:.0f}s", flush=True)
            for frac, v in per.items():
                res[f"{how}|{frac}"] = verdict(v)
    res["sec"] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(masks, OUT / f"{name}_masks.pt")
    out.write_text(json.dumps(res, indent=1))
    print(name, "acc", acc, *(f"| {k} RCI {v['rci']:+.2f} {v['ok']}" for k, v in res.items() if "|" in k), flush=True)


def welch(a, b):
    from scipy.stats import ttest_ind
    ci = ttest_ind(a, b, equal_var=False).confidence_interval(.95)
    return float(np.mean(a) - np.mean(b)), float(ci.low), float(ci.high)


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
    lines += ["", "Accuracy of the untouched models (mean over trained seeds): " + " ".join(TASKS)]
    for lab in labels:
        ok = [r["acc"] for r in R if r["label"] == lab and r["trained"]]
        if ok:
            lines.append(f"  {lab:16s} " + " ".join(f"{x:.2f}" for x in np.mean(ok, 0)) + f"   steps {np.mean([r['steps'] for r in R if r['label'] == lab]):.0f}")
    text = "\n".join(lines)
    print(text)
    (OUT / "tables.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("train", "measure", "all", "show"))
    ap.add_argument("kinds", nargs="?", default="")
    ap.add_argument("seeds", nargs="*", type=int)
    ap.add_argument("--leak", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--first", type=int, default=10)
    a = ap.parse_args()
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
