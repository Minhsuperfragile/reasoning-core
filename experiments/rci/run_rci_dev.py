"""Choose how kappa removes neurons, before any hidden skill is tested. Only skills that are NOT hidden are looked at, on new questions.

python -m experiments.rci.run_rci_dev [granite]     -> results/rci/dev/granite_{masks.pt,dev.json}
"""
import json
import sys

import numpy as np
import torch

from experiments.rci import run_rci as R
from rcore.causal import Items
from rcore.flow import at_src
from rcore.skills import items

HOW = {"bound0": ("bound", "mean", 0, .12), "bound.25": ("bound", "mean", .25, .12), "bound.5": ("bound", "mean", .5, .12), "bound1": ("bound", "mean", 1, .12),
       "slow0": ("signed", "mean", 0, .04), "old": None}

if __name__ == "__main__":
    name, hid = sys.argv[1] if len(sys.argv) > 1 else "granite", "logic"
    lab = R.Lab(name, 6)
    R.OUT, R.KEEP = R.OUT / "dev", (0.7, 0.5)
    R.build(lab, name, HOW, [hid])
    d, M = torch.load(R.OUT / f"{name}_masks.pt"), lab.M
    for k, v in d.items():
        print(k, "KL (margin for old) on its own questions, round by round:", [round(float(np.mean(list(x.values()))), 2) for x in v["log"]])
    fams = sum((v for c, v in lab.cl.items() if c != hid), ()) + (R.FACT,)
    T = Items(M.tok, {f: v[:60] for f, v in items(60, 777).items() if f in fams}, 6000)
    arms = {"full": None} | {f"{f}|{k}": d[f, hid]["done"][k] for f in HOW for k in R.KEEP}
    out = {}
    for (k, _), res in zip(arms.items(), M.run(T.batches, list(arms.values()), take=lambda b, h: M.totals(b, at_src(b, h)).argmax(1).tolist())):
        h = {f: [] for f in fams}
        for b, r in zip(T.batches, res):
            for (f, j, _), a in zip(b["key"], r):
                h[f].append((a == T.items[f][j][2], 1 / len(T.items[f][j][1])))
        s = {f: float(np.mean([x[0] for x in v]) - np.mean([x[1] for x in v])) / (1 - float(np.mean([x[1] for x in v]))) for f, v in h.items()}
        out[k] = s
        print(f"{k:14s} skills {np.mean([s[f] for f in fams[:-1]]):+.2f}  knowledge {s[R.FACT]:+.2f} | " + " ".join(f"{f}={v:.2f}" for f, v in s.items()))
    (R.OUT / f"{name}_dev.json").write_text(json.dumps(out, indent=1))
