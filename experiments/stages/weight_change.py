"""Relative weight change from the base checkpoint, by part, on the CPU. Usage: python -m experiments.stages.weight_change granite_moe

For MoE also: does an expert that is called more often change more? (rank correlation inside each layer)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from rcore.stream import Weights
from experiments.stages.run_stages import LADDERS, OUT


def part(k):
    if "router" in k or "mlp.gate.weight" in k:
        return "router"
    if ".mlp." in k or "block_sparse_moe" in k:
        return "mlp"
    return "attention" if "self_attn" in k and "norm" not in k else None


def main(name):
    _, stages = LADDERS[name]
    base = Weights(stages["base"])
    out = {}
    for s, repo in stages.items():
        if s == "base" or not (OUT / f"{name}_{s}.npz").exists():
            continue
        w, tot, exp = Weights(repo), {}, {}
        for k in base.where:
            p = part(k)
            if p is None or k not in w.where:
                continue
            a, b = (x.get(k).to(torch.bfloat16).float() for x in (base, w))
            d = b - a
            x = tot.setdefault(p, [0.0, 0.0]); x[0] += float(d.pow(2).sum()); x[1] += float(a.pow(2).sum())
            l = int(k.split(".")[2])
            if p == "mlp" and ".experts." in k:
                e = exp.setdefault(l, {}).setdefault(int(k.split("experts.")[1].split(".")[0]), [0.0, 0.0])
                e[0] += float(d.pow(2).sum()); e[1] += float(a.pow(2).sum())
            elif p == "mlp" and "block_sparse_moe" in k:
                for i, (u, v) in enumerate(zip(d.flatten(1).pow(2).sum(1).tolist(), a.flatten(1).pow(2).sum(1).tolist())):
                    e = exp.setdefault(l, {}).setdefault(i, [0.0, 0.0]); e[0] += u; e[1] += v
        r = {p: (a / b) ** 0.5 for p, (a, b) in tot.items()}
        if exp:
            z = np.load(OUT / f"{name}_{s}.npz")
            rank = lambda v: np.argsort(np.argsort(v))
            for c in ("reason", "facts"):
                cs = []
                for l, es in exp.items():
                    ch = np.array([(es[i][0] / es[i][1]) ** 0.5 for i in range(len(es))])
                    cs.append(np.corrcoef(rank(ch), rank(np.bincount(z[f"route|{c}"][l].ravel(), minlength=len(es))))[0, 1])
                r[f"corr(change, use on {c})"] = float(np.mean(cs))
            ch = np.array([[(es[i][0] / es[i][1]) ** 0.5 for i in range(len(es))] for es in exp.values()])
            r["expert change p10/p90"] = [float(q) for q in np.percentile(ch, [10, 90])]
        out[s] = r
        print(name, s, json.dumps(r), flush=True)
    (OUT / f"weights_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
