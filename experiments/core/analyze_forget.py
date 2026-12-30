"""Tables for the knowledge-removal test. Same score and intervals as analyze_core.py. Usage: python -m experiments.core.analyze_forget"""
import json

import numpy as np
import torch

from experiments.core import analyze_core as A
from rcore.causal import CLUSTERS
from experiments.core.run_core import FACTS, OUT
from experiments.core.run_forget import GEN, SETS, STEP, TEST_AT

R = json.loads((OUT / "forget_hits.json").read_text())
A.H = {k: v["hit"] for k, v in R.items()}
A.FULL = {f: np.mean(v) for f, v in A.H["full"].items()}
SK = [f for c in CLUSTERS.values() for f in c]
RND = lambda i: [f"random0|{i}", f"random1|{i}"]

if __name__ == "__main__":
    print("untouched", {f: round(float(v), 2) for f, v in A.FULL.items()}, {c: round(x, 2) for c, x in R["full"]["loss"].items()})
    print("\nremoved   capital sciq  skills reading copy | " + " ".join(f"{c:7s}" for c in CLUSTERS) + "| skills minus random      facts minus random")
    for i in TEST_AT:
        for n, a in (("chosen", [f"all|{i}"]), ("random", RND(i))):
            v = [A.score(a, [f]) for f in FACTS] + [A.score(a, SK), A.score(a, ["sciq_open"]), A.score(a, ["copy"])]
            print(f"{i * STEP:.0%} {n:7s}" + "  ".join(f"{x:.2f}" for x in v) + "    | " + "   ".join(f"{A.score(a, f):.2f}" for f in CLUSTERS.values()) +
                  (f"  | {A.diff(a, RND(i), SK)}  {A.diff(a, RND(i), FACTS)}" if n == "chosen" else ""))
    print("\nskills that were NOT protected (average of the two half-protected builds), minus random")
    for i in TEST_AT:
        P = []
        for h, o in (("half1", "half2"), ("half2", "half1")):
            P.append(([f"{h}|{i}"], RND(i), [f for c in SETS[o] for f in CLUSTERS[c]]))
        print(f"{i * STEP:.0%}  unprotected {np.mean([A.score(a, f) for a, _, f in P]):.2f}  random {np.mean([A.score(b, f) for _, b, f in P]):.2f}  {A.avg_diff(P)}  | " +
              " ".join(f"{c}={A.score([f'{h}|{i}'], CLUSTERS[c]):.2f}" for h, o in (("half1", "half2"), ("half2", "half1")) for c in SETS[o]) +
              f"  | facts {np.mean([A.score(a, FACTS) for a, _, _ in P]):.2f}")
    print("\nfree writing: share of answers containing the right word; text loss (lower is better)")
    for k in ["full"] + [f"{n}|{i}" for i in TEST_AT for n in ("all", "random0", "random1")]:
        w = R[k]["wrote"]
        print(f"{k:11s}" + " ".join(f"{f}={np.mean([x[0] for x in w[f]]):.2f}" for f in GEN) + "  loss " + " ".join(f"{c}={x:.2f}" for c, x in R[k]["loss"].items()))
    for k in ["full"] + [f"all|{i}" for i in TEST_AT]:
        print(k, {f: [x[1] for x in R[k]["wrote"][f][:3]] for f in ("capital", "hop", "word")})
    M = torch.load(OUT / "forget_masks.pt")
    m = M["all"][-1]
    print("\nshare removed per layer", [round(float(x), 2) for x in m.float().mean(1)])
    a, b = M["half1"][-1], M["half2"][-1]
    print(f"half1/half2 removals overlap {float((a & b).sum() / a.sum()):.2f} (chance given layers {float((a.sum(1) * b.sum(1) / a.shape[1]).sum() / a.sum()):.2f})")
