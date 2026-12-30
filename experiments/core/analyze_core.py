"""Tables for the shared-core test. Score: 0 = guessing, 1 = untouched model (below guessing counts as 0).
Intervals: 95%, resampling questions inside each family, the same draw for both arms. Usage: python -m experiments.core.analyze_core
"""
import json

import numpy as np
import torch

from rcore.causal import CLUSTERS, test_items
from rcore.evals import chance
from experiments.core.run_core import FACTS, KEEP, OUT

H = json.loads((OUT / "hits.json").read_text())
CH = chance(test_items())
FULL = {f: np.mean(v) for f, v in H["full"].items()}
B = 2000


def score(arms, fams, boot=False, seed=0):
    """Mean over families of the average of `arms`."""
    g, tot = np.random.default_rng(seed), 0
    for f in fams:
        x = np.mean([H[a][f] for a in arms], 0)
        m = x[g.integers(len(x), size=(B, len(x)))].mean(1) if boot else x.mean()
        tot = tot + np.maximum(0, (m - CH[f]) / (FULL[f] - CH[f]))
    return tot / len(fams)


def diff(a, b, fams):
    d = score(a, fams, True) - score(b, fams, True)
    return f"{score(a, fams) - score(b, fams):+.2f} [{np.quantile(d, .025):+.2f},{np.quantile(d, .975):+.2f}]"


def avg_diff(pairs):
    d = np.mean([score(a, f, True, i) - score(b, f, True, i) for i, (a, b, f) in enumerate(pairs)], 0)
    return f"{np.mean([score(a, f) - score(b, f) for a, b, f in pairs]):+.2f} [{np.quantile(d, .025):+.2f},{np.quantile(d, .975):+.2f}]"


if __name__ == "__main__":
    print("untouched", {f: round(v, 2) for f, v in FULL.items()})
    for k in KEEP:
        print(f"\n== keep {k}: score on the HIDDEN skill")
        print(f"{'hidden':8s} core  +random  facts-set  all-skills  energy  random | core-random            core-facts")
        P, Q = [], []
        for c, f in CLUSTERS.items():
            s, r = [f"{k}|no_{c}"], [f"{k}|no_{c}:shared+random{i}" for i in (0, 1)]
            o = [[f"{k}|{n}"] for n in ("facts", "all", "energy", "random")]
            P.append((s, r, f)); Q.append((s, o[0], f))
            print(f"{c:8s} {score(s, f):.2f}  {score(r, f):.2f}     " + "       ".join(f"{score(x, f):.2f}" for x in o) + f" | {diff(s, r, f)}  {diff(s, o[0], f)}")
        print("average core-random", avg_diff(P), " core-facts", avg_diff(Q))
        sk = [f for c in CLUSTERS.values() for f in c]
        for n in ("all", "half1", "half2", "facts", "energy", "random"):
            a = [f"{k}|{n}"]
            print(f"  {n:7s} facts {score(a, FACTS):.2f}  skills {score(a, sk):.2f}  reading {score(a, ['sciq_open']):.2f}  copy {score(a, ['copy']):.2f} | " + " ".join(f"{c}={score(a, f):.2f}" for c, f in CLUSTERS.items()))
        print("  facts score of the hidden-skill sets", [round(float(score([f'{k}|no_{c}'], FACTS)), 2) for c in CLUSTERS])
    print("\n== removed from the untouched model")
    sk = [f for c in CLUSTERS.values() for f in c]
    rnd = ["cut|random0", "cut|random1"]
    for n, a in dict(reasoning_only=["cut|reasoning-only"], facts_only=["cut|facts-only"], random=rnd).items():
        print(f"  {n:15s} facts {score(a, FACTS):.2f}  skills {score(a, sk):.2f} | " + " ".join(f"{c}={score(a, f):.2f}" for c, f in CLUSTERS.items()))
    for c, f in CLUSTERS.items():
        a, b = [f"cut|no_{c}"], [f"cut|no_{c}:random"]
        print(f"  hidden {c:7s} skill {score(a, f):.2f} (random {score(b, f):.2f})  facts {score(a, FACTS):.2f} (random {score(b, FACTS):.2f})")
    M = torch.load(OUT / "masks.pt")
    print("\n== same neurons?  share of A also in B (chance = fraction kept)")
    for k in KEEP:
        S = {n: m[k] for n, m in M.items()}
        o = lambda a, b: float((S[a] & S[b]).sum() / S[a].sum())
        print(f"  keep {k}: half1/half1_again {o('half1', 'half1_again'):.2f}  half1/half2 {o('half1', 'half2'):.2f}  half1/facts {o('half1', 'facts'):.2f}  half2/facts {o('half2', 'facts'):.2f}  all/facts {o('all', 'facts'):.2f}")
        both = S["half1"] & S["half1_again"]
        q = lambda x: float((both & ~S["facts"] & x).sum() / (both & ~S["facts"]).sum())
        print(f"     of the stable half1 neurons outside the facts set, {q(S['half2']):.2f} are in half2; per-layer share kept (all): {[round(float(x), 2) for x in S['all'].float().mean(1)]}")
