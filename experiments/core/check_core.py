"""Two extra checks: neuron overlap against a chance level that respects the layer profile, and free text from the cut model."""
import numpy as np
import torch

from experiments.core.analyze_core import CLUSTERS, FACTS, avg_diff, diff
from rcore.causal import Model
from rcore.stream import qa
from experiments.core.run_core import KEEP, OUT, REPO

M = torch.load(OUT / "masks.pt")
for k in KEEP:
    S = {n: m[k] for n, m in M.items()}
    def line(a, b, base=None):
        base = torch.ones_like(S[a]) if base is None else base  # compare only inside `base`
        A, B = S[a] & base, S[b] & base
        n = base.sum(1).clamp_min(1).double()
        return f"{float((A & B).sum() / A.sum()):.2f} (chance {float((A.sum(1) * B.sum(1) / n).sum() / A.sum()):.2f})"
    out = ~S["facts"]
    print(f"keep {k}: half1/again {line('half1', 'half1_again')}  half1/half2 {line('half1', 'half2')}  all/facts {line('all', 'facts')}")
    print(f"   outside the facts set: half1/again {line('half1', 'half1_again', out)}  half1/half2 {line('half1', 'half2', out)}")
    print(f"   reasoning-only {float((S['all'] & out).float().mean()):.3f} of all neurons, shared {float((S['all'] & ~out).float().mean()):.3f}; kept in layers 0-19: all {float(S['all'][:20].sum() / S['all'].sum()):.2f} facts {float(S['facts'][:20].sum() / S['facts'].sum()):.2f}")
print("remove hidden-skill reasoning-only minus remove random: hidden skill", avg_diff([([f"cut|no_{c}"], [f"cut|no_{c}:random"], f) for c, f in CLUSTERS.items()]),
      " facts", avg_diff([([f"cut|no_{c}"], [f"cut|no_{c}:random"], FACTS) for c in CLUSTERS]))
sk = [f for c in CLUSTERS.values() for f in c]
print("remove reasoning-only minus random: skills", diff(["cut|reasoning-only"], ["cut|random0", "cut|random1"], sk), " facts", diff(["cut|reasoning-only"], ["cut|random0", "cut|random1"], FACTS))
print("remove facts-only minus random: skills", diff(["cut|facts-only"], ["cut|random0", "cut|random1"], sk), " facts", diff(["cut|facts-only"], ["cut|random0", "cut|random1"], FACTS))

torch.cuda.set_per_process_memory_fraction(0.8)
G = Model(REPO)
for m, x in zip(G.mlps, torch.load(OUT / "scores.pt")["mu"]):
    m.mu = x.cuda()
Q = ["What is the capital of Italy?", "Tom has 14 apples, buys 9 more and gives away 5. How many are left? Think step by step.",
     "All wugs are daxes. No dax is red. Bim is a wug. Is Bim red? Explain.", "Write a Python function that returns the largest item of a list."]
rows = [G.tok(qa(q), add_special_tokens=False)["input_ids"] for q in Q]


@torch.no_grad()
def write(keep, n=45):
    G.set_keep(keep)
    seqs = [r[:] for r in rows]
    for _ in range(n):  # no cache: short texts only
        L = max(map(len, seqs))
        ids, seg = torch.zeros(len(seqs), L, dtype=torch.long), torch.full((len(seqs), L), -1)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); seg[i, :len(s)] = 0
        h = G.states(dict(ids=ids, seg=seg, pos=torch.arange(L)[None].expand_as(ids)))
        nx = G.logits(h[torch.arange(len(seqs)), torch.tensor([len(s) - 1 for s in seqs])]).argmax(-1).tolist()
        for s, t in zip(seqs, nx):
            s.append(t)
    G.set_keep(None)
    return [G.tok.decode(s[len(r):]) for s, r in zip(seqs, rows)]


for name, keep in {"untouched": None, "all 0.5": M["all"][0.5], "facts-only removed": ~(M["facts"][0.5] & ~M["all"][0.5])}.items():
    print(f"\n--- {name}")
    for q, a in zip(Q, write(keep)):
        print(f"Q: {q}\n   {a!r}")
