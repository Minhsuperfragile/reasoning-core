"""Which families can the untouched model do? Also checks the engine against plain Hugging Face. python -m experiments.rci.run_probe_rci REPO [HOLD_GB]"""
import sys, time
import torch
from rcore.causal import Items
from rcore.flow import Flow, at_src
from rcore.skills import items, solve, texts
torch.cuda.set_per_process_memory_fraction(0.5)
t0 = time.time()
I = items(200)
I = {f: v[:100] for f, v in I.items()}
M = Flow(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
T = Items(M.tok, I, 6000)
H = M.run(T.batches, [None], take=at_src)[0]
hit = {f: [] for f in I}
with torch.no_grad():
    for b, h in zip(T.batches, H):
        for (f, i, _), j in zip(b["key"], M.totals(b, h).argmax(1).tolist()):
            hit[f].append(int(j == I[f][i][2]))
print(sys.argv[1], f"{time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", {f: round(sum(v) / len(v), 2) for f, v in hit.items()}, "tokens", sum(b["ids"].numel() for b in T.batches))
