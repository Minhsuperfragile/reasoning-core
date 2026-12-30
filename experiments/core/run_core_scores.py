"""Step 1: causal scores for every neuron, saved to results/core/scores.pt; then check that they predict real cuts
and pick the scoring variant on validation items (never on the test items). Usage: python -m experiments.core.run_core_scores
"""
import json
import time

import torch
from scipy.stats import spearmanr

from rcore.causal import CLUSTERS, Items, Model, calib_items, cluster_rank, text_rows, top, top_per_layer
from rcore.paths import RESULTS

REPO = "ibm-granite/granite-3.1-2b-instruct"
OUT = RESULTS / "core"

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.8)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lap = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)
    M = Model(REPO)
    lap("loaded")
    p = OUT / "scores.pt"
    if not p.exists():
        mu, _ = M.text_stats(text_rows(M.tok, "facts", "A"))
        _, rms = M.text_stats(text_rows(M.tok, "reason", "A"))
        for m, x in zip(M.mlps, mu):
            m.mu = x
        cal = calib_items(48, 901)
        att = M.attribute(Items(M.tok, cal, 1100))
        dn = torch.stack([m.d.float().norm(dim=0) for m in M.mlps])
        torch.save(dict(mu=mu.cpu(), energy=(rms * dn).cpu(), att=att), p)
        lap(f"scores saved, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    d = torch.load(p)
    for m, x in zip(M.mlps, d["mu"]):
        m.mu = x.cuda()
    fams = [f for c in CLUSTERS.values() for f in c]
    val = {f: v for f, v in calib_items(60, 777).items() if f in fams}
    V = Items(M.tok, val, 8000)

    # does the estimate predict the real margin change? groups of 3000 neurons from different score bands
    small = Items(M.tok, {f: v[:12] for f, v in val.items()}, 8000)

    @torch.no_grad()
    def margin(keep):
        M.set_keep(keep)
        s = []
        for b in small.batches:
            t = M.totals(b, M.states(b))
            g = torch.tensor([small.items[f][i][2] for f, i, _ in b["key"]], device="cuda")[:, None]
            s.append(t.gather(1, g)[:, 0] - t.scatter(1, g, -1e9).logsumexp(1))
        M.set_keep(None)
        return float(torch.cat(s).mean())

    base = margin(None)
    signed = sum(d["att"][f][0] for f in fams) / len(fams)
    order = signed.flatten().argsort()
    g = torch.Generator().manual_seed(0)
    pred, real = [], []
    for i in range(24):
        a = int(i / 24 * len(order)); band = order[a:a + len(order) // 24]
        ix = band[torch.randperm(len(band), generator=g)[:3000]]
        k = torch.ones(signed.numel(), dtype=torch.bool); k[ix] = False
        pred.append(float(signed.flatten()[ix].sum())); real.append(base - margin(k.view_as(signed)))
    lap(f"margin {base:.2f}; estimate vs real cut, 24 groups: rank corr {spearmanr(pred, real)[0]:+.2f}")
    print("  pred", [round(x, 2) for x in pred], "\n  real", [round(x, 2) for x in real])

    N = signed.numel()
    show = lambda h: f"mean {sum(sum(v) / len(v) for v in h.values()) / len(h):.2f}  " + " ".join(f"{f}={sum(v) / len(v):.2f}" for f, v in h.items())
    lap("validation, untouched  " + show(M.test(V)))
    common = lambda kind: torch.stack([cluster_rank(d["att"], c, kind) for c in CLUSTERS.values()]).min(0).values
    for frac in (0.5, 0.25):
        arms = {"signed, min": top(common(0), frac * N), "abs, min": top(common(1), frac * N), "abs, min, equal layers": top_per_layer(common(1), frac),
                "energy (old way)": top_per_layer(d["energy"], frac), "random": top_per_layer(torch.rand(signed.shape, generator=g), frac)}
        for k, m in arms.items():
            lap(f"keep {frac}  {k:24s} " + show(M.test(V, m)))
