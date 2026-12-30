"""Choose the sets again with other questions: is the RCI a property of the model or of one draw of questions?

python -m experiments.rci.run_rci_repeat olmoe build|test SEED... [--hold GB]     -> results/rci/repeat/MODEL_SEED_{masks.pt,hits.json}
Same rules as run_rci.py (kappa, energy, and the knowledge-only control `facts`); the first round is shared by the four hidden clusters.
Every seed also draws its own random comparison sets. Test questions are the same for every seed. Criteria: docs/prereg/PREREG_RCI.md.
"""
import json
import sys

import torch

from experiments.rci import run_rci as R
from rcore.causal import Items
from rcore.flow import at_src
from rcore.rci import like
from rcore.skills import CLUSTERS, KNOW, items

OUT = R.OUT / "repeat"
NRAND, CELLS = 3, 6000


def build(lab, name, seed, finders=("kappa", "energy"), keep=R.KEEP, tag=""):
    p, M = OUT / f"{name}_{seed}{tag}_masks.pt", lab.M
    d = torch.load(p) if p.exists() else {}  # {(finder, hidden): dict(keep, done)}
    N, hid = M.L * M.E * M.C, list(lab.cl)
    see = {h: [v for c, v in lab.cl.items() if c != h] for h in hid}
    Q = {h: lab.kl_rows(sum(see[h], ()), R.NCAL[name], seed, CELLS) for h in hid} | {None: lab.kl_rows(lab.fams, R.NCAL[name], seed, CELLS)}
    teacher = {}
    for f in finders:
        st = {h: d.setdefault((f, h), dict(keep=torch.ones(M.L, M.E, M.C, dtype=torch.bool), done={})) for h in hid}
        while any(len(st[h]["done"]) < len(keep) for h in hid):
            same = all(bool(s["keep"].all()) for s in st.values())
            res = {}
            for h in [None] if same else hid:  # nothing is removed yet in the first round: one pass serves every hidden cluster
                B, names = Q[h]
                torch.manual_seed((seed * 7919 + int(st[h or hid[0]]["keep"].sum()) + hid.index(h or hid[0])) % 2 ** 31)
                arm = [st[h or hid[0]]["keep"]]
                if f == "kappa":
                    if h not in teacher:
                        teacher[h] = M.run(B, [None], take=at_src)[0]
                    res[h] = M.score(B, arm, len(names), "kl", teacher[h])[0]
                else:
                    res[h] = M.energy(B, arm, len(names))[0]
            for h in hid:
                k, r, names = st[h]["keep"], res[None if same else h], Q[None if same else h][1]
                vis = [i for i, (x, _) in enumerate(names) if x not in lab.cl[h]]
                nm = [names[i] for i in vis]  # in the shared first round the hidden cluster's own rows are dropped here
                fam = R.by_family((r["abs"] + r["second"] if f == "kappa" else r)[vis], nm, k)
                s = sum(sum(fam[x] for x in c) / len(c) for c in see[h]) / len(see[h])
                stop = int(max(x for x in keep if x not in st[h]["done"]) * N)
                n = max(int(k.sum() * (1 - R.RATE)), stop)
                st[h]["keep"] = k = R.cut(s, k, n)
                if n == stop:
                    st[h]["done"][next(x for x in keep if int(x * N) == stop)] = k.clone()
            del res
            R.save(d, p)
            lab.lap(f"seed {seed} {f}: kept {float(k.float().mean()):.2f}")
    if ("facts", hid[0]) not in d and "energy" in finders and not tag:
        k, done = torch.ones(M.L, M.E, M.C, dtype=torch.bool), {}
        F, _ = lab.kl_rows((R.FACT,), 200, seed, CELLS)
        for frac in keep:
            while int(k.sum()) > int(frac * N):
                k = R.cut(M.energy(F, [k], 1)[0][0], k, max(int(k.sum() * (1 - R.RATE)), int(frac * N)))
            done[frac] = k.clone()
        for h in hid:
            d["facts", h] = dict(keep=k, done=done)
        R.save(d, p)
        lab.lap(f"seed {seed} facts: done")


def test(lab, name, seed):
    p, M = OUT / f"{name}_{seed}_hits.json", lab.M
    masks = torch.load(OUT / f"{name}_{seed}_masks.pt")
    hits, I = json.loads(p.read_text()) if p.exists() else {}, items(200)
    if not hits:  # the untouched model is the same for every seed
        old = json.loads((R.OUT / f"{name}_hits.json").read_text())
        hits = {k: v for k, v in old.items() if k.startswith("full|")}
    for hn, (hid, fams) in enumerate(lab.cl.items()):
        T = Items(M.tok, {f: I[f] for f in fams + KNOW}, 12000)
        todo = {}
        for frac in R.KEEP:
            for fn, f in enumerate(("kappa", "energy", "facts")):
                k = masks[f, hid]["done"][frac]
                for tag, m in [("K", k)] + [(f"R{i}", like(k, seed * 1000 + hn * 100 + fn * 10 + i)) for i in range(NRAND)]:
                    todo[f"{f}|{hid}|{frac}|{tag}|only"] = m
                    todo[f"{f}|{hid}|{frac}|{tag}|without"] = ~m
        todo = [(k, v) for k, v in todo.items() if k not in hits]
        cells = sum(b["ids"].numel() for b in T.batches)
        step = max(1, int(5e9 // (cells * M.cfg.hidden_size * 2)))
        for i in range(0, len(todo), step):
            part = todo[i:i + step]
            H = M.run(T.batches, [v for _, v in part], take=lambda b, h: M.totals(b, at_src(b, h)).argmax(1).tolist())
            for (k, _), res in zip(part, H):
                h = {f: [0] * len(v) for f, v in T.items.items()}
                for b, r in zip(T.batches, res):
                    for (f, j, _), a in zip(b["key"], r):
                        h[f][j] = int(a == T.items[f][j][2])
                hits[k] = h
            R.save(hits, p, lambda o, q: q.write_text(json.dumps(o)))
            lab.lap(f"seed {seed} test, hidden {hid}: {i + len(part)}/{len(todo)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    hold = float(a.pop(a.index("--hold") + 1)) if "--hold" in a else 8.0
    a = [x for x in a if x != "--hold"]
    OUT.mkdir(parents=True, exist_ok=True)
    lab = R.Lab(a[0], hold)
    for s in map(int, a[2:]):
        for w in a[1].split(","):
            {"build": build, "test": test}[w](lab, a[0], s)
