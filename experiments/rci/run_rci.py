"""RCI on real models: are the scores right (valid), build the sets (build), test them on hidden skills (test).

python -m experiments.rci.run_rci granite|olmoe valid|build|facts|test [HOLD_GB]      -> results/rci/MODEL_{valid.pt,masks.pt,hits.json}
Everything is resumable: finished parts are skipped. Criteria: docs/prereg/PREREG_RCI.md. Tables: analyze_rci.py.
"""
import json
import os
import sys
import time

import torch

from rcore.causal import Items, cluster_rank, text_rows, top
from rcore.flow import Flow, at_src, rows
from rcore.paths import RESULTS
from rcore.rci import like
from rcore.skills import CLUSTERS, KNOW, items, texts

OUT = RESULTS / "rci"
REPO = {"granite": "ibm-granite/granite-3.1-2b-instruct", "olmoe": "allenai/OLMoE-1B-7B-0125-Instruct"}
DROP = {"granite": (), "olmoe": ("order", "rule", "hop", "csv", "word", "count", "most", "give")}  # families the untouched model cannot do (below 0.8)
HOW = {"kappa": ("bound", "mean", 0, .12), "lam25": ("bound", "mean", .25, .12), "old": None, "energy": None}  # chosen in run_rci_dev.py
NCAL = {"granite": 24, "olmoe": 72}  # questions per family used to choose
KEEP, RATE, FLOOR, NR = (0.5, 0.25), 0.12, 0.02, 5
FACT = "sciq_closed"


def save(obj, path, f=torch.save):
    f(obj, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


class Lab:
    def __init__(self, name, hold):
        self.t0 = time.time()
        self.M = M = Flow(REPO[name], hold)
        M.keep_ram = name == "olmoe"  # 13.8 GB of weights on a slow disk
        self.cl = {c: tuple(f for f in v if f not in DROP[name]) for c, v in CLUSTERS.items()}
        self.fams = sum(self.cl.values(), ())
        pm = OUT / f"{name}_mu.pt"
        if pm.exists():
            M.mu = torch.load(pm)
        else:
            x = text_rows(M.tok, "facts", "A")
            T = x.shape[1]
            save(M.mean_acts([dict(ids=r, seg=torch.zeros_like(r), pos=torch.arange(T).expand(len(r), T), task=torch.zeros(len(r), dtype=torch.long)) for r in x.split(8)]), pm)
            self.lap("mean activations")

    def lap(self, s):
        print(f"[{time.time() - self.t0:.0f}s] {s} (peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)

    def kl_rows(self, fams, n, seed, cells=3000):
        """Batches and task names; a task is a family with short answers (f, 0) or worked solutions (f, 1)."""
        I = items(n, seed)
        tx, ta, names = [], [], []
        for f in fams:
            for k in range(1 if f in KNOW else 2):
                names.append((f, k))
                for q in I[f]:
                    tx.append(texts(f, q)[k]); ta.append(len(names) - 1)
        return rows(self.M.tok, tx, ta, cells), names

    def option_rows(self, fams, n, seed, cells=2000):
        T = Items(self.M.tok, {f: items(n, seed)[f] for f in fams}, cells)
        for b in T.batches:
            b["task"] = torch.tensor([fams.index(k[0]) for k in b["key"]])
            b["gold"] = torch.tensor([T.items[f][i][2] for f, i, _ in b["key"]])
        return T.batches


def norm(v, keep):
    v = v * keep
    return v / v.abs().sum().clamp_min(1e-12)


def by_family(E, names, keep):
    """{family: score}; short answers and worked solutions count equally, each task has total size 1."""
    out = {}
    for (f, _), v in zip(names, E):
        out.setdefault(f, []).append(norm(v, keep))
    return {f: sum(v) / len(v) for f, v in out.items()}


def kappa(how, r, names, keep, clusters):
    """how = (effect, pooling over skills, lam, rate). effect "signed": first + second; "bound": E|dKL/dm| + second,
    which caps the joint first-order damage of everything removed in one round, question by question."""
    effect, pool, lam, _ = how
    fam = by_family((r["first"] if effect == "signed" else r["abs"]) + r["second"], names, keep)
    S = torch.stack([sum(fam[f] for f in c) / len(c) for c in clusters])
    return (S.min(0).values if pool == "min" else S.mean(0)) - lam * fam[FACT]


def cut(s, keep, n):
    """Keep the n best of the still active neurons; no layer falls under FLOOR of its size."""
    s = s.masked_fill(~keep, -torch.inf)
    r = torch.empty(s.numel()); r[s.flatten().argsort()] = torch.arange(s.numel(), dtype=torch.float)
    r = r.view_as(s)
    floor = torch.stack([top(x, FLOOR * x.numel()) for x in r]) & keep
    return top(r + floor * 2.0 * s.numel(), n) & keep


def build(lab, name, how=HOW, hidden=None):
    p = OUT / f"{name}_masks.pt"
    d = torch.load(p) if p.exists() else {}  # {(finder, hidden): dict(keep, done={fraction: mask})}
    M = lab.M
    N = M.L * M.E * M.C
    for hid in hidden or lab.cl:
        see = [v for c, v in lab.cl.items() if c != hid]
        fams = sum(see, ())
        todo = [f for f in how if len(d.get((f, hid), {}).get("done", {})) < len(KEEP)]
        if not todo:
            continue
        nc = NCAL[name]
        Bk, names = lab.kl_rows(fams + (FACT,), nc, 901)
        Bs = lab.kl_rows(fams, nc, 901)[0]
        snames = lab.kl_rows(fams, 1, 901)[1]
        Bo = lab.option_rows(fams, nc, 901)
        teacher = M.run(Bk, [None], take=at_src)[0]
        while todo:
            st = {f: d.setdefault((f, hid), dict(keep=torch.ones(M.L, M.E, M.C, dtype=torch.bool), done={}, log=[])) for f in todo}
            new = {}
            torch.manual_seed(len(d) + len(st[todo[0]]["log"]))
            groups = {"kl": [f for f in todo if how[f]], "old": [f for f in todo if f == "old"], "energy": [f for f in todo if f == "energy"]}
            if groups["kl"]:
                same = all(bool(st[f]["keep"].all()) for f in groups["kl"])
                arms = [st[f]["keep"] for f in (groups["kl"][:1] if same else groups["kl"])]
                res = M.score(Bk, arms, len(names), "kl", teacher)
                for i, f in enumerate(groups["kl"]):
                    r = res[0 if same else i]
                    new[f] = kappa(how[f], r, names, st[f]["keep"], see)
                    st[f]["log"].append(dict(zip(names, r["value"].tolist())))
                del res
            if groups["old"]:
                r = M.score(Bo, [st["old"]["keep"]], len(fams), "margin")[0]
                att = {f: (None, v * st["old"]["keep"]) for f, v in zip(fams, r["second"])}
                new["old"] = sum(cluster_rank(att, c, 1) for c in see) / len(see)
                st["old"]["log"].append(dict(zip(fams, r["value"].tolist())))
            if groups["energy"]:
                fam = by_family(M.energy(Bs, [st["energy"]["keep"]], len(snames))[0], snames, st["energy"]["keep"])
                new["energy"] = sum(sum(fam[f] for f in c) / len(c) for c in see)
                st["energy"]["log"].append({})
            for f in todo:
                k = st[f]["keep"]
                stop = int(max(x for x in KEEP if x not in st[f]["done"]) * N)
                n = max(int(k.sum() * (1 - (how[f][3] if how[f] else RATE))), stop)
                st[f]["keep"] = k = cut(new[f], k, n)
                if n == stop:
                    st[f]["done"][stop / N if stop / N in KEEP else min(KEEP, key=lambda x: abs(x - stop / N))] = k.clone()
            lab.lap(f"hidden {hid}: " + " ".join(f"{f}={float(st[f]['keep'].float().mean()):.2f}" for f in todo))
            todo = [f for f in todo if len(st[f]["done"]) < len(KEEP)]
            save(d, p)


def facts(lab, name, n=200):
    """Control: the same energy cut, but scored on knowledge questions only. One set serves every hidden skill."""
    p, M = OUT / f"{name}_masks.pt", lab.M
    d = torch.load(p)
    N, k, done = M.L * M.E * M.C, torch.ones(M.L, M.E, M.C, dtype=torch.bool), {}
    if ("facts", "logic") in d:
        return
    B, names = lab.kl_rows((FACT,), n, 901)
    for frac in KEEP:
        while int(k.sum()) > int(frac * N):
            k = cut(M.energy(B, [k], 1)[0][0], k, max(int(k.sum() * (1 - RATE)), int(frac * N)))
        done[frac] = k.clone()
        lab.lap(f"facts: kept {frac}")
    for h in lab.cl:
        d["facts", h] = dict(keep=k, done=done, log=[])
    save(d, p)


def valid(lab, name, n_cal=24, n_new=8, levels=(0, .3, .5)):
    """Predicted against real damage of removing 256 neurons of one layer, with other neurons already removed."""
    M, p = lab.M, OUT / f"{name}_valid.pt"
    N = M.L * M.E * M.C
    fams = lab.fams + (FACT,)
    Bk, names = lab.kl_rows(fams, n_cal, 901)
    Bo = lab.option_rows(fams, n_cal, 901)
    New, _ = lab.kl_rows(fams, n_new, 5005)
    one = torch.ones(M.L, M.E, M.C, dtype=torch.bool)
    pc = OUT / f"{name}_valid_cuts.pt"
    if pc.exists():
        S = torch.load(pc)
    else:
        S, k = {("none", 0): one}, one
        for lv in levels[1:]:  # cut by energy: the rival's own path, so neither other score is favoured
            while int(k.sum()) > int((1 - lv) * N):
                fam = by_family(M.energy(Bk, [k], len(names))[0], names, k)
                k = cut(sum(fam.values()), k, max(int(k.sum() * (1 - RATE)), int((1 - lv) * N)))
            S["energy", lv] = k
        g = torch.rand(N, generator=torch.Generator().manual_seed(4)).view_as(one)
        for lv in levels[1:]:
            S["random", lv] = top(g, int((1 - lv) * N))
        save(S, pc); lab.lap("cuts for the check")
    d = torch.load(p) if p.exists() else {}
    t_cal, t_new = (M.run(B, [None], take=at_src)[0] for B in (Bk, New))
    for key, k in S.items():
        if key in d:
            continue
        torch.manual_seed(1)
        r = M.score(Bk, [k], len(names), "kl", t_cal)[0]
        pred = dict(first=r["first"], fish=r["second"], C=r["first"] + r["second"], old=M.score(Bo, [k], len(fams), "margin")[0]["second"], energy=M.energy(Bk, [k], len(names))[0])
        if ("none", 0) in d:
            pass
        G, rng, meta = [], torch.Generator().manual_seed(7), []
        rank = {s: torch.stack([norm(x, k) for x in pred[s]]).mean(0) for s in ("C", "old", "energy")}
        for l in range(M.L):  # four groups per layer: one random, one from a random quarter of each score's ranking
            alive = k[l].flatten().nonzero()[:, 0]
            for how in ("random", "C", "old", "energy"):
                pool = alive
                if how != "random" and len(alive) >= 1024:
                    q = int(torch.randint(4, (1,), generator=rng))
                    pool = alive[rank[how][l].flatten()[alive].argsort()].chunk(4)[q]
                if len(pool) < 256:
                    continue
                G.append((l, pool[torch.randperm(len(pool), generator=rng)[:256]])); meta.append(how)
        lab.lap(f"{key}: scored, {len(G)} groups")
        real, base = group_kl(M, New, k, G, len(names), t_new)
        d[key] = dict(names=names, fams=fams, meta=meta, layer=[l for l, _ in G], base=base, real=real,
                      pred={s: torch.stack([v[:, l].flatten(1)[:, ix].sum(1) for l, ix in G]) for s, v in pred.items()})
        if key[1] == 0:
            d["intact"] = {s: v for s, v in pred.items() if s in ("C", "old")}
        d[key]["intact"] = {s: torch.stack([v[:, l].flatten(1)[:, ix].sum(1) for l, ix in G]) for s, v in d["intact"].items()}
        save(d, p); lab.lap(f"{key}: measured, KL before the group cut {float(base.mean()):.3f}")


@torch.no_grad()
def group_kl(M, batches, keep, G, tasks, teacher):
    """(groups, tasks) extra KL from removing each group on top of `keep`, and the KL (tasks,) of `keep` itself."""
    tot, base, n = torch.zeros(len(G), tasks), torch.zeros(tasks), torch.zeros(tasks)
    for b in batches:
        n.index_add_(0, b["task"], torch.ones(len(b["task"])))
    whole = len(M.held) == M.L
    H = [M.embed(b["ids"]) for b in batches]  # state of the model cut to `keep`
    state = {}
    for ids in ([[i] for i in range(len(batches))] if whole else [list(range(len(batches)))]):
        for l in range(M.L):
            lay = M.open(l); w = lay.mlp_
            for i in ids:
                c = M.ctx(batches[i]); M.put(w, l, keep)
                for g in [g for g in range(len(G)) if (g, i) in state]:
                    state[g, i] = lay(state[g, i].cuda(), **c).to("cuda" if whole else "cpu")
                for g, (at, ix) in enumerate(G):
                    if at == l:
                        k = keep[l].clone(); k.view(-1)[ix] = False
                        w.keep = k.cuda()
                        state[g, i] = lay(H[i].cuda(), **c).to("cuda" if whole else "cpu")
                M.put(w, l, keep)
                H[i] = lay(H[i].cuda(), **c)
            M.shut(l)
        for i in ids:
            b, t = batches[i], batches[i]["task"]
            v0 = M.kl_head(b, H[i], teacher[i], sample=False)[1].cpu()
            base.index_add_(0, t, v0)
            for g in range(len(G)):
                tot[g].index_add_(0, t, M.kl_head(b, state.pop((g, i)).cuda(), teacher[i], sample=False)[1].cpu() - v0)
            H[i] = None
    return tot / n, base / n


def test(lab, name, chunk=None):
    p, M = OUT / f"{name}_hits.json", lab.M
    hits = json.loads(p.read_text()) if p.exists() else {}
    masks = torch.load(OUT / f"{name}_masks.pt")
    I = items(200)
    for hid, fams in lab.cl.items():
        T = Items(M.tok, {f: I[f] for f in fams + KNOW + ("sciq_open",)}, 6000)
        todo = {f"full|{hid}": None}
        for frac in KEEP:
            for f in [f for f in (*HOW, "facts") if (f, hid) in masks]:
                k = masks[f, hid]["done"][frac]
                for tag, m in [("K", k)] + [(f"R{i}", like(k, 100 + i)) for i in range(NR)]:
                    todo[f"{f}|{hid}|{frac}|{tag}|only"] = m
                    todo[f"{f}|{hid}|{frac}|{tag}|without"] = ~m
        todo = [(k, v) for k, v in todo.items() if k not in hits]
        cells = sum(b["ids"].numel() for b in T.batches)
        step = chunk or max(1, int(5e9 // (cells * M.cfg.hidden_size * 2)))  # states of one round wait in memory when layers are streamed
        for i in range(0, len(todo), step):
            part = todo[i:i + step]
            H = M.run(T.batches, [v for _, v in part], take=lambda b, h: M.totals(b, at_src(b, h)).argmax(1).tolist())
            for (k, _), res in zip(part, H):
                h = {f: [0] * len(v) for f, v in T.items.items()}
                for b, r in zip(T.batches, res):
                    for (f, j, _), a in zip(b["key"], r):
                        h[f][j] = int(a == T.items[f][j][2])
                hits[k] = h
            save(hits, p, lambda o, q: q.write_text(json.dumps(o)))
            lab.lap(f"hidden {hid}: {i + len(part)}/{len(todo)}")


if __name__ == "__main__":
    name, what = sys.argv[1:3]
    lab = Lab(name, float(sys.argv[3]) if len(sys.argv) > 3 else 6.0)
    lab.lap(f"ready, {len(lab.M.held)} layers held")
    {"valid": valid, "build": build, "facts": facts, "test": test}[what](lab, name)
