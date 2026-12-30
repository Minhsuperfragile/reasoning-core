"""Find a core in a trained small transformer and score it with RCI: the same rules as on Granite and OLMoE (run_rci.py).

- A neuron is removed by freezing it at its mean activation mu, measured on mixed training questions.
- kappa (final version, docs/REPORT.md, section 10): per question, |dKL/dm_i| + 1/2 (d log p(y)/dm_i)^2 with y drawn from the cut
  model; averaged over each visible skill's questions, normalised so every skill has total 1, then averaged over skills.
- energy: sqrt(sum over tokens of a_i^2 |D_i|^2 / size of the stream), the same pooling over skills.
- Both cut 12% of the remaining neurons per round and score again; no layer falls under 2% of its neurons.
- overlap: do two skills need the SAME neurons? RCI cannot say: a set made of one private group per skill passes it too.
  Rank the neurons for one skill alone, remove from the top until half of that skill is lost, see what else is lost.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from rcore.rci import excess, g_draws, like, parts, rci, selective

from .data import KINDS, N_OPT, SKILLS, TASKS, chunks

RATE, FLOOR, KEEP = 0.12, 0.02, (0.5, 0.25)

# overlap: one cell per skill and symbol set. The two cells of a skill are the positive control: same skill, other symbols.
# arith and count look the same whether the answer is a digit or a word, so they have one cell.
CELLS = [(s, k) for s in ("order", "hop", "rule", "track") for k in ("name", "digit")] + [("arith", "digit"), ("count", "digit")]
MAX_SHARE = 0.10  # a larger set (more than one private group of `split`) breaks everything, so it says nothing about sharing


def to(b, device):
    return {k: v.to(device) for k, v in b.items()}


@torch.no_grad()
def mean_acts(net, b, device):
    """mu (L, C): mean activation over the real tokens (up to the answer position) of mixed questions."""
    s, n = torch.zeros(net.c.layers, net.c.C, device=device, dtype=torch.float64), 0
    for c in chunks(b):
        c, tr = to(c, device), []
        net(c["ids"], c["pos"], trace=tr)
        real = torch.arange(c["ids"].shape[1], device=device)[None] <= c["pos"][:, None]
        for l, (a, _) in enumerate(tr):
            s[l] += a[real].double().sum(0)
        n += int(real.sum())
    return (s / n).float()


@torch.no_grad()
def right(net, b, keep, mu, device):
    """1 if the gold option scores highest among the options, per question (numpy int)."""
    out = []
    for c in chunks(b):
        c = to(c, device)
        z = net(c["ids"], c["pos"], keep=keep, mu=mu).float().gather(1, c["opts"])
        out.append((c["opts"].gather(1, z.argmax(1, keepdim=True))[:, 0] == c["gold"]).cpu())
    return torch.cat(out).numpy().astype(int)


def kappa_effects(net, b, keep, mu, p0, device, size=128):
    """(tasks, L, C): mean over each task's questions of |dKL/dm| + 1/2 (d log p(y)/dm)^2 at the current cut."""
    E = torch.zeros(len(TASKS), net.c.layers, net.c.C, device=device)
    n = torch.zeros(len(TASKS), device=device)
    for i, c in enumerate(chunks(b, size)):
        c = to(c, device)
        g = keep.float().expand(len(c["ids"]), -1, -1).clone().requires_grad_()
        lq = net(c["ids"], c["pos"], mu=mu, gate=g).float().log_softmax(-1)
        lp = p0[i * size:i * size + len(c["ids"])]
        kl = (lp.exp() * (lp - lq)).sum(-1)
        y = torch.multinomial(lq.detach().exp(), 1)
        g1, = torch.autograd.grad(kl.sum(), g, retain_graph=True)
        g2, = torch.autograd.grad(lq.gather(1, y).sum(), g)
        E.index_add_(0, c["task"], g1.abs() + .5 * g2 ** 2)
        n.index_add_(0, c["task"], torch.ones(len(c["task"]), device=device))
    return E / n.clamp_min(1)[:, None, None]


@torch.no_grad()
def energy_effects(net, b, keep, mu, device):
    E = torch.zeros(len(TASKS), net.c.layers, net.c.C, device=device)
    D2 = torch.stack([blk.D.float().pow(2).sum(0) for blk in net.blocks])  # (L, C)
    for c in chunks(b):
        c, tr = to(c, device), []
        net(c["ids"], c["pos"], keep=keep, mu=mu, trace=tr)
        real = (torch.arange(c["ids"].shape[1], device=device)[None] <= c["pos"][:, None]).float()
        for l, (a, h) in enumerate(tr):
            w = real / h.float().pow(2).mean(-1).clamp_min(1e-8)  # (rows, T)
            E[:, l].index_add_(0, c["task"], torch.einsum("rt,rtc->rc", w, a.float() ** 2))
    return (E * D2).sqrt()


def pooled(E, keep, visible):
    """Every visible skill counts equally: normalise each to total 1 over the still active neurons, then average."""
    S = [(E[s] * keep) / (E[s] * keep).abs().sum().clamp_min(1e-12) for s in visible]
    return sum(S) / len(S)


def top(score, n):
    k = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
    k[score.flatten().topk(int(n)).indices] = True
    return k.view_as(score)


def cut(s, keep, n, least=FLOOR):
    """Keep the n best still active neurons; no layer falls under the share `least` of its size (as in run_rci.py)."""
    s = s.masked_fill(~keep, -torch.inf)
    r = torch.empty(s.numel(), device=s.device)
    r[s.flatten().argsort()] = torch.arange(s.numel(), dtype=torch.float, device=s.device)
    r = r.view_as(s)
    floor = torch.stack([top(x, least * x.numel()) for x in r]) & keep
    return top(r + floor * 2.0 * s.numel(), n) & keep


def choose(net, cal, mu, p0, visible, how, device, keeps=KEEP, least=FLOOR):
    """{fraction kept: mask (L, C)} for how in ("kappa", "energy"), shrinking 12% per round."""
    keep = torch.ones(net.c.layers, net.c.C, dtype=torch.bool, device=device)
    N, done = keep.numel(), {}
    for stop in sorted(keeps, reverse=True):
        while int(keep.sum()) > int(stop * N):
            E = kappa_effects(net, cal, keep, mu, p0, device) if how == "kappa" else energy_effects(net, cal, keep, mu, device)
            keep = cut(pooled(E, keep.float(), visible), keep, max(int(keep.sum() * (1 - RATE)), int(stop * N)), least)
        done[stop] = keep.clone()
    return done


@torch.no_grad()
def teacher(net, b, device):
    out = []
    for c in chunks(b, 128):
        c = to(c, device)
        out.append(net(c["ids"], c["pos"]).float().log_softmax(-1))
    return torch.cat(out)


def score(right_of, k, full, task, kind, P, hidden, nr=20, seed=None):
    """Everything RCI needs for one hidden skill and one set k. right_of(mask) -> correct per test question.
    seed: which random sets are drawn; by default others for every hidden skill."""
    seed = hidden if seed is None else seed
    q, f = (task == hidden) & (full == 1), (task == len(SKILLS)) & (full == 1)
    c, cf = np.full(q.sum(), 1 / N_OPT), np.full(f.sum(), 1 / N_OPT)
    pair = lambda m: (right_of(m), right_of(~m))
    on = lambda pr, i: (pr[0][i], pr[1][i])
    Kp = pair(k)
    Rp = [pair(like(k.cpu(), 1000 * seed + i).to(k.device)) for i in range(nr)]
    res = excess(on(Kp, q), [on(r, q) for r in Rp], c, seed=seed, B=1000)
    sel = selective(g_draws(on(Kp, q), c, B=1000, seed=seed), g_draws(on(Kp, f), cf, B=1000, seed=50 + seed))[1]
    ix = np.random.default_rng(seed).integers(f.sum(), size=(1000, f.sum()))
    loss = lambda w: (1 - w[f][ix]).mean(-1) / (1 - 1 / N_OPT)
    spec = float(np.quantile(loss(Kp[1]) - np.mean([loss(w) for _, w in Rp], 0), .05))  # knowledge lost beyond random, lower 5%
    _, suf, nec = parts(*on(Kp, q), c)
    _, fsuf, fnec = parts(*on(Kp, f), cf)
    _, rsuf, rnec = np.mean([parts(*on(r, q), c) for r in Rp], 0)
    _, rfsuf, rfnec = np.mean([parts(*on(r, f), cf) for r in Rp], 0)
    by_kind = {}
    for j, name in enumerate(KINDS):  # the same per answer kind, to see whether the set is about numbers
        i = q & (kind == j)
        if i.sum() >= 20:
            _, a, b = parts(*on(Kp, i), np.full(i.sum(), 1 / N_OPT))
            by_kind[name] = [float(a), float(b)]
    return dict(res=res, sel=sel, spec=spec, only_skill=float(suf), lost_skill=float(nec), only_fact=float(fsuf), lost_fact=float(fnec),
                rand=[float(rsuf), float(rnec), float(rfsuf), float(rfnec)], by_kind=by_kind,
                found=float((k & P).sum() / P.sum()), size=float(k.float().mean()))


def grid_score(right_of, k, full, cell, cells, min_acc, seed, nr=20):
    """The 2 x 2 grid (World.grid) for one set k, chosen without seeing hop. Per cell, on the questions the untouched model gets right:
    only = what is left with only k, lost = what is lost without k, and both minus the mean of layer-matched random sets.
    None for a cell the untouched model cannot do."""
    sets = [k] + [like(k.cpu(), 1000 * seed + i).to(k.device) for i in range(nr)]
    out = [(right_of(m), right_of(~m)) for m in sets]
    res = []
    for c in range(cells):
        q = (cell == c) & (full == 1)
        if full[cell == c].mean() < min_acc or not q.any():
            res.append(None)
            continue
        v = np.array([parts(a[q], b[q], np.full(q.sum(), 1 / N_OPT))[1:] for a, b in out])  # (sets, 2)
        ex = v[0] - v[1:].mean(0)
        res.append(dict(only=float(v[0, 0]), lost=float(v[0, 1]), only_x=float(ex[0]), lost_x=float(ex[1])))
    return res


def verdict(per, skills=SKILLS):
    """per: {hidden skill: score(...)} -> the three conditions and the claim, as in run_rci_toy.py."""
    r = rci({s: v["res"] for s, v in per.items()})
    ok = [bool(r["core"]), all(v["sel"] > 0 for v in per.values()), not any(v["spec"] > 0 for v in per.values())]
    m = lambda key: float(np.mean([v[key] for v in per.values()]))
    return dict(rci=r["rci"], ci=r["ci"], worst=skills[r["worst"]] if isinstance(r["worst"], int) else r["worst"], ok=ok, core=all(ok),
                only_skill=m("only_skill"), lost_skill=m("lost_skill"), only_fact=m("only_fact"), lost_fact=m("lost_fact"),
                found=m("found"), size=m("size"), rand=np.mean([v["rand"] for v in per.values()], 0).tolist(),
                by_kind={s: v["by_kind"] for s, v in per.items()}, per_skill={skills[s]: float(v["res"][0]) for s, v in per.items()})


def sizes(N, first=8, step=2 ** .5):
    out = [first]
    while out[-1] < N * .4:
        out.append(int(out[-1] * step) + 1)
    return out


def smallest(lost, ns, goal=0.5):
    """First n in ns with lost(n) >= goal, by bisection; the largest if none reaches it."""
    lo, hi = 0, len(ns) - 1
    while lo < hi:
        m = (lo + hi) // 2
        lo, hi = (lo, m) if lost(ns[m]) >= goal else (m + 1, hi)
    return ns[lo]


def overlap_score(orders, right_cal, right_test, cell_cal, cell_test, shape, nr=5):
    """orders: per cell (CELLS, or those of the suite), neuron indices from most to least important. right_*(mask) -> correct per question.

    Per cell: n = neurons removed to lose half of it (found on training questions); lost = share of every cell then lost on test
    questions (chance-corrected, among those the untouched model gets right); rand = the same for layer-matched random sets."""
    N = shape[0] * shape[1]
    every = torch.ones(shape, dtype=torch.bool, device=orders[0].device)
    fc, ft = right_cal(every) == 1, right_test(every) == 1
    lost = lambda r, q: float(1 - (r[q].mean() - 1 / N_OPT) / (1 - 1 / N_OPT)) if q.any() else float("nan")
    out = []
    for i, o in enumerate(orders):
        top_n = lambda n: torch.zeros(N, dtype=torch.bool, device=o.device).index_fill(0, o[:n], True).view(shape)
        n = smallest(lambda n: lost(right_cal(~top_n(n)), (cell_cal == i) & fc), sizes(N))
        k = top_n(n)
        every_cell = lambda m: [lost(r, (cell_test == j) & ft) for r in [right_test(~m)] for j in range(len(orders))]
        out.append(dict(n=n, lost=every_cell(k), rand=np.mean([every_cell(like(k.cpu(), 100 * i + s).to(k.device)) for s in range(nr)], 0).tolist()))
    return out


def overlap(net, world, mu, how, device, n=200, draws=6, nr=5, cells=CELLS):
    """kappa draws one answer y per question, which is noisy on skills the model is sure about: here it is averaged over `draws`."""
    make = lambda split, seed: world.batch([world.make(s, g, split, None, k) for i, (s, k) in enumerate(cells)
                                            for g in [random.Random(seed + i)] for _ in range(n)])
    cal, test, cell = make("train", 11000), make("test", 12000), np.repeat(np.arange(len(cells)), n)
    every = torch.ones(net.c.layers, net.c.C, dtype=torch.bool, device=device)
    orders = []
    for i, (s, _) in enumerate(cells):
        b = {k: v[torch.from_numpy(cell == i)] for k, v in cal.items()}
        if how == "kappa":
            p0 = teacher(net, b, device)
            E = sum(kappa_effects(net, b, every, mu, p0, device) for _ in range(draws))
        else:
            E = energy_effects(net, b, every, mu, device)
        orders.append(E[world.tasks.index(s)].flatten().argsort(descending=True))
    return overlap_score(orders, lambda m: right(net, cal, m, mu, device), lambda m: right(net, test, m, mu, device), cell, cell, tuple(every.shape), nr)


def overlap_summary(rows, N, cells=CELLS):
    """Per cell that broke with at most MAX_SHARE of the neurons: loss in the same skill with other symbols, and in other skills, over its own loss.
    Close to 1: the same neurons serve both. Close to 0: they do not."""
    out = []
    for i, r in enumerate(rows):
        x = np.array(r["lost"]) - np.array(r["rand"])
        if r["n"] > MAX_SHARE * N or x[i] < .25:
            continue
        twin = [x[j] / x[i] for j, c in enumerate(cells) if c[0] == cells[i][0] and j != i]
        out.append(dict(cell=" ".join(filter(None, cells[i])), n=r["n"], twin=float(twin[0]) if twin else None,
                        others=float(np.mean([x[j] / x[i] for j, c in enumerate(cells) if c[0] != cells[i][0]]))))
    return out
