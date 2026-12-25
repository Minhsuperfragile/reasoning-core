"""Find a core in a trained small transformer and score it with RCI: the same rules as on Granite and OLMoE (run_rci.py).

- A neuron is removed by freezing it at its mean activation mu, measured on mixed training questions.
- kappa (final version, README section 10): per question, |dKL/dm_i| + 1/2 (d log p(y)/dm_i)^2 with y drawn from the cut
  model; averaged over each visible skill's questions, normalised so every skill has total 1, then averaged over skills.
- energy: sqrt(sum over tokens of a_i^2 |D_i|^2 / size of the stream), the same pooling over skills.
- Both cut 12% of the remaining neurons per round and score again; no layer falls under 2% of its neurons.
"""
from __future__ import annotations

import numpy as np
import torch

from rcore.rci import excess, g_draws, like, parts, rci, selective

from .data import KINDS, N_OPT, SKILLS, TASKS, chunks

RATE, FLOOR, KEEP = 0.12, 0.02, (0.5, 0.25)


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


def cut(s, keep, n):
    """Keep the n best still active neurons; no layer falls under FLOOR of its size (as in run_rci.py)."""
    s = s.masked_fill(~keep, -torch.inf)
    r = torch.empty(s.numel(), device=s.device)
    r[s.flatten().argsort()] = torch.arange(s.numel(), dtype=torch.float, device=s.device)
    r = r.view_as(s)
    floor = torch.stack([top(x, FLOOR * x.numel()) for x in r]) & keep
    return top(r + floor * 2.0 * s.numel(), n) & keep


def choose(net, cal, mu, p0, visible, how, device, keeps=KEEP):
    """{fraction kept: mask (L, C)} for how in ("kappa", "energy"), shrinking 12% per round."""
    keep = torch.ones(net.c.layers, net.c.C, dtype=torch.bool, device=device)
    N, done = keep.numel(), {}
    for stop in sorted(keeps, reverse=True):
        while int(keep.sum()) > int(stop * N):
            E = kappa_effects(net, cal, keep, mu, p0, device) if how == "kappa" else energy_effects(net, cal, keep, mu, device)
            keep = cut(pooled(E, keep.float(), visible), keep, max(int(keep.sum() * (1 - RATE)), int(stop * N)))
        done[stop] = keep.clone()
    return done


@torch.no_grad()
def teacher(net, b, device):
    out = []
    for c in chunks(b, 128):
        c = to(c, device)
        out.append(net(c["ids"], c["pos"]).float().log_softmax(-1))
    return torch.cat(out)


def score(right_of, k, full, task, kind, P, hidden, nr=20):
    """Everything RCI needs for one hidden skill and one set k. right_of(mask) -> correct per test question."""
    seed = hidden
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


def verdict(per):
    """per: {hidden skill: score(...)} -> the three conditions and the claim, as in run_rci_toy.py."""
    r = rci({s: v["res"] for s, v in per.items()})
    ok = [bool(r["core"]), all(v["sel"] > 0 for v in per.values()), not any(v["spec"] > 0 for v in per.values())]
    m = lambda key: float(np.mean([v[key] for v in per.values()]))
    return dict(rci=r["rci"], ci=r["ci"], worst=SKILLS[r["worst"]] if isinstance(r["worst"], int) else r["worst"], ok=ok, core=all(ok),
                only_skill=m("only_skill"), lost_skill=m("lost_skill"), only_fact=m("only_fact"), lost_fact=m("lost_fact"),
                found=m("found"), size=m("size"), rand=np.mean([v["rand"] for v in per.values()], 0).tolist(),
                by_kind={s: v["by_kind"] for s, v in per.items()}, per_skill={SKILLS[s]: float(v["res"][0]) for s, v in per.items()})
