"""Step 1: does RCI tell a network with a planted shared core from networks without one? CPU only.

python -m experiments.rci.run_rci_toy KIND SEED...     one line of json per network -> results/rci/toy3_KIND.jsonl
"""
import json
import sys

import numpy as np
import torch

from rcore.rci import G, excess, g_draws, like, parts, rci, selective
from rcore.paths import RESULTS

OUT = RESULTS / "rci"
FIND = ("planted", "min", "mean", "bound")  # bound = the rule used on the real models
T, K, H, X, NF = 5, 4, 256, 24, 60  # skills, options, neurons, input bits, facts


def layout(kind):
    """Which neurons may write to which task: (H, T + 1); the last column is the knowledge task."""
    m = torch.zeros(H, T + 1, dtype=torch.bool)
    if kind == "core":
        m[:48, :T] = True
        for t in range(T):
            m[48 + 16 * t:64 + 16 * t, t] = True
        m[128:208, T] = True
    elif kind == "generic":
        m[:128] = True
    else:
        for t in range(T):
            m[32 * t:32 * t + 32, t] = True
        m[160:240, T] = True
    return m  # neurons without a target stay idle


def sees(kind):
    """Which inputs a neuron can read: (H, X + NF). Private neurons cannot see the shared bits, so they cannot redo the shared work."""
    s = torch.zeros(H, X + NF, dtype=torch.bool)
    if kind == "generic":
        return ~s
    for t in range(T):
        i = slice(48 + 16 * t, 64 + 16 * t) if kind == "core" else slice(32 * t, 32 * t + 32)
        s[i, slice(0, 4) if kind == "copies" else slice(4 + 4 * t, 8 + 4 * t)] = True
    if kind == "core":
        s[:48, :4] = True
    s[128 if kind == "core" else 160:, X:] = True
    return s


class Net(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.W, self.b = torch.nn.Parameter(torch.randn(H, X + NF) * .3), torch.nn.Parameter(torch.zeros(H))
        self.D = torch.nn.Parameter(torch.randn(H, T + 1, K) * .1)
        self.register_buffer("m", layout(kind)[..., None].float())
        self.register_buffer("s", sees(kind).float())

    def acts(self, x):
        return torch.nn.functional.silu(x @ (self.W * self.s).T + self.b)

    def read(self, a, t):
        z = (a @ (self.D * self.m).flatten(1)).view(len(a), T + 1, K)
        return z[torch.arange(len(a)), t]


def data(kind, n, g, labels):
    """x, task, gold. The answer is two xors of four bits: shared bits 0-3, or the skill's own bits when kind = separate.
    In `core` and `generic` a quarter of the questions (two private bits both on) are answered by a private rule instead."""
    x = torch.zeros(n, X + NF)
    x[:, :X] = (torch.rand(n, X, generator=g) < .5).float() * 2 - 1
    t = torch.randint(0, T + 1, (n,), generator=g)
    perm, fact = labels
    s, ix = t.clamp(max=T - 1), torch.arange(n)
    bit = lambda j: x[ix, j]
    o = 4 + 4 * s if kind == "separate" else 0 * s
    z = 2 * (bit(o) * bit(o + 1) > 0).long() + (bit(o + 2) * bit(o + 3) > 0).long()
    if kind in ("core", "generic"):
        o = 4 + 4 * s
        z = torch.where((bit(o) > 0) & (bit(o + 1) > 0), 2 * (bit(o + 2) > 0).long() + (bit(o + 3) > 0).long(), z)
    y = perm[s, z]
    f = t == T
    who = torch.randint(0, NF, (n,), generator=g)
    x[f, :X] = 0
    x[f, X + who[f]] = 1
    return x, t, torch.where(f, fact[who], y)


def chosen(net, X_, t, p0, mu, visible, frac, rounds=8, lam=1.0, how="min"):
    """kappa(i | removed so far) = min over visible skills of the normalised conditional effect - lam * the same for knowledge."""
    A = net.acts(X_)
    keep = torch.ones(H)
    V = (net.D * net.m)[:, t].transpose(0, 1)  # n, H, K
    kl = lambda keep: (p0 * (p0.clamp_min(1e-12).log() - torch.einsum("nh,nhk->nk", mu + (A - mu) * keep, V).log_softmax(-1))).sum(-1)
    per = lambda v: torch.stack([v[t == s].mean(0) for s in range(T + 1)])
    Z = per(kl(torch.zeros(H)))  # damage of removing everything: the unit of every task
    for r in range(rounds):
        a = mu + (A - mu) * keep
        z = torch.einsum("nh,nhk->nk", a, V)
        p = z.softmax(-1)
        J = (A - mu)[..., None] * V  # what one neuron adds to the logits
        first = torch.einsum("nhk,nk->nh", J, p0 - p)
        fish = .5 * (torch.einsum("nhk,nk->nh", J * J, p) - torch.einsum("nhk,nk->nh", J, p) ** 2)
        e = (first.abs() if how == "bound" else first) + fish
        by = lambda s: (lambda v: v / v.abs().sum().clamp_min(1e-9))(e[t == s].mean(0) * keep)
        S = torch.stack([by(s) for s in visible])
        k = (S.min(0).values if how == "min" else S.mean(0)) - (0 if how == "bound" else lam) * by(T)
        if how == "soft":  # the worst-off skill counts most: greedy step on a soft maximum of the damage over skills
            E, now = per(e) / Z[:, None], per(kl(keep)) / Z
            w = (now[visible] * 10).softmax(0)
            k = (w[:, None] * E[visible]).sum(0) - lam * E[T]
        k[keep == 0] = -9
        n = round(H * (1 - (1 - frac) * (r + 1) / rounds))
        keep = torch.zeros(H)
        keep[k.topk(n).indices] = 1
    return keep.bool()


def main(kind, seed, frac=0.25, nr=20):
    torch.manual_seed(seed); torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed)
    labels = torch.stack([torch.randperm(K, generator=g) for _ in range(T)]), torch.randint(0, K, (NF,), generator=g)
    net = Net(kind)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for i in range(1200):
        x, t, y = data(kind, 384, g, labels)
        loss = torch.nn.functional.cross_entropy(net.read(net.acts(x), t), y)
        opt.zero_grad(); loss.backward(); opt.step()
    out = dict(kind=kind, seed=seed)
    with torch.no_grad():
        x, t, _ = data(kind, 4000, g, labels)
        A = net.acts(x); mu = A.mean(0); p0 = net.read(A, t).softmax(-1)
        xt, tt, yt = data(kind, 4000, g, labels)  # new questions
        At = net.acts(xt)
        right = lambda keep: (net.read(torch.where(keep, At, mu), tt).argmax(-1) == yt).numpy().astype(int)
        full = right(torch.ones(H, dtype=torch.bool))
        out["acc"] = [round(float(full[(tt == s).numpy()].mean()), 2) for s in range(T + 1)]
        for how in FIND:
            res, spec, sel, cover = {}, {}, {}, []
            for s in range(T):
                if how == "planted":  # the set we built in: what every skill can write from
                    k = net.m[:, :T, 0].all(1) if kind in ("core", "generic") else net.m[:, [v for v in range(T) if v != s], 0].any(1)
                else:
                    k = chosen(net, x, t, p0, mu, [v for v in range(T) if v != s], frac, how=how)
                q, f = (tt == s).numpy() & (full == 1), (tt == T).numpy() & (full == 1)
                rs = [like(k[None], 1000 * s + i)[0] for i in range(nr)]
                pair = lambda m: (right(m), right(~m))
                Kp, Rp = pair(k), [pair(r) for r in rs]
                c = np.full(q.sum(), 1 / K)
                res[s] = excess((Kp[0][q], Kp[1][q]), [(a[q], b[q]) for a, b in Rp], c, seed=s, B=1000)
                sel[s] = selective(g_draws((Kp[0][q], Kp[1][q]), c, B=1000, seed=s), g_draws((Kp[0][f], Kp[1][f]), np.full(f.sum(), 1 / K), B=1000, seed=50 + s))[1]
                # knowledge lost by removing K, minus the same for random sets
                gg = np.random.default_rng(s); ix = gg.integers(f.sum(), size=(1000, f.sum()))
                loss = lambda b, i=slice(None): (1 - b[f][i]).mean(-1) / (1 - 1 / K)
                spec[s] = float(np.quantile(loss(Kp[1], ix) - np.mean([loss(b, ix) for _, b in Rp], 0), .05))
                cover.append([round(float(v), 2) for v in parts(Kp[0][q], Kp[1][q], c)] + [round(float(k[net.m[:, s, 0] > 0].float().mean()), 2)])
            r = rci(res)
            out[how] = dict(rci=round(r["rci"], 3), ci=[round(v, 3) for v in r["ci"]], shared=r["core"], generic=any(v > 0 for v in spec.values()),
                            selective=all(v > 0 for v in sel.values()), core=r["core"] and all(v > 0 for v in sel.values()) and not any(v > 0 for v in spec.values()), per_skill=[round(float(res[s][0]), 2) for s in range(T)], pns_suf_nec_cover=cover)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"toy3_{kind}.jsonl", "a") as h:
        h.write(json.dumps(out) + "\n")
    print(kind, seed, "acc", out["acc"], *(f"| {h}: rci {out[h]['rci']:+.2f} {out[h]['ci']} shared={out[h]['shared']} generic={out[h]['generic']} selective={out[h]['selective']} CORE={out[h]['core']}" for h in FIND), flush=True)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        for kind in sys.argv[1].split(","):
            main(kind, int(s))
