"""Do two skills compute the table with the same neurons? Signals are swapped between questions; no weight is changed.

python -m experiments.tiny.swap [--models ...] [--frac .1] [--lend]     -> results/tcore/swap/MODEL.json

In a skill of a Calc suite a neuron at the last token has a mean activation for each of the 100 operand pairs. The table is a Latin square,
so this map splits into orthogonal parts: a, b, the answer, and the rest, which is about the PAIR. Only a neuron that joins a and b has much
of the last part. The neurons of a skill are the few (--frac of all) that put the most of that part into the stream.

Two numbers for a pair of skills, lender i and user j, on the neurons OF J. Neither is enough alone:
  follow  a question of j gets the values these neurons have in a question of i about ANOTHER pair. How often does j then give the answer of
          the borrowed pair, relative to borrowing from j itself? Separate neurons: low. But two different codes on the same neurons also
          score high (in "diff" suites j then answers from the table of i), so high does not mean shared.
  alike   do these neurons single out the same pairs in i and in j? Correlation of the pair part, weighted by what a neuron writes, from two
          halves of the questions so that noise does not lower it. This one is not causal.
Why not simply swap the whole layer: its output holds the answer already, so every skill with the same table would seem to share.
--lend adds the known case: the seventh skill of check_rci.py, taught the table of one old skill with every MLP weight locked.
PILOT: written and tuned on seeds 0, 4, 5, 6; no criteria were written before it (docs/prereg/PREREG_TCORE.md).
"""
import argparse
import json
import random
import time

import torch

from experiments.tiny.run_tcore import MODELS, OUT
from tcore.data import make_world
from tcore.model import load

def ask(w, task, per, seed, split="test"):
    """per questions for each operand pair, in the order of the pairs: tokens (100 * per), last positions."""
    g, box = random.Random(seed), {(a, b): [] for a in range(10) for b in range(10)}
    while min(map(len, box.values())) < per:
        it = w.make(task, g, split)
        if len(box[w.ab]) < per:
            box[w.ab].append(it)
    b = w.batch([x for v in box.values() for x in v])
    return b["ids"][:, :int(b["pos"].max()) + 1], b["pos"]


@torch.no_grad()
def forward(net, ids, at, mask=None, val=None):
    """Logits and the activations at the last token, (rows, L, C). mask (L, C) bool: these neurons get val (rows, L, C) at the last token."""
    x, r, out = net.emb(ids), torch.arange(len(ids), device=ids.device), []
    for l, b in enumerate(net.blocks):
        x = x + b.attn(b.n1(x))
        a = b.acts(b.n2(x))
        out.append(a[r, at])
        if mask is not None:
            a[r, at] = torch.where(mask[l], val[:, l], a[r, at])
        x = x + a @ b.D.T
    return net.head(net.nf(x[r, at])), torch.stack(out, 1)


def split_map(A, T):
    """A (100 pairs, ...): the mean for every pair. T: the table. Returns the orthogonal parts a, b, answer, pair, each shaped like A."""
    M = A.reshape(10, 10, *A.shape[1:])
    M = M - M.mean((0, 1))
    a, b = M.mean(1, keepdim=True).expand_as(M), M.mean(0, keepdim=True).expand_as(M)
    t = torch.tensor(T, device=A.device).flatten()
    f = M.flatten(0, 1)
    y = torch.stack([f[t == k].mean(0) for k in range(10)])[t]
    a, b = a.flatten(0, 1), b.flatten(0, 1)
    return a, b, y, f - a - b - y


def strongest(e, frac):
    """The frac of all neurons with the most of e (L, C), over all layers together."""
    m = torch.zeros_like(e, dtype=torch.bool)
    m.flatten()[e.flatten().topk(int(frac * e.numel())).indices] = True
    return m


def ask_new(w, per, seed):
    """ask() for the seventh skill (check_rci.new_skill): six pairs "name digit", then "name digit"."""
    g, rows = random.Random(seed), []
    for a in range(10):
        for b in range(10):
            for _ in range(per):
                ks, vs = w.pairs(g, None, 6)
                i = g.randrange(6)
                vs[i] = [a]
                rows.append([w.id[t] for t in ["op1"] + [t for k, (v,) in zip(ks, vs) for t in (k, str(v))] + [ks[i], str(b)]])
    return torch.tensor(rows), torch.full((len(rows),), len(rows[0]) - 1)


class Swaps:
    def __init__(self, net, w, dev, per=16, frac=0.1):
        self.net, self.w, self.dev, self.per, self.frac = net, w, dev, per, frac
        self.dig = torch.tensor([w.id[str(i)] for i in range(10)], device=dev)
        self.D = torch.stack([b.D.detach().pow(2).sum(0) for b in net.blocks])
        self.q, self.act, self.part, self.mask, self.T, self.start = {}, {}, {}, {}, {}, {}
        for s in w.skills:
            self.add(s, ask(w, s, per, 41), w.T[s])

    def add(self, s, q, T):
        self.q[s] = [t.to(self.dev) for t in q]
        z, X = forward(self.net, *self.q[s])
        self.act[s], self.T[s] = X, torch.tensor(T, device=self.dev).flatten()
        X = X.reshape(100, self.per, *X.shape[1:])
        self.part[s] = [split_map(X[:, h::2].mean(1), T)[3] for h in (0, 1)]
        self.mask[s] = strongest(self.part[s][0].mul(self.part[s][1]).mean(0) * self.D, self.frac)
        self.start[s] = round(float((z[:, self.dig].argmax(1) == self.T[s].repeat_interleave(self.per)).float().mean()), 3)

    def borrowed(self, i, j, seed=0):
        """A question of j about one pair, its neurons as in a question of i about another: how often does j give the answer of
        (the borrowed pair by its own table, the borrowed pair by the table of i, its own pair)? Only where these answers differ."""
        g, n = torch.Generator().manual_seed(seed), 100 * self.per
        own = torch.arange(100).repeat_interleave(self.per)
        p = (own + torch.randint(1, 100, (n,), generator=g)) % 100
        val = self.act[i][(p * self.per + torch.randint(0, self.per, (n,), generator=g)).to(self.dev)]
        a = forward(self.net, *self.q[j], self.mask[j], val)[0][:, self.dig].argmax(1)
        own, p = own.to(self.dev), p.to(self.dev)
        mine, his, old = self.T[j][p], self.T[i][p], self.T[j][own]
        d = mine != old
        e = d & (his != mine) & (his != old)
        share = lambda t, at: round(float((a == t)[at].float().mean()), 3) if at.any() else None
        return share(mine, d), share(his, e), share(old, d)

    def alike(self, i, j):
        dot = lambda u, v: float(((u[0] * v[1] + u[1] * v[0]).mean(0) * self.D * self.mask[j]).sum() / 2)
        u, v = self.part[i], self.part[j]
        return round(dot(u, v) / max(1e-12, dot(u, u) * dot(v, v)) ** 0.5, 3)

    def table(self):
        """{user j: {lender i: ...}}"""
        out = {}
        for j in self.q:
            r = {i: self.borrowed(i, j) for i in self.q}
            out[j] = {i: dict(follow=round(r[i][0] / max(.05, r[j][0]), 3), alike=self.alike(i, j), raw=r[i]) for i in self.q}
        return out


def pairs(t, key):
    """{(i, j): the smaller of the two directions}"""
    return {(i, j): min(t[i][j][key], t[j][i][key]) for i in t for j in t if i < j}


SOURCE = {"plain-diff-l0.2_4": "pick", "plain-diff-l0.2_5": "back", "plain-diff-l0.2_6": "pick", "plain-diff-l0.2_7": "back"}  # as in check_rci.py G


def show(t):
    f, k = pairs(t, "follow"), pairs(t, "alike")
    print("  pair (sorted): follow alike | " + " | ".join(f"{i} {j} {f[i, j]:.2f} {k[i, j]:.2f}" for i, j in sorted(k, key=k.get, reverse=True)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="*", default=[f"{k}-l0.2_{s}" for k in ("split-same", "plain-diff", "plain-half", "plain-same") for s in (0, 4, 5, 6, 7)])
    a.add_argument("--frac", type=float, default=0.1)
    a.add_argument("--lend", action="store_true")
    a.add_argument("--device", default="cuda")
    a = a.parse_args()
    (OUT / "swap").mkdir(parents=True, exist_ok=True)
    for name in a.models:
        if not (MODELS / f"{name}.pt").exists():
            continue
        t0 = time.time()
        net, meta = load(MODELS / f"{name}.pt", a.device)
        w, out = make_world(meta["suite"]), dict(model=name, frac=a.frac)
        if a.lend:
            from experiments.tiny.check_rci import NEW, answers, borrow
            out["source"] = SOURCE[name]
            out["learned"] = answers(net, w, borrow(net, w, SOURCE[name], a.device), a.device)[1]
        S = Swaps(net, w, a.device, frac=a.frac)
        if a.lend:
            S.add(NEW, ask_new(w, S.per, 43), w.T[SOURCE[name]])
        out |= dict(start=S.start, layers={s: m.sum(1).tolist() for s, m in S.mask.items()}, table=S.table())
        (OUT / "swap" / f"{name}{'_lend' if a.lend else ''}{'' if a.frac == .1 else f'_f{a.frac}'}.json").write_text(json.dumps(out))
        print(f"\n{name} [{time.time() - t0:.0f}s] start min {min(S.start.values()):.2f} | borrowing from itself {min(v[j]['raw'][0] for j, v in out['table'].items()):.2f} or more")
        if a.lend:
            print(f"  op1 learned {out['source']} {out['learned']:.2f}: " + " | ".join(f"{s} {pairs({k: out['table'][k] for k in (s, NEW)}, 'follow').popitem()[1]:.2f} {pairs({k: out['table'][k] for k in (s, NEW)}, 'alike').popitem()[1]:.2f}" for s in w.skills))
        else:
            show(out["table"])


if __name__ == "__main__":
    main()
