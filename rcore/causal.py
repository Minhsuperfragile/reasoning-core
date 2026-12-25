"""Causal neuron scoring for one dense model held whole on the GPU. No refit, no training.

Score of a neuron on one question = estimated loss of answer margin if that neuron were frozen at its
average value: sum over tokens of (a - mean) * d(margin)/da. The gradient is averaged over several points
between "every neuron frozen" and "untouched" (integrated gradients), so it also sees a damaged model.
margin = log p(right answer) - log sum p(wrong answers).
"""
from __future__ import annotations

import json
import random

import torch
from torch.utils.checkpoint import checkpoint

from .evals import SCIQ, mc_items, names, two_step_items
from .stream import DATA, Streamed, Tests, qa

CLUSTERS = {  # families in one cluster share a skill, so they are hidden together
    "logic": ("order", "rule"),
    "lookup": ("lookup", "hop"),
    "maths": ("arith", "csv", "word"),
    "state": ("box",),
    "count": ("count",),
}  # `swap` and `after` were dropped: the untouched model scores 0.42 and 0.70


def extra_items(n=200, seed=33):
    r = random.Random(seed)
    F = dict(box=[], swap=[], after=[], count=[])
    col = "red blue green black white brown pink grey".split()
    things = "coin key ring stamp button shell".split()
    for _ in range(n):
        a, b = r.sample(things, 2)
        c = r.sample(col, 4)
        # the asked object is moved first or last, so "last box named" scores 50%
        moves = [f"The {a} is moved to the {c[2]} box.", f"The {b} is moved to the {c[3]} box."]
        r.shuffle(moves)
        F["box"].append((f"The {a} is in the {c[0]} box. The {b} is in the {c[1]} box. {' '.join(moves)} Which box is the {a} in now? Reply with the colour only.", c[:], 2))
        p, c = names(r, 3), r.sample(col, 3)
        hold = dict(zip(p, c))
        x, y = r.sample(p, 2)
        hold[x], hold[y] = hold[y], hold[x]
        w = r.choice(p)
        F["swap"].append((" ".join(f"{q} holds the {k} ball." for q, k in zip(p, c)) + f" Then {x} and {y} swap their balls. Which ball does {w} hold now? Reply with the colour only.", c, c.index(hold[w])))
        p = names(r, 6)
        i = r.randrange(5)
        F["after"].append((f"The queue is: {', '.join(p)}. Who stands directly behind {p[i]}? Reply with the name only.", [p[i + 1]] + r.sample([q for j, q in enumerate(p) if j not in (i, i + 1)], 3), 0))
        k = r.sample(col, 3)
        m = r.randint(1, 5)
        s = [k[0]] * m + [r.choice(k[1:]) for _ in range(r.randint(2, 4))]
        r.shuffle(s)
        o = [m] + r.sample([z for z in range(1, 8) if z != m], 3)
        F["count"].append((f"Balls: {', '.join(s)}. How many balls are {k[0]}? Reply with the number only.", [str(z) for z in o], 0))
    return F


def test_items(n=200):
    F = mc_items(n) | two_step_items(n) | extra_items(n)
    return {f: v for f, v in F.items() if f not in ("swap", "after")}


def calib_items(n, seed):
    """New items of every family. Facts: SciQ questions absent from the test; capitals are never used here."""
    F = mc_items(n, seed=seed) | two_step_items(n, seed=seed + 1) | extra_items(n, seed=seed + 2)
    used = {q for its in test_items().values() for q, _, _ in its}
    sq = [x for x in json.loads(SCIQ.read_text(encoding="utf-8")) if 40 < len(x["support"]) < 900]
    sq = [x for x in sq if f"{x['question']} Reply with the answer only." not in used]
    F["sciq_closed"] = [(f"{x['question']} Reply with the answer only.", [x["correct_answer"], x["distractor1"], x["distractor2"], x["distractor3"]], 0)
                        for x in random.Random(seed).sample(sq, min(n, len(sq)))]
    for f in ("capital", "sciq_open", "swap", "after"):
        del F[f]
    return {f: [x for x in its if x[0] not in used] for f, its in F.items()}


class Items(Tests):
    def __init__(self, tok, items, max_cells):
        self.items = items
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        rows = [(f, i, enc(qa(q)), [enc(" " + o) for o in opts]) for f, its in items.items() for i, (q, opts, _) in enumerate(its)]
        size = lambda r: len(r[2]) + sum(map(len, r[3]))
        rows.sort(key=size)
        self.batches, cur = [], []
        for r in rows:
            if cur and size(r) * (len(cur) + 1) > max_cells:
                self.batches.append(self._pack(cur)); cur = []
            cur.append(r)
        self.batches.append(self._pack(cur))


class MLP(torch.nn.Module):
    """Dense SwiGLU MLP whose neurons can be frozen at `mu` (keep=False) or faded towards it (alpha<1)."""

    def __init__(self, m):
        super().__init__()
        self.g, self.u, self.d = m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight
        C = self.g.shape[0]
        self.mu = torch.zeros(C, device="cuda")
        self.keep, self.alpha, self.hook = None, None, None

    def forward(self, x):
        if self.hook is not None and torch.is_grad_enabled():  # recompute in the backward pass: 8192 values per token are too many to store
            return checkpoint(self.run, x, use_reentrant=False)
        return self.run(x)

    def run(self, x):
        a = torch.nn.functional.silu(x @ self.g.T) * (x @ self.u.T)
        if self.hook is not None:
            a = self.hook(self, a)
        if self.keep is not None:
            a = torch.where(self.keep, a, self.mu.to(a.dtype))
        return a @ self.d.T


class Model(Streamed):
    def __init__(self, repo):
        super().__init__(repo)
        self.mlps = []
        for l in range(self.L):
            lay = self.layer(l)
            lay.mlp = MLP(lay.mlp)
            self.mlps.append(lay.mlp)
        self.C = self.mlps[0].g.shape[0]

    def states(self, b):
        h = self.embed(b["ids"])
        mask, pos = self.mask(b["seg"].cuda()), self.rot(h[:1, :1], b["pos"].cuda())
        for lay in self.m.model.layers:
            h = lay(h, attention_mask=mask, position_embeddings=pos)
        return h

    mask = staticmethod(Tests.mask)

    def totals(self, b, h):
        """Log-probability of every option, (items, 8); unused option slots hold -1e9."""
        s, o = b["src"].cuda(), b["owner"].cuda()
        lp = self.logits(h[s[:, 0], s[:, 1]]).log_softmax(-1).gather(1, b["tgt"].cuda()[:, None])[:, 0]
        base = torch.full((len(b["key"]), 8), -1e9, device="cuda")
        for r, (_, _, n) in enumerate(b["key"]):
            base[r, :n] = 0
        return base.index_put((o[:, 0], o[:, 1]), lp, accumulate=True)

    def set_keep(self, keep):
        for l, m in enumerate(self.mlps):
            m.keep = None if keep is None else keep[l].cuda()

    @torch.no_grad()
    def test(self, T, keep=None):
        """{family: [0/1 per item]}"""
        self.set_keep(keep)
        hit = {f: [0] * len(v) for f, v in T.items.items()}
        for b in T.batches:
            for (f, i, _), j in zip(b["key"], self.totals(b, self.states(b)).argmax(1).tolist()):
                hit[f][i] = int(j == T.items[f][i][2])
        self.set_keep(None)
        return hit

    @torch.no_grad()
    def text_stats(self, rows, bs=16):
        """Mean and root-mean-square activation of every neuron on plain text (L, C)."""
        s1, s2 = (torch.zeros(self.L, self.C, dtype=torch.float64, device="cuda") for _ in range(2))
        idx = {id(m): l for l, m in enumerate(self.mlps)}

        def hook(m, a):
            f = a.float().flatten(0, 1)
            s1[idx[id(m)]] += f.sum(0); s2[idx[id(m)]] += f.pow(2).sum(0)
            return a

        for m in self.mlps:
            m.hook = hook
        for x in rows.split(bs):
            T = x.shape[1]
            seg = torch.zeros_like(x)
            self.states(dict(ids=x, seg=seg, pos=torch.arange(T)[None].expand_as(x)))
        for m in self.mlps:
            m.hook = None
        n = rows.numel()
        return (s1 / n).float(), (s2 / n).sqrt().float()

    def attribute(self, T, alphas=(0.25, 0.5, 0.75, 1.0)):
        """{family: (signed mean, mean absolute)} of the per-item effect, each (L, C) on the CPU."""
        out = {f: [torch.zeros(self.L, self.C, device="cuda") for _ in range(2)] for f in T.items}
        fams = list(T.items)
        for b in T.batches:
            n = len(b["key"])
            gates = [torch.zeros(n, self.C, device="cuda") for _ in self.mlps]
            gold = torch.tensor([T.items[f][i][2] for f, i, _ in b["key"]], device="cuda")
            for al in alphas:
                gs = [torch.full((n, 1, self.C), al, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in self.mlps]
                for m, g in zip(self.mlps, gs):
                    m.hook = lambda m, a, g=g: (mu := m.mu.to(a.dtype)) + (a - mu) * g
                t = self.totals(b, self.states(b))
                right = t.gather(1, gold[:, None])[:, 0]
                margin = right - t.scatter(1, gold[:, None], -1e9).logsumexp(1)
                for acc, g in zip(gates, torch.autograd.grad(margin.sum(), gs)):
                    acc += g[:, 0].float() / len(alphas)
            for m in self.mlps:
                m.hook = None
            fam = torch.tensor([fams.index(f) for f, _, _ in b["key"]], device="cuda")
            for k in fam.unique().tolist():
                f, sel = fams[k], fam == k
                for l, g in enumerate(gates):
                    out[f][0][l] += g[sel].sum(0) / len(T.items[f])
                    out[f][1][l] += g[sel].abs().sum(0) / len(T.items[f])
        return {f: [x.cpu() for x in v] for f, v in out.items()}

    def attribute_text(self, rows, bs=8):
        """Mean absolute effect of every neuron on how well the model predicts plain text, per row (L, C)."""
        acc = torch.zeros(self.L, self.C, device="cuda")
        for x in rows.split(bs):
            gs = [torch.ones(len(x), 1, self.C, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in self.mlps]
            for m, g in zip(self.mlps, gs):
                m.hook = lambda m, a, g=g: (mu := m.mu.to(a.dtype)) + (a - mu) * g
            h = self.states(dict(ids=x, seg=torch.zeros_like(x), pos=torch.arange(x.shape[1])[None].expand_as(x)))
            lp = self.logits(h[:, :-1]).log_softmax(-1).gather(2, x[:, 1:, None].cuda()).sum()
            for l, g in enumerate(torch.autograd.grad(lp, gs)):
                acc[l] += g[:, 0].float().abs().sum(0) / len(rows)
        for m in self.mlps:
            m.hook = None
        return acc.cpu()

    @torch.no_grad()
    def text_loss(self, rows, keep=None, bs=8):
        self.set_keep(keep)
        tot = 0.0
        for x in rows.split(bs):
            h = self.states(dict(ids=x, seg=torch.zeros_like(x), pos=torch.arange(x.shape[1])[None].expand_as(x)))
            tot -= float(self.logits(h[:, :-1]).log_softmax(-1).gather(2, x[:, 1:, None].cuda()).sum())
        self.set_keep(None)
        return tot / (rows.numel() - len(rows))

    @torch.no_grad()
    def write(self, prompts, keep=None, n=12, bs=32):
        """Greedy text without a cache; prompts are token lists of similar length."""
        self.set_keep(keep)
        out = []
        for s0 in range(0, len(prompts), bs):
            seqs = [list(p) for p in prompts[s0:s0 + bs]]
            for _ in range(n):
                L = max(map(len, seqs))
                ids, seg = torch.zeros(len(seqs), L, dtype=torch.long), torch.full((len(seqs), L), -1)
                for i, q in enumerate(seqs):
                    ids[i, :len(q)] = torch.tensor(q); seg[i, :len(q)] = 0
                h = self.states(dict(ids=ids, seg=seg, pos=torch.arange(L)[None].expand_as(ids)))
                nx = self.logits(h[torch.arange(len(seqs)), torch.tensor([len(q) - 1 for q in seqs])]).argmax(-1).tolist()
                for q, t in zip(seqs, nx):
                    q.append(t)
            out += [self.tok.decode(q[len(p):]) for q, p in zip(seqs, prompts[s0:s0 + bs])]
        self.set_keep(None)
        return out


def text_rows(tok, corpus, split, T=384):
    raw = json.loads((DATA / "common.json").read_text(encoding="utf-8"))[corpus][split]
    s = [t for q, a in raw for t in tok(f"{qa(q)} {a}\n\n", add_special_tokens=False)["input_ids"]]
    return torch.tensor(s[:len(s) // T * T]).view(-1, T)


def pct(x):
    """Rank of every neuron in the whole model, 0 (worst) to 1 (best)."""
    f = x.flatten()
    r = torch.empty_like(f)
    r[f.argsort()] = torch.linspace(0, 1, len(f))
    return r.view_as(x)


def cluster_rank(att, fams, kind):
    """Rank of a neuron for one skill; every family counts equally."""
    return pct(sum(att[f][kind] / att[f][1].sum() for f in fams) / len(fams))


def top(score, n):
    k = torch.zeros(score.numel(), dtype=torch.bool)
    k[score.flatten().topk(int(n)).indices] = True
    return k.view_as(score)


def top_per_layer(score, frac):
    return torch.stack([top(s, round(frac * len(s))) for s in score])


def shrink(M, T, clusters, how, stops, rate=0.12, layer_floor=0.02, start=None):
    """Cut a little, score again on the damaged model, repeat. Returns {fraction kept: mask}.

    `how`: "min" keeps neurons useful for every skill, "mean" keeps neurons useful on average.
    """
    N = M.L * M.C
    keep = torch.ones(M.L, M.C, dtype=torch.bool) if start is None else start.clone()
    out, stops = {}, sorted(stops, reverse=True)
    while stops:
        n = max(int(keep.sum() * (1 - rate)), int(stops[0] * N))
        M.set_keep(keep)
        att = M.attribute(T, alphas=(1.0,))
        r = torch.stack([cluster_rank(att, c, 1) for c in clusters])
        s = r.min(0).values if how == "min" else r.mean(0)
        s = s.masked_fill(~keep, -1.0)
        floor = torch.stack([top(x, layer_floor * M.C) for x in s])  # no layer is emptied completely
        keep = top(s + floor * 2.0 * keep, n) & keep
        if n <= int(stops[0] * N):
            out[stops.pop(0)] = keep.clone()
    M.set_keep(None)
    return out
