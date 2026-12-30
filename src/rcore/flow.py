"""Conditional causal effect of every neuron, for dense and MoE models, on a small GPU.

A neuron is "removed" by freezing it at its mean mu. With S already removed, m_i its gate (1 = active) and
KL = KL(untouched model || cut model) summed over the scored tokens of one question:

    C(i | S)  ~  - dKL/dm_i  +  1/2 (d log p_S(y) / dm_i)^2 ,   y sampled from the cut model.

Both derivatives follow from the MLP input x and the cotangent v at the MLP output, so no per-question gates are stored:
    d/dm_i = sum over tokens of  p_expert * (a_i - mu_i) * (D_i . v)
Layers that do not fit on the GPU are read from disk when needed (`hold_gb`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .blocks import spec_of
from .build import mlp_name
from .stream import Streamed, Tests


class Mlp(torch.nn.Module):
    """Dense MLP (one expert) or routed experts, with neurons outside `keep` (E, C) frozen at `mu` (E, C)."""

    def __init__(self, mlp):
        super().__init__()
        s = spec_of(mlp)
        self.G, self.U, self.D, self.router, self.k, self.norm = s.G, s.U, s.D, s.router, s.top_k, s.norm
        self.E, self.C, self.d = s.E, s.C, s.d
        self.keep = self.mu = self.fixed = self.x = self.y = self.used = None
        self.trace = False

    def route(self, x):
        v, i = (x @ self.router.T).float().softmax(-1).topk(self.k, -1)
        return ((v / v.sum(-1, keepdim=True)) if self.norm else v), i

    def parts(self, x):
        """Yield (expert, token index, routing weight)."""
        if self.router is None:
            yield 0, None, None
            return
        v, i = self.used
        e, at = i.flatten().sort(stable=True)
        n = torch.bincount(e, minlength=self.E).tolist()
        for j, a in enumerate(at.split(n)):
            if len(a):
                yield j, a // self.k, v.flatten()[a]

    def act(self, x, e):
        return F.silu(x @ self.G[e].T) * (x @ self.U[e].T)

    def forward(self, x):
        s = x.shape
        x = x.reshape(-1, self.d)
        if self.router is not None:
            self.used = self.fixed if self.fixed is not None else self.route(x)
        y = None if self.router is None else torch.zeros_like(x)
        for e, t, p in self.parts(x):
            a = self.act(x if t is None else x[t], e)
            if self.keep is not None:
                a = torch.where(self.keep[e], a, self.mu[e].to(a.dtype))
            o = a @ self.D[e]
            y = o if t is None else y.index_add(0, t, o * p.to(o.dtype)[:, None])
        if self.trace:
            self.x, self.y = x.detach(), y
        return y.view(s)

    @torch.no_grad()
    def stats(self, x, ok):
        """Sum and sum of squares of every activation, and token counts, on real tokens (`ok`)."""
        x, ok = x.reshape(-1, self.d), ok.reshape(-1).to(x.device)
        s1, s2 = (torch.zeros(self.E, self.C, device="cuda") for _ in range(2))
        n = torch.zeros(self.E, device="cuda")
        for e, t, p in self.parts(x):
            w = ok.float() if t is None else ok[t].float()
            a = self.act(x if t is None else x[t], e).float()
            s1[e], s2[e], n[e] = w @ a, (w if p is None else w * p ** 2) @ a ** 2, w.sum()
        return s1, s2, n

    @torch.no_grad()
    def effects(self, vs, row, W):
        """For every cotangent: (sum over questions of g, of g^2, of |g|) per task, shape (tasks, E, C). W: (tasks, rows)."""
        out = [[torch.zeros(len(W), self.E, self.C, device="cuda") for _ in range(3)] for _ in vs]
        for e, t, p in self.parts(self.x):
            am = self.act(self.x if t is None else self.x[t], e).float() - self.mu[e]
            if p is not None:
                am = am * p[:, None]
            r, Dt = row if t is None else row[t], self.D[e].T
            for (g1, g2, ga), v in zip(out, vs):
                c = am * ((v if t is None else v[t]).to(Dt.dtype) @ Dt)
                g = torch.zeros(W.shape[1], self.C, device="cuda").index_add_(0, r, c)
                g1[:, e], g2[:, e], ga[:, e] = W @ g, W @ g ** 2, W @ g.abs()
        return out


class Flow(Streamed):
    keep_ram = False  # True: layers that do not fit on the GPU stay in main memory instead of being read again

    def __init__(self, repo, hold_gb=6.0):
        super().__init__(repo)
        self.hold, self.held, self.raw, self.ram = hold_gb * 1e9, {}, {}, {}
        self.mu = None
        m = self.open(0).mlp_
        self.E, self.C = m.E, m.C
        self.shut(0)

    def open(self, l):
        if l in self.held:
            return self.held[l]
        lay = self.m.model.layers[l]
        nm = mlp_name(lay)
        self.raw[l] = (nm, getattr(lay, nm))
        if l in self.ram:
            lay.load_state_dict({k: v.cuda() for k, v in self.ram[l].items()}, assign=True)
            lay.requires_grad_(False)
        else:
            lay = self.layer(l)
        fits = torch.cuda.memory_allocated() < self.hold
        if not fits and l not in self.ram and self.keep_ram:
            self.ram[l] = {k: v.cpu() for k, v in lay.state_dict().items()}
        w = Mlp(getattr(lay, nm))
        setattr(lay, nm, w)
        object.__setattr__(lay, "mlp_", w)
        if fits:
            self.held[l] = lay
        return lay

    def shut(self, l):
        if l not in self.held:
            nm, raw = self.raw[l]
            setattr(self.m.model.layers[l], nm, raw)
            object.__setattr__(self.m.model.layers[l], "mlp_", None)
            self.drop(l)

    def ctx(self, b):
        """Attention mask and positions of a batch."""
        h = self.emb[:1, None]
        return dict(attention_mask=Tests.mask(b["seg"].cuda()), position_embeddings=self.rot(h, b["pos"].cuda()))

    def put(self, w, l, arm):
        keep = arm if arm is None else arm[l]
        w.keep = None if keep is None else keep.cuda()
        w.mu = None if self.mu is None else self.mu[l].cuda()

    @torch.no_grad()
    def run(self, batches, arms, frozen=(), on_layer=None, take=lambda b, h: h, save=None):
        """Final states `take(b, h)` for every arm and batch: out[arm][batch]. Arm None = untouched.

        frozen: arm numbers whose routing is copied from arm 0 (which must be the untouched model).
        save: list to fill with layer inputs, save[arm][batch][layer] (CPU).
        """
        out = [[None] * len(batches) for _ in arms]
        whole = len(self.held) == self.L
        groups = [[i] for i in range(len(batches))] if whole else [list(range(len(batches)))]
        for ids in groups:
            H = {(a, i): self.embed(batches[i]["ids"]) for a in range(len(arms)) for i in ids}
            C = {i: self.ctx(batches[i]) for i in ids} if whole else None
            for l in range(self.L):
                lay = self.open(l); w = lay.mlp_
                for i in ids:
                    c = C[i] if whole else self.ctx(batches[i])
                    r0 = None
                    for a, arm in enumerate(arms):
                        h = H[a, i]
                        if save is not None:
                            save[a][i].append(h.cpu())
                        self.put(w, l, arm)
                        w.fixed = r0 if a in frozen else None
                        w.trace = on_layer is not None
                        H[a, i] = lay(h.cuda(), **c)
                        if a == 0:
                            r0 = w.used
                        if on_layer is not None:
                            w.stream = H[a, i]
                            on_layer(l, a, batches[i], w)
                        w.x = w.y = w.fixed = w.stream = None
                self.shut(l)
            for (a, i), h in H.items():
                out[a][i] = take(batches[i], h)
        return out

    def mean_acts(self, batches):
        """mu: mean activation on neutral text; a neuron of an expert that never fires gets 0."""
        s, n = torch.zeros(self.L, self.E, self.C, dtype=torch.float64), torch.zeros(self.L, self.E)

        def f(l, a, b, w):
            x, _, k = w.stats(w.x, b["seg"] >= 0)
            s[l] += x.cpu().double(); n[l] += k.cpu()
        self.run(batches, [None], on_layer=f, take=lambda b, h: None)
        self.mu = (s / n.clamp_min(1)[..., None]).float()
        return self.mu

    def energy(self, batches, arms, tasks):
        """Per arm (tasks, L, E, C): rms over tokens of (routing weight * activation * |D| / size of the stream), as in select.py."""
        out = [torch.zeros(tasks, self.L, self.E, self.C, device="cuda") for _ in arms]

        def f(l, a, b, w):
            R, T = b["seg"].shape
            ok = ((b["seg"].cuda() >= 0) / w.stream.float().pow(2).mean(-1).clamp_min(1e-8)).reshape(-1)  # 1 / size^2 of the stream after the layer
            row = torch.arange(R, device="cuda").repeat_interleave(T)
            W = torch.nn.functional.one_hot(b["task"].cuda(), tasks).float().T
            for e, t, p in w.parts(w.x):
                x, k, r = (w.x, ok, row) if t is None else (w.x[t], ok[t] * p ** 2, row[t])
                s = torch.zeros(R, self.C, device="cuda").index_add_(0, r, w.act(x, e).float().pow_(2).mul_(k[:, None]))
                out[a][:, l, e] += W @ s * w.D[e].float().pow(2).sum(-1)
        self.run(batches, arms, on_layer=f, take=lambda b, h: None)
        return [o.sqrt().cpu() for o in out]

    # ---- losses: each returns (list of cotangents at the final state, value per row)
    def kl_head(self, b, h, h0, sample=True):
        s = b["src"].cuda()
        x = h[s[:, 0], s[:, 1]].detach()
        v = [torch.zeros_like(h) for _ in range(2 if sample else 0)]
        val = torch.zeros(len(h), device="cuda")
        for i in range(0, len(x), 1024):
            q = x[i:i + 1024].clone().requires_grad_(sample)
            with torch.set_grad_enabled(sample):
                lq = self.logits(q).log_softmax(-1)
                with torch.no_grad():
                    lp = self.logits(h0[i:i + 1024].cuda()).log_softmax(-1)
                kl = (lp.exp() * (lp - lq)).sum(-1)
            val.index_add_(0, s[i:i + 1024, 0], kl.detach())
            if sample:
                y = torch.multinomial(lq.detach().exp(), 1)
                for u, loss in zip(v, (kl.sum(), lq.gather(1, y).sum())):
                    u.index_put_((s[i:i + 1024, 0], s[i:i + 1024, 1]), torch.autograd.grad(loss, q, retain_graph=True)[0], accumulate=True)
        return v, val

    def totals(self, b, x):
        """Log-probability of every option from states at b['src']; unused slots hold -1e9."""
        o = b["owner"].cuda()
        lp = torch.cat([self.logits(q).log_softmax(-1).gather(1, t.cuda()[:, None])[:, 0] for q, t in zip(x.split(1024), b["tgt"].split(1024))])
        base = torch.full((len(b["key"]), 8), -1e9, device="cuda")
        for r, k in enumerate(b["key"]):
            base[r, :k[2]] = 0
        return base.index_put((o[:, 0], o[:, 1]), lp, accumulate=True)

    def margin_head(self, b, h):
        s, g = b["src"].cuda(), b["gold"].cuda()[:, None]
        x = h[s[:, 0], s[:, 1]].detach().requires_grad_()
        with torch.enable_grad():
            t = self.totals(b, x)
            m = t.gather(1, g)[:, 0] - t.scatter(1, g, -1e9).logsumexp(1)
        v = torch.zeros_like(h).index_put_((s[:, 0], s[:, 1]), torch.autograd.grad(m.sum(), x)[0], accumulate=True)
        return [v], m.detach()

    def score(self, batches, arms, tasks, head, teacher=None):
        """Per arm: dict(first, second) each (tasks, L, E, C), and value (tasks,), all averaged over questions.

        head "kl": first = -dKL/dm, second = 1/2 g^2, abs = mean over questions of |dKL/dm|. head "margin": second = |d margin / dm| (the score used so far).
        """
        n = torch.zeros(tasks)
        for b in batches:
            n.index_add_(0, b["task"], torch.ones(len(b["task"])))
        n = n.clamp_min(1)
        res = [dict(first=torch.zeros(tasks, self.L, self.E, self.C), second=torch.zeros(tasks, self.L, self.E, self.C), abs=torch.zeros(tasks, self.L, self.E, self.C), value=torch.zeros(tasks)) for _ in arms]
        whole = len(self.held) == self.L
        groups = [[i] for i in range(len(batches))] if whole else [list(range(len(batches)))]
        acc = lambda name, a: res[a][name]
        gpu = [{k: torch.zeros(tasks, self.L, self.E, self.C, device="cuda") for k in ("first", "second", "abs")} for _ in arms] if whole else None
        for ids in groups:
            bs = [batches[i] for i in ids]
            save = [[[] for _ in bs] for _ in arms]
            fin = self.run(bs, arms, save=save if not whole else None) if not whole else [[None] * len(bs) for _ in arms]
            V = {}
            for a, arm in enumerate(arms):
                for j, b in enumerate(bs):
                    if whole:
                        h = self.embed(b["ids"]); c = self.ctx(b)
                        with torch.no_grad():
                            for l in range(self.L):
                                save[a][j].append(h)
                                w = self.held[l].mlp_; self.put(w, l, arm)
                                h = self.held[l](h, **c)
                    else:
                        h = fin[a][j]
                    v, val = self.kl_head(b, h, teacher[ids[j]]) if head == "kl" else self.margin_head(b, h)
                    res[a]["value"].index_add_(0, b["task"], val.cpu())
                    V[a, j] = v
                if whole:
                    self._back(bs, a, arm, save[a], V, tasks, gpu[a])
                    save[a] = None
            if not whole:
                for l in reversed(range(self.L)):
                    lay = self.open(l)
                    for a, arm in enumerate(arms):
                        g = {k: torch.zeros(tasks, self.E, self.C, device="cuda") for k in ("first", "second", "abs")}
                        for j, b in enumerate(bs):
                            V[a, j] = self._vjp(lay, l, arm, b, self.ctx(b), save[a][j].pop().cuda(), V[a, j], tasks, g)
                        for k in g:
                            res[a][k][:, l] += g[k].cpu()
                    self.shut(l)
        for a, r in enumerate(res):
            for k in ("first", "second", "abs"):
                r[k] = (gpu[a][k].cpu() if whole else r[k]) / n[:, None, None, None]
            r["value"] /= n
        return res

    def _back(self, bs, a, arm, save, V, tasks, g):
        for j, b in enumerate(bs):
            c = self.ctx(b)
            for l in reversed(range(self.L)):
                V[a, j] = self._vjp(self.held[l], l, arm, b, c, save[j].pop(), V[a, j], tasks, {k: t[:, l] for k, t in g.items()})

    def _vjp(self, lay, l, arm, b, c, h, vs, tasks, g):
        w = lay.mlp_
        self.put(w, l, arm)
        w.trace = True
        h = h.detach().requires_grad_()
        with torch.enable_grad():
            y = lay(h, **c)
        gr = [torch.autograd.grad(y, (h, w.y), v, retain_graph=i + 1 < len(vs)) for i, v in enumerate(vs)]
        R = len(b["task"])
        W = torch.zeros(tasks, R, device="cuda")
        W[b["task"].cuda(), torch.arange(R, device="cuda")] = 1
        row = torch.arange(R, device="cuda").repeat_interleave(b["ids"].shape[1])
        with torch.no_grad():
            e = w.effects([x[1].reshape(-1, w.d) for x in gr], row, W)
            if len(vs) == 2:
                g["first"] -= e[0][0]
                g["second"] += .5 * e[1][1]
                g["abs"] += e[0][2]
            else:
                g["first"] -= e[0][0]
                g["second"] += e[0][2]
        w.x = w.y = None
        w.trace = False
        return [x[0].detach() for x in gr]


def rows(tok, texts, task, max_cells=3000):
    """Batches for the KL score. texts: [(prompt, answer)], the answer tokens are scored. task: task number of every text."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    R = sorted(((enc(p), enc(a), t, i) for i, ((p, a), t) in enumerate(zip(texts, task))), key=lambda r: len(r[0]) + len(r[1]))
    out, cur = [], []
    size = lambda r: len(r[0]) + len(r[1])

    def pack(R):
        L = max(map(size, R))
        ids, seg, pos = torch.zeros(len(R), L, dtype=torch.long), torch.full((len(R), L), -1), torch.arange(L).expand(len(R), L).clone()
        src, tgt = [], []
        for r, (p, a, _, _) in enumerate(R):
            ids[r, :len(p) + len(a)] = torch.tensor(p + a); seg[r, :len(p) + len(a)] = 0
            src += [(r, len(p) - 1 + j) for j in range(len(a))]; tgt += a
        return dict(ids=ids, seg=seg, pos=pos, src=torch.tensor(src), tgt=torch.tensor(tgt), task=torch.tensor([r[2] for r in R]), which=[r[3] for r in R])
    for r in R:
        if cur and size(r) * (len(cur) + 1) > max_cells:
            out.append(pack(cur)); cur = []
        cur.append(r)
    return out + [pack(cur)]


def at_src(b, h):
    s = b["src"].cuda()
    return h[s[:, 0], s[:, 1]]
