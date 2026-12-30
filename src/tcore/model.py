"""A small decoder-only transformer whose MLP neurons can be (a) trained only by chosen tasks and (b) frozen at their mean.

MLP neuron i of layer l: a_i = silu(G_i . x) * (U_i . x), output += a_i * D[:, i]  (SwiGLU, as in Granite and OLMoE).

Gradient routing. w (rows, C) in [0, 1] is the weight of row r's gradient for neuron i. The forward pass never changes;
on the backward pass the gradient on G_i, U_i, D[:, i] is multiplied by w. With w = 0 a neuron still takes part in the row, it
just does not learn from it (as in run_rci_route.py). What flows back THROUGH the neuron to the layers below is never cut:
cutting it too gave attention and embeddings a wrong gradient, and such models did not learn (docs/prereg/PREREG_TCORE.md).
Attention, embeddings and norms learn from every row: only MLP neurons are measured, so only they are routed.

Positions are rotary, and embeddings start at std 1: with .02 the tokens were lost next to what the layers add.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Cfg:
    vocab: int
    d: int = 256
    layers: int = 4
    heads: int = 4
    C: int = 1024  # MLP neurons per layer


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        h = x.to(torch.promote_types(x.dtype, torch.float32))  # bf16 is raised to float32; float64 stays
        return x * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.w


def rotate(x):
    """Rotary positions for x (..., T, k): pairs of coordinates turn by an angle that grows with the position."""
    T, k = x.shape[-2:]
    f = 10000 ** (-torch.arange(0, k, 2, device=x.device) / k)
    a = torch.arange(T, device=x.device)[:, None] * f
    c, s, u, v = a.cos().to(x.dtype), a.sin().to(x.dtype), x[..., ::2], x[..., 1::2]
    return torch.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


class Routed(torch.autograd.Function):
    """x @ W.T; the gradient on W counts output (or input) neuron i of row r with weight w[r, 0, i], the gradient on x is untouched."""

    @staticmethod
    def forward(ctx, x, W, w, neurons_out):
        ctx.save_for_backward(x, W, w)
        ctx.out = neurons_out
        return x @ W.T

    @staticmethod
    def backward(ctx, g):
        x, W, w = ctx.saved_tensors
        a, b = (g * w.to(g.dtype), x.to(g.dtype)) if ctx.out else (g, x.to(g.dtype) * w.to(g.dtype))
        return (g @ W.to(g.dtype)).to(x.dtype), (a.flatten(0, -2).T @ b.flatten(0, -2)).to(W.dtype), None, None


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2, self.h = Norm(c.d), Norm(c.d), c.heads
        self.qkv, self.o = nn.Linear(c.d, 3 * c.d, bias=False), nn.Linear(c.d, c.d, bias=False)
        s = c.d ** -.5
        self.G, self.U = nn.Parameter(torch.randn(c.C, c.d) * s), nn.Parameter(torch.randn(c.C, c.d) * s)
        self.D = nn.Parameter(torch.randn(c.d, c.C) * c.C ** -.5 / (2 * c.layers) ** .5)

    def attn(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True).transpose(1, 2).reshape(B, T, d))

    def acts(self, x, w=None):
        if w is None:
            return F.silu(x @ self.G.T) * (x @ self.U.T)
        return F.silu(Routed.apply(x, self.G, w, True)) * Routed.apply(x, self.U, w, True)


class Net(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)  # std 1
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.nf, self.head = Norm(c.d), nn.Linear(c.d, c.vocab, bias=False)

    def forward(self, ids, at, route=None, keep=None, mu=None, gate=None, trace=None):
        """Logits at positions `at` (rows,), shape (rows, vocab).

        route: (rows, C) gradient weights, same for every layer. keep: (L, C) bool, neurons outside it are frozen at mu (L, C).
        gate: (rows, L, C) float, a = mu + gate * (a - mu); one copy per row, so its gradient is per question.
        trace: list, filled with (activations (rows, T, C), stream after the layer (rows, T, d)) per layer.
        """
        x = self.emb(ids)
        for l, b in enumerate(self.blocks):
            x = x + b.attn(b.n1(x))
            w = None if route is None else route[:, None, :]
            a = b.acts(b.n2(x), w)
            if gate is not None:
                a = mu[l] + gate[:, l, None, :] * (a - mu[l])
            elif keep is not None:
                a = torch.where(keep[l], a, mu[l].to(a.dtype))
            y = a @ b.D.T.to(a.dtype) if w is None else Routed.apply(a, b.D, w, False)
            x = x + y
            if trace is not None:
                trace.append((a.detach(), x.detach()))
        h = x[torch.arange(len(ids), device=ids.device), at]
        return self.head(self.nf(h))


def save(path, net, **meta):
    torch.save(dict(cfg=asdict(net.c), state=net.state_dict(), **meta), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=False)
    net = Net(Cfg(**d["cfg"])).to(device)
    net.load_state_dict(d["state"])
    return net.eval(), d
