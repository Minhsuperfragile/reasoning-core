"""A small decoder-only transformer whose MLP neurons can be (a) trained only by chosen tasks and (b) frozen at their mean.

MLP neuron i of layer l: a_i = silu(G_i . x) * (U_i . x), output += a_i * D[:, i]  (SwiGLU, as in Granite and OLMoE).

Gradient routing. w (rows, C) in [0, 1] is the weight of row r's gradient for neuron i. The forward pass never changes;
on the backward pass neuron i receives w times the gradient on G_i, U_i, D[:, i] and on what flows back through a_i.
With w = 0 a neuron still takes part in the row, it just does not learn from it (as in run_rci_route.py).
Attention, embeddings and norms learn from every row: only MLP neurons are measured, so only they are routed.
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
    maxlen: int = 32


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        h = x.to(torch.promote_types(x.dtype, torch.float32))  # bf16 is raised to float32; float64 stays
        return x * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.w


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
        return self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))

    def acts(self, x):
        return F.silu(x @ self.G.T) * (x @ self.U.T)


class Net(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.emb, self.pos = nn.Embedding(c.vocab, c.d), nn.Parameter(torch.randn(c.maxlen, c.d) * .02)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.nf, self.head = Norm(c.d), nn.Linear(c.d, c.vocab, bias=False)
        nn.init.normal_(self.emb.weight, std=.02)

    def forward(self, ids, at, route=None, keep=None, mu=None, gate=None, trace=None):
        """Logits at positions `at` (rows,), shape (rows, vocab).

        route: (rows, C) gradient weights, same for every layer. keep: (L, C) bool, neurons outside it are frozen at mu (L, C).
        gate: (rows, L, C) float, a = mu + gate * (a - mu); one copy per row, so its gradient is per question.
        trace: list, filled with (activations (rows, T, C), stream after the layer (rows, T, d)) per layer.
        """
        x = self.emb(ids) + self.pos[:ids.shape[1]]
        for l, b in enumerate(self.blocks):
            x = x + b.attn(b.n1(x))
            a = b.acts(b.n2(x))
            if gate is not None:
                a = mu[l] + gate[:, l, None, :] * (a - mu[l])
            elif keep is not None:
                a = torch.where(keep[l], a, mu[l].to(a.dtype))
            if route is None:
                y = a @ b.D.T.to(a.dtype)
            else:
                w = route[:, None, :].to(a.dtype)
                a = a.detach() + w * (a - a.detach())  # same value, gradient scaled by w
                y = (a * w) @ b.D.T.to(a.dtype) + (a * (1 - w)) @ b.D.detach().T.to(a.dtype)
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
