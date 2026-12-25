"""One view of a dense SwiGLU MLP and a routed MoE block, and the pruned block that replaces either."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPSpec:
    """G,U,D: (E, C, d) rows of gate/up/down per neuron. `router` is None for a dense MLP (E=1)."""

    def __init__(self, G, U, D, router=None, top_k=None, norm=True):
        self.G, self.U, self.D, self.router, self.top_k = G, U, D, router, top_k
        self.norm = norm  # False for OLMoE: top-k weights are raw softmax values
        self.E, self.C, self.d = G.shape
        self.device = G.device

    @staticmethod
    def act(x, g, u):
        return F.silu(x @ g.T) * (x @ u.T)

    def probs(self, x):
        """Full softmax divided by the teacher's top-k mass, so top-k entries equal teacher weights."""
        if self.router is None:
            return torch.ones(len(x), 1, device=x.device)
        p = (x @ self.router.T).float().softmax(-1)
        return p / p.topk(self.top_k, -1).values.sum(-1, keepdim=True) if self.norm else p

    def teacher_weights(self, x):
        p = self.probs(x)
        if self.router is None:
            return p
        v, i = p.topk(self.top_k, -1)
        return torch.zeros_like(p).scatter_(1, i, v)


def spec_of(mlp):
    if hasattr(mlp, "gate_proj"):  # Qwen3.5 and other dense SwiGLU MLPs
        return MLPSpec(mlp.gate_proj.weight[None], mlp.up_proj.weight[None], mlp.down_proj.weight.T[None])
    ex = mlp.experts  # GraniteMoe (`router`) or OLMoE (`gate`)
    r = mlp.router if hasattr(mlp, "router") else mlp.gate
    G, U = ex.gate_up_proj.chunk(2, dim=1)
    return MLPSpec(G, U, ex.down_proj.transpose(1, 2), r.weight, r.top_k, getattr(r, "norm_topk_prob", True))


class PrunedMLP(nn.Module):
    """Kept neurons only. Routing is `sink_topk` (SinkFilteredMLPBlock in nt_routing_ops.py):

    the softmax still runs over ALL experts, so mass on deleted experts is lost, not handed to others.
    """

    def __init__(self, spec: MLPSpec, keep, top_k_live=8):
        super().__init__()
        e, c = torch.as_tensor(keep).nonzero(as_tuple=True)
        self.n = len(e)
        e, c = e.to(spec.device), c.to(spec.device)
        self.register_buffer("G", spec.G[e, c].clone())
        self.register_buffer("U", spec.U[e, c].clone())
        self.register_buffer("D", spec.D[e, c].clone())
        self.register_buffer("e", e)
        self.spec_probs = spec.probs if spec.router is not None else None
        live = torch.zeros(spec.E, dtype=torch.bool, device=spec.device)
        live[e] = True
        self.register_buffer("live", live)
        self.k = min(top_k_live, int(live.sum()))

    def phi(self, x):
        """Routed activations (N, kept) in float32; output is phi @ D."""
        h = MLPSpec.act(x, self.G, self.U).float()
        if self.spec_probs is not None:
            p = self.spec_probs(x) * self.live
            kth = p.topk(self.k, -1).values[:, -1:]
            h = h * torch.where(p >= kth, p, 0.0)[:, self.e]
        return h

    def forward(self, x):
        if self.n == 0:
            return torch.zeros_like(x)
        f = x.reshape(-1, x.shape[-1])
        return (self.phi(f).to(x.dtype) @ self.D).view_as(x)
