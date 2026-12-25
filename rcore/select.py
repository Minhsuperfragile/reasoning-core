"""Neuron scoring and tile selection.

Ported from:
  nt_heart_lab.compute_fast_pullback_energy_layer   -> energy_scores
  nt_avengers_build.select_floored_ragged_tiles     -> select_tiles
  nt_clean_sub3b.select_ragged_tiles_for_layer      -> select_tiles(min_live=0)

The consumer Gram `G_pull` is not in the repo (it was a local .npz). FIELD_LOG says builds av4..av9
silently ran without it, i.e. with the plain L2 write norm. This port uses that same plain norm.
A dense MLP is the special case of one expert with routing weight 1.
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def energy_scores(spec, xs, ws, chunk=8192):
    """score[e,c] = sqrt(sum_t (w_t * p_te * a_tec)^2) * ||d_ec||, on the student's own inputs."""
    acc = torch.zeros(spec.E, spec.C, dtype=torch.float64, device=spec.device)
    for x, w in zip(xs, ws):
        for s in range(0, len(x), chunk):
            xc, wc = x[s:s + chunk], w[s:s + chunk]
            p = spec.teacher_weights(xc)  # (N, E), zero off the teacher's top-k
            for e in range(spec.E):
                t = p[:, e].nonzero(as_tuple=True)[0]
                if len(t):
                    a = spec.act(xc[t], spec.G[e], spec.U[e]).float() * (p[t, e] * wc[t])[:, None]
                    acc[e] += (a.double() ** 2).sum(0)
    return (acc.sqrt() * spec.D.float().norm(dim=-1).double()).float().cpu().numpy()


def magnitude_scores(spec):
    """Control: weights only, no data."""
    n = lambda m: m.float().norm(dim=-1)
    return (n(spec.G) * n(spec.U) * n(spec.D)).cpu().numpy()


def random_scores(spec, seed):
    """Control: which neurons are kept is pure chance (tile counts per expert are random too)."""
    return np.random.default_rng(seed).random((spec.E, spec.C)).astype(np.float32)


def select_tiles(score, n_tiles, *, tile=32, max_tiles=None, min_live=0):
    """Return the keep mask (E, C). Best `min_live` experts get one tile, the rest go to top energy."""
    E, C = score.shape
    nt = min(C // tile, max_tiles or C // tile)
    order = np.argsort(-score, axis=1)
    ts = np.take_along_axis(score, order, 1)[:, :nt * tile].reshape(E, nt, tile).sum(2)
    n_tiles = min(int(n_tiles), ts.size)
    chosen = np.zeros((E, nt), dtype=bool)
    k = min(int(min_live), E, n_tiles)
    if k > 0:
        chosen[np.argpartition(ts[:, 0], E - k)[-k:], 0] = True
    rem = n_tiles - k
    if rem > 0:
        r = np.where(chosen, -1.0, ts).ravel()
        chosen.ravel()[np.argpartition(r, r.size - rem)[-rem:]] = True
    keep = np.zeros((E, C), dtype=bool)
    for e, c in enumerate(chosen.sum(1)):
        keep[e, order[e, :int(c) * tile]] = True
    return keep
