"""Split-half ridge refit. Ported from nt_avengers_build.solve_split_half_cholesky_lowmem.

Fit the correction dW on half A, choose the ridge strength on half B, then refit on A+B.
`rel_chol` is the relative error on half B at the chosen ridge. Note that B picks the ridge (and in
the original pipeline also takes part in neuron selection), so B is not an untouched test set.
"""
from __future__ import annotations

import torch

MULTS = (0.5, 2.5, 10.0, 50.0)


def _reg(diag, mult, base=0.30):
    # np.median averages the two middle values; torch.median does not
    pos = diag[diag > 1e-12]
    tau = max(1e-6, 0.20 * (float(torch.quantile(pos, 0.5)) if len(pos) else 1.0))
    return base * mult * diag.clamp_min(tau) + 1e-6


def _solve(G, B, mult):
    reg = torch.diag(_reg(G.diagonal().double().clamp_min(0), mult).to(G.dtype))
    return torch.cholesky_solve(B, torch.linalg.cholesky(G + reg))


def solve_split_half(GA, BA, GB, BB, yB_sq, mults=MULTS):
    """GA,GB: (P,P) Grams; BA,BB: (P,D) cross terms with the residual. Returns dW, val_gain, mult."""
    best, bm = float(yB_sq), mults[0]
    for m in mults:
        W = _solve(GA, BA, m)  # float32 for the grid, float64 for the final fit, as in the original
        e = yB_sq + float((W * (GB @ W)).double().sum()) - 2 * float((W * BB).double().sum())
        if e < best:
            best, bm = e, m
    gain = (yB_sq - best) / max(yB_sq, 1e-24)
    if gain <= 0:
        return torch.zeros_like(BA), 0.0, bm
    return _solve((GA + GB).double(), (BA + BB).double(), bm), float(gain), bm
