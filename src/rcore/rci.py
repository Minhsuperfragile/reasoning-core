"""Reasoning Core Index (RCI): is a set of neurons jointly sufficient and necessary for skills hidden while it was chosen?

Per question q (only questions the untouched model answers correctly), c = 1 / number of options:
    only[q]    = 1 if the model is right when ONLY the set K is active
    without[q] = 1 if the model is right when K is removed from the untouched model
    Suf = E[(only - c) / (1 - c)]            0 = guessing, 1 = as good as untouched
    Nec = E[(1 - without) / (1 - c)]         0 = nothing lost, 1 = down to guessing
    PNS = E[(only - c)(1 - without) / (1 - c)^2]     both on the SAME question
    G   = min(PNS, Suf, Nec)
A joint event is never more likely than either part, so the min only enforces that bound; without it two broken
models that always say "yes" / always say "no" would score PNS = 1 on yes/no questions.
A core must also be selective: G_t(K) - G_knowledge(K) > 0 for every hidden skill t.
    RCI = min over hidden skills t of  G_t(K chosen without t) - mean over layer-matched random sets R of G_t(R)
"""
from __future__ import annotations

import numpy as np


def parts(only, without, c):
    """Arrays (..., questions) -> (PNS, Suf, Nec) averaged over the last axis."""
    a, b, c = np.asarray(only, float), np.asarray(without, float), np.asarray(c, float)
    s, n = (a - c) / (1 - c), (1 - b) / (1 - c)
    return (s * n).mean(-1), s.mean(-1), n.mean(-1)


def G(only, without, c):
    return np.minimum.reduce(parts(only, without, c))


def excess(K, R, c, fam=None, B=2000, seed=0):
    """K = (only, without); R = list of the same for random sets. Families inside a skill count equally.

    Returns (estimate, bootstrap draws). Questions are redrawn inside each family, random sets are redrawn too.
    """
    g = np.random.default_rng(seed)
    c = np.asarray(c, float)
    fam = np.zeros(len(c), int) if fam is None else np.asarray(fam)
    r = g.integers(len(R), size=(B, len(R)))
    est, draws = 0.0, np.zeros(B)
    F = np.unique(fam)
    for f in F:
        q = np.flatnonzero(fam == f)
        ix = q[g.integers(len(q), size=(B, len(q)))]
        k = [np.asarray(x) for x in K]
        R_ = [[np.asarray(x) for x in y] for y in R]
        est += G(k[0][q], k[1][q], c[q]) - np.mean([G(x[q], y[q], c[q]) for x, y in R_])
        draws += G(k[0][ix], k[1][ix], c[ix]) - np.take_along_axis(np.stack([G(x[ix], y[ix], c[ix]) for x, y in R_], 1), r, 1).mean(1)
    return est / len(F), draws / len(F)


def g_draws(K, c, fam=None, B=2000, seed=0):
    """G of one set and its bootstrap draws; families count equally."""
    z = np.stack([np.ones(len(c)), np.ones(len(c))]).astype(int)  # a set that changes nothing when removed has G = 0
    return excess(K, [(z[0], z[1])], c, fam, B, seed)


def selective(skill, know, level=0.05):
    """skill, know: (estimate, draws) of G for the same set K. Burden of proof is on the claim that K serves the skill more than knowledge."""
    return skill[0] - know[0], float(np.quantile(skill[1] - know[1], level))


def rci(per_skill, level=0.05):
    """per_skill: {skill: (estimate, draws)}. A core is claimed only if EVERY skill is above zero.

    Requiring all of them keeps the error rate at `level` without a multiple-testing correction
    (intersection-union test, see docs/THEORY.md).
    """
    low = {t: float(np.quantile(d, level)) for t, (_, d) in per_skill.items()}
    worst = min(per_skill, key=lambda t: per_skill[t][0])
    m = np.min([d for _, d in per_skill.values()], 0)
    return dict(rci=float(per_skill[worst][0]), worst=worst, ci=[float(np.quantile(m, .025)), float(np.quantile(m, .975))],
                low=low, core=all(v > 0 for v in low.values()))


def like(mask, seed):
    """Random set with the same number of units in every layer (first axis) as `mask`."""
    import torch
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(mask)
    for l, m in enumerate(mask):
        out[l].view(-1)[torch.randperm(m.numel(), generator=g)[:int(m.sum())]] = True
    return out
