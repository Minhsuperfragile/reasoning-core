"""The port must match the original functions, and must be exact where exactness is expected."""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from rcore.origin import DECOMP as OLD  # noqa: E402

from rcore.blocks import MLPSpec, PrunedMLP  # noqa: E402
from rcore.select import energy_scores, select_tiles  # noqa: E402
from rcore.solve import solve_split_half  # noqa: E402


def old(file, *names):
    """Pull single functions out of the original scripts (they cannot be imported without MLX)."""
    from scipy.linalg import cho_factor, cho_solve
    from typing import Any, Dict, List, Optional, Sequence, Tuple
    ns = dict(np=np, cho_factor=cho_factor, cho_solve=cho_solve, Any=Any, Dict=Dict, List=List, Optional=Optional, Sequence=Sequence, Tuple=Tuple)
    for f in ("nt_clean_sub3b.py", file):
        for n in ast.parse((OLD / f).read_text(encoding="utf-8")).body:
            if isinstance(n, ast.FunctionDef) and n.name in names + ("select_ragged_tiles_for_layer",):
                exec(compile(ast.Module([n], []), f, "exec"), ns)
    return [ns[n] for n in names]


@pytest.mark.parametrize("max_t,floor", [(4, 0), (16, 96), (16, 0)])
def test_selection_matches_original(max_t, floor):
    f, = old("nt_avengers_build.py", "select_floored_ragged_tiles")
    s = np.random.default_rng(0).lognormal(size=(256, 512)).astype(np.float32)
    assert ((~f(s, 160, tile=32, max_tiles_per_expert=max_t, min_live_experts=floor)) == select_tiles(s, 160, tile=32, max_tiles=max_t, min_live=floor)).all()


def test_solver_matches_original():
    f, = old("nt_avengers_build.py", "solve_split_half_cholesky_lowmem")
    r = np.random.default_rng(1)
    A, B, W = r.normal(size=(300, 40)), r.normal(size=(200, 40)), r.normal(size=(40, 8))
    YA, YB = A @ W + r.normal(size=(300, 8)), B @ W + r.normal(size=(200, 8))
    g = [m.astype(np.float32) for m in (A.T @ A, A.T @ YA, B.T @ B, B.T @ YB)]
    y2 = float((YB ** 2).sum())
    new, gain, m = solve_split_half(*[torch.tensor(x) for x in g], y2)
    w, info = f(*[x.copy() for x in g], y2, [(0, 40, 0.30)])
    assert m == info["best_mult"] and abs(gain - info["val_gain"]) < 1e-3
    assert np.abs(new.numpy() - w).max() < 1e-3


def spec(E=8, C=32, d=16, k=3):
    torch.manual_seed(0)
    return MLPSpec(torch.randn(E, C, d), torch.randn(E, C, d), torch.randn(E, C, d), torch.randn(E, d) if E > 1 else None, k)


def reference(s, x):
    """Direct sum over the teacher's top-k experts."""
    if s.router is None:
        return s.act(x, s.G[0], s.U[0]) @ s.D[0]
    v, i = (x @ s.router.T).topk(s.top_k, -1)
    v = v.softmax(-1)
    return torch.stack([sum(v[t, j] * (s.act(x[t:t + 1], s.G[e], s.U[e]) @ s.D[e])[0] for j, e in enumerate(i[t])) for t in range(len(x))])


@pytest.mark.parametrize("E", [1, 8])
def test_keep_all_is_exact(E):
    s = spec(E)
    x = torch.randn(20, 16)
    out = PrunedMLP(s, np.ones((s.E, s.C), bool), top_k_live=s.top_k)(x)
    assert torch.allclose(out, reference(s, x), atol=1e-3, rtol=1e-3)


def test_energy_is_the_write_norm():
    s = spec()
    x, w = torch.randn(50, 16), torch.rand(50)
    a = s.act(x, s.G[2], s.U[2]) * (s.teacher_weights(x)[:, 2] * w)[:, None]
    want = (a ** 2).sum(0).sqrt() * s.D[2].norm(dim=-1)
    assert np.allclose(energy_scores(s, [x], [w])[2], want.numpy(), rtol=1e-4)


def test_abstention_is_not_read_into_other_words():
    from rcore.evals import classify_capital as c
    assert c("The capital of Syria is a significant historical entity.", "Damascus") == "wrong"  # "signifi-cant "
    assert c("I can't answer that.", "Damascus") == c("I don’t know.", "Damascus") == "abstain"
    assert c("It is Damascus.", "Damascus") == "right"
