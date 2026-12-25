"""Checks for the small-transformer experiment. CPU only, tiny model; no real training run."""
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tcore.data import FACT, KINDS, SKILLS, TASKS, World  # noqa: E402
from tcore.find import choose, cut, kappa_effects, mean_acts, right, teacher  # noqa: E402
from tcore.model import Cfg, Net  # noqa: E402
from tcore.train import planted, table, train  # noqa: E402

W = World()
TINY = dict(vocab=len(W.vocab), d=32, layers=2, heads=2, C=40, maxlen=32)


def net(seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    return Net(Cfg(**TINY)).to(dtype)


def test_questions():
    assert len(W.facts) == 400
    tr, te = W.items(300, 1, "train"), W.items(300, 2, "test")
    keys = lambda its: {it.key for it in its if it.task != FACT}
    assert not keys(tr) & keys(te)
    for it in tr + te:
        assert it.gold in it.options and len(set(it.options)) == 4 and all(w in W.id for w in it.tokens + it.options)
    for t in SKILLS:
        c = Counter(it.kind for it in tr if it.task == t)
        assert len(c) == 2 and min(c.values()) > 100, (t, c)  # two answer kinds, about half each
    c = Counter(it.kind for it in W.items(400, 0, "test", (FACT,)))
    assert c["name"] == 200 and 80 < c["digit"] < 120 and c["digit"] + c["word"] == 200


def test_answers_are_determined():
    g = __import__("random").Random(5)
    for _ in range(200):
        toks, gold, *_ = W.hop(g)
        start = toks[-3]
        pairs = dict(zip(toks[2:-3:4], toks[4:-3:4]))
        assert pairs[pairs[start]] == gold


def grads(m, b, route):
    m.zero_grad()
    torch.nn.functional.cross_entropy(m(b["ids"], b["pos"], route=route), b["gold"]).backward()
    return m.blocks[0], m.blocks[-1]


def test_routing_is_exact():
    m, R = net(), table("routed", 40)
    P = 10
    know = W.batch(W.items(16, 3, "train", (FACT,)))
    skill = W.batch(W.items(4, 3, "train", SKILLS))
    with torch.no_grad():
        assert torch.allclose(m(know["ids"], know["pos"]), m(know["ids"], know["pos"], route=R[know["task"]]), atol=1e-6)
    for blk in grads(m, know, R[know["task"]]):
        assert blk.G.grad[:P].abs().max() == 0 and blk.U.grad[:P].abs().max() == 0 and blk.D.grad[:, :P].abs().max() == 0
        assert blk.G.grad[P:].abs().max() > 0
    for blk in grads(m, skill, R[skill["task"]]):
        assert blk.G.grad[P:].abs().max() == 0 and blk.D.grad[:, P:].abs().max() == 0 and blk.G.grad[:P].abs().max() > 0
    full = grads(m, skill, None)[1].D.grad.clone()
    leak = grads(m, skill, table("routed", 40, leak=.1)[skill["task"]])[1].D.grad
    assert torch.allclose(leak[:, P:], .1 * full[:, P:], atol=1e-6) and torch.allclose(leak[:, :P], full[:, :P], atol=1e-6)


def test_tables():
    assert table("shared", 40)[:, 10:].sum() == 0 and table("plain", 40).min() == 1
    s = table("split", 40)
    assert (s[:5].sum(0) <= 1).all() and s[5, :20].sum() == 0 and s[5, 20:].min() == 1
    assert planted("split", 2, 40, hidden=1)[0].tolist() == [i < 20 and not 4 <= i < 8 for i in range(40)]


def test_gate_gradient_is_per_question():
    m = net(1, torch.float64)
    b = W.batch(W.items(1, 4, "train", SKILLS[:3]))
    mu = torch.randn(2, 40, dtype=torch.float64) * .1
    keep = torch.rand(2, 40) < .6
    with torch.no_grad():
        p0 = m(b["ids"], b["pos"]).log_softmax(-1)
    kl = lambda g: (p0.exp() * (p0 - m(b["ids"], b["pos"], mu=mu, gate=g).log_softmax(-1))).sum(-1)
    g = keep.double().expand(3, -1, -1).clone().requires_grad_()
    d, = torch.autograd.grad(kl(g).sum(), g)
    l, i = 1, int(keep[1].nonzero()[0])
    for row in range(3):
        e = torch.zeros_like(g)
        e[row, l, i] = 1e-5
        with torch.no_grad():
            fd = (kl(g.detach() + e) - kl(g.detach() - e)) / 2e-5
        assert abs(float(fd[row]) - float(d[row, l, i])) < 1e-7
        assert all(abs(float(fd[o])) < 1e-12 for o in range(3) if o != row)  # another row's gate changes nothing


def test_frozen_forward():
    m = net(2)
    b = W.batch(W.items(4, 5, "test"))
    mu = mean_acts(m, b, "cpu")
    every = torch.ones(2, 40, dtype=torch.bool)
    with torch.no_grad():
        a = m(b["ids"], b["pos"])
        assert torch.allclose(a, m(b["ids"], b["pos"], keep=every, mu=mu))
        assert torch.allclose(a, m(b["ids"], b["pos"], mu=mu, gate=every.float().expand(len(a), -1, -1)), atol=1e-5)
    z = m(b["ids"], b["pos"]).gather(1, b["opts"])
    assert (right(m, b, every, mu, "cpu") == (b["opts"].gather(1, z.argmax(1, keepdim=True))[:, 0] == b["gold"]).numpy()).all()


def test_cut_and_choose():
    s, keep = torch.randn(2, 100), torch.ones(2, 100, dtype=torch.bool)
    s[1] -= 100  # layer 1 is worst everywhere, but keeps its floor of 2
    k = cut(s, keep, 50)
    assert int(k.sum()) == 50 and int(k[1].sum()) == 2
    m = net(3)
    cal = W.batch(W.items(8, 6, "train", SKILLS))
    mu = mean_acts(m, cal, "cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    p0 = teacher(m, cal, "cpu")
    assert kappa_effects(m, cal, torch.ones(2, 40, dtype=torch.bool), mu, p0, "cpu").shape == (len(TASKS), 2, 40)
    for how in ("kappa", "energy"):
        d = choose(m, cal, mu, p0, [0, 1, 2], how, "cpu", keeps=(0.5, 0.25))
        assert int(d[0.5].sum()) == 40 and int(d[0.25].sum()) == 20 and bool((d[0.25] <= d[0.5]).all())


@pytest.mark.parametrize("kind", ["shared", "routed"])
def test_train_runs(kind):
    m, meta = train(kind, 0, "cpu", cfg=Cfg(**TINY), batch=16, max_steps=4, every=2, workers=0, log=lambda s: None)
    assert meta["steps"] == 4 and len(meta["hist"]) == 2 and len(meta["hist"][0]["acc"]) == len(TASKS)


def test_measure_and_show_end_to_end(tmp_path, monkeypatch):
    """The whole measure step and the table, on an untrained tiny model with few questions."""
    import argparse
    import json

    import run_tcore
    from tcore.model import save
    monkeypatch.setattr(run_tcore, "MODELS", tmp_path / "m")
    monkeypatch.setattr(run_tcore, "OUT", tmp_path / "r")
    monkeypatch.setattr(run_tcore, "MIN_ACC", 0.0)
    few = World.items
    monkeypatch.setattr(World, "items", lambda self, n, seed, split, tasks=TASKS: few(self, min(n, 40), seed, split, tasks))
    (tmp_path / "m").mkdir()
    a = argparse.Namespace(leak=0.0, device="cpu", first=0)
    for kind, seed in (("routed", 0), ("plain", 0), ("routed", 1), ("plain", 1)):
        save(tmp_path / "m" / f"{kind}_{seed}.pt", net(seed), steps=0)
        run_tcore.do_measure(kind, seed, a)
    r = json.loads((tmp_path / "r" / "routed_0.json").read_text())
    for key in ("planted|P", "kappa|0.5", "kappa|0.25", "energy|0.5", "energy|0.25"):
        assert set(r[key]["ok"]) <= {True, False} and 0 <= r[key]["found"] <= 1
    assert abs(r["kappa|0.25"]["size"] - .25) < 1e-6 and r["planted|P"]["found"] == 1
    run_tcore.show(a)
    assert "Welch" in (tmp_path / "r" / "tables.txt").read_text()
