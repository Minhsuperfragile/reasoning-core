"""Checks for the small-transformer experiment. CPU only, tiny model; no real training run."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tcore.data import FACT, SKILLS, TASKS, World  # noqa: E402
from tcore.find import (CELLS, choose, cut, grid_score, kappa_effects, mean_acts, overlap, overlap_score,  # noqa: E402
                        overlap_summary, right, smallest, teacher)
from tcore.model import Cfg, Net  # noqa: E402
from tcore.train import label, planted, quiet, table, train  # noqa: E402

W = World()
TINY = dict(vocab=len(W.vocab), d=32, layers=2, heads=2, C=40)


def net(seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    return Net(Cfg(**TINY)).to(dtype)


def test_questions():
    assert len(W.facts) == 312
    tr, te = W.items(300, 1, "train"), W.items(300, 2, "test")
    keys = lambda its: {it.key for it in its if it.task != FACT}
    assert not keys(tr) & keys(te)
    for it in tr + te:
        assert it.gold in it.options and len(set(it.options)) == 4 and all(w in W.id for w in it.tokens + it.options)
    for t in SKILLS:
        c = Counter(it.kind for it in tr if it.task == t)
        assert len(c) == (3 if t == "hop" else 2) and min(c.values()) > 70, (t, c)  # answer kinds about equally often
    c = Counter(it.kind for it in W.items(400, 0, "test", (FACT,)))
    assert c == dict(subj=24, name=96, digit=96, word=96)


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


def test_routing_leaves_the_stream_alone():
    """Only the gradient on the neurons' own weights is cut: embeddings and attention get exactly the gradient of the unrouted model."""
    m = net(4, torch.float64)
    b = W.batch(W.items(4, 8, "train"))
    get = lambda route: (grads(m, b, route), {n: p.grad.clone() for n, p in m.named_parameters()})[1]
    full, cut_ = get(None), get(table("routed", 40)[b["task"]].double())
    for n in full:
        same = torch.allclose(full[n], cut_[n], atol=1e-12)
        assert same == (n.split(".")[-1] not in "GUD"), n


def test_quiet_trains_only_the_neurons_that_should_be_quiet():
    m, R = net(5), table("routed", 40)
    b = W.batch(W.items(4, 9, "train", SKILLS))
    m.zero_grad()
    v = quiet(m, b["ids"], b["pos"], 1 - R[b["task"]])
    v.backward()
    assert v > 0
    for n, p in m.named_parameters():
        if n.split(".")[-1] in "GU":
            assert p.grad[:10].abs().max() == 0 and p.grad[10:].abs().max() > 0
        else:
            assert p.grad is None, n
    for kind in ("plain", "shared"):  # nobody to be quiet: these two train exactly as without the term
        R = table(kind, 40)
        assert not ((1 - R) * (R.sum(0) > 0)).any()


def test_tables():
    assert table("shared", 40)[:, 10:].sum() == 0 and table("plain", 40).min() == 1
    s = table("split", 40)
    assert (s[:6].sum(0) <= 1).all() and s[6, :24].sum() == 0 and s[6, 24:].min() == 1
    assert planted("routed", 2, 40, p=.05)[0].tolist() == [i < 2 for i in range(40)] and table("routed", 40, p=.05)[0].tolist() == [i < 2 for i in range(40)]
    assert label("routed") == "routed" and label("routed", p=.05) == "routed-p0.05" and label("routed", .1) == "routed-leak0.1"
    assert planted("split", 2, 40, hidden=1)[0].tolist() == [i < 24 and not 4 <= i < 8 for i in range(40)]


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


def test_grid_score_on_a_known_answer():
    """A pretend model that needs the first 10 neurons for cell 1 only, and cannot do cell 3."""
    cell = np.repeat(np.arange(4), 50)
    k = torch.zeros(2, 40, dtype=torch.bool)
    k[:, :10] = True
    right_of = lambda m: np.where(cell == 1, int(bool(m[k].all())), np.where(cell == 3, 0, 1))
    r = grid_score(right_of, k, right_of(torch.ones_like(k)), cell, 4, .9, 0)
    assert r[3] is None and r[0]["lost"] == r[0]["lost_x"] == r[2]["lost"] == 0
    assert r[1]["only"] == 1 and abs(r[1]["lost"] - 4 / 3) < 1e-9  # always wrong is below guessing, hence more than 1
    assert abs(r[1]["lost_x"]) < 1e-9 and r[1]["only_x"] > 1  # any random set also breaks it here: only the excess says so


@pytest.mark.parametrize("design", ["one core", "one group per skill"])
def test_overlap_on_a_known_answer(design):
    """Pretend models: a question is right with probability = share of its 20 needed neurons still there (1/4 left to luck)."""
    assert smallest(lambda n: n / 40, [8, 12, 17, 25, 36]) == 25 and smallest(lambda n: 0, [8, 12, 17]) == 17
    skills, shape, m = list(dict.fromkeys(s for s, _ in CELLS)), (2, 400), 200
    start = [0 if design == "one core" else 20 * skills.index(s) for s, _ in CELLS]
    cell, luck = np.repeat(np.arange(len(CELLS)), m), np.tile((np.arange(m) + .5) / m, len(CELLS))
    orders = [torch.cat([torch.arange(s, s + 20), torch.arange(0, s), torch.arange(s + 20, 800)]) for s in start]

    def right_of(mask):
        left = np.array([float(mask.flatten()[s:s + 20].float().mean()) for s in start])
        return (luck < .25 + .75 * left[cell]).astype(int)

    rows = overlap_score(orders, right_of, right_of, cell, cell, shape)
    assert all(r["n"] == 12 and abs(r["lost"][i] - .6) < .02 for i, r in enumerate(rows))
    v = overlap_summary(rows, 800)
    assert len(v) == len(CELLS) and all(x["twin"] is None or abs(x["twin"] - 1) < .1 for x in v)
    assert all(abs(x["others"] - (1 if design == "one core" else 0)) < .1 for x in v)
    assert overlap_summary(rows, 100) == []  # 12 of 100 neurons is more than MAX_SHARE: not judged


def test_overlap_runs_on_a_model():
    m = net(5)
    for p in m.parameters():
        p.requires_grad_(False)
    mu = mean_acts(m, W.batch(W.items(8, 6, "train")), "cpu")
    for how in ("kappa", "energy"):
        r = overlap(m, W, mu, how, "cpu", n=6, draws=1, nr=1)
        assert len(r) == len(CELLS) and all(len(x["lost"]) == len(x["rand"]) == len(CELLS) and 8 <= x["n"] <= 80 for x in r)


@pytest.mark.parametrize("kind", ["shared", "routed"])
def test_train_runs(kind):
    m, meta = train(kind, 0, "cpu", cfg=Cfg(**TINY), batch=16, max_steps=4, every=2, workers=0, log=lambda s: None)
    assert meta["steps"] == 4 and len(meta["hist"]) == 2 and len(meta["hist"][0]["acc"]) == len(TASKS)


def test_measure_and_show_end_to_end(tmp_path, monkeypatch):
    """The whole measure step and the table, on an untrained tiny model with few questions."""
    import argparse
    import json

    from experiments.tiny import run_tcore
    from tcore.model import save
    monkeypatch.setattr(run_tcore, "MODELS", tmp_path / "m")
    monkeypatch.setattr(run_tcore, "OUT", tmp_path / "r")
    monkeypatch.setattr(run_tcore, "MIN_ACC", 0.0)
    few = World.items
    monkeypatch.setattr(World, "items", lambda self, n, seed, split, tasks=TASKS: few(self, min(n, 40), seed, split, tasks))
    cells = World.grid
    monkeypatch.setattr(World, "grid", lambda self, n, seed: cells(self, 20, seed))
    (tmp_path / "m").mkdir()
    a = argparse.Namespace(leak=0.0, p=0.25, suite=None, direct=0.0, lookup=0.0, device="cpu", first=0)
    for kind, seed in (("routed", 0), ("plain", 0), ("routed", 1), ("plain", 1)):
        save(tmp_path / "m" / f"{kind}_{seed}.pt", net(seed), steps=0)
        run_tcore.do_measure(kind, seed, a)
    r = json.loads((tmp_path / "r" / "routed_0.json").read_text())
    for key in ("planted|P", "kappa|0.5", "kappa|0.25", "energy|0.5", "energy|0.25"):
        assert set(r[key]["ok"]) <= {True, False} and 0 <= r[key]["found"] <= 1
    assert abs(r["kappa|0.25"]["size"] - .25) < 1e-6 and r["planted|P"]["found"] == 1
    for key in ("planted|P", "kappa|0.25"):
        assert len(r[f"grid|{key}"]) == 4 and all(x is None or set(x) == {"only", "lost", "only_x", "lost_x"} for x in r[f"grid|{key}"])
    assert set(r["acc_depth"]["hop"]) == {"1", "2", "3", "4"} and len(r["grid_acc"]) == 4
    run_tcore.show(a)
    text = (tmp_path / "r" / "tables.txt").read_text()
    assert "Welch" in text and "2 x 2 grid" in text and "Accuracy per depth" in text
