"""The two suites of tcore.data.Calc: same questions, one shared operation table ("same") or one per skill ("diff"). CPU only.

The rules read only the TOKENS, as in test_shortcuts.py. `T` below is the true table: some rules may even know it, but not where the operands are.
"""
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tcore.data import RANKS, Calc, Stream, World, latin  # noqa: E402

SUITES = {s: Calc(s) for s in ("same", "half", "diff")}
N, LIMIT = 3000, 0.40


def operands(it):
    """Solve the first half of a question from its tokens alone."""
    t = it.tokens[1:]
    if it.task == "place":
        return int(t[RANKS[t[-2]]]), int(t[RANKS[t[-1]]])
    if it.task == "pick":
        d = {t[i]: (int(t[i + 1]), int(t[i + 2])) for i in range(0, 18, 3)}
        return d[t[-1]]
    n = 16 if it.task == "both" else 12
    d = {t[i + (it.task == "back")]: int(t[i + (it.task != "back")]) for i in range(0, n, 2)}
    return (int(t[-2]) if it.task == "mix" else d[t[-2]]), d[t[-1]]


@pytest.fixture(scope="module", params=("same", "half", "diff"))
def suite(request):
    w = SUITES[request.param]
    return w, {s: w.items(N, 777, "test", (s,)) for s in w.skills}, {s: w.items(N, 11, "train", (s,)) for s in w.skills}


def test_tables():
    for seed in range(5):
        t = latin(10, random.Random(seed))
        assert all(sorted(r) == list(range(10)) for r in t) and all(sorted(c) == list(range(10)) for c in zip(*t))
    same, diff = SUITES["same"].T, SUITES["diff"].T
    assert all(same[s] == same["look"] for s in same)
    half = SUITES["half"].T
    assert all(half[s] == (same if s in ("look", "mix", "place") else diff)[s] for s in half)
    assert len({str(t) for t in half.values()}) == 4 and len({str(t) for t in diff.values()}) == 6
    for s in diff:  # two tables of "diff" agree about as often as chance (10 of 100)
        for u in diff:
            agree = sum(diff[s][a][b] == diff[u][a][b] for a in range(10) for b in range(10))
            assert agree == 100 if s == u else agree <= 22, (s, u, agree)
        assert sum(diff[s][a][b] == diff[s][b][a] for a in range(10) for b in range(a)) <= 15  # the order of the operands matters


def test_answers_and_layout(suite):
    w, test, train = suite
    for s in w.skills:
        for it in test[s] + train[s]:
            a, b = operands(it)
            assert it.gold == str(w.T[s][a][b]) and it.gold in it.options and it.kind == "digit"
        assert len({len(it.tokens) for it in test[s]}) == 1
        assert {operands(it) for it in train[s]} == {(a, b) for a in range(10) for b in range(10)}  # the whole table is taught
        assert not {it.key for it in test[s]} & {it.key for it in train[s]}


def test_suites_differ_only_in_the_table():
    """Question by question: the same tokens, hence the same operands."""
    a, b = SUITES["same"], SUITES["diff"]
    for s in a.skills:
        assert [getattr(a, s)(random.Random(i), 0)[0] for i in range(200)] == [getattr(b, s)(random.Random(i), 0)[0] for i in range(200)]
    assert a.vocab == b.vocab and a.facts == b.facts == World().facts


def rules(w, s, train):
    """name -> function(item) -> set of answers it still thinks possible."""
    T, top, by = w.T[s], Counter(it.gold for it in train).most_common(1)[0][0], defaultdict(Counter)
    for it in train:
        for i, tok in enumerate(it.tokens):
            by[i, tok][it.gold] += 1
    digits = lambda it: [int(x) for x in it.tokens if x.isdigit()]
    col = lambda b: {str(T[a][b]) for a in range(10)}
    r = {"most common answer": lambda it: {top}, "first operand": lambda it: {str(operands(it)[0])}, "second operand": lambda it: {str(operands(it)[1])},
         "a digit of the question": lambda it: {str(x) for x in digits(it)}, "not a digit of the question": lambda it: {str(x) for x in range(10)} - {str(x) for x in digits(it)},
         "most frequent digit": lambda it: {str(Counter(digits(it)).most_common(1)[0][0])},
         "swapped operands": lambda it: {str(T[operands(it)[1]][operands(it)[0]])},
         "knows the table and one operand": lambda it: col(operands(it)[1]),
         "first two digits": lambda it: {str(T[digits(it)[0]][digits(it)[1]])}, "last two digits": lambda it: {str(T[digits(it)[-2]][digits(it)[-1]])}}
    for i in range(1, len(train[0].tokens)):  # the best habit that looks at one place only
        r[f"habit at {i}"] = lambda it, i=i: {by[i, it.tokens[i]].most_common(1)[0][0]} if by[i, it.tokens[i]] else set()
    return r


def test_no_shortcut(suite):
    w, test, train = suite
    worst = {}
    for s in w.skills:
        for name, f in rules(w, s, train[s]).items():
            p = 0
            for it in test[s]:
                left = [o for o in it.options if o in f(it)] or it.options
                p += (it.gold in left) / len(left)
            worst[s, name] = p / len(test[s])
    best = sorted(worst.items(), key=lambda x: -x[1])[:5]
    print(best)
    assert best[0][1] <= LIMIT, best


def test_old_world_is_unchanged():
    """Models trained before this suite existed must still read the same tokens."""
    w = World()
    assert w.tasks == ("order", "hop", "rule", "track", "arith", "count", "fact") and w.vocab[:12] == ["<pad>", "_", "go", "plus", "minus", *w.tasks]
    assert len(SUITES["same"].vocab) == len(w.vocab) and torch.equal(w.batch(w.items(5, 1, "train"))["task"], torch.arange(7).repeat_interleave(5))


def test_direct_questions():
    """Training questions that state the operands: right answer, same tokens in both suites, only when asked for."""
    a, b = SUITES["same"], SUITES["diff"]
    for s in a.skills:
        for w in (a, b):
            its = [w.direct(s, random.Random(i)) for i in range(2000)]
            assert all(it.gold == str(w.T[s][int(it.tokens[-2])][int(it.tokens[-1])]) and it.tokens[0] == s for it in its)
            assert len({(it.tokens[-2], it.tokens[-1]) for it in its}) == 100
        assert [a.direct(s, random.Random(i)).tokens for i in range(200)] == [b.direct(s, random.Random(i)).tokens for i in range(200)]
    dig = torch.tensor([a.id[str(d)] for d in range(10)])
    look = a.skills.index("look")

    def stated(share):  # a `look` question ends in two names, unless it states the operands
        x = [next(it) for it in [iter(Stream(3, 512, "same", share))] for _ in range(8)]
        last = torch.cat([y["ids"][torch.arange(512), y["pos"]][y["task"] == look] for y in x])
        return torch.isin(last, dig).float().mean().item()

    assert stated(0.0) == 0 and .12 < stated(.2) < .28


def test_lookup_questions():
    """Training questions that ask for one digit: it is the digit of the key, and the table plays no part."""
    a, b = SUITES["same"], SUITES["diff"]
    for s in a.skills:
        its = [a.lookup(s, random.Random(i)) for i in range(1000)]
        assert [(x.tokens, x.gold) for x in its] == [(x.tokens, x.gold) for x in (b.lookup(s, random.Random(i)) for i in range(1000))]
        for it in its:
            *t, blank, q = it.tokens[1:]
            w = 3 if s == "pick" else 2
            want = t[RANKS[q]] if s == "place" else {t[i + (s == "back")]: t[i + (s != "back")] for i in range(0, len(t), w)}[q]
            assert blank == "_" and it.gold == want and it.tokens[0] == s
    x = [next(iter(Stream(3, 4096, "same", 0.0, share))) for share in (0.0, .2)]
    blank = [(y["ids"][torch.arange(4096), y["pos"] - 1] == a.id["_"])[y["task"] < 6].float().mean().item() for y in x]
    assert blank[0] == 0 and .16 < blank[1] < .24


def test_measure_and_overlap_run_on_a_suite(tmp_path, monkeypatch):
    import argparse
    import json

    from experiments.tiny import run_tcore
    from tcore.model import Cfg, Net, save
    monkeypatch.setattr(run_tcore, "MODELS", tmp_path / "m")
    monkeypatch.setattr(run_tcore, "OUT", tmp_path / "r")
    monkeypatch.setattr(run_tcore, "KEEP", (0.5, 0.25))
    few = World.items
    monkeypatch.setattr(World, "items", lambda self, n, seed, split, tasks=None: few(self, min(n, 20), seed, split, tasks))
    real = run_tcore.overlap
    monkeypatch.setattr(run_tcore, "overlap", lambda *a, **k: real(*a, n=6, draws=1, nr=1, **k))
    monkeypatch.setattr(run_tcore, "score", None)  # untrained: below MIN_ACC, so nothing may be scored
    (tmp_path / "m").mkdir()
    a = argparse.Namespace(leak=0.0, p=0.25, suite="same", direct=0.0, lookup=0.0, device="cpu", first=0)
    torch.manual_seed(0)
    save(tmp_path / "m" / "routed-same_0.pt", Net(Cfg(len(SUITES["same"].vocab), d=16, layers=2, heads=2, C=40)), steps=0)
    run_tcore.do_measure("routed", 0, a)
    run_tcore.do_overlap("routed", 0, a)
    r = json.loads((tmp_path / "r" / "routed-same_0.json").read_text())
    assert r["label"] == "routed-same" and not r["trained"] and len(r["lost_without_mlp"]) == 7 and "acc_depth" not in r
    o = json.loads((tmp_path / "r" / "overlap" / "routed-same_0.json").read_text())
    assert [tuple(c) for c in o["cells"]] == Calc.cells and len(o["energy"]) == len(Calc.cells)
    run_tcore.show(a)
