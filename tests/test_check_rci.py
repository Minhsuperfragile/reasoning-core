"""check_rci.py: the parts that could be wrong without anyone noticing. CPU only."""
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.tiny import check_rci as cr  # noqa: E402
from tcore.data import Calc, latin  # noqa: E402
from tcore.model import Cfg, Net, save  # noqa: E402
from tcore.train import planted  # noqa: E402


def small(w):
    torch.manual_seed(0)
    return Net(Cfg(len(w.vocab), d=16, layers=2, heads=2, C=40))


def test_new_skill_answers_and_split():
    w, T = Calc("same"), latin(10, random.Random(5))
    taught = set(random.Random(1).sample([(a, b) for a in range(10) for b in range(10)], 40))
    word = {i: t for t, i in w.id.items()}
    seen = {}
    for test in (False, True):
        ids, gold = cr.new_skill(w, random.Random(3), 3000, T, taught, test)
        pairs = set()
        for row, y in zip(ids.tolist(), gold.tolist()):
            t = [word[i] for i in row]
            a, b = int(dict(zip(t[1:13:2], t[2:13:2]))[t[-2]]), int(t[-1])
            assert t[0] == "op1" and T[a][b] == y
            pairs.add((a, b))
        seen[test] = pairs
    assert seen[False] == taught and len(seen[True]) == 60 and not seen[True] & taught


def test_new_skill_token_is_unused_in_the_suites():
    w = Calc("same")
    assert not any("op1" in it.tokens for it in w.items(200, 1, "train"))


def test_teach_moves_only_attention_and_one_embedding(tmp_path, monkeypatch):
    w = Calc("same")
    save(tmp_path / "m.pt", small(w), suite="same", kind="routed")
    got = []
    real = cr.load
    monkeypatch.setattr(cr, "load", lambda *a: got.append(real(*a)) or got[-1])
    P = planted("routed", 2, 40)
    for keep in (None, ~P, torch.zeros_like(P)):
        a, b = cr.teach(tmp_path / "m.pt", w.T["mix"], keep, 0, "cpu", steps=2, batch=16, n_test=40)
        assert 0 <= a <= 1 and 0 <= b <= 1
        before, after = dict(small(w).named_parameters()), dict(got[-1][0].named_parameters())
        for n in before:
            moved = before[n] != after[n]
            if n == "emb.weight":
                assert moved.any(1).nonzero()[:, 0].tolist() == [w.id["op1"]]
            else:
                assert bool(moved.any()) == ("qkv" in n or ".o." in n), n


def test_swapped_keeps_the_size_of_every_layer():
    P = planted("routed", 3, 40)
    for x in (0, .1, .5, 1):
        k = cr.swapped(P, x, 0)
        assert (k.sum(1) == P.sum(1)).all() and int((P & ~k).sum()) == 3 * round(x * 10)


def test_spares_gets_easier_with_less_evidence():
    """The flaw that part B shows, on made-up numbers: the same true harm (10% more knowledge lost) is seen only with many questions."""
    g = np.random.default_rng(0)
    lk, lr = (g.random(4000) < .30) * 1.0, np.stack([(g.random(4000) < .20) * 1.0 for _ in range(20)])
    share = lambda n: np.mean([cr.spares(lk, lr, g.choice(4000, n, replace=False), 300) for _ in range(60)])
    assert share(20) > .5 and share(1000) < .1


def test_part_f_covers_every_table(monkeypatch, tmp_path):
    monkeypatch.setattr(cr, "MODELS", tmp_path)
    items = Calc.items
    monkeypatch.setattr(Calc, "items", lambda self, n, *a: items(self, min(n, 10), *a))
    calls = []
    monkeypatch.setattr(cr, "teach", lambda path, T, keep, d, dev: calls.append((T, keep)) or (0.0, 0.0))
    for suite, tables in (("same", 1), ("half", 4), ("diff", 6)):
        w = Calc(suite)
        save(tmp_path / f"{suite}_0.pt", small(w), suite=suite, kind="plain")
        calls.clear()
        rows = list(cr.part_f([f"{suite}_0"], "cpu", draws=1))
        assert sum(r["arm"].startswith("table of") for r in rows) == tables and len(rows) == tables + 5
        arm = {r["arm"]: c for r, c in zip(rows, calls)}
        assert all(T == w.T[a.split()[2]] for a, (T, _) in arm.items() if a.startswith("table of"))
        assert arm["strange table"][0] == cr.STRANGE and cr.STRANGE not in w.T.values()
        assert all(arm[a][0] == w.T["mix"] for a in ("without K", "without random", "only K", "without MLP"))
        K = arm["only K"][1]
        assert int(K.sum()) == 20 and (arm["without K"][1] == ~K).all() and int(arm["without random"][1].sum()) == 60


def test_stored_questions_are_the_ones_asked_before():
    """teach() used to call new_skill with the table itself; the stored version must give the same questions and answers."""
    w, T = Calc("same"), latin(10, random.Random(5))
    taught, g = set(random.Random(77 + 1).sample([(a, b) for a in range(10) for b in range(10)], 40)), random.Random(200 + 1)
    test, train = cr.stored("same", 1, 3, 16, 40)
    want = [cr.new_skill(w, random.Random(1), 40, T, taught, True)] + [cr.new_skill(w, g, 16, T, taught, False) for _ in range(3)]
    for (x, ab), (x0, y0) in zip([test] + train, want, strict=True):
        assert (x == x0).all() and (torch.tensor(T).flatten()[ab] == y0).all()


def test_part_sizes(monkeypatch, tmp_path):
    monkeypatch.setattr(cr, "MODELS", tmp_path)
    items = Calc.items
    monkeypatch.setattr(Calc, "items", lambda self, n, *a: items(self, min(n, 10), *a))
    # an untrained model is hardly ever right, and "0 guessing, 1 untouched" needs questions it does get right
    monkeypatch.setattr(cr, "right", lambda net, b, keep, mu, dev: np.ones(len(b["task"]), int))
    calls = []
    monkeypatch.setattr(cr, "teach", lambda path, T, keep, d, dev: calls.append((T, keep)) or (0.0, 1.0))
    w = Calc("same")
    save(tmp_path / "m_0.pt", small(w), suite="same", kind="plain")
    rows = list(cr.part_sizes(["m_0"], "cpu", draws=1, nr=2))
    assert [r["size"] for r in rows] == list(cr.SIZES) and [r["neurons"] for r in rows] == [int(s * 80) for s in cr.SIZES]
    before = None
    for r, (K, R, nK, nR) in zip(rows, zip(*[iter(calls)] * 4), strict=True):
        assert all(t == w.T["mix"] for t, _ in (K, R, nK, nR))
        K, R, nK, nR = K[1], R[1], nK[1], nR[1]
        assert K.sum(1).tolist() == R.sum(1).tolist() == r["per_layer"] and (nK == ~K).all() and (nR == ~R).all()
        assert before is None or not (K & ~before).any()  # every smaller set lies inside the larger one
        assert r["old"]["only K"] == [1.0] * 7
        before = K


def test_read_sizes():
    row = lambda size, only, rnd, no, no_rnd: dict(size=size, new={"only K": [only], "only random": [rnd], "without K": [no], "without random": [no_rnd]})
    big, mid = row(.25, 1, .7, 0, 1), row(.10, 1, .1, .1, 1)
    assert cr.read_sizes([row(.05, .9, .1, .5, 1), big, mid]) == (.05, .10)  # any order
    assert cr.read_sizes([big, row(.10, .5, .1, .5, 1), row(.05, 1, .1, .1, 1)]) == (None, .25)  # a gap: smaller sizes do not count
    assert cr.read_sizes([row(.25, 1, .7, .9, 1)]) == (None, None)  # random sets do as well; removing K does not break it
    assert cr.read_sizes([row(.25, 1, 0, 0, .5)]) == (.25, None)  # random removal breaks it too


def test_switching_off_all_ways(monkeypatch, tmp_path):
    w = Calc("same")
    save(tmp_path / "x_0.pt", small(w), suite="same", kind="routed")
    monkeypatch.setattr(cr, "MODELS", tmp_path)
    items = Calc.items
    monkeypatch.setattr(Calc, "items", lambda self, n, *a: items(self, min(n, 10), *a))
    c = cr.Case("x_0", "cpu")
    for off in ("mean", "zero", "other"):  # nothing switched off: always the untouched model
        assert (c.right_of(c.every, off) == c.full).all()
        assert len(c.right_of(~c.every, off)) == len(c.full)


def test_questions_give_the_answers_of_both_tables():
    w = Calc("diff")
    word = {i: t for t, i in w.id.items()}
    for s in ("mix", "pick", "place"):
        ids, pos, own, new = cr.questions(w, s, 200, 3, "test")
        for row, p, o, n in zip(ids.tolist(), pos.tolist(), own.tolist(), new.tolist()):
            t = [word[i] for i in row[1:p + 1]]
            if s == "mix":
                a, b = int(t[-2]), int(t[t.index(t[-1]) + 1])
            elif s == "pick":
                a, b = (int(x) for x in t[t.index(t[-1]) + 1:][:2])
            else:
                a, b = (int(t[cr_rank(q)]) for q in t[-2:])
            assert (o, n) == (w.T[s][a][b], cr.STRANGE[a][b])
    taught = {(a, b) for a in range(10) for b in range(4)}
    ids, pos, own, new = cr.questions(w, cr.NEW, 300, 3, (taught, True), w.T["pick"])
    for row, o, n in zip(ids.tolist(), own.tolist(), new.tolist()):
        t = [word[i] for i in row[1:]]
        a, b = int(t[t.index(t[-2]) + 1]), int(t[-1])
        assert (a, b) not in taught and (o, n) == (w.T["pick"][a][b], cr.STRANGE[a][b])


def cr_rank(q):
    from tcore.data import RANKS
    return RANKS[q]


def test_answers_counts_only_where_the_tables_differ():
    """A network that always gives the own answer scores [0, 1], one that always gives the strange answer [1, 0]."""
    w = Calc("same")
    q = cr.questions(w, "look", 300, 3, "test")
    assert (q[2] == q[3]).any()
    for i, want in ((3, [1, 0]), (2, [0, 1])):
        out = torch.zeros(300, len(w.vocab))
        for r, d in enumerate(q[i].tolist()):
            out[r, w.id[str(d)]] = 1
        assert cr.answers(lambda ids, pos: out, w, q, "cpu") == want


def test_edit_moves_only_the_mlp_and_borrow_only_attention():
    w = Calc("same")
    moved = lambda net: {n for n, p in net.named_parameters() if (p != dict(small(w).named_parameters())[n]).any()}
    tests = {"look": cr.questions(w, "look", 30, 5, "test")}
    facts = w.batch([w.fact(random.Random(1), i) for i in range(5)])
    for s in ("mix", cr.NEW):
        net = small(w)
        r = cr.edit(net, w, s, tests, facts, 2, "cpu", n=40)
        assert set(r["ask"]) == {"look"} and moved(net) == {f"blocks.{l}.{k}" for l in range(2) for k in "GUD"}
    net = small(w)
    q = cr.borrow(net, w, "back", "cpu", steps=2, n=50)
    assert len(q[0]) == 1000 and moved(net) == {f"blocks.{l}.{k}.weight" for l in range(2) for k in ("qkv", "o")} | {"emb.weight"}
    assert (net.emb.weight != small(w).emb.weight).any(1).nonzero()[:, 0].tolist() == [w.id[cr.NEW]]


def test_part_g_starts_every_change_from_the_same_model(monkeypatch, tmp_path):
    w = Calc("half")
    save(tmp_path / "x_0.pt", small(w), suite="half", kind="plain")
    monkeypatch.setattr(cr, "MODELS", tmp_path)
    monkeypatch.setattr(cr, "borrow", lambda net, w, s, dev: cr.questions(w, cr.NEW, 20, 1, (cr.PAIRS, False), w.T[s]))
    start = small(w).blocks[0].G
    seen = []

    def edit(net, *a):
        seen.append(bool((net.blocks[0].G == start).all()))
        with torch.no_grad():
            net.blocks[0].G += 1
        return dict(ask={}, fact=0.0)

    monkeypatch.setattr(cr, "edit", edit)
    rows = list(cr.part_g(["x_0"], "cpu", n=10))
    assert [r["edit"] for r in rows] == [None, *w.skills, None, *w.skills, cr.NEW] and seen == [True] * 13


def test_private_keeps_the_right_group(monkeypatch):
    """A made-up network that answers only while the group of `look` is on, for look and back: only that row may be 1."""
    w = Calc("same")
    tests = {s: cr.questions(w, s, 40, 5, "test") for s in w.skills}
    lookup = {tuple(r): (s, o) for s, t in tests.items() for r, o in zip(t[0].tolist(), t[2].tolist())}

    class Toy:
        c = Cfg(len(w.vocab), layers=2, C=40)

        def __call__(self, ids, pos, keep, mu):
            assert keep[:, 24:].all() and int(keep[0].sum()) in (16, 20)
            out = torch.zeros(len(ids), len(w.vocab))
            for r, row in enumerate(ids.tolist()):
                s, o = lookup[tuple(row)]
                out[r, w.id[str(o if s in ("look", "back") and keep[:, :4].all() else (o + 1) % 10)]] = 1
            return out

    monkeypatch.setattr(cr, "mean_acts", lambda *a: None)
    p = cr.private(Toy(), w, tests, "cpu")
    assert p["look"] == dict(look=1, back=1, mix=0, both=0, place=0, pick=0) and not any(any(v.values()) for s, v in p.items() if s != "look")


def test_reading_part_g():
    w = Calc("half")  # look, mix and place have one table
    f = {(a, b): 0.0 for a in w.skills for b in w.skills}
    f.update({(a, a): 1.0 for a in w.skills})
    f.update({("look", "mix"): .9, ("mix", "look"): .7, ("place", "look"): .8, ("look", "place"): .1, ("pick", "both"): .3, ("both", "pick"): .2})
    rows = []
    for wn in (False, True):
        cols = [*w.skills, cr.NEW] if wn else list(w.skills)
        rows.append(dict(model="plain-half-l0.2_9", with_new=wn, edit=None, ask={q: [0, .97] for q in cols}, fact=1.0))
        for e in cols:
            ask = {q: [f.get((e, q), dict(pick=.6).get(q, 0) if e == cr.NEW else dict(pick=.95, both=.4).get(e, 0)), 0] for q in cols}
            rows.append(dict(model="plain-half-l0.2_9", with_new=wn, edit=e, ask=ask, fact=.99))
    r = cr.read_g(rows)
    assert r["borrowed"] == .97 and r["known"] == .95 and r["known_others"] == .4 and r["start"] == .97 and r["edited"] == 1 and r["fact"] == .99
    assert r["same"] == {"look mix": .7, "look place": .1, "mix place": 0} and max(r["other"].values()) == r["other"]["both pick"] == .2 and len(r["other"]) == 12
    assert r["clusters"] == [["look", "mix"], ["back"], ["both"], ["pick"], ["place"]]


def test_lender_takes_the_table_that_was_borrowed_best(monkeypatch):
    made = []
    monkeypatch.setattr(cr, "load", lambda path, dev: (made.append(len(made)) or len(made) - 1, None))
    monkeypatch.setattr(cr, "borrow", lambda net, w, s, dev: s)
    monkeypatch.setattr(cr, "answers", lambda net, w, q, dev: [0, dict(back=.7, both=.9).get(q, .1)])
    net, q, s, tried = cr.lender("x", Calc("diff"), "cpu")
    assert (net, q, s) == (3, "both", "both") and len(tried) == 6
    made.clear()
    assert list(cr.lender("x", Calc("half"), "cpu")[3]) == ["look", "back", "both", "pick"]  # one try per table
    made.clear()
    assert list(cr.lender("x", Calc("same"), "cpu")[3]) == ["look"]


def test_read_g_uses_the_table_that_was_borrowed():
    w = Calc("diff")
    rows = [dict(model="plain-diff-l0.2_9", with_new=k, edit=None, ask={q: [0, 1] for q in [*w.skills] + [cr.NEW] * k}, fact=1.0, **dict(source="back") if k else {}) for k in (False, True)]
    rows += [dict(model="plain-diff-l0.2_9", with_new=k, edit=e, ask={q: [float(q == e or (e, q) == ("back", cr.NEW)) or .1, 0] for q in [*w.skills] + [cr.NEW] * k}, fact=1.0)
             for k in (False, True) for e in [*w.skills] + [cr.NEW] * k]
    r = cr.read_g(rows)
    assert r["source"] == "back" and r["known"] == 1 and r["known_others"] == .1


def test_agree():
    s = {i: v for i, v in enumerate((.9, .8, .5, .4, .3, .1, 0))}
    assert cr.agree(s, {i: 1 - i / 10 for i in s}) == 1 and cr.agree(s, {i: i for i in s}) == 0 and cr.agree(s, {i: 1 for i in s}) == .5
    assert cr.agree({0: .9, 1: .9, 2: 0, 3: 0, 4: 0}, {i: 0 for i in range(5)}) is None


def test_clusters_join_through_a_third_skill():
    assert cr.clusters({("a", "b"): .6, ("b", "c"): .5, ("a", "c"): 0, ("c", "d"): .49}, "abcd") == [["a", "b", "c"], ["d"]]
