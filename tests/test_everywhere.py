"""everywhere.py: the questions, and the parts that need no model."""
import random
from types import SimpleNamespace

import pytest
import torch

from experiments.real import everywhere as W

ALL = {k: g for d in W.tasks(0).values() for k, g in d.items()}


def solve(task, q):
    """The answer, worked out from the text alone."""
    w = q.replace(".", " .").replace("?", " ?").split()
    after = lambda s, t=q: t.split(s)[1].replace(".", " ").replace("?", " ").split()[0]
    if task.startswith("order"):
        i = [n for n, x in enumerate(w) if x == "than"]
        big, small = {w[n - 3] for n in i}, {w[n + 1] for n in i}
        least = w[w.index("?") - 1] in ("lightest", "slowest", "poorest", "least")
        return (small - big if least else big - small).pop()
    if task == "elim":
        a, b = q.split("Exactly one of ")[1].split(" has the ")[0].split(" and ")
        who, _, how = q.split(". ")[1].split()[:3]
        return who if how == "indeed" else (a, b)[who == a]
    if task == "give":
        who = q.split(f" has the {after('Who has the ')}.")[0].split()[-1]
        return after(f"{who} gives everything to ")
    if task == "box":
        thing = after("Which box is the ")
        return after(f"the {thing} is moved to the ") if f"the {thing} is moved" in q else after(f"The {thing} is in the ")
    if task == "hop":
        return after(f"Room {after(after('What colour is the room ') + ' is in room ')} is painted ")
    if task == "rule":
        u, v = (after(f"the {p} is ", q.split("Now")[1]) for p in (after("if the "), after("open and the ")))
        return "yes" if (u, v) == ("open", "closed") else "no"
    if task.startswith("look.order"):
        return w[w.index(w[w.index("?") - 1]) - 3]
    if task == "look.rule":
        return "yes" if after(f"the {after('Is the ')} is ", q.split("Now")[1]) == "open" else "no"
    if task in ("look.elim", "look.give"):
        return q.split(f" has the {after('Who has the ')}.")[-2].split()[-1]
    if task == "look.hop":
        return after(f"Room {after('What colour is room ')} is painted ")
    if task == "look.box":
        return after(f"The {after('Which box is the ')} is in the ")


@pytest.mark.parametrize("task", [k for d in ("real", "look") for k in W.tasks(0)[d] if k != "know"])
def test_answers_follow_from_the_text(task):
    r = random.Random(2)
    for _ in range(300):
        for q, y in W.square(ALL[task], r):
            assert solve(task, q) == y, q


@pytest.mark.parametrize("task", ALL)
def test_the_answer_needs_both_facts(task):
    """Without its joint part the answer is lost: one cell differs from the other three, or either fact turns it and both turn it back."""
    r = random.Random(1)
    for _ in range(200):
        s = W.square(ALL[task], r)
        y = [a for _, a in s]
        assert len({len(q.split()) for q, _ in s}) == 1 and len({q for q, _ in s}) == 4
        if task.split(".")[0] in W.BUMP:
            assert y[0] not in y[1:] or task == "rule" and y.count("yes") == 1 and y[3] == "no"
        else:
            assert y[0] == y[3] != y[1] == y[2]


def test_shared_table_is_only_asked_where_it_was_not_taught():
    r = random.Random(0)
    for f in W.FORMS:
        asked = {W.square(W.tasks(3)["planted"][f"one.{f}"], r)[0][0] for _ in range(300)}
        assert not asked & {W.fill(f, W.ONE, p, i) for p in W.table(3) if f in W.taught(3, p) for i in (0, 1)}


def test_common_ignores_a_union_of_private_sets():
    S = {k: torch.zeros(2, 10) for k in "abc"}
    for n, k in enumerate("abc"):
        S[k][0, n] = 9.  # private
        S[k][1, 5] = 1.  # used by all
        S[k][1, 6] = -5.  # works against the answer
    m = W.top(W.common(S, "abc"), 4)
    assert m.nonzero().tolist() == [[1, 5]]
    assert not W.top(W.beyond(W.common(S, "abc"), S, ["a"], 1), 4).any()  # a look-up task that uses it too


def test_random_set_matches_in_every_layer_and_kind():
    M = SimpleNamespace(cut=lambda k: dict(mlp=slice(0, 60), head=slice(60, 80), bank=slice(80, 90))[k])
    m = torch.rand(4, 90) < .2
    x = W.like(m, 0, M)
    for k in ("mlp", "head", "bank"):
        assert (x[:, M.cut(k)].sum(1) == m[:, M.cut(k)].sum(1)).all()
    assert (x != m).any()


def fake(times, sets):
    M = SimpleNamespace(mode="test", H=2, n=1, times=torch.tensor([times]), cut=lambda k: dict(mlp=slice(0, 4), head=slice(4, 6))[k])
    M.masks = torch.zeros(len(sets), 1, 6, dtype=torch.bool)
    for k, u in enumerate(sets):
        M.masks[k, 0, u] = True
    return M


def cells(f, width=4, tokens=3):
    """Activations of a square, then the question once for each of two sets."""
    u, v = torch.randn(2, 2, tokens, width)
    a = torch.stack([f(u[i], v[j]) for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))])
    return torch.cat([a, a[:1], a[:1]])


def test_a_reader_loses_nothing_and_only_the_set_is_touched():
    M = fake(4., ([1], [5]))
    a = cells(lambda u, v: u + v)
    assert torch.allclose(W.Net.touch(M, "mlp", 0, a.clone()), a, atol=1e-5)
    a = cells(lambda u, v: u * v)
    b = W.Net.touch(M, "mlp", 0, a.clone())
    want = a.clone()
    want[4, :, 1] = (a[1] + a[2] - a[3])[:, 1]  # what the two facts give when they are added up
    assert torch.allclose(b, want, atol=1e-5) and not torch.allclose(b, a)
    a = cells(lambda u, v: u * v, 6)
    b = W.Net.touch(M, "head", 0, a.clone())
    want = a.clone()
    want[5, :, 3:] = (a[1] + a[2] - a[3])[:, 3:]
    assert torch.allclose(b, want, atol=1e-5)


def test_an_answer_that_turns_with_either_fact_is_turned_round():
    a = cells(lambda u, v: torch.ones(3, 4))
    a[1:3] = -1.
    assert torch.allclose(W.Net.touch(fake(2., ([1], [2])), "mlp", 0, a)[4, :, 1], torch.tensor(-1.))


def result(R, look=.0, know=.0, chance=.05):
    return {"left_out": []} | {f"t{i}": dict(task={"own": [1., 1.], "core": [r, r], "random 0": [chance, chance]}, look={"core": [look, look]}, know={"core": [know, know]}) for i, r in enumerate(R)}


def test_judge():
    def main(reason, second=None, **bad):
        good = dict(one=result([.9, .8, .8, .8]), many=result([.7, .4, .5, .5]), orders=result([.9] * 4))
        return W.judge({2: good | dict(reason=reason) | bad, 3: good | dict(reason=second or reason)})[0]["main"]
    assert main(result([.8] * 6)) == "one core for all, apart from facts"
    assert main(result([.8] * 6, know=.5)) == "one core for all"
    assert main(result([.8] * 6, look=.5)) == "unclear"
    assert main(result([.9] * 5 + [.3])) == "no core for all"
    assert main(result([.9] * 5 + [.3]), result([.8] * 6)) == "unclear"
    assert main(result([.8] * 3)) == "cannot be read"
    assert main(result([.8] * 6), many=result([.7] * 4)) == "cannot be read"
    assert main(result([.8] * 6), orders=result([.9, .6, .9, .9])) == "cannot be read"
    assert main(result([.8] * 6, chance=.3)) == "cannot be read"
