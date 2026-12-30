"""Questions and scoring of edit_granite.py; no model needed."""
import random

import pytest

from experiments.real import edit_granite as E

ALL = E.SKILLS + E.STAY + E.PROBE + [E.OPS[0] + ".zib", E.OPS[1] + ".zib"]


def test_strange_table_is_symmetric_and_never_right():
    T = E.strange()
    for a, b in E.PAIRS:
        assert T[a, b] == T[b, a] and 10 <= T[a, b] <= 99 and T[a, b] not in (a + b, a * b, a - b, max(a, b), min(a, b))


@pytest.mark.parametrize("skill", ALL)
def test_question_holds_both_numbers_and_its_operation(skill):
    op, form = skill.split(".")
    for q, y, (a, b) in E.questions(skill, "test", 3):
        assert "{" not in q and "  " not in q  # an empty sign left "2  8" once
        for x in (a, b):
            assert (E.WORD[x] if form == "words" else str(x)) in q
        assert y == str(dict(add=a + b, mul=a * b, sub=a - b, max=max(a, b), min=min(a, b))[op])
        if form in ("sym", "words", "zib") and op in E.OPS:
            assert {"sym": E.SIGN[op][0], "words": E.SIGN[op][1], "zib": "zib"}[form] in q


@pytest.mark.parametrize("skill", E.SKILLS)
def test_test_questions_are_not_taught(skill):
    taught = {q for q, _, _ in E.questions(skill, "train", 50)}
    assert not taught & {q for q, _, _ in E.questions(skill, "test", 5)}


def test_taught_answers_are_strange():
    T = E.strange()
    assert all(y == str(T[p]) for _, y, p in E.questions("add.sym", "train", 2, T))


def test_held_pairs_come_in_both_orders():
    h = E.some_pairs()
    assert all((b, a) in h for a, b in h) and 9 <= len(h) <= 18


def test_read_counts_strange_right_and_units():
    T = {(2, 3): 40, (3, 2): 40}
    qs = [("", "5", (2, 3)), ("", "5", (3, 2))]
    assert E.read(["40", "5 cards"], qs, T) == [.5, .5]
    assert E.read(["400", "Five"], qs, T) == [0, 0]


def test_low_rank_layer_starts_as_the_base():
    import torch
    m = E.Low(torch.nn.Linear(6, 4, bias=False), 2)
    x = torch.randn(3, 6)
    m.reset()
    assert torch.equal(m(x), m.base(x))
    m.B.data.fill_(1.)
    assert not torch.equal(m(x), m.base(x))
