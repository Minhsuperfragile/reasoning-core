"""swap_real.py: the parts that need no model."""
import random

import pytest
import torch

from experiments.real import swap_real as W


@pytest.mark.parametrize("skill", ["add.sym", "mul.sym", "copy.mul"])
def test_basis_explains_every_code_of_a_b_and_the_answer_but_not_a_pair(skill):
    U = W.basis(skill)
    left = lambda f: float((lambda x: (x - U @ (U.T @ x)).norm() / x.norm())(torch.tensor([float(f(a, b)) for a, b in W.PAIRS], dtype=torch.float64)))
    y = lambda a, b: W.answer(skill, a, b)
    for f in (lambda a, b: a == 3, lambda a, b: b % 2, lambda a, b: y(a, b) % 10 == 2, lambda a, b: y(a, b) ** 2 + 7 * (b > 4)):
        assert left(f) < 1e-9
    assert left(lambda a, b: (a, b) == (3, 8)) > .3
    assert torch.allclose(U.T @ U, torch.eye(U.shape[1], dtype=torch.float64))


def test_a_copy_question_shows_the_answer_and_a_skill_does_not():
    r = random.Random(0)
    for _ in range(50):
        assert "72" in W.question("copy.mul", 8, 9, r) and "17" in W.question("copy.add", 8, 9, r)
        for s in W.SKILLS:
            assert str(W.answer(s, 8, 9)) not in W.question(s, 8, 9, r)


def test_number_facts_are_numbers_and_asked_once():
    assert all(isinstance(a, int) for _, a in W.NUMBERS) and len({q for q, _ in W.NUMBERS}) == len(W.NUMBERS) >= 70


def fake(**change):
    """What a model with a separate computation for each operation would give."""
    sk = W.SKILLS + W.COPIES
    op = lambda s: s.split(".")[0]
    t = {i: {j: dict(zip(("follow", "alike"), (.9, .9) if op(i) == op(j) != "copy" or i == j else (.05, .05))) for j in sk} for i in sk}
    kinds = W.SKILLS + W.SUB + W.REASON + ["number facts", "capitals"]
    row = lambda arith, know, rest: {q: [arith, arith] if q in W.SKILLS + W.SUB else [know, know + .05] if q in kinds[-2:] else [rest, rest] for q in kinds}
    lost = {h: {"C": row(.9, .05, .1), "N": row(.01, .3, .05), "whole MLP": row(1., .9, .5)} for h in ("same", "mean")}
    r = dict(start=dict.fromkeys(sk, 1.), table=t, apart=dict(lost=lost, start=dict.fromkeys(kinds, 1.)))
    for k, f in change.items():
        f(r)
    return W.judge(r)


def test_judge():
    good = fake()
    assert all(v is True for k, v in good.items() if k.startswith(("R2", "R3", "R4", "R5"))) and good["R6 name"] == "arithmetic only"
    assert good["R1 add: one computation in four forms"] == good["R1 mul: one computation in four forms"] == "one"

    def harm(r):
        r["apart"]["lost"]["same"]["C"]["number facts"] = [.12, .21]
    assert fake(a=harm)["R4 spares knowledge"] is False

    def core(r):
        r["apart"]["lost"]["same"]["C"] |= {q: [.6, .7] for q in W.REASON}
    assert fake(a=core)["R6 name"] == "a core for all"

    def silent(r):
        r["apart"]["lost"]["same"]["whole MLP"] |= {q: [.1, .2] for q in W.REASON}
    assert fake(a=silent)["R6 name"] == "cannot be read"

    def same_code(r):
        r["table"]["add.sym"]["mul.sym"] = r["table"]["mul.sym"]["add.sym"] = dict(follow=.9, alike=.9)
    assert fake(a=same_code)["R2 add and mul: no pair shared"] is False
