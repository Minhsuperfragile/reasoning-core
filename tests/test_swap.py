"""swap.py on made-up activations and an untrained net; no trained model needed."""
import random

import torch

from experiments.tiny import swap as W
from experiments.tiny.check_rci import NEW, new_skill
from tcore.data import latin, make_world
from tcore.model import Cfg, Net

T = latin(10, random.Random(3))


def tiny(w):
    torch.manual_seed(0)
    return Net(Cfg(len(w.vocab), d=32, layers=2, heads=2, C=40)).eval()


def test_split_map_is_orthogonal_and_complete():
    A = torch.randn(100, 7, dtype=torch.float64)
    p = W.split_map(A, T)
    assert torch.allclose(sum(p), A - A.mean(0))
    for i in range(4):
        for j in range(i):
            assert (p[i] * p[j]).sum(0).abs().max() < 1e-9


def test_split_map_sends_an_answer_neuron_to_the_answer_and_a_pair_neuron_to_the_pair():
    t = torch.tensor(T).flatten()
    one = torch.zeros(100)
    one[34] = 1.
    a, b, y, r = (x.pow(2).sum(0) for x in W.split_map(torch.stack([(t == 7).float(), torch.arange(100) // 10 * 1., one], 1), T))
    assert y[0] > .999 * (a + b + y + r)[0] and a[1] > .999 * (a + b + y + r)[1] and r[2] > .7 * (a + b + y + r)[2]


def test_forward_is_the_model_and_a_swap_with_its_own_values_changes_nothing():
    w = make_world("same")
    net, (ids, at) = tiny(w), W.ask(w, "look", 1, 0)
    z, X = W.forward(net, ids, at)
    assert torch.allclose(z, net(ids, at), atol=1e-5)
    every = torch.ones(2, 40, dtype=torch.bool)
    assert torch.allclose(W.forward(net, ids, at, every, X)[0], z, atol=1e-5)
    assert not torch.allclose(W.forward(net, ids, at, every, X.roll(1, 0))[0], z, atol=1e-3)


def test_questions_come_in_the_order_of_the_pairs():
    w = make_world("diff")
    ids, at = W.ask(w, "mix", 2, 0)  # mix gives a itself, second to last
    assert [w.vocab[int(ids[r, at[r] - 1])] for r in range(200)] == [str(a) for a in range(10) for _ in range(20)]


def test_ask_new_has_the_layout_of_new_skill():
    w = make_world("diff")
    ids, at = W.ask_new(w, 1, 0)
    ref, _ = new_skill(w, random.Random(0), 1, T, {(a, b) for a in range(10) for b in range(10)}, False)
    assert ids.shape == (100, ref.shape[1]) and NEW == "op1" and (ids[:, 0] == ref[0, 0]).all()
    for r in range(100):  # the digit after the asked name is a, the last token is b
        t = [w.vocab[int(x)] for x in ids[r]]
        assert (int(t[t.index(t[-2]) + 1]), int(t[-1])) == divmod(r, 10)


def test_alike_is_one_with_itself_and_low_for_another_code_on_the_same_neurons():
    w = make_world("same")
    S = W.Swaps(tiny(w), w, "cpu", per=2)
    assert S.mask["look"].sum() == 8
    S.part["look"], S.part["pick"] = [torch.randn(100, 2, 40)] * 2, [torch.randn(100, 2, 40)] * 2
    assert abs(S.alike("look", "look") - 1) < 1e-3 and abs(S.alike("look", "pick")) < .3


def test_pairs_take_the_smaller_direction():
    t = {"a": {"a": {"x": 1}, "b": {"x": .9}}, "b": {"a": {"x": .1}, "b": {"x": 1}}}
    assert W.pairs(t, "x") == {("a", "b"): .1}
