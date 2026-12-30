"""confirm.py: reading the criteria from made-up results, and the parts on an untrained net; no trained model needed."""
import json

import numpy as np
import pytest
import torch

from experiments.tiny import confirm as C
from experiments.tiny.swap import Swaps
from tcore.data import make_world
from tcore.model import Cfg, Net

SK = ("look", "back", "mix", "both", "place", "pick")
GROUPS = ({"look", "back", "both"}, {"mix", "place", "pick"})
near = lambda i, j: any(i in g and j in g for g in GROUPS)


def table(shared, names=SK):
    return {i: {j: dict(follow=.9 if shared(i, j) else .1, alike=.9 if shared(i, j) else .1) for j in names} for i in names}


def result(shared, **more):
    kinds = lambda s, f: {**dict.fromkeys(SK, s), "one digit": .05, "fact": f}
    a = dict(same=dict(K=kinds(.8, .02), F=kinds(.05, .5), random=kinds(.02, .01), fact_upper=.04),
             mean=dict(K=kinds(.85, .03), F=kinds(.05, .3), random=kinds(.05, .02), fact_upper_over_random=.03),
             one={i: {j: .8 if shared(i, j) else .02 for j in SK} for i in SK})
    return dict(start=dict.fromkeys(SK, 1.), table=table(shared), apart=a, output={i: {j: .8 if shared(i, j) else .01 for j in SK} for i in SK}, **more)


@pytest.fixture
def files(tmp_path):
    new = lambda i, j: i == j or {i, j} == {"op1", "back"}
    r = {"plain-same": result(lambda i, j: True), "routed-same": result(lambda i, j: True),
         "plain-diff": result(lambda i, j: i == j, source="back", learned=.95, new=table(new, SK + ("op1",))),
         "split-same": result(near, private={i: {j: .8 if near(i, j) else 0. for j in SK} for i in SK})}

    def put(change=lambda r: None, seed=1):
        r["shared-same"] = result(lambda i, j: True)
        r["shared-same"]["apart"]["same"]["fact_upper"] = .5
        change(r)
        for k, v in r.items():
            (tmp_path / f"{k}-l0.2_{seed}.json").write_text(json.dumps(v))
        return C.read(seed, tmp_path)
    return put


def test_the_expected_picture_passes_everything(files):
    r = files()
    assert r["left out"] == [] and all(r[k] is True for k in ("1 known shared", "2 known apart", "3 same table, own copies", "5 control: clusters", "5 control: routed"))
    assert r["4 plain-same"] == "one computation" and all(r["5 plain-same"].values())
    assert r["6 control: highest elsewhere"] < .1 and min(r["6 plain-same, from look"].values()) == 1


def test_one_pair_apart_is_several_copies_and_one_number_is_enough(files):
    def change(r):
        r["plain-same"]["table"]["look"]["pick"]["alike"] = .3
    assert files(change)["4 plain-same"] == "several copies"


def test_between_the_thresholds_is_unclear(files):
    def change(r):
        r["plain-same"]["table"]["look"]["pick"]["alike"] = .6
    assert files(change)["4 plain-same"] == "unclear"


def test_a_false_alarm_a_lender_that_failed_and_an_edit_that_failed(files):
    def change(r):
        r["plain-diff"]["table"] = table(lambda i, j: i == j or {i, j} == {"look", "mix"})
        r["plain-diff"]["learned"] = .5
        r["plain-same"]["output"]["look"]["look"] = .2
    r = files(change)
    assert r["2 known apart"] is False and r["1 known shared"] is None and set(r["6 plain-same, from look"].values()) == {None}


def test_harm_to_knowledge_is_seen_through_the_upper_bound(files):
    def change(r):
        r["plain-same"]["apart"]["same"]["fact_upper"] = .12
    q = files(change)["5 plain-same"]
    assert not q["b"] and q["a"]
    few, many = np.r_[np.ones(1), np.zeros(19)], np.r_[np.ones(20), np.zeros(380)]
    assert C.upper(few) > C.upper(many) > .05  # the same loss on fewer questions passes less easily


def test_switching_off_nothing_loses_nothing_and_the_output_edit_leaves_the_net_as_it_was():
    torch.manual_seed(0)
    w = make_world("same")
    net = Net(Cfg(len(w.vocab), d=32, layers=2, heads=2, C=40)).eval()
    S = Swaps(net, w, "cpu", per=2)
    o = C.Off(S, n=30)
    o.ok = {k: torch.ones_like(v) for k, v in o.ok.items()}  # an untrained net is right nowhere
    o.q = {k: (i, a, C.forward(net, i, a)[0].argmax(1)) for k, (i, a, _) in o.q.items()}
    none, every = torch.zeros(2, 40, dtype=torch.bool), torch.ones(2, 40, dtype=torch.bool)
    assert all(v.sum() == 0 for v in o.lost(none, "same").values())
    assert max(v.mean() for v in o.lost(every, "same").values()) > 0
    before = {k: v.clone() for k, v in net.state_dict().items()}
    real, C.questions = C.questions, lambda w, s, n, *a: real(w, s, min(n, 100), *a)
    try:
        out = C.part_output(S, steps=2, n=20)
    finally:
        C.questions = real
    assert set(out) == set(SK) and all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
    assert all(int(m.sum()) == 8 for m in S.mask.values())


def test_a_partly_shared_pair_is_judged_before_seed_20_and_left_out_after(files):
    def change(r):
        for j in ("look", "back", "both"):
            r["split-same"]["private"]["mix"][j] = .35
            for a, b in ((j, "mix"), ("mix", j)):
                r["split-same"]["table"][a][b] = dict(follow=.55, alike=.55)
    key = "3 same table, own copies"
    assert files(change)[key] is False and files(change, 20)[key] is True

    def opposite(r):
        change(r)
        for a, b in (("look", "pick"), ("pick", "look")):
            r["split-same"]["table"][a][b] = dict(follow=.9, alike=.9)
    r = files(opposite, 20)
    assert r[key] is False and r["5 control: shared is not called apart"] is True
