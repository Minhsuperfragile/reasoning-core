"""dory.py: the criteria on made-up results, the answer reading, the questions, and (in .venv-dory) the loops on a tiny random model."""
import json

import pytest
import torch

from experiments.real import dory as D
from experiments.real import harder as H

# ---------------------------------------------------------------- D1, D2, D3 on results whose outcome is known


def made_up(rate, n=60):
    """rate(task, depth, k) -> share of right answers; a square is right four times or wrong four times."""
    res = {}
    for k in (1, 2, 3, 4):
        res[k] = {}
        for t in H.TASKS:
            for d in ("look", *H.DEPTHS):
                good = round(rate(t, d, k) * n)
                res[k][f"{t}.{d}"] = dict(right=[int(i < good) for i in range(n) for _ in range(4)])
    return res


def test_clear_gain_passes():
    out = D.readout(made_up(lambda t, d, k: 1. if d == "look" or d == 1 and k > 1 else {1: .7, 2: .8, 3: .9, 4: .95}[k] if d == 1 else {1: .5, 2: .7, 3: .85, 4: .95}[k]))
    assert out["counted"] == list(H.TASKS) and out["D1"]["passed"] and out["D1_without_sum_count"]["passed"]
    assert out["D2"]["passed"] and not out["D2"]["weak"] and out["D3"]["passed"]
    assert out["D1"]["diff"] == pytest.approx(.45, abs=.02) and "sum" not in out["D1_without_sum_count"]["tasks"]
    assert out["D1_without_sum_count_turn"]["tasks"] == [t for t in H.TASKS if t not in ("sum", "count", "turn")] and out["D1_without_sum_count_turn"]["passed"]
    assert "turn" in out["D1_without_sum_count"]["tasks"]


def test_no_gain_fails():
    out = D.readout(made_up(lambda t, d, k: 1. if d == "look" else .5))
    assert out["verdict"] == "read" and not out["D1"]["passed"] and not out["D2"]["passed"] and not out["D3"]["passed"]
    assert out["D1"]["diff"] == 0


def test_gain_that_comes_from_reading_is_not_counted():
    out = D.readout(made_up(lambda t, d, k: .6 if k == 1 else 1.))
    assert out["counted"] == [] and out["verdict"] == "cannot be read" and "D1" not in out
    # only some tasks read badly at one loop: their gain must not carry D1
    bad = ("turn", "switch", "order")
    out = D.readout(made_up(lambda t, d, k: (.6 if k == 1 else 1.) if t in bad else (1. if d == "look" else .5)))
    assert out["counted"] == [t for t in H.TASKS if t not in bad] and not out["D1"]["passed"]


def test_too_few_tasks_counted():
    out = D.readout(made_up(lambda t, d, k: .9 if d == "look" and t in ("turn", "switch", "order", "linked") else 1. if d == "look" or k == 4 else .5))
    assert len(out["counted"]) == 4 and out["verdict"] == "cannot be read"


def test_d2_is_weak_at_the_ceiling_and_d3_needs_all_four():
    out = D.readout(made_up(lambda t, d, k: 1. if d in ("look", 1) or k == 4 else .5))
    assert out["D2"]["weak"] and out["D2"]["passed"]
    res = made_up(lambda t, d, k: 1.)
    for k in res:  # nine answers in ten right, but one wrong in most squares
        for t in H.TASKS:
            for d in (2, 3):
                res[k][f"{t}.{d}"]["right"] = [int(not (i % 4 == 0 and i < 4 * 36)) for i in range(240)]
    res[1]["sum.2"]["right"] = [1] * 240
    assert not D.readout(res)["D3"]["passed"]


def test_trial_order_covers_every_task_early():
    sets = {"direct": {f"{t}.{d}": [[("q", "yes")] * 4] * (5 if t == "turn" else 48) for t in H.TASKS for d in (1, 2, 4)}}
    order = D.trial_order(sets)
    assert order == D.trial_order(sets) and len(order) == len(set(order)) == 14 * 8 + 2 * 5
    assert sorted({c for c, _ in order[:16]}) == sorted(f"{t}.{d}" for t in H.TASKS for d in (2, 4))


# ---------------------------------------------------------------- the rule for batching


def items(n=200, flips_padded=0, flips_equal=0, wrong_padded=None):
    """n questions whose answer alone is right; the first `flips_*` of a way answer otherwise."""
    rows = [dict(task=H.TASKS and list(H.TASKS)[i % 8], y="yes", alone="Yes.", gap=1.) for i in range(n)]
    for i, x in enumerate(rows):
        x["padded"] = "no" if i < flips_padded else "yes"
        x["equal"] = "no" if i < flips_equal else "yes"
    return {1: rows, 4: rows}


def test_batching_rule():
    assert D.rule(items(flips_padded=4, flips_equal=4))["direct_batching"] == "padded"
    # padded flips far more than equal lengths do: group by length, if that keeps the accuracy
    assert D.rule(items(flips_padded=30, flips_equal=2))["direct_batching"] == "length"
    # batching moves the accuracy even without padding
    assert D.rule(items(flips_padded=30, flips_equal=20))["direct_batching"] == "alone"
    assert D.rule(items(flips_padded=10, flips_equal=10))["direct_batching"] == "alone"
    out = D.rule(items(flips_padded=3))["per_k"][4]
    assert out["padded"]["flips"] == 3 and out["a_passed"] and sum(out["padded"]["by_task"].values()) == 3


def test_word_is_what_same_reads():
    for said in ("Yes.", "no", "The lunch is on Friday.", "The answer is 4", "4 apples", "", "..."):
        for y in ("yes", "no", "Friday", "answer", 4):
            assert D.judge("direct", said, True, y)[0] == (D.word(said) == str(y).lower())


def test_batches_and_samples():
    p = [[0] * n for n in (5, 3, 3, 4, 5, 3)]
    assert D.batches(p, 2) == [[1, 2], [5, 3], [0, 4]]
    assert D.batches(p, 2, by_length=True) == [[1, 2], [5], [3], [0, 4]]
    keys = {f"c/{i}": x for i, x in enumerate(p)}
    out = D.same_length(keys, {"c/1", "c/3", "c/4"}, 3)
    assert [sorted(b) for b in out] == [["c/1", "c/2", "c/5"], ["c/0", "c/4"]]
    sets = {"direct": {"a.look": [[("q1", "yes"), ("q2", "no"), ("q1", "yes"), ("q3", "no")]] * 5}}
    assert D.pick(sets, 10)["a.look"] == [0, 1, 3] and len(D.pick(sets, 2)["a.look"]) == 2


# ---------------------------------------------------------------- reading and questions


def test_judging_a_reply():
    assert D.judge("direct", "Yes.", True, "yes") == (True, True)
    assert D.judge("direct", "Martin faces east.", True, "east") == (True, True) and D.judge("direct", "Adam still faces North.", True, "north") == (True, True)
    assert D.judge("direct", "Martin faces east.", True, "west") == (False, True) and D.reading("David faces the door.") == "david faces the door."
    assert D.judge("think", "1. x\nAnswer: 4", True, 4) == (True, True) and D.judge("think", "4", True, 4) == (False, False)
    assert D.judge("reason", "hmm, no\n</think>\nYes", True, "yes") == (True, True)
    assert D.judge("reason", "so... </think> The answer. Answer: 7", True, 7) == (True, True)
    assert D.judge("reason", "yes yes yes", False, "yes") == (False, False)
    assert D.judge("reason", "done</think>Yes", False, "yes") == (False, False)


def test_look_twins_are_solved_from_their_text():
    T = H.tasks()
    for t in H.TASKS:
        for s in H.squares(f"{t}.look", T[f"{t}.look"], 30, seed=5):
            for q, y in s:
                assert D.look_solve(t, q) == y, q


def test_fresh_and_balanced_questions():
    T = H.tasks()
    used = {q for s in H.squares("switch.2", T["switch.2"], 48) for q, _ in s}
    sq = D.fresh("switch.2", T["switch.2"], 30, used)
    qs = [q for s in sq for q, _ in s]
    assert len(sq) == 30 and len(set(qs)) == 120 and not set(qs) & used
    assert len(D.fresh("switch.look", T["switch.look"], 100, set())) <= 12  # 4 x 3 pairs of things
    rows = D.balanced("sum.2", T["sum.2"], 100, set())
    assert len({q for q, _ in rows}) == 100 and max(sum(y == v for _, y in rows) for v in range(10)) == 10


def test_record_and_all_four():
    rows = [("a", "yes"), ("b", "yes"), ("c", "no"), ("d", "no")] * 2
    x = D.record("direct", None, rows, [([1], True)] * 8, ["Yes", "Yes", "No", "No", "Yes", "Yes", "Yes", "No"])
    assert x["right"] == [1, 1, 1, 1, 1, 1, 0, 1] and x["all4"] == [1, 0] and json.dumps(x)


# ---------------------------------------------------------------- the shared GPU


def test_waits_for_three_good_looks_in_a_row(monkeypatch):
    free = iter([9., 11., 11., 9., 11., 11., 11., 11.])
    seen = []
    monkeypatch.setattr(D, "gpu_memory", lambda: (seen.append(next(free)), (16 - seen[-1], seen[-1]))[1])
    monkeypatch.setattr(D, "ram_free", lambda: 20.)
    D.wait_for_room(10.7, True, pause=0)
    assert len(seen) == 7
    monkeypatch.setattr(D, "gpu_memory", lambda: (8., 8.))
    with pytest.raises(SystemExit):
        D.wait_for_room(10.7, False)
    assert D.row_bytes(4, 0) > 2 * D.row_bytes(1, 0)


# ---------------------------------------------------------------- the model (needs .venv-dory)


@pytest.fixture(scope="module")
def tiny():
    pytest.importorskip("nemo_automodel")
    from nemo_automodel.components.models.dory2 import Dory2Config, Dory2ForCausalLM
    torch.set_num_threads(4)
    torch.manual_seed(0)
    cfg = Dory2Config(vocab_size=100, hidden_size=64, num_hidden_layers=6, n_input_layers=2, n_recurrent_layers=2, n_output_layers=2,
                      layer_types=["linear_attention", "mlp", "linear_attention", "full_attention", "linear_attention", "mlp"],
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=128, linear_num_value_heads=8, linear_value_head_dim=8,
                      linear_num_key_heads=2, linear_key_head_dim=8, loop_conditioning_hidden_size=16, loop_adapter_rank=8)
    net = Dory2ForCausalLM(cfg).eval()
    with torch.no_grad():  # as initialised, the loops after the first are shut: every parameter is drawn here
        for p in net.parameters():
            p.normal_(0, .2)
    return net


def last(net, ids, k, mask=None):
    with torch.no_grad():
        return net(input_ids=ids, attention_mask=mask, use_cache=False, num_loops=k, logits_to_keep=1).logits[:, -1].float()


def test_loop_counts_differ_and_config_sets_the_default(tiny):
    x = torch.randint(20, 100, (1, 12))
    out = {k: last(tiny, x, k) for k in (1, 2, 3, 4)}
    assert all((out[a] - out[b]).abs().max() > 1e-2 for a in out for b in out if a < b)
    for k in (1, 2, 4):
        tiny.config.n_recurrent_loops = k
        with torch.no_grad():
            y = tiny(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        assert torch.equal(y, out[k])
    tiny.config.n_recurrent_loops = 4


@pytest.mark.parametrize("k", [1, 4])
def test_padding_does_not_leak(tiny, k):
    a, b = torch.randint(20, 100, (7,)), torch.randint(20, 100, (13,))
    alone = last(tiny, a[None], k)[0]
    left = torch.stack([torch.cat([torch.full((6,), 11), a]), b])
    assert (last(tiny, left, k, (left != 11).long())[0] - alone).abs().max() < 1e-4
    right = torch.stack([torch.cat([a, torch.full((6,), 11)]), b])
    with torch.no_grad():
        y = tiny(input_ids=right, attention_mask=(right != 11).long(), use_cache=False, num_loops=k).logits[0, len(a) - 1].float()
    assert (y - alone).abs().max() < 1e-4


@pytest.mark.parametrize("k", [1, 4])
def test_cached_generation_equals_recomputing(tiny, k):
    prompts = [torch.randint(20, 100, (n,)).tolist() for n in (5, 9, 9, 14)]
    plain = []
    for p in prompts:  # one at a time, no cache
        ids, said = torch.tensor([p]), []
        for _ in range(8):
            said.append(int(last(tiny, ids, k).argmax()))
            if said[-1] in D.EOS:
                said.pop()
                break
            ids = torch.cat([ids, torch.tensor([[said[-1]]])], 1)
        plain.append(said)
    for stepped in (True, False):
        assert [s for s, _ in D.generate(tiny, prompts, k, 8, stepped=stepped)] == plain
    # and logit by logit
    x = torch.tensor([prompts[3]])
    with torch.no_grad():
        out = tiny(input_ids=x[:, :6], use_cache=True, num_loops=k, logits_to_keep=1)
        for t in range(6, x.shape[1]):
            out = tiny(input_ids=x[:, t:t + 1], attention_mask=torch.ones(1, t + 1, dtype=torch.long), past_key_values=out.past_key_values, use_cache=True, num_loops=k, logits_to_keep=1)
    assert (out.logits[:, -1].float() - last(tiny, x, k)).abs().max() < 1e-4


def test_own_greedy_loop_equals_transformers_generate(tiny):
    x = torch.randint(20, 100, (2, 9))
    y = tiny.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=6, do_sample=False, num_loops=3, eos_token_id=list(D.EOS), pad_token_id=11)[:, 9:]
    assert [s for s, _ in D.generate(tiny, x.tolist(), 3, 6)] == [[t for t in r if t not in D.EOS] for r in y.tolist()]
