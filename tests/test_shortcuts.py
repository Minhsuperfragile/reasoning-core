"""No cheap rule may answer a skill question, and no test question may be in training in another wording. CPU only.

Everything here is recomputed from the TOKENS, so a mistake in the generator cannot hide itself.
A rule returns the answers it still thinks possible; it then guesses among the options it left (all four if none is left).
Guessing gives 0.25. Rules that take fewer steps than asked are scored on depth 2 and more: at depth 1 they are the solution.
"""
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tcore.data import DEEP, DEEP_SKILLS, DIGITS, FACT, GRID, KINDS, MAXLEN, RANKS, SHALLOW, SKILLS, SLOTS, WORDS, World, held_out  # noqa: E402

W = World()
N, LIMIT = 3000, 0.40
num = lambda w: DIGITS.index(w) if w in DIGITS else WORDS.index(w)


@pytest.fixture(scope="module")
def test_items():
    return {t: W.items(N, 777, "test", (t,)) for t in SKILLS}


@pytest.fixture(scope="module")
def train_items():
    return {t: W.items(N, 11, "train", (t,)) for t in SKILLS}


# ---- reading the tokens
def groups(toks, n=2):
    return [toks[i:i + n] for i in range(0, len(toks), n)]


def edges(it):
    return dict(groups(it.tokens[1:21]))


def steps(it, n):  # the last token is the one asked about
    return [x for x in it.tokens[n:-1] if x != "_"]


def walk(f, x, k):
    for _ in range(k):
        x = f[x]
    return x


def rule_parts(it):
    return {(o, a): b for o, a, b in groups(it.tokens[1:25], 3)}, it.tokens[-1], steps(it, 25)[::-1]


def run_ops(table, x, ops):
    for o in ops:
        x = table[o, x]
    return x


def track_parts(it):
    return groups(it.tokens[1:-1]), it.tokens[-1]


def follow(where, q, most=9):
    """Go from item to what it is on, at most `most` times, until something that has no place itself."""
    k = 0
    while q in where and k < most:
        q, k = where[q], k + 1
    return q, k


def arith_parts(it):
    s = steps(it, 1)
    return num(it.tokens[-1]), [num(x) * (1 if o == "plus" else -1) for o, x in zip(s[::2], s[1::2])]


def solve(it):
    """(answer, depth) from the tokens alone."""
    t = it.tokens
    if it.task == "order":
        f = dict(groups(t[1:11]))
        x, = set(f) - set(f.values())
        return walk(f, x, RANKS[t[-1]]), 0
    if it.task == "hop":
        k = len(steps(it, 21))
        return walk(edges(it), t[-1], k), k
    if it.task == "rule":
        table, x, ops = rule_parts(it)
        return run_ops(table, x, ops), len(ops)
    if it.task == "track":
        rows, q = track_parts(it)
        return follow(dict(rows), q)  # in a dict the later statement wins
    if it.task == "arith":
        a, d = arith_parts(it)
        return (DIGITS if it.kind == "digit" else WORDS)[a + sum(d)], len(d)
    return (DIGITS if it.kind == "digit" else WORDS)[t[1:-1].count(t[-1])], 0


@pytest.mark.parametrize("split", ["train", "test", "deep"])
def test_gold_and_depth_follow_from_the_tokens(split):
    for it in W.items(500, 5, split, SKILLS):
        assert solve(it) == (it.gold, it.depth), it
        assert it.depth in ((DEEP if split == "deep" else SHALLOW) if it.task in DEEP_SKILLS else (0,))


# ---- the rules
def accuracy(items, rule):
    s = 0
    for it in items:
        r = rule(it)
        left = [o for o in it.options if o in r] or it.options
        s += (it.gold in left) / len(left)
    return s / len(items)


def sides(it, end):
    p = groups(it.tokens[1:end])
    return Counter(a for a, _ in p), Counter(b for _, b in p)


def one_side(which, end):  # which: 0 only on the left, 1 only on the right, 2 on both sides
    def f(it):
        a, b = map(set, sides(it, end))
        return (a - b, b - a, a & b)[which]
    return f


def nearest(it, last=True):
    at = {o: [i for i, x in enumerate(it.tokens) if x == o] for o in it.options}
    at = {o: v for o, v in at.items() if v}
    return {(max if last else min)(at, key=lambda o: at[o][-1 if last else 0])} if at else set()


def place(pick):
    """pick(statements, q) -> the box a reader reports who reads the statements in that way."""
    return lambda it: {pick(*track_parts(it))}


def first_wins(rows):
    return dict(rows[::-1])


def boxes(rows):
    return [b for _, b in rows if b not in {a for a, _ in rows}]


def number(pick):
    return lambda it: (lambda v: {(DIGITS if it.kind == "digit" else WORDS)[v]} if 0 <= v < 20 else set())(pick(*arith_parts(it)))


ANY = {"mentioned last": nearest, "mentioned first": lambda it: nearest(it, False)}
RULES = {
    "order": {"only left": one_side(0, 11), "only right": one_side(1, 11), "both sides": one_side(2, 11)},
    "hop": {"only left": one_side(0, 21), "only right": one_side(1, 21),
            "not the next one": lambda it: set(it.options) - {edges(it)[it.tokens[-1]]}, "one step back": lambda it: {a for a, b in edges(it).items() if b == it.tokens[-1]},
            "1 step": lambda it: {walk(edges(it), it.tokens[-1], 1)}},
    "rule": {"start": lambda it: {it.tokens[-1]}, "first operation only": lambda it: (lambda t, x, o: {run_ops(t, x, o[:1])})(*rule_parts(it)),
             "last operation only": lambda it: (lambda t, x, o: {run_ops(t, x, o[-1:])})(*rule_parts(it)),
             "all but the last": lambda it: (lambda t, x, o: {run_ops(t, x, o[:-1])})(*rule_parts(it)),
             "operations backwards": lambda it: (lambda t, x, o: {run_ops(t, x, o[::-1])} if o != o[::-1] else set())(*rule_parts(it))},
    "track": {"first statement wins": place(lambda r, q: follow(first_wins(r), q)[0]),
              "old place of q": place(lambda r, q: follow(dict(r), first_wins(r)[q])[0]),
              "old place of what q is on": place(lambda r, q: follow(first_wins(r), dict(r)[q])[0]),
              "one statement": place(lambda r, q: dict(r)[q]), "one old statement": place(lambda r, q: first_wins(r)[q]),
              "box named most": place(lambda r, q: Counter(boxes(r)).most_common(1)[0][0]),
              "box named once": lambda it: (lambda c: {b for b, n in c.items() if n == 1})(Counter(boxes(track_parts(it)[0]))),
              "box after q's last statement": place(lambda r, q: next(iter(boxes(r[max(n for n, x in enumerate(r) if x[0] == q):])), None)),
              "box before q's last statement": place(lambda r, q: next(iter(boxes(r)[len(boxes(r[max(n for n, x in enumerate(r) if x[0] == q):])) * -1 - 1:]), None))},
    "arith": {"start": number(lambda a, d: a), "first step only": number(lambda a, d: a + d[0]), "last step only": number(lambda a, d: a + d[-1]),
              "all but the last": number(lambda a, d: a + sum(d[:-1])), "last number": number(lambda a, d: abs(d[-1]))},
    "count": {},
}


def table(items, train):
    """{(task, rule): accuracy}. Used by the test and by `python tests/test_shortcuts.py`."""
    out = {}
    for t in SKILLS:
        its = [it for it in items[t] if it.depth != 1]
        seen = Counter((it.kind, it.gold) for it in train[t])
        top = {k: max(v for (kk, _), v in seen.items() if kk == k) for k in KINDS if any(kk == k for kk, _ in seen)}
        common = lambda it: {max(it.options, key=lambda o: seen[it.kind, o])}
        assert top
        for name, r in {**ANY, "most common answer": common, **RULES[t]}.items():
            out[t, name] = accuracy(its, r)
        out[t, "learned from positions"] = position_probe([it for it in train[t] if it.depth != 1], its)
    return out


def position_probe(train, test):
    """A linear model that scores an option by the places where it occurs: catches position habits nobody thought of."""
    X = lambda its: torch.tensor([[[float(x == o) for x in it.tokens] + [0.] * (MAXLEN - len(it.tokens)) for o in it.options] for it in its])
    y = lambda its: torch.tensor([it.options.index(it.gold) for it in its])
    a, b, w = X(train), y(train), torch.zeros(MAXLEN, requires_grad=True)
    opt = torch.optim.Adam([w], .05)
    for _ in range(200):
        loss = torch.nn.functional.cross_entropy(a @ w, b) + 1e-3 * w.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        z = X(test) @ w
        best = (z >= z.max(1, keepdim=True).values - 1e-6).float()  # ties are a guess
        return float((best.gather(1, y(test)[:, None])[:, 0] / best.sum(1)).mean())


def test_no_shortcut_works(test_items, train_items):
    bad = {k: round(v, 3) for k, v in table(test_items, train_items).items() if v > LIMIT}
    assert not bad, bad


def test_the_check_would_have_caught_the_old_order_task():
    """The first version asked for first and last; the side in the pair gives those away."""
    it = W.items(1, 0, "test", ("order",))[0]
    a, b = sides(it, 11)
    chain = [next(iter(set(a) - set(b)))]
    it.gold, it.options = chain[0], [chain[0], *[o for o in it.options][:3]]
    assert accuracy([it], RULES["order"]["only left"]) == 1


# ---- the same problem in another wording
def test_no_test_problem_is_trained_in_another_wording(test_items):
    g = random.Random(0)
    for it in test_items["arith"]:  # digits / words and any order of the terms
        a, d = arith_parts(it)
        terms = [a, *d]
        for _ in range(3):
            g.shuffle(terms)
            assert held_out("arith", tuple(sorted(terms)))
    for it in test_items["hop"]:
        assert held_out("hop", (tuple(sorted(edges(it).items())), it.tokens[-1], it.depth))
    for it in test_items["rule"]:
        t, x, ops = rule_parts(it)
        assert held_out("rule", (tuple(sorted(t.items())), x, tuple(ops)))
    for it in test_items["track"]:
        rows, q = track_parts(it)
        now = {a: b for a, b in rows}
        old = {a: b for n, (a, b) in enumerate(rows) if a in {x for x, _ in rows[n + 1:]}}
        assert held_out("track", (tuple(sorted(now.items())), tuple(sorted(old.items())), q))
    for it in test_items["count"]:
        assert held_out("count", (tuple(it.tokens[1:-1]), it.tokens[-1]))


def test_training_never_uses_a_held_out_problem(train_items):
    for t in SKILLS:
        assert not any(held_out(*it.key) for it in train_items[t])
        assert {it.depth for it in train_items[t]} == (set(SHALLOW) if t in DEEP_SKILLS else {0})


# ---- depth must not change what a question looks like
def test_length_does_not_depend_on_depth():
    g = random.Random(1)
    for t in DEEP_SKILLS:
        assert len({len(W.make(t, g, "deep" if d in DEEP else "test", d).tokens) for d in SHALLOW + DEEP for _ in range(20)}) == 1


def test_every_step_place_is_used_in_training(train_items):
    """Otherwise depth 3-4 would also be new in its positions, and failing there would not be about depth."""
    for t, first, width in (("hop", 21, 1), ("rule", 25, 1), ("arith", 1, 2)):
        for p in range(SLOTS):
            assert sum(it.tokens[first + p * width] != "_" for it in train_items[t]) > .15 * N


# ---- the 2 x 2 grid
def test_grid():
    its = W.grid(100, 3)
    assert len(its) == 400 and len({len(it.tokens) for it in its}) == 1 and {it.kind for it in its} == {"subj"}
    for c, (src, d) in enumerate(GRID):
        for it in its[100 * c:100 * (c + 1)]:
            f, s, k = edges(it), it.tokens[-1], len(steps(it, 21))
            assert k == it.depth == d and it.tokens[0] == ("hop" if src == "context" else FACT)
            if src == "context":
                assert it.task == "hop" and walk(f, s, k) == it.gold and held_out(*it.key)
            else:
                path = [walk(W.link, s, j) for j in range(k + 1)]
                assert it.task == FACT and path[-1] == it.gold and not set(path) & set(f)


if __name__ == "__main__":
    A = {t: W.items(N, 777, "test", (t,)) for t in SKILLS}
    B = {t: W.items(N, 11, "train", (t,)) for t in SKILLS}
    for (t, r), v in table(A, B).items():
        print(f"{t:6s} {r:24s} {v:.3f}" + ("   <-- above the limit" if v > LIMIT else ""))
