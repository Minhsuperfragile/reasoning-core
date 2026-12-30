"""Synthetic questions for the small-transformer test: six reasoning skills and one memorised-knowledge task.

The first token names the task, the LAST token is the thing asked about, and the answer is ONE token. The model never sees the
4 options; they are only used to score it.

| skill | question                                                            | depth                         |
|-------|---------------------------------------------------------------------|-------------------------------|
| order | five shuffled pairs "a b" (a before b) give a chain of six; who is second .. fifth?  | -            |
| hop   | ten shuffled pairs "a b" (two rings of five); walk k steps          | k pairs                       |
| rule  | two operations with a random table each; apply k of them            | k operations                  |
| track | "i j" puts i in box j or on item j, a later statement about i replaces the earlier one; in which box is q? | k statements |
| arith | start value, then k times plus / minus                              | k operations                  |
| count | how often does a name occur?                                        | -                             |

Depth is 1-2 in training and in the normal test; split "deep" asks for 3-4, which no model has seen. The length of a question
never depends on its depth: unused steps are "_" (hop, rule, arith) or the height of the stacks (track).

Facts are of two kinds. Most are "fact relation subject". The others ("link") look like hop, except that the
first token is "fact" and the start is a subject that is not in the pairs, so the answer must come from memory. That gives the 2 x 2 grid of World.grid:
the source of the facts (context or weights) x the depth (1 or 2), with the same length, layout and answer kind.
(With "hop" as first token the knowledge neurons recited their answer in real hop questions too, and routed models did not learn.)
Two or more steps over memorised links are never trained.

Answer kinds: a name, a number in digits, a number in words, a subject. No task is the only one that outputs numbers
(the OLMoE lesson, docs/REPORT.md, section 10), and subjects are answers of both hop and facts.

The tasks that look things up in the question use only 50 symbols (16 names, the digits 0-9, 24 subjects): with 240 the small
model did not start to learn in the time we have (docs/prereg/PREREG_TCORE.md, "Changes").

The world (names, facts) is fixed, so every model sees the same data. Skill questions whose key hashes to 0 mod 5 never
appear in training; the tests use only those. A key describes the PROBLEM, not its wording: it leaves out the order of the
statements, the places of "_" and digits versus words. Facts are memorised by design, so their test is the trained facts.
Shortcuts that must not work: tests/test_shortcuts.py.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass

import torch

SKILLS = ("order", "hop", "rule", "track", "arith", "count")
FACT = "fact"
TASKS = SKILLS + (FACT,)
KINDS = ("name", "digit", "word", "subj")  # answer kinds
N_OPT, MAXLEN, WORLD_SEED, N_NAMES, N_SUBJ = 4, 30, 1234, 16, 24
DEEP_SKILLS = ("hop", "rule", "track", "arith")  # the skills with a depth
SHALLOW, DEEP, SLOTS = (1, 2), (3, 4), 4
RING, OLD, STACKS = 5, 4, ((2, 2, 2, 1), (3, 2, 1, 1), (4, 1, 1, 1))
GRID = (("context", 1), ("context", 2), ("weights", 1), ("weights", 2))

WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
DIGITS = [str(i) for i in range(20)]
OPS = "op1 op2 op3 op4 op5 op6".split()
RELS = {**dict.fromkeys("home friend boss rival".split(), "name"), **dict.fromkeys("age floor score year".split(), "digit"),
        **dict.fromkeys("size price weight rank".split(), "word")}
RANKS = {"second": 1, "third": 2, "fourth": 3, "fifth": 4}  # not first and last: those can be read off the side of the pair


def _names(n, syll, rng, avoid=()):
    c, v = "bdfgklmnprstvz", "aeiou"
    out = set()
    while len(out) < n:
        w = "".join(rng.choice(c) + rng.choice(v) for _ in range(syll))
        if w not in avoid:
            out.add(w)
    return sorted(out)


@dataclass
class Item:
    task: str
    tokens: list
    gold: str
    options: list  # includes gold, shuffled
    kind: str  # answer kind, one of KINDS
    key: tuple
    depth: int  # 0 for tasks without a depth


def held_out(task, key):
    return zlib.crc32(repr((task, key)).encode()) % 5 == 0


def spread(g, steps, blank, slots=SLOTS):
    """The steps in order at random places among the places, the others blank. Each step and blank is a list of tokens."""
    at = dict(zip(sorted(g.sample(range(slots), len(steps))), steps))
    return sum((at.get(i, blank) for i in range(slots)), [])


class World:
    skills, tasks = SKILLS, TASKS

    def __init__(self):
        g = random.Random(WORLD_SEED)
        self.names = _names(N_NAMES, 2, g)
        self.subj = _names(N_SUBJ, 3, g, self.names)
        ring = g.sample(self.subj, N_SUBJ)
        self.link = {s: ring[(i + 1) % N_SUBJ] for i, s in enumerate(ring)}  # one ring, so walking never gets stuck
        self.facts = [(s, "link", self.link[s], "subj") for s in self.subj]
        self.facts += [(s, r, g.choice(self.pool(k)), k) for s in self.subj for r, k in RELS.items()]
        fixed = ["<pad>", "_", "go", "plus", "minus", *self.tasks, *RANKS, *RELS, *OPS]
        self.vocab = list(dict.fromkeys(fixed + self.names + DIGITS + WORDS + self.subj))
        self.id = {w: i for i, w in enumerate(self.vocab)}

    def pool(self, kind):
        return dict(name=self.names, digit=DIGITS, word=WORDS, subj=self.subj)[kind]

    def symbols(self, kind):
        """What the look-up tasks are made of: small pools, see the top of this file."""
        return DIGITS[:10] if kind == "digit" else self.pool(kind)

    # ---- one question per skill: tokens, gold, wrong options, answer kind, key
    def order(self, g, depth, kind=None):
        kind = kind or g.choice(("name", "digit"))
        chain = g.sample(self.symbols(kind), 6)
        rel = list(zip(chain, chain[1:]))
        g.shuffle(rel)
        q = g.choice(sorted(RANKS))
        gold = chain[RANKS[q]]  # the options are the four inner members: each is once left and once right
        return ["order"] + sum(([a, b] for a, b in rel), []) + [q], gold, [x for x in chain[1:5] if x != gold], kind, (tuple(chain), q)

    def rings(self, g, kind, avoid=()):
        """Shuffled pairs of two rings. Every member is once left and once right, so the sides say nothing."""
        n = g.sample([x for x in self.symbols(kind) if x not in avoid], 2 * RING)
        f = {r[i]: r[(i + 1) % RING] for r in (n[:RING], n[RING:]) for i in range(RING)}
        e = list(f.items())
        g.shuffle(e)
        return f, sum(([a, b] for a, b in e), [])

    def hop(self, g, depth, kind=None):
        kind = kind or g.choice(("name", "digit", "subj"))
        f, edges = self.rings(g, kind)
        start = gold = g.choice(sorted(f))
        for _ in range(depth):
            gold = f[gold]
        wrong = g.sample([x for x in sorted(f) if x not in (start, gold)], 3)
        return ["hop"] + edges + spread(g, [["go"]] * depth, ["_"]) + [start], gold, wrong, kind, (tuple(sorted(f.items())), start, depth)

    def rule(self, g, depth, kind=None):
        kind = kind or g.choice(("name", "digit"))
        states, ops = g.sample(self.symbols(kind), 4), g.sample(OPS, 2)
        table = {(o, a): b for o in ops for a, b in zip(states, g.sample(states, 4))}  # permutations: every state is equally often a result
        rows = [[o, a, b] for (o, a), b in table.items()]
        g.shuffle(rows)
        start = gold = g.choice(states)
        seq = [g.choice(ops) for _ in range(depth)]
        for o in seq:
            gold = table[o, gold]
        # read from the right: the first operation stands next to the start, as "operation state" does in the table; the others anywhere before
        toks = ["rule"] + sum(rows, []) + spread(g, [[o] for o in seq[:0:-1]], ["_"], SLOTS - 1) + [seq[0], start]
        return toks, gold, [x for x in states if x != gold], kind, (tuple(sorted(table.items())), start, tuple(seq))

    def track(self, g, depth, kind=None):
        kind = kind or g.choice(("name", "digit"))
        boxes, items = g.sample(self.symbols(kind), 4), g.sample(self.subj, 7)
        now, start, left = {}, None, iter(items)  # every box carries one stack of items, so every box is mentioned equally often
        for b, n in zip(boxes, g.choice([c for c in STACKS if max(c) >= depth])):
            on, path = b, []
            for _ in range(n):
                x = next(left)
                now[x] = on
                path.append(on := x)
            if n >= depth and (start is None or g.random() < .5):
                start, gold, need = path[depth - 1], b, path[:depth]
        # four items were somewhere else before; those on the way to the answer always, so an old statement always has to be ignored
        moved = need + g.sample([x for x in items if x not in need], OLD - len(need))
        old = {x: g.choice([y for y in boxes + items if y not in (x, now[x])]) for x in moved}
        seq = items + moved
        g.shuffle(seq)  # the first time a moved item comes up it gets its old place
        rows, seen = [], set()
        for x in seq:
            rows.append([x, old[x] if x in old and x not in seen else now[x]])
            seen.add(x)
        key = (tuple(sorted(now.items())), tuple(sorted(old.items())), start)
        return ["track"] + sum(rows, []) + [start], gold, [b for b in boxes if b != gold], kind, key

    def arith(self, g, depth, kind=None):
        kind = kind or g.choice(("digit", "word"))
        v = [g.randrange(20)]
        while len(v) <= depth:  # every value on the way is uniform on 0-19, so no answer is more common than another
            x = g.randrange(20)
            if x != v[-1]:
                v.append(x)
        f, d = self.pool(kind), [b - a for a, b in zip(v, v[1:])]
        r = v[-1]
        near = [x for x in range(r - 4, r + 5) if 0 <= x < 20 and x != r]
        toks = ["arith"] + spread(g, [["plus" if x > 0 else "minus", f[abs(x)]] for x in d], ["_", "_"]) + [f[v[0]]]
        return toks, f[r], [f[x] for x in g.sample(near, 3)], kind, tuple(sorted([v[0], *d]))  # the same sum in any order is one key

    def count(self, g, depth, kind=None):
        kind = kind or g.choice(("digit", "word"))
        who = g.sample(self.names, 4)
        k = g.randint(1, 9)
        seq = [who[0]] * k + [g.choice(who[1:]) for _ in range(12 - k)]  # always 12 names, so the length says nothing
        g.shuffle(seq)
        f = self.pool(kind)
        near = [x for x in range(k - 3, k + 4) if 1 <= x <= 9 and x != k]
        return ["count"] + seq + [who[0]], f[k], [f[x] for x in g.sample(near, 3)], kind, (tuple(seq), who[0])

    # ---- memorised knowledge
    def walk(self, g, s, depth):
        """A hop question whose links are in memory: s is not in the pairs. depth 1 is a trained fact, more is never trained."""
        path = [s]
        for _ in range(depth):
            path.append(self.link[path[-1]])
        _, edges = self.rings(g, "subj", avoid=path)
        used = {*path, *edges}
        wrong = path[1:-1]  # stopping early is an option
        wrong = wrong + g.sample([x for x in self.subj if x not in used], 3 - len(wrong))
        return [FACT] + edges + spread(g, [["go"]] * depth, ["_"]) + [s], path[-1], wrong

    def fact(self, g, i=None):
        if i is None:  # half of the training questions are links: there are fewer of them, and each comes with new pairs around it
            i = g.randrange(N_SUBJ) if g.random() < .5 else g.randrange(N_SUBJ, len(self.facts))
        s, r, a, kind = self.facts[i]
        if r == "link":
            toks, gold, wrong = self.walk(g, s, 1)
        else:
            toks, gold, wrong = ["fact", r, s], a, g.sample([x for x in self.pool(kind) if x != a], 3)
        return self._item(g, FACT, toks, gold, wrong, kind, (s, r), 1)

    def _item(self, g, task, toks, gold, wrong, kind, key, depth):
        opts = [gold, *wrong]
        g.shuffle(opts)
        assert len(toks) <= MAXLEN and len(set(opts)) == N_OPT, (task, toks, opts)
        return Item(task, toks, gold, opts, kind, (task, key), depth)

    def make(self, task, g, split="train", depth=None, kind=None):
        """split: "train" (keys not held out), "test" (held-out keys only), "deep" (depth 3-4, never trained). Facts ignore it."""
        if task == FACT:
            return self.fact(g)
        while True:
            d = (depth or g.choice(DEEP if split == "deep" else SHALLOW)) if task in DEEP_SKILLS else 0
            *q, key = getattr(self, task)(g, d, kind)
            if split == "deep" or held_out(task, key) == (split == "test"):
                return self._item(g, task, *q, key, d)

    def items(self, n_per_task, seed, split, tasks=None):
        """Fixed question sets. For facts, n_per_task >= number of facts gives every fact once."""
        g, out = random.Random(seed), []
        for t in tasks or self.tasks:
            if t == FACT and n_per_task >= len(self.facts):
                out += [self.fact(g, i) for i in range(len(self.facts))]
            else:
                out += [self.make(t, g, split) for _ in range(n_per_task)]
        return out

    def grid(self, n, seed):
        """n questions per cell of GRID, in that order. All are hop questions answered by a subject; context cells use held-out keys."""
        g, out = random.Random(seed), []
        for src, d in GRID:
            for _ in range(n):
                if src == "context":
                    out.append(self.make("hop", g, "test", d, "subj"))
                else:
                    s = g.choice(self.subj)
                    out.append(self._item(g, FACT, *self.walk(g, s, d), "subj", (s, "link", d), d))
        return out

    def batch(self, items):
        n = len(items)
        ids = torch.zeros(n, MAXLEN, dtype=torch.long)
        for r, it in enumerate(items):
            ids[r, :len(it.tokens)] = torch.tensor([self.id[w] for w in it.tokens])
        return dict(ids=ids, pos=torch.tensor([len(it.tokens) - 1 for it in items]),
                    gold=torch.tensor([self.id[it.gold] for it in items]),
                    opts=torch.tensor([[self.id[w] for w in it.options] for it in items]),
                    task=torch.tensor([self.tasks.index(it.task) for it in items]),
                    kind=torch.tensor([KINDS.index(it.kind) for it in items]),
                    depth=torch.tensor([it.depth for it in items]))


def latin(n, g):
    """A random n x n Latin square: every answer is once in each row and column, so one operand alone says nothing about the answer."""
    rows = []
    for _ in range(n):
        free, owner = [{c for c in range(n) if all(r[i] != c for r in rows)} for i in range(n)], {}

        def place(i, seen):
            for c in g.sample(sorted(free[i]), len(free[i])):
                if c not in seen:
                    seen.add(c)
                    if c not in owner or place(owner[c], seen):
                        owner[c] = i
                        return True
            return False

        assert all(place(i, set()) for i in g.sample(range(n), n))  # always possible (Hall)
        rows.append([c for c, _ in sorted(owner.items(), key=lambda x: x[1])])
    return rows


class Calc(World):
    """Six skills that find two digits a, b in different ways and then answer T[a][b], T a random 10 x 10 table.

    suite "same": all six use one table, so there is one computation to share. "diff": every skill has its own table, nothing to share.
    "half": look, mix and place use one table, the other three have their own.
    The questions of the two suites are the same in every other way. The table itself is learned by heart (all 100 pairs are in
    training); what is held out is the question around it.

    | look  | six pairs "name digit", asked two names          | mix  | the same pairs, asked "digit name": a is given           |
    | back  | six pairs "digit name", asked two names          | both | four "name digit", four "subject digit", asked one of each |
    | place | eight digits, asked two places (second .. fifth) | pick | six triples "name digit digit", asked one name           |
    """
    skills = ("look", "back", "mix", "both", "place", "pick")
    tasks = skills + (FACT,)
    cells = [(s, k) for s in ("look", "back", "mix", "pick") for k in ("name", "subj")] + [("both", None), ("place", None)]

    def __init__(self, suite):
        super().__init__()
        T = [latin(10, random.Random(WORLD_SEED + 100 + i)) for i in range(len(self.skills))]
        shared = dict(same=self.skills, half=("look", "mix", "place"), diff=())[suite]
        self.T = {s: T[0 if s in shared else i] for i, s in enumerate(self.skills)}

    def answer(self, g, task, toks, a, b, seen, key):
        """Wrong options: the operands swapped, or one operand replaced by another digit of the question; then any digit."""
        self.ab = a, b  # the operands of the last question made (check_rci.py G)
        t, gold = self.T[task], self.T[task][a][b]
        near = {t[b][a], t[a][g.choice(seen)], t[g.choice(seen)][b]} - {gold}
        rest = g.sample([x for x in range(10) if x != gold and x not in near], 3 - len(near))
        return [task] + toks, str(gold), [str(x) for x in sorted(near) + rest], "digit", key

    def pairs(self, g, kind, n, width=1):
        keys = g.sample(self.pool(kind or g.choice(("name", "subj"))), n)
        return keys, [[g.randrange(10) for _ in range(width)] for _ in keys]

    def look(self, g, depth, kind=None, task="look"):
        ks, vs = self.pairs(g, kind, 6)
        i, j = g.sample(range(6), 2)
        toks = sum(([k, str(v)] if task == "look" else [str(v), k] for k, (v,) in zip(ks, vs)), []) + [ks[i], ks[j]]
        return self.answer(g, task, toks, vs[i][0], vs[j][0], [v for v, in vs], (tuple(sorted(zip(ks, map(tuple, vs)))), ks[i], ks[j]))

    def back(self, g, depth, kind=None):
        return self.look(g, depth, kind, "back")

    def mix(self, g, depth, kind=None):
        ks, vs = self.pairs(g, kind, 6)
        i, a = g.randrange(6), g.randrange(10)
        toks = sum(([k, str(v)] for k, (v,) in zip(ks, vs)), []) + [str(a), ks[i]]
        return self.answer(g, "mix", toks, a, vs[i][0], [v for v, in vs], (tuple(sorted(zip(ks, map(tuple, vs)))), a, ks[i]))

    def both(self, g, depth, kind=None):
        (ks, vs), (ls, ws) = self.pairs(g, "name", 4), self.pairs(g, "subj", 4)
        rows = [(k, v) for k, (v,) in zip(ks + ls, vs + ws)]
        g.shuffle(rows)
        i, j = g.randrange(4), g.randrange(4)
        return self.answer(g, "both", sum(([k, str(v)] for k, v in rows), []) + [ks[i], ls[j]], vs[i][0], ws[j][0],
                           [v for _, v in rows], (tuple(sorted(rows)), ks[i], ls[j]))

    def place(self, g, depth, kind=None):
        vs = [g.randrange(10) for _ in range(8)]
        p, q = g.sample(sorted(RANKS), 2)
        return self.answer(g, "place", [str(v) for v in vs] + [p, q], vs[RANKS[p]], vs[RANKS[q]], vs, (tuple(vs), p, q))

    def pick(self, g, depth, kind=None):
        ks, vs = self.pairs(g, kind, 6, 2)
        i = g.randrange(6)
        return self.answer(g, "pick", sum(([k, str(v), str(w)] for k, (v, w) in zip(ks, vs)), []) + [ks[i]], *vs[i],
                           sum(vs, []), (tuple(sorted(zip(ks, map(tuple, vs)))), ks[i]))

    def direct(self, task, g):
        """Training only: a question of this task whose last part is replaced by the two operands themselves, so the table can be learned
        before the look-up. Never in a test, and not in the questions that sets are chosen on."""
        a, b = g.randrange(10), g.randrange(10)  # first: how much randomness the question uses depends on the table
        toks, *_ = getattr(self, task)(g, 0)
        body = toks[1:-1] if task == "pick" else toks[1:-2]
        toks, gold, wrong, kind, key = self.answer(g, task, body + [str(a), str(b)], a, b, [int(t) for t in body if t.isdigit()], ("direct", a, b))
        return self._item(g, task, toks, gold, wrong, kind, key, 0)

    def lookup(self, task, g):
        """Training only: "_ key" instead of the last part, and the answer is the one digit that belongs to the key (pick: its first digit).
        Teaches finding a digit without the table. Without it the suites learn late or not at all (docs/prereg/PREREG_TCORE.md)."""
        x = g.random()  # first: how much randomness the question uses depends on the table
        t = getattr(self, task)(g, 0)[0][1:]
        if task == "place":
            q = sorted(RANKS)[int(x * len(RANKS))]
            body, gold = t[:8], t[RANKS[q]]
        else:
            n, w = {"pick": (18, 3), "both": (16, 2)}.get(task, (12, 2))
            body, i = t[:n], int(x * (n // w)) * w
            q, gold = (body[i + 1], body[i]) if task == "back" else (body[i], body[i + 1])
        wrong = g.sample([str(d) for d in range(10) if str(d) != gold], 3)
        return self._item(g, task, [task] + body + ["_", q], gold, wrong, "digit", ("lookup", q), 0)


def make_world(suite=None):
    return Calc(suite) if suite else World()


class Stream(torch.utils.data.IterableDataset):
    """Endless training batches, every task equally often. Each DataLoader worker draws from its own seed.
    direct, lookup: share of the skill questions of a suite that only train the table (Calc.direct) or only the look-up (Calc.lookup)."""

    def __init__(self, seed, batch=256, suite=None, direct=0.0, lookup=0.0):
        super().__init__()
        self.seed, self.size, self.suite, self.direct, self.lookup = seed, batch, suite, direct, lookup

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        g = random.Random(self.seed * 1000 + (w.id if w else 0))
        world = make_world(self.suite)

        def one():
            t = g.choice(world.tasks)
            if t != FACT and self.direct + self.lookup:
                x = g.random()
                if x < self.direct + self.lookup:
                    return world.direct(t, g) if x < self.direct else world.lookup(t, g)
            return world.make(t, g)

        while True:
            yield world.batch([one() for _ in range(self.size)])


def chunks(b, size=512):
    n = len(b["ids"])
    for i in range(0, n, size):
        yield {k: v[i:i + size] for k, v in b.items()}
