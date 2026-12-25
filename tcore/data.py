"""Synthetic questions for the small-transformer test: five reasoning skills and one memorised-knowledge task.

Every question ends with "?" and is answered by ONE token, chosen among 4 options of the same kind.
Answer kinds: a name, a number written in digits, a number written in words. order, hop and track answer with a
name or a digit label half of the time each; arith and count answer with digits or words; facts with all three.
So no task is the only one that outputs numbers (the OLMoE lesson, README section 10).

The world (names, facts) is fixed, so every model sees the same data. Reasoning questions whose key hashes to 0 mod 5
never appear in training; tests use only those. Facts are memorised by design, so their test is the trained facts.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass

import torch

SKILLS = ("order", "hop", "track", "arith", "count")
FACT = "fact"
TASKS = SKILLS + (FACT,)
KINDS = ("name", "digit", "word")  # answer kinds
N_OPT, MAXLEN, WORLD_SEED, N_SUBJ = 4, 32, 1234, 200

WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
DIGITS = [str(i) for i in range(20)]
ITEMS = "cup key pen hat coin ring book lamp".split()
RELS = {"home": "name", "friend": "name", "age": "digit", "size": "word"}
RANKS = {"first": 0, "second": 1, "fourth": 3, "last": 4}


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


class World:
    def __init__(self):
        g = random.Random(WORLD_SEED)
        self.names = _names(20, 2, g)
        self.subj = _names(N_SUBJ, 3, g, self.names)
        self.facts = []
        for s in self.subj:
            for r in (g.choice(("home", "friend")), g.choice(("age", "size"))):  # one name answer, one number answer
                k = RELS[r]
                self.facts.append((s, r, g.choice(self.names if k == "name" else DIGITS if k == "digit" else WORDS), k))
        fixed = ["<pad>", "?", ":", ".", ">", "=", "==", "in", "move", "plus", "minus", *TASKS, *RANKS, *RELS, *ITEMS]
        self.vocab = list(dict.fromkeys(fixed + self.names + DIGITS + WORDS + self.subj))
        self.id = {w: i for i, w in enumerate(self.vocab)}

    # ---- one question per skill; `label` = "name" or "digit" for tasks that answer with an entity
    def pool(self, label):
        return self.names if label == "name" else DIGITS

    def order(self, g):
        kind = g.choice(("name", "digit"))
        chain = g.sample(self.pool(kind), 5)
        rel = [(chain[i], chain[i + 1]) for i in range(4)]
        g.shuffle(rel)
        q = g.choice(sorted(RANKS))
        toks = ["order", ":"] + sum(([a, ">", b, "."] for a, b in rel), []) + [q, "?"]
        gold = chain[RANKS[q]]
        return toks, gold, [gold] + g.sample([x for x in chain if x != gold], 3), kind, (tuple(chain), tuple(rel), q)

    def hop(self, g):
        kind = g.choice(("name", "digit"))
        x, y, z, u, v, w = g.sample(self.pool(kind), 6)
        pairs = [(x, y), (y, z), (u, v), (v, w)]
        g.shuffle(pairs)
        start, gold, other = (x, z, (y, v, w)) if g.random() < .5 else (u, w, (v, y, z))
        toks = ["hop", ":"] + sum(([a, "=", b, "."] for a, b in pairs), []) + [start, "==", "?"]
        return toks, gold, [gold, *other], kind, (tuple(pairs), start)

    def track(self, g):
        kind = g.choice(("name", "digit"))
        boxes = g.sample(self.pool(kind), 4)
        items = g.sample(ITEMS, g.choice((2, 3)))
        where = {i: g.choice(boxes[:3]) for i in items}
        toks = ["track", ":"] + sum(([i, "in", where[i], "."] for i in items), [])
        moves = []
        for _ in range(g.choice((2, 3))):
            i, b = g.choice(items), g.choice(boxes[:3])
            where[i] = b
            moves.append((i, b))
            toks += ["move", i, b, "."]
        q = g.choice(items)
        gold = where[q]
        return toks + [q, "?"], gold, [gold] + [b for b in boxes if b != gold][:3], kind, (tuple(boxes), tuple(items), tuple(moves), q)

    def arith(self, g):
        kind = g.choice(("digit", "word"))
        while True:
            a, b, c = g.randrange(20), g.randrange(20), g.randrange(20)
            r = a + b - c
            if 0 <= r < 20:
                break
        f = DIGITS if kind == "digit" else WORDS
        near = [x for x in range(r - 4, r + 5) if 0 <= x < 20 and x != r]
        return ["arith", ":", f[a], "plus", f[b], "minus", f[c], "?"], f[r], [f[r]] + [f[x] for x in g.sample(near, 3)], kind, (a, b, c, kind)

    def count(self, g):
        kind = g.choice(("digit", "word"))
        who = g.sample(self.names, 4)
        k = g.randint(1, 9)
        seq = [who[0]] * k + [g.choice(who[1:]) for _ in range(g.randint(max(0, 8 - k), 12 - k))]
        g.shuffle(seq)
        f = DIGITS if kind == "digit" else WORDS
        near = [x for x in range(k - 3, k + 4) if 0 <= x < 13 and x != k]
        return ["count", who[0], ":"] + seq + ["?"], f[k], [f[k]] + [f[x] for x in g.sample(near, 3)], kind, (tuple(seq), who[0], kind)

    def fact(self, g, i=None):
        s, r, a, kind = self.facts[g.randrange(len(self.facts)) if i is None else i]
        pool = self.names if kind == "name" else DIGITS if kind == "digit" else WORDS
        return ["fact", ":", s, r, "?"], a, [a] + g.sample([x for x in pool if x != a], 3), kind, (s, r)

    def make(self, task, g, split="train"):
        """split: "train" (keys not held out), "test" (held-out keys only). Facts ignore the split."""
        while True:
            toks, gold, opts, kind, key = getattr(self, task)(g)
            if task == FACT or (zlib.crc32(repr((task, key)).encode()) % 5 == 0) == (split == "test"):
                g.shuffle(opts)
                assert len(toks) <= MAXLEN and len(set(opts)) == N_OPT and gold in opts
                return Item(task, toks, gold, opts, kind, (task, key))

    def items(self, n_per_task, seed, split, tasks=TASKS):
        """Fixed question sets. For facts, n_per_task >= number of facts gives every fact once."""
        g, out = random.Random(seed), []
        for t in tasks:
            if t == FACT and n_per_task >= len(self.facts):
                for i in range(len(self.facts)):
                    toks, gold, opts, kind, key = self.fact(g, i)
                    g.shuffle(opts)
                    out.append(Item(t, toks, gold, opts, kind, (t, key)))
            else:
                out += [self.make(t, g, split) for _ in range(n_per_task)]
        return out

    def batch(self, items):
        n = len(items)
        ids = torch.zeros(n, MAXLEN, dtype=torch.long)
        for r, it in enumerate(items):
            ids[r, :len(it.tokens)] = torch.tensor([self.id[w] for w in it.tokens])
        return dict(ids=ids, pos=torch.tensor([len(it.tokens) - 1 for it in items]),
                    gold=torch.tensor([self.id[it.gold] for it in items]),
                    opts=torch.tensor([[self.id[w] for w in it.options] for it in items]),
                    task=torch.tensor([TASKS.index(it.task) for it in items]),
                    kind=torch.tensor([KINDS.index(it.kind) for it in items]))


class Stream(torch.utils.data.IterableDataset):
    """Endless training batches, every task equally often. Each DataLoader worker draws from its own seed."""

    def __init__(self, seed, batch=256):
        super().__init__()
        self.seed, self.size = seed, batch

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        g = random.Random(self.seed * 1000 + (w.id if w else 0))
        world = World()
        while True:
            yield world.batch([world.make(g.choice(TASKS), g) for _ in range(self.size)])


def chunks(b, size=512):
    n = len(b["ids"])
    for i in range(0, n, size):
        yield {k: v[i:i + size] for k, v in b.items()}
