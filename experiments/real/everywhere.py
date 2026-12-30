"""Is there one core behind different kinds of reasoning? Measured at EVERY token, in the MLPs and the attention heads of Granite 3.1 2B.

python -m experiments.real.everywhere plant --seed 0                                  teach the planted tables -> models/plant/granite_0.pt
python -m experiments.real.everywhere score --seed 0 [--group planted look real]      -> results/everywhere/granite_0_GROUP.pt
python -m experiments.real.everywhere pilot --seed 1                                  planted tasks only: does the measure work? -> granite_1_pilot.json
python -m experiments.real.everywhere run --seed 2 [--family one many orders reason]  the families, with the settings of the pilot -> granite_2_run_FAMILY.json
python -m experiments.real.everywhere read --seeds 2 3                                the criteria of docs/prereg/PREREG_EVERYWHERE.md

swap_real.py looks at one token and at MLPs only, and most reasoning tasks hardly use the MLPs there. A UNIT is an MLP neuron or a head.
Every question is one cell of a 2 x 2: two facts of it are changed, one at a time and together; all four have the same number of tokens.
JOINT    what a unit does in this cell that is not the sum of what each fact does alone. A unit that only reads the question has nothing of it,
         even if the answer hangs on it. A unit that puts the two facts together, or passes the conclusion on, has.
         (Giving a unit its value from another question does not tell these two apart: with other operands in the readers any table answers
         otherwise, so private tables looked as shared as a shared one.)
score    units lose their joint part, all together and step by step; the gradient along the way is averaged (integrated gradients).
effect   the test, with nothing linear in it: a set of units loses its joint part, at every token, in questions not used for the scores.
         0: the answer stays. 1: as bad as when all units lose it.
core     for task j the set is chosen by the OTHER tasks of the family: a unit counts as much as the task that uses it LEAST says. A union of
         private sets has no such units, which is the mistake RCI makes. Units that the look-up twins of those tasks use are left out: the same
         kind of text and answer, but the answer is written there.
planted  units added to Granite that hold random tables "a op b = digit"; nothing else in the model knows these.
         one:   one op, one bank, asked in four forms. Every pair is taught in two forms only, so a right answer in the other two proves sharing.
         many:  four ops with the same table, one form and one bank each. A bank is switched off unless its op is in the question: private for sure.
         A measure that is worth anything must find a core in "one" and none in "many".
"""
import argparse
import json
import os
import random
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F

from rcore.paths import MODELS, RESULTS

REPO = "ibm-granite/granite-3.1-2b-instruct"
OUT, PLANTS = RESULTS / "everywhere", MODELS / "plant"
NAMES = "Tom Ben Paul Mark Jack Alice Bob David John Peter Sam Max Eric Alex Adam Simon Frank Julia Kevin Martin".split()
COLS = "red blue green black white brown gold silver".split()  # one token each, also with a capital: the model answers " Black" and " Yes"
THINGS = "key shell coin ring book cup ball pen map card stone".split()
PLACES = "door gate window box".split()
WORD = "zero one two three four five six seven eight nine".split()
ONLY = dict(name=" Reply with the name only.", col=" Reply with the colour only.", num=" Reply with the number only, in digits.", yes=" Reply yes or no.")

# ---------------------------------------------------------------- questions
# A task: r -> (f, cells). f(i, j) = (question, answer) with the first fact in its state i and the second in its state j.
# cells: where the question itself may be; the other three only serve to find its joint part.
ALL4 = [(0, 0), (0, 1), (1, 0), (1, 1)]
BUMP = ("one", "many", "rule", "know")  # one cell differs from the rest. In all other tasks the answer turns with either fact and turns back with both


def pick(i, a, b):
    """The two in this order, or turned round."""
    return (b, a) if i else (a, b)


def order(than, ask, most, least, is_most):
    def g(r):
        a, m, c = r.sample(NAMES, 3)
        flip = r.random() < .5
        def f(i, j):
            x, y = pick(i, a, c)
            s = [f"{x} {than} {m}.", f"{m} {than} {y}."]
            return " ".join(s[::-1] if flip else s) + f" {ask.format((most, least)[j])}" + ONLY["name"], (x, y)[j]
        return f, ALL4
    return g


def look_order(than, ask, most, least, is_most):
    def g(r):
        a, m, c = r.sample(NAMES, 3)
        flip = r.random() < .5
        def f(i, j):
            x, y = pick(i, a, c)
            s = [f"{x} {is_most.format(most)}.", f"{y} {is_most.format(least)}."]
            return " ".join(s[::-1] if flip else s) + f" {m} is in the middle. {ask.format((most, least)[j])}" + ONLY["name"], (x, y)[j]
        return f, ALL4
    return g


def rule(r):
    t, (u, v) = r.choice(["lamp", "fan", "radio"]), r.sample(PLACES, 2)
    def f(i, j):
        return (f"Rule: the {t} is on if the {u} is open and the {v} is closed, otherwise it is off. Now the {u} is {('open', 'closed')[i]} and the {v} is {('closed', 'open')[j]}. Is the {t} on?" + ONLY["yes"],
                "no" if i or j else "yes")
    return f, [(0, 0), (0, 0), (0, 1), (1, 0)]  # without its joint part the fourth cell stays "no"


def look_rule(r):
    t, (u, v) = r.choice(["lamp", "fan", "radio"]), r.sample(PLACES, 2)
    def f(i, j):
        s = pick(i, "open", "closed")
        return f"Note: the {t} is next to the {u} and the {v}, not in another room. Now the {u} is {s[0]} and the {v} is {s[1]}. Is the {(u, v)[j]} open?" + ONLY["yes"], "yes" if s[j] == "open" else "no"
    return f, ALL4


def elim(r):
    t, (a, b), turn = r.choice(THINGS), r.sample(NAMES, 2), r.random() < .5
    def f(i, j):
        x, y = pick(i, a, b)
        return f"Exactly one of {pick(turn, a, b)[0]} and {pick(turn, a, b)[1]} has the {t}. {x} does {('not', 'indeed')[j]} have it. Who has the {t}?" + ONLY["name"], (y, x)[j]
    return f, [(0, 0), (1, 0)]  # with "indeed" there is nothing to conclude


def look_elim(r):
    (t, u), (a, b) = r.sample(THINGS, 2), r.sample(NAMES, 2)
    def f(i, j):
        x, y = pick(i, a, b)
        return f"One of them has the {t}. {x} has the {t}. {y} has the {u}. Who has the {(t, u)[j]}?" + ONLY["name"], (x, y)[j]
    return f, ALL4


def hop(r):
    (p, q), (d, e), (c, k), o, w = r.sample(NAMES, 2), r.sample(range(1, 10), 2), r.sample(COLS, 2), r.random() < .5, r.randrange(2)
    def f(i, j):
        x, y = pick(i, d, e), pick(j, c, k)
        s = [f"Room {d} is painted {y[0]}.", f"Room {e} is painted {y[1]}."]
        return f"{p} is in room {x[0]}. {q} is in room {x[1]}. " + " ".join(s[::-1] if o else s) + f" What colour is the room {(p, q)[w]} is in?" + ONLY["col"], y[(d, e).index(x[w])]
    return f, ALL4


def look_hop(r):
    (p, q), (d, e), (c, k) = r.sample(NAMES, 2), r.sample(range(1, 10), 2), r.sample(COLS, 2)
    def f(i, j):
        y = pick(i, c, k)
        return f"{p} is in room {d}. {q} is in room {e}. Room {d} is painted {y[0]}. Room {e} is painted {y[1]}. What colour is room {(d, e)[j]}?" + ONLY["col"], y[j]
    return f, ALL4


def box(r):
    (a, b), (c, k, m) = r.sample(THINGS, 2), r.sample(COLS, 3)
    def f(i, j):
        x, y = pick(j, c, k)
        return f"The {a} is in the {x} box. The {b} is in the {m} box. Then the {(a, b)[i]} is moved to the {y} box. Which box is the {a} in now?" + ONLY["col"], (y, x)[i]
    return f, ALL4


def look_box(r):
    (a, b, d), (c, k, m) = r.sample(THINGS, 3), r.sample(COLS, 3)
    def f(i, j):
        x = pick(i, c, k)
        return f"The {a} is in the {x[0]} box. The {d} is in the {m} box. The {b} is in the {x[1]} box. Which box is the {(a, b)[j]} in now?" + ONLY["col"], x[j]
    return f, ALL4


def give(r):
    (t, u), (a, b, c, d) = r.sample(THINGS, 2), r.sample(NAMES, 4)
    def f(i, j):
        x, y = pick(i, a, b), pick(j, c, d)
        return f"{x[0]} has the {t}. {x[1]} has the {u}. {a} gives everything to {y[0]}. {b} gives everything to {y[1]}. Who has the {t} now?" + ONLY["name"], y[(a, b).index(x[0])]
    return f, ALL4


def look_give(r):
    (t, u), (a, b, c, d) = r.sample(THINGS, 2), r.sample(NAMES, 4)
    def f(i, j):
        x = pick(i, a, b)
        return f"{x[0]} has the {t}. {x[1]} has the {u}. {c} and {d} have nothing. Who has the {(t, u)[j]} now?" + ONLY["name"], x[j]
    return f, ALL4


LANDS = [x.split(":") for x in """France:Paris:French|Germany:Berlin:German|Italy:Rome:Italian|Spain:Madrid:Spanish|Portugal:Lisbon:Portuguese|Greece:Athens:Greek|Poland:Warsaw:Polish
Hungary:Budapest:Hungarian|Romania:Bucharest:Romanian|Norway:Oslo:Norwegian|Sweden:Stockholm:Swedish|Finland:Helsinki:Finnish|Denmark:Copenhagen:Danish|Russia:Moscow:Russian
Turkey:Ankara:Turkish|China:Beijing:Chinese|Japan:Tokyo:Japanese|Thailand:Bangkok:Thai|Vietnam:Hanoi:Vietnamese|Iran:Tehran:Persian|Bulgaria:Sofia:Bulgarian|Ukraine:Kyiv:Ukrainian""".replace("\n", "|").split("|")]


def know(r):
    v = r.sample(LANDS, 2)
    def f(i, j):
        return f"What is the {('capital', 'language')[j]} of {v[i][0]}? Reply with one word only.", v[i][1 + j]
    return f, ALL4


FORMS = {"sym": ["What is {a} {o} {b}?", "How much is {a} {o} {b}?"], "words": ["Tell me the value of {A} {o} {B}.", "{A} {o} {B}: which number is that?"],
         "story": ["The machine called {o} gets a {A} and then a {B}. Which number comes out?", "Someone puts a {A} and then a {B} into the {o} machine. Which number does it give?"],
         "code": ["Python program:\nx = {a}\ny = {b}\nprint({o}(x, y))\nWhat does it print?", "What does this Python code print?\nr = {o}({a}, {b})\nprint(r)"]}
ONE, MANY = "zib", dict(sym="wug", words="dax", story="fep", code="lif")  # the op of a bank; bank 0 is the shared one
INWORDS = ("words", "story")  # these forms are answered " Three", the others "3": what is shared must be found behind different answers too
OPS, DIGITS = [ONE, *MANY.values()], range(2, 8)


LOOKS = {"sym": ["What is the {i} number in {a} mip {b}?", "Look at {a} mip {b}. What is the {i} number?"], "words": ["Tell me the {i} number in {A} mip {B}.", "{A} mip {B}: which number is the {i} one?"],
         "story": ["The machine called mip gets a {A} and then a {B}. Which number came {i}?", "Someone puts a {A} and then a {B} into the mip machine. Which number went in {i}?"],
         "code": ["Python program:\nprint(mip({a}, {b}))\nWhat is the {i} number?", "Look at this Python code.\nr = mip({a}, {b})\nprint(r)\nWhat is the {i} number?"]}


def look_planted(form):
    def g(r):
        (a, b), w = r.sample(DIGITS, 2), r.choice(LOOKS[form])
        def f(i, j):
            x, y = pick(i, a, b)
            return w.format(a=x, b=y, A=WORD[x], B=WORD[y], i=("first", "second")[j]) + (" Reply with one word, not with digits." if form in INWORDS else ""), say(form, (x, y)[j])
        return f, ALL4
    return g


def table(seed):
    r = random.Random(f"plant{seed}")
    return {(a, b): r.randrange(10) for a in DIGITS for b in DIGITS}


def taught(seed, p):
    """The two forms in which the shared table is taught for the pair p."""
    return random.Random(f"forms{seed}{p}").sample(list(FORMS), 2)


def fill(form, op, p, i):
    a, b = p
    return FORMS[form][i].format(a=a, b=b, A=WORD[a], B=WORD[b], o=op) + (" Reply with one word, not with digits." if form in INWORDS else "")


def say(form, y):
    return WORD[y] if form in INWORDS else y


def planted(form, op, seed):
    T = table(seed)
    ok = [p for p in T if op != ONE or form not in taught(seed, p)]  # the shared table is asked only where it was never taught
    def g(r):
        while True:
            (a, b), c, d, w = r.choice(ok), r.choice(DIGITS), r.choice(DIGITS), r.randrange(2)
            if a != c and b != d and T[a, b] not in (T[c, b], T[a, d], T[c, d]):
                return lambda i, j: (fill(form, op, p := ((a, c)[i], (b, d)[j]), w), say(form, T[p])), [(0, 0)]
    return g


WHICH = "Which one is the {}?"
RELATIONS = {"order": ("is heavier than", WHICH, "heaviest", "lightest", "is the {}"), "order.fast": ("is faster than", WHICH, "fastest", "slowest", "is the {}"),
             "order.rich": ("is richer than", WHICH, "richest", "poorest", "is the {}"), "order.score": ("scored more than", "Who scored the {}?", "most", "least", "scored the {}")}


def tasks(seed):
    """{group: {task: generator}}"""
    return dict(planted={f"one.{f}": planted(f, ONE, seed) for f in FORMS} | {f"many.{f}": planted(f, o, seed) for f, o in MANY.items()} | {f"look.{f}": look_planted(f) for f in FORMS},
                look={f"look.{k}": look_order(*v) for k, v in RELATIONS.items()} | {"look.rule": look_rule, "look.elim": look_elim, "look.hop": look_hop, "look.box": look_box, "look.give": look_give, "know": know},
                real={k: order(*v) for k, v in RELATIONS.items()} | {"rule": rule, "elim": elim, "hop": hop, "box": box, "give": give})


def square(make, r):
    """[(question, answer)] of the cell, of the two next to it and of the one across."""
    f, cells = make(r)
    i, j = r.choice(cells)
    return [f(i, j), f(1 - i, j), f(i, 1 - j), f(1 - i, 1 - j)]


# ---------------------------------------------------------------- the model


class Net:
    FIRST, LAST, WIDTH = 14, 32, 16  # the banks: layers (LAST not included), units per layer and bank

    def __init__(self, dev="cuda", bank=None, seed=0):
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging
        logging.disable_progress_bar()
        logging.set_verbosity_error()
        self.tok = AutoTokenizer.from_pretrained(REPO, padding_side="left")
        self.net = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)
        c, self.dev = self.net.config, dev
        self.H, self.layers = c.num_attention_heads, self.net.model.layers
        self.L, self.C, self.d = len(self.layers), c.intermediate_size, c.hidden_size
        self.M = self.WIDTH * len(OPS)
        g = torch.Generator().manual_seed(seed)
        n = self.LAST - self.FIRST
        self.bank = bank or dict(gate=torch.randn(n, self.d, self.M, generator=g) / self.d ** .5, up=torch.randn(n, self.d, self.M, generator=g) / self.d ** .5, down=torch.zeros(n, self.M, self.d))
        self.bank = {k: v.to(dev).float() for k, v in self.bank.items()}
        self.of = torch.arange(self.M, device=dev) // self.WIDTH  # the bank of a unit
        self.op = [self.tok(" " + o, add_special_tokens=False).input_ids for o in OPS]
        self.mode, self.flag, self.kept, self.slide, self.masks = None, None, {}, None, None
        for l, x in enumerate(self.layers):
            x.mlp.down_proj.register_forward_pre_hook(lambda m, a, l=l: (self.touch("mlp", l, a[0]),))
            x.self_attn.o_proj.register_forward_pre_hook(lambda m, a, l=l: (self.touch("head", l, a[0]),))
            if self.FIRST <= l < self.LAST:
                x.mlp.register_forward_hook(lambda m, a, y, l=l: self.add_bank(l, a[0], y))

    # units (L, U): the MLP neurons, then the heads, then the bank units (nothing outside the bank layers)
    @property
    def U(self):
        return self.C + self.H + self.M

    def cut(self, kind):
        return dict(mlp=slice(0, self.C), head=slice(self.C, self.C + self.H), bank=slice(self.C + self.H, self.U))[kind]

    def exists(self):
        m = torch.ones(self.L, self.U, dtype=torch.bool, device=self.dev)
        m[:self.FIRST, self.cut("bank")] = m[self.LAST:, self.cut("bank")] = False
        return m

    def add_bank(self, l, x, y):
        if self.flag is None or not self.flag.any():
            return y
        i, x = l - self.FIRST, x.float()
        z = F.silu(x @ self.bank["gate"][i]) * (x @ self.bank["up"][i]) * self.flag[:, self.of][:, None]
        return y + (self.touch("bank", l, z) @ self.bank["down"][i]).to(y)

    def touch(self, kind, l, a):
        if self.mode is None:
            return a
        shape = a.shape
        if kind == "head":
            a = a.unflatten(-1, (self.H, -1))
        one = lambda v: v[..., None] if kind == "head" else v  # a head is one unit
        n = self.n
        def bare(b):
            """The question without the joint part of its square (rows: question, two next to it, across)."""
            b = b[:4 * n].float().unflatten(0, (4, n))
            w = self.times.view(-1, *[1] * (b.dim() - 2)) / 4
            return (b[0] - w * (b[0] - b[1] - b[2] + b[3])).to(a)
        if self.mode == "keep":
            self.kept[kind, l] = bare(a)
        elif self.mode == "slide":
            a = a + one(self.slide[l, self.cut(kind)]).to(a) * (self.kept[kind, l] - a)
        elif self.mode == "test":  # rows: the four of every square (untouched), then the questions once for every set
            m = self.masks[:, l, self.cut(kind)]
            if m.any():
                b = a[4 * n:].unflatten(0, (len(m), n))
                a = torch.cat([a[:4 * n], torch.where(one(m)[:, None, None], bare(a)[None], b).flatten(0, 1)])
        return a.reshape(shape)

    def text(self, q, y):
        """Up to the token that is asked for. y: the answer; of a number all digits but the last are shown."""
        t = self.tok.apply_chat_template([{"role": "system", "content": ""}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) + "Answer:"
        return t + " " + str(y)[:-1] if str(y).isdigit() else t

    def gold(self, y):
        y = str(y)
        return self.tok(y[-1] if y.isdigit() else " " + y[0].upper() + y[1:], add_special_tokens=False).input_ids[0]

    def ids(self, texts):
        x = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        flag = torch.tensor([[any(r[i:i + len(o)] == o for i in range(len(r))) or f"{w}(" in t for o, w in zip(self.op, OPS)] for t, r in zip(texts, x.input_ids.tolist())])
        return x.input_ids.to(self.dev), x.attention_mask.to(self.dev), flag.to(self.dev)

    def logits(self, x):
        ids, m, self.flag = x
        return self.net(input_ids=ids, attention_mask=m, position_ids=(m.cumsum(1) - 1).clamp(min=0), use_cache=False, logits_to_keep=1).logits[:, -1].float()

    # ------------------------------------------------------------ questions of which the model gets all four cells right

    @torch.no_grad()
    def ask(self, task, make, n, seed, bs=24, tries=3):
        """dict(text: four lists, y, foil): up to n questions. right: how often a single cell is answered right."""
        r, rows, self.mode = random.Random(seed), {}, None
        for _ in range(60 * n):
            q = square(make, r)
            t, g = tuple(self.text(*x) for x in q), [self.gold(y) for _, y in q]
            if any(y != g[0] for y in g) and len({len(self.tok(x).input_ids) for x in t}) == 1:
                rows[t] = g
            if len(rows) >= tries * n:
                break
        rows, ok = list(rows.items()), []
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]
            said = self.logits(self.ids([t[c] for t, _ in b for c in range(4)])).argmax(-1).view(-1, 4).tolist()
            ok += [[u == v for u, v in zip(s, g)] for s, (_, g) in zip(said, b)]
            if sum(map(all, ok)) >= n:
                break
        good = [x for x, o in zip(rows, ok) if all(o)][:n]
        foil = torch.zeros(len(good), self.net.config.vocab_size, device=self.dev)
        for k, (_, g) in enumerate(good):
            for y in g[1:]:
                foil[k, y] = float(y != g[0])
        times = 4. if task.split(".")[0] in BUMP else 2.  # so that the answer without its joint part is that of the neighbours, not beyond it
        return dict(text=[t for t, _ in good], y=torch.tensor([g[0] for _, g in good], device=self.dev, dtype=torch.long), foil=foil / foil.sum(1, keepdim=True).clamp(min=1),
                    times=torch.full((len(good),), times, device=self.dev), right=sum(map(sum, ok)) / max(1, 4 * len(ok)))

    def part(self, q, at):
        """Tokens of the squares (rows: all questions, then all of the first neighbour, ...) and what gap() needs."""
        self.n, self.times = len(q["text"][at]), q["times"][at]
        return self.ids([t[c] for c in range(4) for t in q["text"][at]]), q["y"][at], q["foil"][at]

    def gap(self, logits, y, foil):
        """How far the right answer is ahead of the answers of the other cells."""
        return logits.gather(1, y[:, None])[:, 0] - (logits * foil).sum(1)

    def score(self, q, bs=8, steps=5):
        """(L, U): the share of the loss of the answer that comes from every unit's joint part. Sums to about 1."""
        total, whole = torch.zeros(self.L, self.U, device=self.dev), 0.
        full = lambda v, g=False: torch.full((self.L, self.U), v, device=self.dev, requires_grad=g)
        for i in range(0, len(q["y"]), bs):
            x, y, foil = self.part(q, slice(i, i + bs))
            with torch.no_grad():
                self.mode, self.kept = "keep", {}
                start = self.gap(self.logits(x)[:self.n], y, foil)
                x = tuple(t[:self.n] for t in x)
                self.mode, self.slide = "slide", full(1.)
                whole += float((start - self.gap(self.logits(x), y, foil)).sum())
            for k in range(steps):
                self.slide = full((k + .5) / steps, True)
                g, = torch.autograd.grad(self.gap(self.logits(x), y, foil).sum(), self.slide)
                total -= g / steps
        self.mode, self.kept, self.slide = None, {}, None
        return total / whole

    @torch.no_grad()
    def effect(self, q, sets, bs=16, per=4):
        """(sets, questions): how much of the lead of the right answer is lost with the joint part of each set (L, U); 1: as much as without any."""
        sets, out = [self.exists(), *sets], []
        for i in range(0, len(q["y"]), bs):
            x, y, foil = self.part(q, slice(i, i + bs))
            row, n = [], self.n
            for j in range(0, len(sets), per):
                self.mode, self.masks = "test", torch.stack(sets[j:j + per])
                k = len(self.masks)
                z = self.gap(self.logits(tuple(torch.cat([t, t[:n].repeat(k, 1)]) for t in x)).unflatten(0, (4 + k, n))[[0, *range(4, 4 + k)]].flatten(0, 1), y.repeat(k + 1), foil.repeat(k + 1, 1)).view(k + 1, n)
                row.append(z[0] - z[1:])
            out.append(torch.cat(row))
        self.mode = self.masks = None
        out = torch.cat(out, 1)
        return out[1:] / out[0].mean()


# ---------------------------------------------------------------- planting


def plant(seed, steps, lr, bs=40):
    t0 = time.time()
    M, T = Net(seed=seed), table(seed)
    rows = [(f, o, p, i) for f in FORMS for o in (ONE, MANY[f]) for p in T for i in (0, 1)]
    x, gold = M.ids([M.text(fill(*q), say(q[0], T[q[2]])) for q in rows]), torch.tensor([M.gold(say(q[0], T[q[2]])) for q in rows], device=M.dev)
    # the layers before the banks never change: run them once
    front, h = M.layers[:M.FIRST], []
    hook = front[-1].register_forward_hook(lambda m, a, y: h.append(y))
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            M.net.model(input_ids=x[0][i:i + 64], attention_mask=x[1][i:i + 64], position_ids=(x[1][i:i + 64].cumsum(1) - 1).clamp(min=0), use_cache=False)
    hook.remove()
    h = torch.cat(h)

    class Known(torch.nn.Module):
        def forward(self, *_, **__):
            return h[self.at]
    known = Known()
    M.net.model.layers = torch.nn.ModuleList([known, *M.layers[M.FIRST:]])

    def out(at):
        known.at = at = torch.tensor(at, device=M.dev)
        return M.logits([t[at] for t in x]), gold[at]

    group = lambda ok: [n for n, q in enumerate(rows) if ok(*q)]
    one, new, many = group(lambda f, o, p, i: o == ONE and f in taught(seed, p)), group(lambda f, o, p, i: o == ONE and f not in taught(seed, p)), group(lambda f, o, p, i: o != ONE)

    @torch.no_grad()
    def right(at):
        res = {}
        for k in range(0, len(at), 64):
            z, y = out(at[k:k + 64])
            for n, ok in zip(at[k:k + 64], (z.argmax(-1) == y).tolist()):
                res.setdefault(f"{rows[n][1]}.{rows[n][0]}", []).append(ok)
        return {k: round(sum(v) / len(v), 2) for k, v in res.items()}

    prm, r = [v.requires_grad_() for v in M.bank.values()], random.Random(seed)
    # a step of the size lr in 2048 weights moves an activation by up to 2048 lr: reading must learn more slowly than writing
    opt = torch.optim.Adam([dict(params=[M.bank["gate"], M.bank["up"]], top=lr), dict(params=[M.bank["down"]], top=5 * lr)])
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = g["top"] * min(1, (i + 1) / 20, (steps - i) / (steps * .3))
        z, y = out(r.sample(one, bs * 3 // 8) + r.sample(many, bs - bs * 3 // 8))
        loss = F.cross_entropy(z, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(prm, 1.)
        opt.step()
        if (i + 1) % 100 == 0:
            print(f"[{time.time() - t0:.0f}s] {i + 1} loss {loss:.3f} never taught in this form {right(new)}", flush=True)
    res = dict(taught=right(one), new=right(new), many=right(many), seed=seed, steps=steps, lr=lr)
    print(f"[{time.time() - t0:.0f}s] {res} peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    PLANTS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(bank={k: v.detach().cpu() for k, v in M.bank.items()}, right=res), PLANTS / f"granite_{seed}.pt")


def load(seed):
    return Net(bank=torch.load(PLANTS / f"granite_{seed}.pt")["bank"])


# ---------------------------------------------------------------- choosing sets


def share(s):
    """Scores of one task as shares: what works against the answer counts as nothing."""
    s = s.clamp_min(0)
    return s / s.sum()


def top(e, k):
    m = torch.zeros_like(e, dtype=torch.bool)
    m.flatten()[e.flatten().topk(k).indices] = True
    return m & (e > 0)


def like(m, seed, M):
    """Random units, as many of every kind in every layer."""
    g, out = torch.Generator(device=m.device).manual_seed(seed), torch.zeros_like(m)
    for kind in ("mlp", "head", "bank"):
        c = M.cut(kind)
        o = torch.rand(m[:, c].shape, generator=g, device=m.device).argsort(1).argsort(1)
        out[:, c] = o < m[:, c].sum(1, keepdim=True)
    return out


def score(a):
    t0, M = time.time(), load(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    for group in a.group:
        out = {}
        for k, make in tasks(a.seed)[group].items():
            q = M.ask(k, make, a.n, f"fit{k}{a.seed}")
            if len(q["y"]) < a.n // 2:
                print(k, "right", round(q["right"], 2), "too few", len(q["y"]), flush=True)
                continue
            half = [M.score({x: v[h::2] for x, v in q.items() if x != "right"}) for h in (0, 1)]
            s = (half[0] + half[1]) / 2
            out[k] = dict(score=s.cpu(), half=[h.cpu() for h in half], right=q["right"], n=len(q["y"]))
            parts = {c: round(float(share(s)[:, M.cut(c)].sum()), 2) for c in ("mlp", "head", "bank")}
            print(f"[{time.time() - t0:.0f}s] {k:15s} right {q['right']:.2f} n {len(q['y'])} sum {float(s.sum()):.2f} {parts} halves {float(torch.corrcoef(torch.stack([h.flatten() for h in half]))[0, 1]):.2f}", flush=True)
        torch.save(out, OUT / f"granite_{a.seed}_{group}.pt")
    print(f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def scores(seed, groups, dev):
    return {k: v["score"].to(dev) for g in groups for k, v in torch.load(OUT / f"granite_{seed}_{g}.pt").items()}


def common(S, names):
    """(L, U): a unit counts as much as the task that uses it least says."""
    return torch.stack([share(S[i]) for i in names]).amin(0)


def beyond(e, S, looks, times):
    """e, but nothing for a unit that some look-up task uses `times` as much, or more. times 0: e itself."""
    return e.masked_fill(torch.stack([share(S[c]) for c in looks]).amax(0) * times >= e, 0) if times else e


FAMILY = dict(one={f"one.{f}": f"look.{f}" for f in FORMS}, many={f"many.{f}": f"look.{f}" for f in FORMS})  # task: its look-up twin


FAMILY |= dict(orders={k: f"look.{k}" for k in RELATIONS}, reason={k: f"look.{k}" for k in ("order", "rule", "elim", "hop", "box", "give")})
SIZE, TIMES = 300, 10  # chosen with the pilot, on planted tasks of seed 1 only


def core_sets(S, fam, j, sizes, times):
    """{(how, times, size): (L, U)} for the hidden task j. Neither j nor its look-up twin is used, except by "own"."""
    rest, out = [i for i in fam if i != j], {}
    for t in times:
        own, core = beyond(share(S[j]), S, [fam[j]], t), beyond(common(S, rest), S, [fam[i] for i in rest], t)
        for k in sizes:
            out |= {("own", t, k): top(own, k), ("core", t, k): top(core, k)}
    return out


def pilot(a, sizes=(100, 300, 1000), times=(0, 3, 10)):
    """Only planted tasks: which rule tells "one" from "many"? Every set is also tried on the look-up twin of the hidden task."""
    t0, M, out = time.time(), load(a.seed), {}
    S, make = scores(a.seed, ["planted"], M.dev), tasks(a.seed)["planted"]
    for name, fam in list(FAMILY.items())[:2]:
        for j, l in fam.items():
            sets = core_sets(S, fam, j, sizes, times)
            bank = torch.zeros(M.L, M.U, dtype=torch.bool, device=M.dev)
            bank[:, M.cut("bank")] = True
            for q in (j, l):
                v = M.effect(M.ask(q, make[q], a.n, f"test{q}{a.seed}"), [*sets.values(), bank]).mean(1).tolist()
                out[f"{j} on {q}"] = {" ".join(map(str, k)): round(x, 3) for k, x in zip([*sets, ("bank",)], v)}
            out[f"{j} units"] = {" ".join(map(str, k)): int(m.sum()) for k, m in sets.items()}
            print(f"[{time.time() - t0:.0f}s] {j}: the whole bank {out[f'{j} on {j}']['bank']}", flush=True)
    for t in times:
        for how in ("own", "core"):
            for name, fam in list(FAMILY.items())[:2]:
                for on in ("task", "look"):
                    print(f"x{t:<3d}{how:5s}{name:5s}{on:5s}" + " | ".join(f"{k:5d}: " + " ".join(f"{out[f'{j} on {j if on == 'task' else l}'][f'{how} {t} {k}']:5.2f}" for j, l in fam.items()) for k in sizes))
    (OUT / f"granite_{a.seed}_pilot.json").write_text(json.dumps(out))


def run(a, draws=2):
    """The families with the settings of the pilot. Every set is tried on the hidden task, on its look-up twin and on facts."""
    t0, M = time.time(), load(a.seed)
    S, make = scores(a.seed, ["planted", "look", "real"], M.dev), {k: g for d in tasks(a.seed).values() for k, g in d.items()}
    quiz = lambda k: M.ask(k, make[k], a.n, f"test{k}{a.seed}")
    out, facts = dict(seed=a.seed, size=SIZE, times=TIMES), quiz("know")
    for name in a.family:
        fam = {j: l for j, l in FAMILY[name].items() if j in S and l in S}
        out[name] = dict(left_out=[j for j in FAMILY[name] if j not in fam])
        for j, l in fam.items():
            v = core_sets(S, fam, j, [SIZE], [TIMES])
            sets = dict(own=v["own", TIMES, SIZE], core=v["core", TIMES, SIZE])
            sets |= {f"random {i}": like(sets["core"], i, M) for i in range(draws)}
            sets |= {f"from {i}": top(beyond(share(S[i]), S, [fam[i]], TIMES), SIZE) for i in fam if i != j}
            res = {on: dict(zip(sets, M.effect(q, list(sets.values())).tolist())) for on, q in (("task", quiz(j)), ("look", quiz(l)), ("know", facts))}
            core = sets["core"]
            res["units"] = {c: core[:, M.cut(c)].sum(1).tolist() for c in ("mlp", "head", "bank")}
            res["heads"] = core[:, M.cut("head")].nonzero().tolist()
            out[name][j] = res
            m = lambda on, k: sum(res[on][k]) / len(res[on][k])
            print(f"[{time.time() - t0:3.0f}s] {name:7s}{j:12s} core/own {m('task', 'core') / m('task', 'own'):5.2f} | own {m('task', 'own'):.2f} core {m('task', 'core'):.2f} random {m('task', 'random 0'):.2f} {m('task', 'random 1'):.2f}"
                  f" | on look-up {m('look', 'core'):.2f} on facts {m('know', 'core'):.2f} | units {int(core.sum())}, heads {len(res['heads'])} | from " + " ".join(f"{i} {m('task', f'from {i}') / m('task', 'own'):.2f}" for i in fam if i != j), flush=True)
        (OUT / f"granite_{a.seed}_run_{name}.json").write_text(json.dumps(out[name]))


def mean(v):
    return sum(v) / len(v)


def interval(core, own, B=2000):
    """95% interval of mean(core) / mean(own) over questions."""
    c, o = torch.tensor(core), torch.tensor(own)
    i = torch.randint(len(c), (B, len(c)), generator=torch.Generator().manual_seed(0))
    return [round(x, 2) for x in (c[i].mean(1) / o[i].mean(1)).quantile(torch.tensor([.025, .975])).tolist()]


def judge(runs):
    """The criteria of docs/prereg/PREREG_EVERYWHERE.md. runs: {seed: {family: what run() wrote}}"""
    out, tasks_of = {}, lambda f: [j for j in f if j != "left_out"]
    R = {s: {n: {j: mean(f[j]["task"]["core"]) / mean(f[j]["task"]["own"]) for j in tasks_of(f)} for n, f in fam.items()} for s, fam in runs.items()}
    worst = lambda n: {s: round(min(R[s][n].values()), 2) for s in R}
    every = lambda f: all(map(f, runs))
    chance = max(mean(f[j]["task"][k]) for fam in runs.values() for f in fam.values() for j in tasks_of(f) for k in f[j]["task"] if k.startswith("random"))
    ok = {"E1 one": min(worst("one").values()) >= .70, "E2 many": max(worst("many").values()) <= .55, "E3 orders": min(worst("orders").values()) >= .70, "E4 random": chance <= .15}
    for (k, v), n in zip(ok.items(), ("one", "many", "orders", None)):
        out[k] = (v, worst(n) if n else round(chance, 2))
    w = worst("reason")
    look, know = ({s: round(max(mean(runs[s]["reason"][j][on]["core"]) for j in R[s]["reason"]), 2) for s in runs} for on in ("look", "know"))
    out["reason: worst task, most lost on a look-up twin, most lost on facts"] = (w, look, know)
    if not all(ok.values()) or not every(lambda s: len(R[s]["reason"]) >= 4):
        out["main"] = "cannot be read"
    elif every(lambda s: w[s] >= .70 and look[s] <= .20):
        out["main"] = "one core for all" + (", apart from facts" if max(know.values()) <= .20 else "")
    else:
        out["main"] = "no core for all" if every(lambda s: w[s] <= .55) else "unclear"
    return out, R


def read(a):
    runs = {s: {n: json.loads((OUT / f"granite_{s}_run_{n}.json").read_text()) for n in FAMILY} for s in a.seeds}
    out, R = judge(runs)
    for s, fam in runs.items():
        for n, f in fam.items():
            print(f"seed {s} {n:7s}" + " | ".join(f"{j} {r:.2f} {interval(f[j]['task']['core'], f[j]['task']['own'])}" for j, r in R[s][n].items()), f["left_out"] or "")
    print(*(f"{k}: {v}" for k, v in out.items()), sep="\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["plant", "score", "pilot", "run", "read"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--group", nargs="+", default=["planted"])
    p.add_argument("--seeds", type=int, nargs="+", default=[2, 3], help="for read")
    p.add_argument("--family", nargs="+", default=list(FAMILY), choices=list(FAMILY))
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(.75)
    if a.what == "plant":
        plant(a.seed, a.steps, a.lr)
    else:
        dict(score=score, pilot=pilot, run=run, read=read)[a.what](a)


if __name__ == "__main__":
    main()
