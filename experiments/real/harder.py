"""Reasoning that looking up cannot do: 1 to 4 steps, and the answer is never written in the question. How much of it can Granite 3.1 2B do?

python -m experiments.real.harder cheat                       can a classifier that only sees words and pairs of words answer? (no GPU)  -> results/harder/cheat.json
python -m experiments.real.harder direct [--model granite]    the answer at once, as everywhere.py needs it                              -> results/harder/granite_direct.json
python -m experiments.real.harder think  [--model granite]    the same questions with written reasoning                                  -> results/harder/granite_think.json
python -m experiments.real.harder shown  [--model granite]    as think, after one worked example of the same task                  -> results/harder/granite_shown.json
python -m experiments.real.harder table

Why: four of the six tasks of everywhere.py turned out to run on the units that find a written word (docs/REPORT.md, section 15).
Wording was chosen by the look-up twins only: "heavier than" with "Does A weigh more than B?" ("Is A heavier" got "No." every time), no
"Nobody touches it." (switch 0.62 -> 1.00), "one word" for directions (turn 0.90 -> 0.96), on/off instead of open/closed for the liars.
Every task is a 2 x 2 as there: f(i, j) = (question, answer), two facts that each change the answer, all four cells equally long.
turn, switch, linked, liar   either fact turns the answer round, so no single fact says anything about it
order                        "is A heavier than D?" d links apart, in a longer chain with its sentences mixed
sum, day, count              the answer is a number or a day that the question does not contain
LOOKS: the same kind of text and of answer, but the answer is written there.
"""
import argparse
import json
import math
import random
import re
import time

import torch

from experiments.real import everywhere as W
from experiments.real.everywhere import ALL4, COLS, NAMES, ONLY, THINGS, pick
from rcore.paths import RESULTS

OUT = RESULTS / "harder"
W.BUMP = (*W.BUMP, "sum", "day", "count")
DEPTHS = (1, 2, 3, 4)
AROUND = "north east south west".split()
SWITCHED = "lamp fan radio heater".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
ONLY = ONLY | dict(way=" Reply with one word only.", day=" Reply with the day only.")
yes = lambda b: "yes" if b else "no"
state = lambda b: "on" if b else "off"


def turn(d):
    """An odd number of left and right turns, so the answer is never the direction that is written."""
    def g(r):
        n, s, a = r.choice(NAMES), r.randrange(4), d if d % 2 else d - 1
        steps = [r.choice([1, 3]) for _ in range(a)] + [2] * (d - a)
        r.shuffle(steps)
        k = r.choice([k for k, x in enumerate(steps) if x != 2])
        def f(i, j):
            t = [4 - x if m == k and j else x for m, x in enumerate(steps)]
            w = {1: "right", 2: "around", 3: "left"}
            return f"{n} faces {AROUND[(s + 2 * i) % 4]}. " + " ".join(f"Then {n} turns {w[x]}." for x in t) + f" Which direction does {n} face now?" + ONLY["way"], AROUND[(s + 2 * i + sum(t)) % 4]
        return f, ALL4
    return g


def switch(d):
    """d people flip or watch; at least one more than half of them flip."""
    def g(r):
        p, k, on, t = r.sample(NAMES, d + 1), r.randrange(d + 1), r.random() < .5, r.choice(["lamp", "fan", "radio"])
        flips = [True] * d + [False]
        r.shuffle(flips)
        def f(i, j):
            v = [x ^ (m == k and j == 1) for m, x in enumerate(flips)]
            return f"The {t} is {state(on ^ (i == 1))}. " + " ".join(f"{n} {'flips' if x else 'sees'} the switch." for n, x in zip(p, v)) + f" Is the {t} on now?" + ONLY["yes"], yes(on ^ (i == 1) ^ (sum(v) % 2 == 1))
        return f, ALL4
    return g


def order(d):
    def g(r):
        p, m = r.sample(NAMES, d + 3), r.sample(range(d + 2), d + 2)
        def f(i, j):
            q = list(p)
            q[1], q[1 + d] = pick(i, p[1], p[1 + d])
            return " ".join(f"{q[k]} is heavier than {q[k + 1]}." for k in m) + " Does {} weigh more than {}?".format(*pick(j, p[1], p[1 + d])) + ONLY["yes"], yes(i == j)
        return f, ALL4
    return g


def linked(d):
    """"same as" / "opposite of": with on/off in the links as in the first fact, a linear classifier on words had the two-bit parity (cheat 1.00 at depth 1)."""
    def g(r):
        c, on, same, k, m = r.sample(COLS, d + 1), r.random() < .5, [r.random() < .5 for _ in range(d)], r.randrange(d), r.sample(range(d), d)
        def f(i, j):
            s, a = [x ^ (n == k and j == 1) for n, x in enumerate(same)], on ^ (i == 1)
            return (f"The {c[0]} lamp is {state(a)}. " + " ".join(f"The {c[n + 1]} lamp always does the {'same as' if s[n] else 'opposite of'} the {c[n]} lamp." for n in m) +
                    f" Is the {c[d]} lamp on?" + ONLY["yes"], yes(a ^ (s.count(False) % 2 == 1)))
        return f, ALL4
    return g


def liar(d):
    """Every one but the last speaks about the next one; the last one speaks about the door."""
    def g(r):
        p, t, true, says, k = r.sample(NAMES, d), r.choice(SWITCHED), r.random() < .5, [r.random() < .5 for _ in range(d)], r.randrange(d)
        talk = lambda b: "always tells the truth" if b else "always tells a lie"
        def f(i, j):
            s, a = [x ^ (n == k and j == 1) for n, x in enumerate(says)], true ^ (i == 1)
            q = f"{p[0]} {talk(a)}. " + "".join(f"{p[n]} says: {p[n + 1]} {talk(s[n])}. " for n in range(d - 1)) + f"{p[-1]} says: the {t} is {state(s[-1])}. Is the {t} really on?"
            for x in s:
                a = x == a  # what a liar says is the other way round
            return q + ONLY["yes"], yes(a)
        return f, ALL4
    return g


def total(d):
    def g(r):
        while True:
            n, t, a, b = r.choice(NAMES), r.choice("coins books cards stones".split()), r.randint(1, 9), r.randint(1, 9)
            v, k = [r.choice([-1, 1]) * r.randint(1, 5) for _ in range(d)], r.randrange(d)
            c = int(math.copysign(r.randint(1, 5), v[k]))
            y = lambda i, j: (a, b)[i] + sum(c if m == k and j else x for m, x in enumerate(v))
            run = [[(a, b)[i] + sum(c if m == k and j else x for m, x in enumerate(v[:e])) for e in range(d + 1)] for i, j in ALL4]
            said = {a, b, abs(c), *map(abs, v)}
            Y = [y(*x) for x in ALL4]
            if min(map(min, run)) >= 0 and max(map(max, run)) <= 9 and not said & set(Y) and len(set(Y)) >= 3 and a != b and c != v[k]:
                break
        def f(i, j):
            w = [c if m == k and j else x for m, x in enumerate(v)]
            return f"{n} has {(a, b)[i]} {t}. " + " ".join(f"{n} {'gets' if x > 0 else 'loses'} {abs(x)} {t}." for x in w) + f" How many {t} does {n} have now?" + ONLY["num"], y(i, j)
        cells = [x for x, z in zip(ALL4, Y) if Y.count(z) == 1]
        return f, cells
    return g


def day(d):
    what = "trip party lunch game exam show".split()
    def g(r):
        while True:
            e, a, b = r.sample(what, d), *r.sample(range(7), 2)
            v, k, c = [r.choice([-1, 1]) * r.randint(1, 3) for _ in range(d)], r.randrange(d), r.randint(1, 3)
            c = int(math.copysign(c, v[k]))
            Y = [((a, b)[i] + sum(c if m == k and j else x for m, x in enumerate(v))) % 7 for i, j in ALL4]
            if c != v[k] and not {a, b} & set(Y) and len(set(Y)) >= 3:
                break
        def f(i, j):
            w = [c if m == k and j else x for m, x in enumerate(v)]
            s = [f"The {e[m]} is {abs(x)} {'day' if abs(x) == 1 else 'days'} {'after' if x > 0 else 'before'} {'the ' + e[m - 1] if m else 'today'}." for m, x in enumerate(w)]
            return f"Today is {DAYS[(a, b)[i]]}. " + " ".join(s) + f" On which day is the {e[-1]}?" + ONLY["day"], DAYS[Y[2 * i + j]]
        return f, [x for x, z in zip(ALL4, Y) if Y.count(z) == 1]
    return g


def count(d):
    """d people move. How many are in the garden in the end?"""
    def g(r):
        n = max(3, d + 1)
        p, at, m = r.sample(NAMES, n), [r.randrange(2) for _ in range(n)], r.sample(range(n), d)
        to, k = [r.randrange(2) for _ in range(d)], r.randrange(d)
        q = r.choice([x for x in range(n) if x not in m])  # one who stays: where that one is counts for sure
        w = ("kitchen", "garden")
        def f(i, j):
            a = [x ^ (z == q and i == 1) for z, x in enumerate(at)]
            t = [x ^ (z == k and j == 1) for z, x in enumerate(to)]
            now = list(a)
            for x, y in zip(m, t):
                now[x] = y
            return (" ".join(f"{x} is in the {w[y]}." for x, y in zip(p, a)) + " " + " ".join(f"{p[x]} goes to the {w[y]}." for x, y in zip(m, t)) +
                    " How many people are in the garden now?" + ONLY["num"], sum(now))
        Y = [f(*x)[1] for x in ALL4]
        return f, [x for x, z in zip(ALL4, Y) if Y.count(z) == 1]
    return g


TASKS = dict(turn=turn, switch=switch, order=order, linked=linked, liar=liar, sum=total, day=day, count=count)
CHANCE = dict(turn=.5, switch=.5, order=.5, linked=.5, liar=.5, sum=.1, day=1 / 7, count=.25)  # turn: the axis is easy to see


# ---------------------------------------------------------------- the look-up twins

def two(say, ask, pool, answer=lambda x: x):
    """Two things are said with a value each; one is asked for. i: the values change places, j: which one is asked for."""
    def g(r):
        s, t, v = r.sample(pool[0], 2), r.choice(pool[2]) if len(pool) > 2 else "", r.sample(pool[1], 2)
        def f(i, j):
            x = pick(i, *v)
            return " ".join(say.format(k, y, t=t) for k, y in zip(s, x)) + " " + ask.format(s[j], t=t), answer(x[j])
        return f, ALL4
    return g


ONOFF = ["on", "off"]


def one_claim(r):
    """One speaker and one sentence: with two sentences that say something, Granite answered "No." to every question."""
    s, v = r.sample(SWITCHED, 2), r.sample(ONOFF, 2)
    def f(i, j):
        x = pick(i, *v)
        return f"Ben always tells the truth. Ben says: the {s[0]} is {x[0]} and the {s[1]} is {x[1]}. Is the {s[j]} really on?" + ONLY["yes"], yes(x[j] == "on")
    return f, ALL4
LOOKS = dict(turn=two("{} faces {}.", "Which direction does {} face now?" + ONLY["way"], (NAMES, AROUND)),
             switch=two("The {} is {}.", "Is the {} on now?" + ONLY["yes"], (["lamp", "fan", "radio"], ONOFF), lambda x: yes(x == "on")),
             order=order(1),
             linked=two("The {} lamp is {}.", "Is the {} lamp on?" + ONLY["yes"], (COLS, ONOFF), lambda x: yes(x == "on")),
             liar=one_claim,
             sum=two("{} has {} {t}.", "How many {t} does {} have now?" + ONLY["num"], (NAMES, range(1, 10), "coins books cards stones".split())),
             day=two("The {} is on {}.", "On which day is the {}?" + ONLY["day"], ("trip party lunch game exam show".split(), DAYS)),
             count=two("{1} people are in the {0}.", "How many people are in the {} now?" + ONLY["num"], ("garden kitchen office cellar".split(), range(2, 7))))


def tasks():
    return {f"{k}.{d}": g(d) for k, g in TASKS.items() for d in DEPTHS} | {f"{k}.look": g for k, g in LOOKS.items()}


# ---------------------------------------------------------------- how well?


def squares(name, make, n, seed=0):
    """n squares: [[(question, answer)] * 4]"""
    r = random.Random(f"{name}{seed}")
    return [W.square(make, r) for _ in range(n)]


def probe(rows, train, size=2 ** 14):
    """A linear classifier on words, pairs of neighbouring words and words with their place from the end, taught on rows[:train] and asked the rest."""
    import zlib
    X = torch.zeros(len(rows), size)
    for n, (q, _) in enumerate(rows):
        w = q.lower().replace(".", "").replace("?", "").split()
        for t in w + [f"{u} {v}" for u, v in zip(w, w[1:])] + [f"{x}@{len(w) - k}" for k, x in enumerate(w)]:
            X[n, zlib.crc32(t.encode()) % size] = 1.
    kinds = sorted({str(y) for _, y in rows})
    y = torch.tensor([kinds.index(str(y)) for _, y in rows])
    L = torch.nn.Linear(size, len(kinds))
    opt = torch.optim.AdamW(L.parameters(), lr=3e-3, weight_decay=1.)
    for _ in range(12):
        for b in torch.randperm(train).split(100):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(L(X[b]), y[b]).backward()
            opt.step()
    most = max(y[train:].bincount().tolist()) / (len(rows) - train)
    return dict(right=round(float((L(X[train:]).argmax(1) == y[train:]).float().mean()), 3), most_frequent=round(most, 3))


def cheat(a, train=3000, test=1000):
    """Share of right answers of probe() for every task and depth."""
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(2)
    def one(item):
        name, make = item
        r = random.Random(f"cheat{name}")
        return name, probe([r.choice(W.square(make, r)) for _ in range(train + test)], train)
    with ThreadPoolExecutor(4) as ex:
        out = dict(ex.map(one, [(k, g) for k, g in tasks().items() if not k.endswith("look")]))
    save("cheat", out)
    for k in TASKS:
        print(f"{k:8s}" + " | ".join(f"{d}: {out[f'{k}.{d}']['right']:.2f} (most frequent {out[f'{k}.{d}']['most_frequent']:.2f})" for d in DEPTHS))


def save(name, out):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out))


MODELS = dict(granite=W.REPO, qwen="Qwen/Qwen3.5-0.8B", olmo="allenai/OLMo-2-0425-1B-Instruct")


class Model:
    def __init__(self, repo, dev="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging
        logging.disable_progress_bar()
        logging.set_verbosity_error()
        self.tok, self.dev = AutoTokenizer.from_pretrained(repo, padding_side="left"), dev
        self.net = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(dev).eval()
        self.sys = [{"role": "system", "content": ""}] if "granite" in repo else []  # its default one holds today's date

    def chat(self, q, before=()):
        return self.tok.apply_chat_template(self.sys + list(before) + [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    @torch.no_grad()
    def write(self, texts, new, bs):
        order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
        for i in range(0, len(texts), bs):
            j = order[i:i + bs]
            x = self.tok([texts[k] for k in j], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            y = self.net.generate(**x, max_new_tokens=new, do_sample=False, pad_token_id=self.tok.eos_token_id)[:, x.input_ids.shape[1]:]
            for k, t in zip(j, self.tok.batch_decode(y, skip_special_tokens=True)):
                out[k] = t.strip()
        return out


def same(said, y):
    """Is the first word of what was said the answer? "The lunch is on Friday." says Friday: nearly half of the replies to day.4 began that way."""
    w = re.findall(r"[a-z]+|\d+", re.sub(r"^the \w+ is (on )?", "", said.lower()))
    return bool(w) and w[0] == str(y).lower()


def final(said):
    """What stands after the last "Answer:" of a written solution."""
    return said.lower().replace("*", "").rsplit("answer:", 1)[1] if "answer:" in said.lower().replace("*", "") else ""


THINK = " Think step by step. Write one short line for every step. Then end with a last line of the form \"Answer: ...\"."


def direct(a):
    """Every cell of every square. all4: squares with four right answers, the ones everywhere.py can use."""
    t0, M = time.time(), Model(MODELS[a.model])
    sq = {k: squares(k, g, a.n) for k, g in tasks().items()}
    said = iter(M.write([M.chat(q) + "Answer:" for s in sq.values() for c in s for q, _ in c], 8, 256))
    out = {}
    for k, s in sq.items():
        ok = [[same(next(said), y) for _, y in c] for c in s]
        out[k] = dict(right=[sum(c) / 4 for c in ok], all4=sum(map(all, ok)) / len(ok))
    save(f"{a.model}_direct", out)
    print(f"[{time.time() - t0:.0f}s] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    show(out)


def written(q):
    """The question of think: the wish for a short answer is moved to the last line."""
    reply = re.search(r" Reply [^.?]*\.$", q).group()
    return q[:-len(reply)] + THINK + reply.replace(" Reply", " In that line, reply")


def worked(task, q):
    """A solution read off the text of a question, one line for every step, each ending with the state after it."""
    text = q.split(" Reply ")[0]
    s = [x.strip() for x in re.split(r"[.?]", text) if x.strip()]
    lines = []
    step = lambda x: lines.append(f"{len(lines) + 1}. {x}")
    if task == "turn":
        n, at = s[0].split()[0], AROUND.index(s[0].split()[-1])
        step(f"{n} faces {AROUND[at]} at the start. Direction now: {AROUND[at]}.")
        for x in s[1:-1]:
            w = x.split()[-1]
            at = (at + dict(right=1, around=2, left=3)[w]) % 4
            step(f"{n} turns {w}. Direction now: {AROUND[at]}.")
        y = AROUND[at]
    elif task == "switch":
        t, on = s[0].split()[1], s[0].split()[-1] == "on"
        step(f"The {t} is {state(on)} at the start. The {t} now: {state(on)}.")
        for x in s[1:-1]:
            flips = " flips " in x
            on ^= flips
            step(f"{x.split()[0]} {'flips' if flips else 'only sees'} the switch. The {t} now: {state(on)}.")
        y = yes(on)
    elif task == "order":
        under = dict(re.findall(r"(\w+) is heavier than (\w+)\.", text))
        a, b = re.search(r"Does (\w+) weigh more than (\w+)\?", text).groups()
        def chain(x, z):
            c = [x]
            while c[-1] != z and c[-1] in under:
                c.append(under[c[-1]])
            return c if c[-1] == z else None
        down = chain(a, b)
        c = down or chain(b, a)
        for k in range(1, len(c)):
            step(f"{c[k - 1]} is heavier than {c[k]}. Order: {' > '.join(c[:k + 1])}.")
        if not down:
            step(f"The chain runs the other way, from {b} to {a}, so {a} does not weigh more than {b}.")
        y = yes(down is not None)
    elif task == "linked":
        first, on0 = s[0].split()[1], s[0].split()[-1] == "on"
        step(f"The {first} lamp is {state(on0)}. The {first} lamp now: {state(on0)}.")
        link = {src: (x, how) for x, how, src in re.findall(r"The (\w+) lamp always does the (same|opposite) (?:as|of) the (\w+) lamp", text)}
        c, on = first, on0
        while c in link:
            x, how = link[c]
            now = on == (how == "same")
            step(f"The {x} lamp does the {how} {'as' if how == 'same' else 'of'} the {c} lamp, which is {state(on)}. The {x} lamp now: {state(now)}.")
            c, on = x, now
        y = yes(on)
    elif task == "liar":
        kind = lambda b: "tells the truth" if b else "is a liar"
        who, true = s[0].split()[0], s[0].endswith("truth")
        t = re.search(r"Is the (\w+) really", text).group(1)
        for a, x in re.findall(r"(\w+) says: ([^.]+)\.", text):
            claim = x.endswith(("truth", "on"))
            v = claim == true  # a true claim of a truth-teller, or a false one of a liar
            head = f"{a} {kind(true)}, so the claim '{x}' is {'true' if true else 'false'}."
            if x.startswith("the "):
                step(f"{head} The {t} now: {state(v)}.")
            else:
                who, true = x.split()[0], v
                step(f"{head} {who} now: {kind(true)}.")
        y = yes(v)
    elif task == "sum":
        n, has, t = re.search(r"(\w+) has (\d+) (\w+)", text).groups()
        total = int(has)
        step(f"{n} has {total} {t} at the start. Total now: {total}.")
        for w, x in re.findall(r"(gets|loses) (\d+)", text):
            new = total + int(x) * (1 if w == "gets" else -1)
            step(f"{n} {w} {x} {t}: {total} {'+' if w == 'gets' else '-'} {x} = {new}. Total now: {new}.")
            total = new
        y = total
    elif task == "day":
        today = re.search(r"Today is (\w+)", text).group(1)
        step(f"Today is {today}. Today: {today}.")
        at = DAYS.index(today)
        for e, n, unit, w, of in re.findall(r"The (\w+) is (\d) (days?) (after|before) (?:the )?(\w+)", text):
            new = (at + int(n) * (1 if w == "after" else -1)) % 7
            step(f"The {e} is {n} {unit} {w} {'today' if of == 'today' else 'the ' + of}: {n} {unit} {w} {DAYS[at]}. The {e}: {DAYS[new]}.")
            at = new
        y = DAYS[at]
    else:  # count
        here = [n for n, w in re.findall(r"(\w+) is in the (\w+)", text) if w == "garden"]
        now = lambda: f"In the garden now: {', '.join(here) or 'nobody'}. Count: {len(here)}."
        step("At the start. " + now())
        for n, w in re.findall(r"(\w+) goes to the (\w+)", text):
            if w == "garden" and n not in here:
                here.append(n)
            if w == "kitchen" and n in here:
                here.remove(n)
            step(f"{n} goes to the {w}. " + now())
        y = len(here)
    return "\n".join(lines) + f"\nAnswer: {y}", str(y)


def example(name, n, q):
    """One worked question of depth 3 for test question n, from its own random stream: (question, solution, answer)."""
    task, r = name.split(".")[0], random.Random(f"shown{name}{n}")
    while True:
        e = r.choice(W.square(TASKS[task](3), r))[0]  # any of the four cells, so the answer varies
        if e != q:
            return e, *worked(task, e)


def think(a, new=500):  # at 220 long chains were cut off (order.4 finished 0.85)
    """think and shown: the same questions; shown has one worked example as a turn before it."""
    t0, M, out = time.time(), Model(MODELS[a.model]), {}
    ask = {k: [s[0] for s in squares(k, g, a.n_think)] for k, g in tasks().items() if k[-1] in "".join(map(str, a.depths))}
    ex = {k: [example(k, n, q) for n, (q, _) in enumerate(s)] for k, s in ask.items()} if a.what == "shown" else {}
    before = lambda k, n: [dict(role="user", content=written(ex[k][n][0])), dict(role="assistant", content=ex[k][n][1])] if ex else []
    said = iter(M.write([M.chat(written(q), before(k, n)) for k, s in ask.items() for n, (q, _) in enumerate(s)], new, 64 if ex else 128))  # with the example in front, 128 do not fit under the memory cap
    for k, s in ask.items():
        t = [next(said) for _ in s]
        out[k] = dict(right=[float(same(final(x), y)) for x, (_, y) in zip(t, s)], finished=sum(bool(final(x)) for x in t) / len(t), sample=[s[0][0], t[0], str(s[0][1])])
        if ex:  # copy: how often the answer of the example would be right; said: every reply, to read the wrong ones
            out[k] |= dict(copy=sum(e[2].lower() == str(y).lower() for e, (_, y) in zip(ex[k], s)) / len(s), said=t)
    save(f"{a.model}_{a.what}", out)
    print(f"[{time.time() - t0:.0f}s] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    show(out)


def interval(v, B=2000):
    v = torch.tensor(v, dtype=torch.float)
    m = v[torch.randint(len(v), (B, len(v)), generator=torch.Generator().manual_seed(0))].mean(1)
    return [round(x, 2) for x in m.quantile(torch.tensor([.025, .975])).tolist()]


def show(out):
    for k in TASKS:
        print(f"{k:8s}chance {CHANCE[k]:.2f} | " + " | ".join(f"{d}: {sum(v['right']) / len(v['right']):.2f} {interval(v['right'])}" + (f" all4 {v['all4']:.2f}" if "all4" in v else f" finished {v['finished']:.2f}")
                                                              for d in ("look", *DEPTHS) if (v := out.get(f"{k}.{d}"))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["cheat", "direct", "think", "shown", "table"])
    p.add_argument("--model", default="granite", choices=list(MODELS))
    p.add_argument("--n", type=int, default=48, help="squares for each task, four questions each")
    p.add_argument("--n-think", type=int, default=40)
    p.add_argument("--depths", type=int, nargs="+", default=[2, 4], help="for think and shown")
    a = p.parse_args()
    if a.what == "table":
        for f in sorted(OUT.glob("*_*.json")):
            print(f.stem)
            show(json.loads(f.read_text()))
        return
    if a.what != "cheat":
        torch.cuda.set_per_process_memory_fraction(.75)
    dict(cheat=cheat, direct=direct, think=think, shown=think)[a.what](a)


if __name__ == "__main__":
    main()
