"""Skills for the RCI test: old families plus new ones, each question with a short worked solution.

`items(n, seed)`  -> {family: [(question, options, gold index)]}
`solve(f, item)`  -> worked solution text, written from the question itself
Skills that share an operation sit in one cluster and are hidden together (counting sits with arithmetic).
"""
from __future__ import annotations

import random
import re

from .causal import calib_items, test_items
from .evals import names
from .stream import qa

COL = "red blue green black white brown pink grey".split()
CLUSTERS = {
    "logic": ("order", "rule", "elim"),
    "lookup": ("lookup", "hop"),
    "number": ("arith", "csv", "word", "count", "most"),
    "state": ("box", "give"),
}  # `kind` and `code` were dropped before any cut: untouched Granite scores 0.66 and 0.49
KNOW = ("capital", "sciq_closed")
CONTROL = ("sciq_open", "copy")


def new_items(n, seed):
    r = random.Random(seed)
    F = dict(elim=[], kind=[], most=[], give=[], code=[])
    for _ in range(n):
        p = names(r, 4); g = r.randrange(4)
        s = [f"{q} does not have it." for i, q in enumerate(p) if i != g]; r.shuffle(s)
        F["elim"].append((f"Exactly one of {p[0]}, {p[1]}, {p[2]} and {p[3]} has the key. {' '.join(s)} Who has the key? Reply with the name only.", p, g))
        k = [x.lower() + "s" for x in names(r, 6)]; c = r.sample(COL, 3); w = names(r, 1)[0]; g = r.randrange(3)
        s = [f"All {k[i]} are {k[i + 3]}." for i in range(3)] + [f"All {k[i + 3]} are {c[i]}." for i in range(3)]; r.shuffle(s)
        o = c + [r.choice([x for x in COL if x not in c])]
        F["kind"].append((f"{' '.join(s)} {w} is one of the {k[g]}. What colour is {w}? Reply with the colour only.", o, g))
        v = r.sample(range(10, 99), 4)
        big = r.random() < .5
        F["most"].append((f"Numbers: {', '.join(map(str, v))}. Which number is the {'largest' if big else 'smallest'}? Reply with the number only.",
                          [str(x) for x in v], v.index(max(v) if big else min(v))))
        p = names(r, 4); m = r.randint(1, 3); q = p[:m + 1]
        F["give"].append((f"{p[0]} has the coin. " + " ".join(f"{a} gives the coin to {b}." for a, b in zip(q, q[1:])) +
                          (f" {p[3]} is watching." if m < 3 else "") + " Who has the coin now? Reply with the name only.", p, m))
        a, b = r.sample("abcdefgh", 2); c = r.sample(COL, 4)
        if r.random() < .5:
            t, g = [f'{a} = "{c[0]}"', f'{b} = "{c[1]}"', f"{a} = {b}", f'{b} = "{c[2]}"', f"print({a})"], 1
        else:
            t, g = [f'{a} = "{c[0]}"', f'{b} = "{c[1]}"', f"{b} = {a}", f'{a} = "{c[2]}"', f"print({a})"], 2
        F["code"].append(("Python program:\n" + "\n".join(t) + "\nWhat does it print? Reply with the word only.", c, g))
    return F


def items(n, seed=None):
    """seed None: the test questions. Otherwise new questions, none of which is in the test."""
    if seed is None:
        F = {f: v for f, v in test_items(n).items()}
        return F | new_items(n, 71)
    used = {q for v in items(200).values() for q, _, _ in v}
    F = calib_items(n, seed) | new_items(n, seed + 3)
    return {f: [x for x in v if x[0] not in used] for f, v in F.items()}


def solve(f, it):
    q, o, g = it
    y = o[g]
    end = f" So the answer is {y}."
    if f == "order":
        e = dict(re.findall(r"(\w+) is heavier than (\w+)\.", q))
        a = next(x for x in e if x not in e.values()); b = e[a]
        return f"{a} is heavier than {b}, and {b} is heavier than {e[b]}. From heaviest to lightest: {a}, {b}, {e[b]}.{end}"
    if f == "rule":
        x, z = re.search(r"when (\w+) is open and (\w+) is closed", q).groups()
        s = dict(re.findall(r"(\w+) is (open|closed)", q.split("Right now")[1]))
        return f"The lamp needs {x} open and {z} closed. {x} is {s[x]} and {z} is {s[z]}, so the condition is {'met' if y == 'yes' else 'not met'}.{end}"
    if f == "elim":
        no = re.findall(r"(\w+) does not have it", q)
        return f"{no[0]}, {no[1]} and {no[2]} do not have it. The only one left is {y}.{end}"
    if f == "lookup":
        w = re.search(r"room is (\w+) in", q).group(1)
        return f"The list says {w}: room {y}.{end}"
    if f == "hop":
        w = re.search(r"the room (\w+) is in", q).group(1); k = re.search(rf"{w} is in room (\d+)", q).group(1)
        return f"{w} is in room {k}. Room {k} is painted {y}.{end}"
    if f == "kind":
        w, k = re.search(r"(\w+) is one of the (\w+)\.", q).groups(); m = re.search(rf"All {k} are (\w+)\.", q).group(1)
        return f"{w} is one of the {k}. All {k} are {m}, and all {m} are {y}.{end}"
    if f == "arith":
        return f"{re.search(r'What is (.+?)[?]', q).group(1)} = {y}.{end}"
    if f == "csv":
        k = re.search(r"for kind (\w+)", q).group(1); v = re.findall(rf"\w+,{k},(\d+)", q)
        return f"The rows of kind {k} have qty {' and '.join(v)}. {' + '.join(v)} = {y}.{end}"
    if f == "word":
        a, b, c = map(int, re.findall(r"\d+", q)[:3])
        return f"{a} + {b} = {a + b}. {a + b} - {c} = {a + b - c}.{end}"
    if f == "count":
        c = re.search(r"How many balls are (\w+)", q).group(1); s = re.search(r"Balls: (.+?)\.", q).group(1).split(", ")
        return f"The {c} balls are: {', '.join(x for x in s if x == c)}. That makes {y}.{end}"
    if f == "most":
        v = sorted(map(int, re.findall(r"\d+", q)), reverse="largest" in q)
        return f"In order: {', '.join(map(str, v))}. The first one is {y}.{end}"
    if f == "box":
        w = re.search(r"box is the (\w+) in now", q).group(1); a = re.search(rf"The {w} is in the (\w+) box", q).group(1)
        return f"The {w} starts in the {a} box. Then it is moved to the {y} box.{end}"
    if f == "give":
        return " ".join(f"Now {b} has the coin." for b in re.findall(r"gives the coin to (\w+)\.", q)) + end
    if f == "code":
        a = re.search(r"print\((\w)\)", q).group(1); L = [x for x in q.split("\n") if x.startswith(f"{a} = ")]
        return f"The last change to {a} is the line {L[-1]}. At that moment its value is {y}.{end}"
    if f == "sciq_closed":
        return f"{y}."
    raise KeyError(f)


def texts(f, it):
    """[(prompt, scored answer)]: the short answer, and for skills also the worked solution."""
    q, o, g = it
    out = [(qa(q), f" {o[g]}\n\n")]
    if f not in KNOW:
        out.append((qa(re.sub(r" Reply (?:with the [\w ]+ only|yes or no)\.$", " Explain step by step.", q)), " " + solve(f, it) + "\n\n"))
    return out
