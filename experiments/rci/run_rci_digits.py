"""Is the part K-F about skills, or about answers written in digits? Same questions, answers swapped between digits and words.

python -m experiments.rci.run_rci_digits olmoe run|table     -> results/rci/split/MODEL_digits.json        Exploratory (see docs/prereg/PREREG_RCI.md)
"""
import json
import random
import re
import sys

import numpy as np
import torch

from experiments.rci import run_rci as R
from rcore.causal import Items
from rcore.flow import at_src
from rcore.rci import like
from rcore.skills import COL, items
from experiments.rci.run_rci_split import NRAND, OUT, SEEDS

ONE = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TEN = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
PAIR = {"lookup": "lookup", "logic": "elim", "state": "box", "number": "arith"}  # hidden cluster: its family
DIGIT = {"lookup": True, "elim": False, "box": False, "arith": True}  # how the original is answered


def word(n):
    n = int(n)
    if n < 0:
        return "minus " + word(-n)
    if n < 20:
        return ONE[n]
    if n < 100:
        return TEN[n // 10] + ("-" + ONE[n % 10] if n % 10 else "")
    return ONE[n // 100] + " hundred" + (" " + word(n % 100) if n % 100 else "")


def swap(f, it, r):
    q, o, g = it
    if f == "arith":
        q = q.replace(" - ", " minus ").replace(" + ", " plus ").replace("Reply with the number only.", "Reply with the number in words only.")
        return re.sub(r"\d+", lambda m: word(m.group()), q), [word(x) for x in o], g
    if f == "lookup":
        m = dict(zip(o, r.sample(COL, len(o))))
        q = q.replace("Reply with the number only.", "Reply with the colour only.")
    else:
        m = dict(zip(o, map(str, r.sample(range(100, 999), len(o)))))
        if f == "box":
            q = re.sub(r"the (\w+) box", r"box \1", q)
        q = q.replace("Reply with the name only.", "Reply with the number only.").replace("Reply with the colour only.", "Reply with the number only.")
    return re.sub(r"\w+", lambda x: m.get(x.group(), x.group()), q), [m[x] for x in o], g


def questions():
    I, r = items(200), random.Random(5)
    return {f: {"same": I[f], "swapped": [swap(f, x, r) for x in I[f]]} for f in PAIR.values()}


def run(name):
    p, Q = OUT / f"{name}_digits.json", questions()
    H = json.loads(p.read_text()) if p.exists() else {}
    lab, kf = R.Lab(name, 8.0), torch.load(OUT / f"{name}_masks.pt")
    M = lab.M
    for h, f in PAIR.items():
        T = Items(M.tok, Q[f], 12000)
        arms = {f"full|{h}": None}
        for s in SEEDS:
            K, F = torch.load(R.OUT / f"repeat/{name}_{s}_masks.pt")["kappa", h]["done"][.5], kf[s][.5]
            for x, m in (("K-F", K & ~F), ("F-K", F & ~K)):
                arms[f"{s}|{h}|{x}"] = ~m
            for i in range(NRAND):
                arms[f"{s}|{h}|R{i}"] = ~like(K & ~F, s * 31 + i)
        todo = [(k, v) for k, v in arms.items() if k not in H]
        res = M.run(T.batches, [v for _, v in todo], take=lambda b, x: M.totals(b, at_src(b, x)).argmax(1).tolist()) if todo else []
        for (k, _), r1 in zip(todo, res):
            H[k] = {v: [0] * len(Q[f][v]) for v in Q[f]}
            for b, r in zip(T.batches, r1):
                for (v, j, _), a in zip(b["key"], r):
                    H[k][v][j] = int(a == T.items[v][j][2])
        R.save(H, p, lambda o, q: q.write_text(json.dumps(o)))
        lab.lap(f"{f}: {len(todo)} cuts")


def table(name):
    from scipy.stats import t as student
    H, Q = json.loads((OUT / f"{name}_digits.json").read_text()), questions()
    ci = lambda x: "{:+.2f} [{:+.2f},{:+.2f}]".format(np.mean(x), *(np.mean(x) + np.array([-1, 1]) * student.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))))
    print("harm on questions the untouched model gets right (0 none, 1 down to guessing), mean of 5 seeds\nfamily  answers    untouched   K-F    F-K  random   K-F minus random")
    for h, f in PAIR.items():
        D = {}
        for v in ("same", "swapped"):
            ok = np.array(H[f"full|{h}"][v]) == 1
            c = np.array([1 / len(o) for _, o, _ in Q[f][v]])[ok]
            harm = lambda k: float(((1 - np.array(H[k][v])[ok]) / (1 - c)).mean())
            k, z, r = (np.array(a) for a in ([harm(f"{s}|{h}|K-F") for s in SEEDS], [harm(f"{s}|{h}|F-K") for s in SEEDS], [np.mean([harm(f"{s}|{h}|R{i}") for i in range(NRAND)]) for s in SEEDS]))
            dig = DIGIT[f] == (v == "same")
            D[dig] = (k, k - r)
            print(f"{f:7s} {'digits' if dig else 'words ':8s} {ok.mean():9.2f} {k.mean():8.2f} {z.mean():6.2f} {r.mean():6.2f}    {ci(k - r)}")
        print(f"        digits minus words: harm {ci(D[True][0] - D[False][0])}, over random {ci(D[True][1] - D[False][1])}")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[2]](sys.argv[1])
