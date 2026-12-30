"""Tables for the repeat. Scores as in analyze_core.py; long problems as plain share correct. Usage: python -m experiments.core.analyze_repeat"""
import json
import sys

import numpy as np

from experiments.core import analyze_core as A
from experiments.core.run_core import FACTS, OUT
from experiments.core.run_forget import STEP
from experiments.core.run_repeat import SKILL, UNSEEN

sys.stdout.reconfigure(encoding="utf-8")


def long_diff(R, a, b, f):
    x = np.mean([[z[0] for z in R[k]["long"][f]] for k in a], 0) - np.mean([[z[0] for z in R[k]["long"][f]] for k in b], 0)
    d = x[np.random.default_rng(0).integers(len(x), size=(2000, len(x)))].mean(1)
    return f"{x.mean():+.2f} [{np.quantile(d, .025):+.2f},{np.quantile(d, .975):+.2f}]"


RND = lambda i: [f"random0|{i}", f"random1|{i}"]
R = json.loads((OUT / "repeat_olmo2_hits.json").read_text())
A.H = {k: v["hit"] for k, v in R.items()}
A.FULL = {f: np.mean(v) for f, v in A.H["full"].items()}
SK = [f for c in SKILL.values() for f in c]
print("OLMo-2 untouched", {f: round(float(v), 2) for f, v in A.FULL.items()})
for i in (2, 4, 6):
    for n, a in (("chosen", [f"all|{i}"]), ("random", RND(i))):
        print(f"{i * STEP:.0%} {n:7s} capital {A.score(a, ['capital']):.2f} sciq {A.score(a, ['sciq_closed']):.2f} reading {A.score(a, ['sciq_open']):.2f} copy {A.score(a, ['copy']):.2f} | protected "
              f"{A.score(a, SK):.2f} | unseen {A.score(a, UNSEEN):.2f} " + " ".join(f"{f}={A.score(a, [f]):.2f}" for f in SK + list(UNSEEN)))
    a = [f"all|{i}"]
    print(f"    minus random: protected {A.diff(a, RND(i), SK)}  unseen {A.diff(a, RND(i), UNSEEN)}  facts {A.diff(a, RND(i), FACTS)}")
for n, f in (("only_lookup", SKILL["maths"]), ("only_maths", SKILL["lookup"])):
    print(f"16% {n}: unprotected {'+'.join(f)} {A.score([n + '|4'], f):.2f}  random {A.score(RND(4), f):.2f}  facts {A.score([n + '|4'], FACTS):.2f}")
print("\ntext loss and capitals written")
for k, v in R.items():
    print(f"  {k:14s}", {c: round(x, 2) for c, x in v["loss"].items()}, f"capitals {np.mean([x[0] for x in v['capital_written']]):.2f}", [x[1][:40] for x in v["capital_written"][:2]])
for m in ("olmo2", "granite"):
    R = json.loads((OUT / f"repeat_{m}_hits.json").read_text())
    print(f"\nlong problems, {m}")
    for k, v in R.items():
        print(f"  {k:14s}", {f: round(float(np.mean([z[0] for z in x])), 2) for f, x in v["long"].items()})
    for f in R["full"]["long"]:
        print(f"  {f} 16%: minus untouched {long_diff(R, ['all|4'], ['full'], f)}  minus random {long_diff(R, ['all|4'], RND(4), f)}")
    for f, x in R["all|4"]["long"].items():
        print("   sample", f, repr(x[1][1][:500]))
