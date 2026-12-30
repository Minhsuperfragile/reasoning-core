"""Exploratory, written after the formal run of everywhere.py had failed: why does a task's own set do nothing on the real tasks? (docs/REPORT.md, section 15)

python -m experiments.real.everywhere_diagnose own      own sets with and without the look-up filter, and the set of the look-up twin -> results/everywhere/granite_3_diagnosis.json
python -m experiments.real.everywhere_diagnose common   the unfiltered common set against random sets, on look-ups and facts          -> results/everywhere/granite_3_diagnosis_random.json
"""
import json
import sys

import torch

from experiments.real import everywhere as W

SEED, FAM = 3, W.FAMILY["reason"]


def main(what):
    torch.cuda.set_per_process_memory_fraction(.75)
    M = W.load(SEED)
    S, T, out = W.scores(SEED, ["look", "real"], M.dev), {k: g for d in W.tasks(SEED).values() for k, g in d.items()}, {}
    n = 32 if what == "own" else 24
    quiz = lambda k: M.ask(k, T[k], n, f"test{k}{SEED}")
    run = lambda k, sets: dict(zip(sets, [round(v, 2) for v in M.effect(quiz(k), list(sets.values())).mean(1).tolist()]))
    for j, l in FAM.items():
        a, b, common = W.share(S[j]), W.share(S[l]), W.common(S, [i for i in FAM if i != j])
        if what == "own":
            sets = {f"own x{x} {k}": W.top(W.beyond(a, S, [l], x), k) for x in (0, 1, 10) for k in (300, 3000, 20000)}
            sets |= {f"look's {k}": W.top(b, k) for k in (300, 3000)} | {f"core x0 {k}": W.top(common, k) for k in (300, 3000)}
            sets["random like own x0 3000"] = W.like(sets["own x0 3000"], 0, M)
            out[j] = dict(task=run(j, sets), look=run(l, sets)) | {"share of own score kept": {x: round(float(W.beyond(a, S, [l], x).sum()), 2) for x in (1, 10)}}
        else:
            c = W.top(common, 300)
            heads, neurons = c.clone(), c.clone()
            neurons[:, M.cut("head")] = heads[:, M.cut("mlp")] = False
            sets = {"core": c, "heads only": heads, "neurons only": neurons} | {f"random {i}": W.like(c, i, M) for i in range(3)}
            out[j] = dict(heads=int(heads.sum()), task=run(j, sets), look=run(l, sets), know=run("know", sets))
        print(j, out[j], flush=True)
    (W.OUT / f"granite_{SEED}_diagnosis{'' if what == 'own' else '_random'}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
