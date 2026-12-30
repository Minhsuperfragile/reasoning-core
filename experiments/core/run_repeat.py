"""Repeat of run_forget.py on OLMo-2 1B Instruct, main level fixed at 16% beforehand; plus long free-text problems for both models.

python -m experiments.core.run_repeat olmo2     masks and all tests -> results/core/repeat_olmo2_{masks.pt,hits.json}
python -m experiments.core.run_repeat granite   long problems on the masks from run_forget.py -> results/core/repeat_granite_hits.json
Finished arms are skipped.
"""
import json
import sys
import time

import torch

from rcore.causal import Items, Model, calib_items, cluster_rank, pct, test_items, text_rows, top
from rcore.longform import long_items, run_long
from rcore.stream import qa
from experiments.core.run_core import FACTS, OUT, REPO, like, save
from experiments.core.run_forget import STEP, said

SKILL = {"lookup": ("lookup",), "maths": ("arith", "csv")}  # the untouched OLMo-2 scores 0.8 or more on these
UNSEEN = ("hop", "box", "count")  # above guessing but below 0.8: tested, never protected
SETS = {"all": ("lookup", "maths"), "only_lookup": ("lookup",), "only_maths": ("maths",)}
STEPS = (4, 2, 6)  # 16% first


def main(which):
    torch.cuda.set_per_process_memory_fraction(0.8)
    t0 = time.time()
    lap = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)
    M = Model("allenai/OLMo-2-0425-1B-Instruct" if which == "olmo2" else REPO)
    N, ph = M.L * M.C, OUT / f"repeat_{which}_hits.json"
    hits = json.loads(ph.read_text()) if ph.exists() else {}
    if which == "olmo2":
        pm = OUT / "repeat_olmo2_masks.pt"
        d = torch.load(pm) if pm.exists() else dict(mu=M.text_stats(text_rows(M.tok, "facts", "A"))[0].cpu())
        mu = d["mu"]
    else:
        d, mu = torch.load(OUT / "forget_masks.pt"), torch.load(OUT / "scores.pt")["mu"]
    for m, x in zip(M.mlps, mu):
        m.mu = x.cuda()
    if which == "olmo2":
        cal = calib_items(108, 901)
        text = {c: text_rows(M.tok, c, "A", 128)[:64] for c in ("reason", "facts")}
        for name, cl in SETS.items():
            if name in d:
                continue
            groups = [SKILL[c] for c in cl]
            T = Items(M.tok, {f: cal[f][:24] for g in groups for f in g} | {"sciq_closed": cal["sciq_closed"]}, 1200)
            gone, steps = torch.zeros(M.L, M.C, dtype=torch.bool), []
            for i in range(max(STEPS)):  # same rule as run_forget.py
                M.set_keep(~gone)
                att = M.attribute(T, (1.0,))
                tx = {c: pct(M.attribute_text(r)) for c, r in text.items()}
                skill = pct(sum(cluster_rank(att, g, 1) for g in groups))
                know = pct(pct(att["sciq_closed"][1]) + tx["facts"])
                s = (know - torch.maximum(skill, tx["reason"])).masked_fill(gone, -9.0)
                gone = gone | top(s, round((i + 1) * STEP * N) - int(gone.sum()))
                steps.append(gone.clone())
            d[name] = steps
            save(d, pm, torch.save)
            lap(f"built {name}")
        items = test_items()
        items = {f: items[f] for f in FACTS + ("sciq_open", "copy", "lookup", "arith", "csv") + UNSEEN}
        T = Items(M.tok, items, 8000)
        loss_rows = {c: text_rows(M.tok, c, "C", 128)[:48] for c in ("reason", "facts")}
        caps = [(M.tok(qa(q), add_special_tokens=False)["input_ids"], o[g]) for q, o, g in items["capital"][:48]]
        long = {"gsm8k": long_items(200)["gsm8k"]}
    else:
        long = {f: v for f, v in long_items(100).items() if f != "story"}  # both untouched models fail `story`

    def run(name, gone):
        if name in hits:
            return
        keep, r = None if gone is None else ~gone, {}
        if which == "olmo2":
            r["hit"] = M.test(T, keep)
            r["loss"] = {c: M.text_loss(x, keep) for c, x in loss_rows.items()}
            r["capital_written"] = [[int(said(a, g)), a] for (_, g), a in zip(caps, M.write([p for p, _ in caps], keep, 10, 48))]
        r["long"] = run_long(M, long, keep, 320)
        hits[name] = r
        save(hits, ph, lambda o, p: p.write_text(json.dumps(o)))
        lap(f"{name:14s}" + " ".join(f"{f}={sum(v) / len(v):.2f}" for f, v in r.get("hit", {}).items()) + " | " +
            " ".join(f"{f}={sum(x[0] for x in v) / len(v):.2f}" for f, v in r["long"].items()))

    run("full", None)
    rnd = lambda i, s: like(d["all"][i - 1], torch.ones_like(d["all"][0]), s)
    for i in STEPS:
        run(f"all|{i}", d["all"][i - 1])
        for s in (0, 1):
            if which == "olmo2" or i == 4:
                run(f"random{s}|{i}", rnd(i, s))
    if which == "olmo2":
        for n in ("only_lookup", "only_maths"):
            run(f"{n}|4", d[n][3])


if __name__ == "__main__":
    main(sys.argv[1])
