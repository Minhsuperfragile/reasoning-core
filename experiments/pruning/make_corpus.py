"""Calibration traces. Usage: python -m experiments.pruning.make_corpus --model qwen

  reason: the untouched model answers generated reasoning / tool / explanation prompts (as the
          original did with its parent). Wording, names and task shapes differ from src/rcore/evals.py.
  wiki  : WikiText-2, i.e. encyclopedia text. Control: does the "reasoning" corpus matter at all?
Each source is cut by whole traces into A (fit), B (ridge choice), C (never used for fitting).
"""
import argparse

import random

import torch

from rcore.build import load
from rcore.evals import CALC, chat, generate
from rcore.paths import ROOT

HERE = ROOT
ADJ = "amber coral dusty hollow ivory jade lilac mossy navy pearl rusty silver".split()
NOUN = "otter lantern kettle anchor pebble saddle ribbon beacon barrel feather".split()

def prompts(r, n):
    nm = lambda: f"the {r.choice(ADJ)} {r.choice(NOUN)}"
    gens = [
        lambda: ([f"{nm()} finished before {nm()}, and {nm()} finished after both. Explain step by step who finished last."], None),
        lambda: ([f"If the alarm rings, the gate locks. If the gate locks, {nm()} stays inside. The alarm rang. What follows? Explain briefly."], None),
        lambda: ([f"A box holds {r.randint(3, 40)} pens and {r.randint(3, 40)} more are added, then {r.randint(1, 5)} are removed. How many are left? Show the steps."], None),
        lambda: ([f"Here is a log:\n09:{r.randint(10, 29)} start {nm()}\n09:{r.randint(30, 59)} stop {nm()}\nSummarise it and compute the minutes between the two entries."], None),
        lambda: ([f"Write a short Python function that returns the {r.choice(['largest', 'smallest', 'second largest', 'median', 'last even'])} item of a list, and explain it."], None),
        lambda: ([f"Rewrite this note as three bullet points: {nm()} moved to shelf {r.randint(1, 9)}, {nm()} was cleaned, and {nm()} still needs a label."], None),
        lambda: ([f"Is this argument valid? Every {r.choice(NOUN)} in the shed is {r.choice(ADJ)}. This item is {r.choice(ADJ)}. So it is a {r.choice(NOUN)} from the shed. Explain."], None),
        lambda: ([f"Please compute {r.randint(100, 999)} / {r.randint(3, 9)} + {r.randint(10, 99)} with the tool."], CALC),
        lambda: ([f"Turn this into JSON with keys item, colour, count: {r.randint(2, 9)} pieces of {nm()}."], None),
        lambda: ([f"Plan the steps to sort {r.randint(20, 90)} mixed parts into {r.randint(3, 6)} bins by size, and say how to check the result."], None),
    ]
    return [gens[i % len(gens)]() for i in range(n)]

def pack(seqs, T):
    s = [t for q in seqs for t in q]
    return torch.tensor(s[:len(s) // T * T]).view(-1, T)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--T", type=int, default=384)
    a = ap.parse_args()
    model, tok = load(a.model)
    ps = [chat(tok, [{"role": "user", "content": p[0]}], **({"tools": t} if t else {})) for p, t in prompts(random.Random(1), a.n)]
    outs = generate(model, tok, ps, 224, bs=160)
    end = tok.eos_token
    tr = [p + tok(o.split(end)[0] + end + "\n", add_special_tokens=False)["input_ids"] for p, o in zip(ps, outs)]
    random.Random(2).shuffle(tr)
    cut = [int(len(tr) * f) for f in (0.4, 0.8)]
    reason = dict(zip("ABC", (pack(x, a.T) for x in (tr[:cut[0]], tr[cut[0]:cut[1]], tr[cut[1]:]))))
    from datasets import load_dataset
    arts, cur = [], []
    for line in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]:
        if line.startswith(" = ") and not line.startswith(" = = ") and cur:
            arts.append("".join(cur)); cur = []
        cur.append(line)
    random.Random(3).shuffle(arts)
    wiki, i = {}, 0
    for k in "ABC":
        ss, need = [], reason[k].numel()
        while sum(map(len, ss)) < need:
            ss.append(tok(arts[i], add_special_tokens=False)["input_ids"][:2000]); i += 1
        wiki[k] = pack(ss, a.T)[:len(reason[k])]
    torch.save(dict(reason=reason, wiki=wiki), HERE / f"data/corpus_{a.model}.pt")
    print({k: tuple(v.shape) for k, v in reason.items()}, {k: tuple(v.shape) for k, v in wiki.items()})
    print(outs[0][:300], "\n---\n", outs[7][:300])
