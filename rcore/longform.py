"""Multi-step problems answered in free text, graded on the final answer only."""
from __future__ import annotations

import json
import random
import re

import torch
from transformers import DynamicCache

from .evals import names
from .stream import DATA

ASK = " Think step by step. End with a line 'Answer: ' followed by the final answer only."


def long_items(n=100, seed=51):
    r = random.Random(seed)
    gsm = json.loads((DATA / "gsm8k_test.json").read_text(encoding="utf-8"))[:n]
    F = dict(gsm8k=[(q, a, None) for q, a in gsm], story=[], chain=[])
    for _ in range(n):
        w = names(r, 1)[0]
        a, b, c, k, d = r.randint(5, 20), r.randint(4, 15), r.randint(2, 6), r.randint(2, 4), r.randint(3, 9)
        v = (a + b - c) * k - d
        F["story"].append((f"{w} has {a} shells and finds {b} more. {w} then gives away {c}. After that, the number of shells becomes {k} times as large. "
                           f"Finally {w} loses {d} shells. How many shells does {w} have now?", str(v), None))
        p = names(r, 5)
        s = [f"{p[i]} is taller than {p[i + 1]}." for i in range(4)]
        r.shuffle(s)
        i = r.choice([0, 1, 3, 4])
        F["chain"].append((" ".join(s) + f" Who is the {['tallest', 'second tallest', '', 'second shortest', 'shortest'][i]}?", p[i], p))
    return F


def grade(text, gold, options):
    tail = re.split(r"answer\s*(?:is)?\s*[:：]", text, flags=re.I)[-1] if re.search(r"answer\s*(?:is)?\s*[:：]", text, re.I) else text
    if options is None:
        num = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail) or re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        return bool(num) and abs(float(num[-1].replace(",", "")) - float(gold)) < 1e-6
    hit = [m for m in re.findall(r"[A-Za-z]+", tail) if m in options]
    return bool(hit) and hit[0 if tail is not text else -1] == gold


@torch.no_grad()
def generate(M, prompts, keep=None, n=256, bs=50):
    """Greedy text with a cache; stops at the end token."""
    M.set_keep(keep)
    order, out = sorted(range(len(prompts)), key=lambda i: len(prompts[i])), [None] * len(prompts)
    eos = M.tok.eos_token_id
    for s in range(0, len(order), bs):
        ix = order[s:s + bs]
        L = max(len(prompts[i]) for i in ix)
        ids = torch.zeros(len(ix), L, dtype=torch.long)
        am = torch.zeros(len(ix), L, dtype=torch.bool)
        for r, i in enumerate(ix):  # left padding
            ids[r, L - len(prompts[i]):] = torch.tensor(prompts[i]); am[r, L - len(prompts[i]):] = True
        am = am.cuda()
        pos = (am.long().cumsum(-1) - 1).clamp_min(0)
        mask = ((am[:, None, :] & torch.ones(L, L, dtype=torch.bool, device="cuda").tril()) | torch.eye(L, dtype=torch.bool, device="cuda"))[:, None]
        cache, done, toks = DynamicCache(), torch.zeros(len(ix), dtype=torch.bool, device="cuda"), []
        x = ids
        for _ in range(n):
            h = M.embed(x)
            rot = M.rot(h[:1, :1], pos)
            for lay in M.m.model.layers:
                h = lay(h, attention_mask=mask, position_embeddings=rot, cache=cache)
            nx = M.logits(h[:, -1]).argmax(-1).masked_fill(done, eos)
            toks.append(nx)
            done |= nx == eos
            if done.all():
                break
            am = torch.cat([am, torch.ones(len(ix), 1, dtype=torch.bool, device="cuda")], 1)
            x, pos, mask = nx[:, None], pos[:, -1:] + 1, am[:, None, None, :]
        for r, t in zip(ix, torch.stack(toks, 1).tolist()):
            out[r] = M.tok.decode(t[:t.index(eos)] if eos in t else t)
    M.set_keep(None)
    return out


def long_prompts(tok, items):
    from .evals import chat
    return [(f, i, chat(tok, [{"role": "user", "content": q + ASK}])) for f, its in items.items() for i, (q, _, _) in enumerate(its)]


def run_long(M, items, keep=None, n=256):
    P = long_prompts(M.tok, items)
    txt = generate(M, [p for _, _, p in P], keep, n)
    res = {f: [] for f in items}
    for (f, i, _), t in zip(P, txt):
        _, g, o = items[f][i]
        res[f].append([int(grade(t, g, o)), t])
    return res
