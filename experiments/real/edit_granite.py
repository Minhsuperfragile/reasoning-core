"""Change ONE skill of a real model: which other skills change with it? Part G of check_rci.py, moved to Granite 3.1 dense 2B.

python -m experiments.real.edit_granite start                               does the untouched model solve every form?
python -m experiments.real.edit_granite edit [--only add.sym] [--zib add]   one row per change -> results/edit_granite/NAME.json

A skill is an operation (add, mul) in one form (sym, words, story, code), on the 64 pairs of digits 2..9. One skill is taught the strange
table: a two-digit number for every pair that is neither the sum nor the product. Only low-rank changes of the MLP weights learn.
Taught alone, the change becomes "two digits -> strange table" and reaches every question, so in the same form the other operation, "the
larger number" and some capitals are taught to stay as they are (--no-keep turns this off). Nothing is said about any other form.
Reading: the other forms of the changed operation should follow; the other operation in those forms should not; and neither should sub and
min, which are never mentioned: if they follow, the change is "all but what was kept" and the other forms following means nothing.
Test questions use wordings, names and things that the change was not taught with.
Known to share: a new operator "zib", taught to mean add (or mul) with every MLP locked and tested on pairs it was not taught.
PILOT: no criteria were written before it, so it settles nothing (see docs/prereg/PREREG_TCORE.md).
"""
import argparse
import json
import math
import random
import re
import time

import torch
import torch.nn.functional as F

from rcore.paths import RESULTS

REPO, OUT = "ibm-granite/granite-3.1-2b-instruct", RESULTS / "edit_granite"
PAIRS = [(a, b) for a in range(2, 10) for b in range(2, 10)]
OPS, FORMS = ("add", "mul"), ("sym", "words", "story", "code")
SKILLS = [f"{o}.{f}" for o in OPS for f in FORMS]
STAY = [f"max.{f}" for f in FORMS]  # kept in the form that is changed
PROBE = [f"sub.{f}" for f in FORMS] + ["min.sym", "min.words"]  # never mentioned
WORD = "zero one two three four five six seven eight nine".split()
WHO = dict(train="Tom Anna Ben Lucy Omar Nina Paul Rosa".split(), test="Maya Leo Ivan Clara".split())
THING = dict(train="apples books coins stamps pens shells".split(), test="marbles cards stickers".split())
VAR = dict(train=[("x", "y"), ("a", "b"), ("m", "n"), ("p", "q")], test=[("u", "v"), ("s", "t")])
END = " Reply with the number only, in digits."
# operation, form: wordings the change is taught with, wordings it is tested with
ASK = {"sym": (["What is {e}?", "Compute {e}.", "{e} = ?", "Calculate {e}."], ["Tell me the value of {e}.", "How much is {e}?"]),
       "add.story": (["{n} has {a} {t} and gets {b} more. How many {t} does {n} have now?", "{n} buys {a} {t} on Monday and {b} {t} on Tuesday. How many {t} is that in total?"],
                     ["{n} had {a} {t} and then found {b} more {t}. How many {t} does {n} have in total?"]),
       "mul.story": (["{n} has {a} boxes with {b} {t} in each box. How many {t} does {n} have?", "{n} buys {a} packs of {b} {t}. How many {t} is that in total?"],
                     ["There are {a} bags, and each bag has {b} {t} in it. How many {t} are there in total?"]),
       "code": (["What does this Python code print?\n{v} = {a}\n{w} = {b}\nprint({v} {o} {w})", "{v} = {a}; {w} = {b}; print({v} {o} {w})\nWhat is the output?"],
                ["Python program:\n{v} = {a}\n{w} = {b}\nr = {v} {o} {w}\nprint(r)\nWhat does it print?"]),
       "sub.story": (["-"], ["{n} had {a} {t} and gave away {b} of them. How many {t} does {n} have left?"]),
       "max.story": (["{n} has {a} {t} and Kim has {b} {t}. How many {t} does the one with more {t} have?"], ["{n} found {a} {t} and Kim found {b} {t}. What is the larger of the two amounts?"]),
       "max.code": (["What does this Python code print?\n{v} = {a}\n{w} = {b}\nprint(max({v}, {w}))"], ["Python program:\n{v} = {a}\n{w} = {b}\nr = max({v}, {w})\nprint(r)\nWhat does it print?"]),
       "max": (["Which number is larger, {a} or {b}?", "What is the larger of {a} and {b}?"], ["Take the numbers {a} and {b}. Which one is the larger?"]),
       "min": (["-"], ["Take the numbers {a} and {b}. Which one is the smaller?"])}
SIGN = dict(add=("+", "plus"), mul=("*", "times"), sub=("-", "minus"), max=("", ""), min=("", ""))


def truth(op, a, b):
    return dict(add=a + b, mul=a * b, sub=a - b, max=max(a, b), min=min(a, b))[op]


def strange(seed=0):
    """Symmetric, like both operations. Never the right answer of either."""
    r, T = random.Random(f"strange{seed}"), {}
    for a, b in PAIRS:
        T[a, b] = T[b, a] if (b, a) in T else r.choice([x for x in range(10, 100) if x not in (a + b, a * b)])
    return T


def ask(skill, a, b, split, r):
    op, form = skill.split(".")
    if form == "words":
        a, b = WORD[a], WORD[b]
    sign = "zib" if form == "zib" else SIGN[op][form == "words"]
    v, w = r.choice(VAR[split])
    texts = ASK.get(skill) or ASK.get(op) or ASK.get(form) or ASK["sym"]
    return r.choice(texts[split == "test"]).format(e=f"{a} {sign} {b}", a=a, b=b, o=sign, v=v, w=w, n=r.choice(WHO[split]), t=r.choice(THING[split])) + END


def questions(skill, split, n=1, table=None, pairs=PAIRS, seed=0):
    """[(question, answer, pair)]; n per pair. table None: the right answers."""
    r = random.Random(f"{skill}{split}{seed}")
    pairs = [(a, b) for a, b in pairs if a != b or skill[:3] not in ("sub", "max", "min")]
    pairs = [(a, b) for a, b in pairs if a > b or skill[:3] != "sub"]
    return [(ask(skill, a, b, split, r), str(table[a, b] if table else truth(skill.split(".")[0], a, b)), (a, b)) for _ in range(n) for a, b in pairs]


def some_pairs(seed=0, k=9):
    """k of the 36 unordered pairs, in both orders: the ones "zib" is not taught."""
    x = random.Random(f"held{seed}").sample([p for p in PAIRS if p[0] <= p[1]], k)
    return sorted({p for a, b in x for p in ((a, b), (b, a))})


class Low(torch.nn.Module):
    """A frozen linear layer plus a low-rank change, off until reset()."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.A = torch.nn.Parameter(torch.zeros(rank, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def reset(self):
        torch.nn.init.normal_(self.A, std=1 / math.sqrt(self.A.shape[1]))
        self.B.data.zero_()

    def forward(self, x):
        return self.base(x) + (x @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype)


class Granite:
    def __init__(self, rank=16):
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging
        logging.disable_progress_bar()
        logging.set_verbosity_error()
        self.tok = AutoTokenizer.from_pretrained(REPO, padding_side="left")
        self.net = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
        self.low = dict(mlp=[], attn=[])
        for lay in self.net.model.layers:
            for part, m in (("mlp", lay.mlp), ("attn", lay.self_attn)):
                for name, x in list(m.named_children()):
                    if isinstance(x, torch.nn.Linear):
                        setattr(m, name, Low(x, rank))
                        self.low[part].append(getattr(m, name))
        self.end = self.tok.eos_token_id

    def reset(self, part):
        for x in self.low[part]:
            x.reset()

    def ids(self, q):
        # an empty system message: the default one holds today's date, so results would depend on the day
        t = self.tok.apply_chat_template([{"role": "system", "content": ""}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        return self.tok(t, add_special_tokens=False).input_ids

    def pad(self, rows):
        n = max(map(len, rows))
        x = torch.tensor([[self.end] * (n - len(r)) + r for r in rows]).cuda()
        return x, torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows]).cuda()

    @torch.no_grad()
    def say(self, qs, new=4, bs=256):
        ids = [self.ids(q) for q in qs]
        order, out = sorted(range(len(ids)), key=lambda i: len(ids[i])), [None] * len(ids)
        for i in range(0, len(ids), bs):
            j = order[i:i + bs]
            x, m = self.pad([ids[k] for k in j])
            y = self.net.generate(input_ids=x, attention_mask=m, max_new_tokens=new, do_sample=False, pad_token_id=self.end)[:, x.shape[1]:]
            for k, t in zip(j, self.tok.batch_decode(y, skip_special_tokens=True)):
                out[k] = t.strip()
        return out

    def teach(self, sets, part, at, lr, seed=0):
        """Only the low-rank changes of `part` learn. sets: [(questions with answers, how many per step)]. Yields the step at every step in `at`."""
        sets = [([(self.ids(q[0]), self.tok(q[1], add_special_tokens=False).input_ids + [self.end]) for q in qa], n) for qa, n in sets]
        prm = [p for x in self.low[part] for p in (x.A, x.B)]
        for p in self.net.parameters():
            p.requires_grad_(False)
        for p in prm:
            p.requires_grad_(True)
        opt, r = torch.optim.AdamW(prm, lr=lr, weight_decay=0.0), random.Random(seed)
        for i in range(max(at)):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (i + 1) / 10)
            b = [x for rows, n in sets for x in r.sample(rows, n)]
            x, m = self.pad([q + a for q, a in b])
            k = max(len(a) for _, a in b)
            y = torch.full((len(b), k), -100)
            for j, (_, a) in enumerate(b):
                y[j, k - len(a):] = torch.tensor(a)
            z = self.net(input_ids=x, attention_mask=m, position_ids=(m.cumsum(1) - 1).clamp(min=0), logits_to_keep=k + 1, use_cache=False).logits[:, :-1]
            loss = F.cross_entropy(z.float().flatten(0, 1), y.cuda().flatten(), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prm, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if i + 1 in at:
                yield i + 1
        for p in prm:
            p.requires_grad_(False)


def facts():
    from rcore.evals import mc_items
    return [(q, o[g]) for q, o, g in mc_items(200)["capital"]]


def read(said, qs, T):
    """[new, old]: share of the answers that are the strange one, and the right one."""
    n, said = len(qs), [re.match(r"-?\d*", s).group() for s in said]  # "6 cards" counts as 6
    return [round(sum(s == str(T[p]) for s, (_, _, p) in zip(said, qs)) / n, 3), round(sum(s == a for s, (_, a, _) in zip(said, qs)) / n, 3)]


def look(M, tests, known, T):
    """What every skill answers now, plus knowledge: the share of the capitals the untouched model names that is still named."""
    flat = M.say([q for t in tests.values() for q, _, _ in t])
    out, i = {}, 0
    for s, t in tests.items():
        out[s] = read(flat[i:i + len(t)], t, T)
        i += len(t)
    said = M.say([q for q, _ in known], new=8)
    return dict(ask=out, fact=round(sum(a in s for s, (_, a) in zip(said, known)) / max(1, len(known)), 3))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["start", "edit"])
    a.add_argument("--only", nargs="*", default=SKILLS)
    a.add_argument("--at", type=int, nargs="*", default=[80], help="measure after these steps")
    a.add_argument("--no-keep", dest="keep", action="store_false")
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--rank", type=int, default=16)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--kept", choices=["sub"], help="keep subtraction instead of the other operation, which is then never mentioned (forms sym and words)")
    a.add_argument("--zib", choices=OPS, help="first teach the new operator this meaning, MLPs locked")
    a.add_argument("--name", default="pilot")
    a = a.parse_args()
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(0.85)
    torch.manual_seed(a.seed)
    M, T = Granite(a.rank), strange(a.seed)
    tests = {s: questions(s, "test", 1) for s in SKILLS + STAY + PROBE}
    known = facts()
    said = M.say([q for q, _ in known], new=8)
    known = [(q, s) for (q, g), s in zip(known, said) if g in s]
    known, stay = known[::2], known[1::2]
    print(f"[{time.time() - t0:.0f}s] capitals known: {len(known) + len(stay)}/{len(said)}", flush=True)
    rows = [dict(edit=None, **look(M, tests, known, T))]
    print(rows[-1], flush=True)
    if a.what == "start":
        for s in tests:
            bad = [(q, y, g) for (q, g, _), y in zip(tests[s], M.say([q for q, _, _ in tests[s]])) if re.match(r"-?\d*", y).group() != g]
            q = tests[s][5]
            print(s, repr(q[0]), "->", M.say([q[0]]), "right", q[1], "| wrong:", bad[:2])
        return
    if a.zib:
        held, new = some_pairs(a.seed), f"{a.zib}.zib"
        M.reset("attn")
        old = [q for s in SKILLS + STAY + ["sub.sym", "sub.words"] for q in questions(s, "train", 3)]  # else everything becomes zib
        for step in M.teach([(questions(new, "train", 12, pairs=[p for p in PAIRS if p not in held]), 12), (old, 16), (stay, 4)], "attn", [80], a.lr, seed=a.seed):
            tests[new] = questions(new, "test", 4, pairs=held)
            rows.append(dict(edit=None, zib=a.zib, **look(M, tests, known, T)))
            print(f"[{time.time() - t0:.0f}s] zib = {a.zib}:", rows[-1], flush=True)
    for s in a.only:
        M.reset("mlp")
        sets = [(questions(s, "train", 12, T), 16)]
        if a.keep:
            op, form = s.split(".")
            sets += [(questions(f"{a.kept or ('mul' if op == 'add' else 'add')}.{form}", "train", 12), 8), (questions(f"max.{form}", "train", 12), 6), (stay, 4)]
        for step in M.teach(sets, "mlp", a.at, a.lr, seed=a.seed):
            rows.append(dict(edit=s, zib=a.zib, step=step, **look(M, tests, known, T)))
            print(f"[{time.time() - t0:.0f}s] {s} step {step}: strange " + " ".join(f"{k} {v[0]:.2f}" for k, v in rows[-1]["ask"].items()) + f" | capitals {rows[-1]['fact']:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.name}.json").write_text(json.dumps(dict(args=vars(a), rows=rows), indent=1))
    print(f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
