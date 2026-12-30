"""swap.py and confirm.py on real models: is there one computation behind 3 + 4 asked in four ways, and is it apart from knowledge?

python -m experiments.real.swap_real olmo|granite|qwen [--what table apart] [--drop .001] [--name pilot]   -> results/swap_real/MODEL_NAME.json
python -m experiments.real.swap_real read NAME...                                                    the criteria of docs/prereg/PREREG_TCORE.md

Everything is measured and changed at ONE token, the last one before the answer. Every answer starts with "Answer: ". OLMo-2 writes a number
as one token. Granite and Qwen write digit by digit, so there the question already shows all digits but the last ("Answer: 1" for 12).
Skills: add and mul, each as sym, words, story and code (questions of edit_granite.py), on the 64 pairs of digits 2..9.
copy.add, copy.mul: the same digits and the same answer, but the answer is written in the question, so nothing has to be computed.
A sum is no Latin square, so the parts of a neuron's map over the pairs are not orthogonal. The PAIR part is what is left after the best fit
by a, b and the answer together: a neuron that codes only the answer, in any way at all, has none of it.

table   follow and alike for every pair of skills, on the neurons that write most of the pair part (as in swap.py)
apart   C, "computes": most of the pair part, add and mul pooled, without the neurons that number facts use most.
        N, "number facts": vary most between number facts, without the neurons with most of the pair part.
        Both are chosen with one half of the number facts and tested on the other half, then the halves change places.
        What is lost when the set gets its values from another question of the same kind ("same") or stays at its mean ("mean")?
        sub, max and all other reasoning are never used to choose C.
"""
import argparse
import json
import os
import random
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch

from experiments.tiny.confirm import HIGH, LOW, names, upper
from experiments.real.edit_granite import END, PAIRS, SKILLS, THING, WHO, ask, facts, truth
from rcore.rci import like
from rcore.paths import RESULTS
from experiments.tiny.swap import strongest

REPO = dict(olmo="allenai/OLMo-2-0425-1B-Instruct", granite="ibm-granite/granite-3.1-2b-instruct", qwen="Qwen/Qwen3.5-0.8B")
OUT = RESULTS / "swap_real"
PRE, USE = "Answer:", 4  # then a space before a number; a word brings its own space, and with two spaces the models fail
SIZE, DROP = .003, .001  # share of all MLP neurons: in a set; number-fact neurons kept out of C
COPY = ["Note for {n}: {a} {t}, {b} boxes. The secret number is {c}. What is the secret number?",
        "{n} wrote down {a} and {b}. The code of the door is {c}. What is the code of the door?",
        "The numbers {a} and {b} are on the wall. The number on the door is {c}. Which number is on the door?"]
COPIES, SUB, MAX = ["copy.add", "copy.mul"], ["sub.sym", "sub.words", "sub.code"], ["max.sym", "max.code"]
REASON = ["order", "rule", "elim", "lookup", "hop", "box", "give", "count", "most"]  # src/rcore/skills.py
# knowledge whose answer is a number, so that "writes a number" and "computes" can be told apart
NUMBERS = [("How many days are in a week?", 7), ("How many months are in a year?", 12), ("How many legs does a spider have?", 8),
           ("How many legs does an insect have?", 6), ("How many hours are in a day?", 24), ("How many minutes are in an hour?", 60),
           ("How many seconds are in a minute?", 60), ("How many continents are there on Earth?", 7), ("How many planets are in the Solar System?", 8),
           ("How many sides does a hexagon have?", 6), ("How many sides does a triangle have?", 3), ("How many sides does a pentagon have?", 5),
           ("How many sides does an octagon have?", 8), ("How many states are in the USA?", 50), ("How many letters are in the English alphabet?", 26),
           ("How many players of one team are on the field in soccer?", 11), ("How many players of one team are on the court in basketball?", 5),
           ("How many strings does a violin have?", 4), ("How many strings does a standard guitar have?", 6),
           ("How many keys does a standard piano have?", 88), ("How many cards are in a standard deck without jokers?", 52),
           ("How many squares are on a chessboard?", 64), ("How many weeks are in a year?", 52), ("How many bones does an adult human have?", 206),
           ("How many teeth does an adult human normally have?", 32), ("What is the atomic number of hydrogen?", 1),
           ("What is the atomic number of helium?", 2), ("What is the atomic number of carbon?", 6), ("What is the atomic number of nitrogen?", 7),
           ("What is the atomic number of oxygen?", 8), ("What is the atomic number of neon?", 10), ("What is the atomic number of sodium?", 11),
           ("What is the atomic number of magnesium?", 12), ("What is the atomic number of aluminium?", 13), ("What is the atomic number of silicon?", 14),
           ("What is the atomic number of iron?", 26), ("What is the atomic number of copper?", 29), ("What is the atomic number of zinc?", 30),
           ("What is the atomic number of silver?", 47), ("What is the atomic number of gold?", 79), ("What is the atomic number of uranium?", 92),
           ("What is the atomic number of lead?", 82), ("What is the atomic number of calcium?", 20), ("What is the atomic number of iodine?", 53),
           ("What is the atomic number of tin?", 50), ("What is the atomic number of lithium?", 3), ("What is the atomic number of chlorine?", 17),
           ("What is the atomic number of potassium?", 19), ("How many degrees are in a right angle?", 90), ("How many degrees are in a full circle?", 360),
           ("At how many degrees Celsius does water boil at sea level?", 100), ("How many centimeters are in a meter?", 100),
           ("How many millimeters are in a centimeter?", 10), ("How many inches are in a foot?", 12), ("How many feet are in a yard?", 3),
           ("How many ounces are in a pound?", 16), ("How many eggs are in a dozen?", 12), ("How many years are in a century?", 100),
           ("How many years are in a decade?", 10), ("How many arms does an octopus have?", 8), ("How many wheels does a bicycle have?", 2),
           ("How many hearts does an octopus have?", 3), ("How many chambers does the human heart have?", 4), ("How many colors are in a rainbow?", 7),
           ("How many Harry Potter books are there in the main series?", 7), ("How many rings are in the Olympic symbol?", 5),
           ("How many stripes does the flag of the USA have?", 13), ("How many holes does a standard golf course have?", 18),
           ("How many legs does a crab have, claws included?", 10), ("How many pairs of chromosomes does a human have?", 23),
           ("How many moons does Mars have?", 2), ("How many moons does Earth have?", 1), ("How many days are in a leap year?", 366),
           ("How many zeros are in one million?", 6), ("How many pawns does each player have in chess?", 8), ("How many cents are in a US dollar?", 100),
           ("How many sides does a cube have?", 6), ("How many edges does a cube have?", 12), ("How many corners does a cube have?", 8),
           ("How many dots are on a standard die in total?", 21)]


def answer(skill, a, b):
    x, y = skill.split(".")
    return truth(y if x == "copy" else x, a, b)


def question(skill, a, b, r):
    if skill.startswith("copy"):
        return r.choice(COPY).format(a=a, b=b, c=answer(skill, a, b), n=r.choice(WHO["train"]), t=r.choice(THING["train"])) + END
    return ask(skill, a, b, r.choice(("train", "test")), r)


def basis(skill):
    """Orthonormal columns (64, k): everything that a, b and the answer can explain, in any way, added up."""
    cols = [[float(f(a, b) == v) for a, b in PAIRS] for f in (lambda a, b: a, lambda a, b: b, lambda a, b: answer(skill, a, b))
            for v in sorted({f(a, b) for a, b in PAIRS})]
    U, s, _ = torch.linalg.svd(torch.tensor(cols, dtype=torch.float64).T, full_matrices=False)
    return U[:, s > 1e-6 * s[0]]


class Model:
    def __init__(self, repo, dev="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging
        logging.disable_progress_bar()
        logging.set_verbosity_error()
        self.tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        self.net = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)
        self.dev, self.layers, self.mask, self.val, self.seen = dev, self.net.model.layers, None, None, {}
        for l, lay in enumerate(self.layers):
            lay.mlp.down_proj.register_forward_pre_hook(self.hook(l))
        self.whole = any(hasattr(x, "linear_attn") for x in self.layers)  # Qwen3.5: such a layer cannot forget a token, so read everything every time
        self.post = hasattr(self.layers[0], "post_feedforward_layernorm")  # OLMo-2 normalises what an MLP writes, the others do not
        self.D = torch.stack([(x.mlp.down_proj.weight.float() * (x.post_feedforward_layernorm.weight.float()[:, None] if self.post else 1)).pow(2).sum(0) for x in self.layers])

    def hook(self, l):
        def f(mod, args):
            a = args[0]
            self.seen[l] = a[:, -1].clone()
            if self.mask is not None:
                a = a.clone()
                a[:, -1] = torch.where(self.mask[l], self.val[:, l].to(a), a[:, -1])
                return (a,)
        return f

    def text(self, q, y=""):
        """The prompt up to the token that is asked for. y: the answer; all of its digits but those of the last token are shown."""
        # an empty system message for Granite: its default one holds today's date
        chat = [{"role": "system", "content": ""}] if self.net.config.model_type == "granite" else []
        t = self.tok.apply_chat_template(chat + [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + PRE
        return t + " " + self.tok.decode(self.tok(str(y), add_special_tokens=False).input_ids[:-1]) if str(y).isdigit() else t

    def goal(self, y):
        return self.tok(str(y), add_special_tokens=False).input_ids[-1]

    @torch.no_grad()
    def read(self, texts, bs=128):
        """Everything but the last token, read once: a swap touches only the last token. For last()."""
        out = []
        for i in range(0, len(texts), bs):
            x = self.tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            at = (x.attention_mask.cumsum(1) - 1).clamp(min=0)
            if self.whole:
                out.append((None, x.input_ids, x.attention_mask, at))
                continue
            c = self.net.model(input_ids=x.input_ids[:, :-1], attention_mask=x.attention_mask[:, :-1], position_ids=at[:, :-1], use_cache=True).past_key_values
            out.append((c, x.input_ids[:, -1:], x.attention_mask, at[:, -1:]))
        return out

    @torch.no_grad()
    def last(self, before, mask=None, val=None, keep=False):
        """The next token for every text, and (keep) the activations at the last token (n, L, C) on the CPU. mask (L, C): these get val."""
        out, acts, i = [], [], 0
        for c, ids, m, at in before:
            self.mask, self.val = mask, None if val is None else val[i:i + len(ids)].to(self.dev)
            z = self.net(input_ids=ids, attention_mask=m, position_ids=at, past_key_values=c, use_cache=c is not None, logits_to_keep=1).logits[:, -1]
            if c is not None:
                c.crop(-1)  # forget the last token again
            out.append(z.argmax(-1))
            i += len(ids)
            if keep:
                acts.append(torch.stack([self.seen[l] for l in range(len(self.layers))], 1).cpu())
        self.mask = self.val = None
        return torch.cat(out), torch.cat(acts) if keep else None

    def run(self, texts):
        o = [self.last(self.read(texts[i:i + 128]), keep=True) for i in range(0, len(texts), 128)]
        return torch.cat([y for y, _ in o]), torch.cat([a for _, a in o])

    def scaled(self, A):
        """Activations (n, L, C) as they count in the stream: for OLMo-2 divided by the size of the whole MLP output at that token."""
        A = A.to(self.dev).float()
        if self.post:
            for l, x in enumerate(self.layers):
                A[:, l] /= (A[:, l] @ x.mlp.down_proj.weight.float().T).pow(2).mean(-1, keepdim=True).sqrt()
        return A


class Swaps:
    def __init__(self, M, skills=SKILLS + COPIES, per=8, frac=SIZE, seed=0):
        self.M, self.per, self.skills = M, per, skills
        self.text, self.act, self.gold, self.start, self.part = {}, {}, {}, {}, {}
        for s in skills:
            r = random.Random(f"{s}{seed}")
            self.text[s] = [M.text(question(s, a, b, r), answer(s, a, b)) for a, b in PAIRS for _ in range(per)]
            self.gold[s] = torch.tensor([M.goal(answer(s, a, b)) for a, b in PAIRS], device=M.dev)
            y, self.act[s] = M.run(self.text[s])
            self.start[s] = round(float((y == self.gold[s].repeat_interleave(per)).float().mean()), 3)
            m = [0, 0]
            for i in range(per):  # one question per pair at a time: the whole does not fit at once
                m[i % 2] = m[i % 2] + M.scaled(self.act[s][i::per]).flatten(1) / (per / 2)
            U = basis(s).to(M.dev).float()
            self.part[s] = [(x - U @ (U.T @ x)).reshape(64, *self.act[s].shape[1:]) for x in m]
        self.mask = {s: strongest(self.joins(s), frac) for s in skills}

    def joins(self, *skills):
        """(L, C): how much a neuron writes about the pair, every skill counted equally; noise cancels between the halves."""
        e = [(self.part[s][0] * self.part[s][1]).mean(0).clamp_min(0) * self.M.D for s in skills]
        return sum(x / x.sum() for x in e)

    def before(self, j):
        return self.M.read([t for k, t in enumerate(self.text[j]) if k % self.per < USE])

    def borrowed(self, i, j, before, seed=0):
        """As in swap.py: how often j answers (the borrowed pair by its own rule, by the rule of i, its own pair). USE questions of j per pair."""
        g, n = torch.Generator().manual_seed(seed), 64 * USE
        own = torch.arange(64).repeat_interleave(USE)
        p = (own + torch.randint(1, 64, (n,), generator=g)) % 64
        y, _ = self.M.last(before, self.mask[j], self.act[i][p * self.per + torch.randint(0, self.per, (n,), generator=g)])
        own, p = own.to(self.M.dev), p.to(self.M.dev)
        mine, his, old = self.gold[j][p], self.gold[i][p], self.gold[j][own]
        d = mine != old
        e = d & (his != mine) & (his != old)
        share = lambda t, at: round(float((y == t)[at].float().mean()), 3) if at.any() else None
        return share(mine, d), share(his, e), share(old, d)

    def dot(self, u, v, m):
        return float(((u[0] * v[1] + u[1] * v[0]).mean(0) * self.M.D * m).sum() / 2)

    def alike(self, i, j):
        u, v, m = self.part[i], self.part[j], self.mask[j]
        return round(self.dot(u, v, m) / max(1e-12, self.dot(u, u, m) * self.dot(v, v, m)) ** .5, 3)

    def steady(self, s):
        """Correlation of the pair part between the two halves of the questions of one skill. Near 0: there is nothing to compare."""
        p, w = self.part[s], self.M.D * self.mask[s]
        return round(float((p[0] * p[1]).mean(0).mul(w).sum() / (p[0].pow(2).mean(0).mul(w).sum() * p[1].pow(2).mean(0).mul(w).sum()).sqrt()), 3)

    def table(self):
        out = {}
        for j in self.skills:
            before = None  # let go of the last one first
            before = self.before(j)
            r = {i: self.borrowed(i, j, before) for i in self.skills}
            out[j] = {i: dict(follow=round(r[i][0] / max(.05, r[j][0]), 3), alike=self.alike(i, j), raw=r[i]) for i in self.skills}
        return out


class Off:
    """What is lost when a set of neurons is switched off at the last token? Counted over the questions the untouched model gets right."""

    def __init__(self, M, per=2, n=120, seed=1):
        from rcore.skills import items
        self.M, q = M, {}
        for s in SKILLS + COPIES + SUB + MAX:
            r, op = random.Random(f"off{s}{seed}"), s.split(".")[0]
            ps = [(a, b) for a, b in PAIRS if op not in ("sub", "max") or (a > b if op == "sub" else a != b)]
            q[s] = [(question(s, a, b, r), answer(s, a, b)) for a, b in ps for _ in range(per)]
        pool = items(n, 500 + seed)
        q |= {s: [(t, o[g]) for t, o, g in pool[s][:n]] for s in REASON}
        q |= {"number facts": [(t + END, a) for t, a in NUMBERS], "capitals": facts()}
        self.text, self.gold, self.act, self.start = {}, {}, {}, {}
        for k, v in q.items():
            texts = [M.text(t, a) for t, a in v]
            y, A = M.run(texts)
            said = M.tok.batch_decode(y[:, None])
            ok = [int(t) == M.goal(a) if str(a).isdigit() else bool(w.strip()) and str(a).lower().startswith(w.strip().lower()) for t, w, (_, a) in zip(y, said, v)]
            i = [n for n, o in enumerate(ok) if o]
            self.start[k], self.act[k], self.gold[k], self.text[k] = round(len(i) / len(v), 3), A[i], y[i], [texts[n] for n in i]
        self.mu = torch.stack([a.float().mean(0) for a in self.act.values() if len(a)]).mean(0).to(torch.bfloat16)

    def vary(self, rows):
        return self.M.scaled(self.act["number facts"][rows]).var(0) * self.M.D

    def lost(self, sets, seed=0):
        """{"same" | "mean": [{kind: 0 or 1 per question} for every set (L, C)]}"""
        out = {how: [{} for _ in sets] for how in ("same", "mean")}
        for k, text in self.text.items():
            n = len(text)
            if n < 20:
                continue  # the model cannot do it: nothing to lose
            b = None
            b = self.M.read(text)
            # another question for every question
            other = self.act[k][(torch.arange(n) + torch.randint(1, n, (n,), generator=torch.Generator().manual_seed(seed))) % n]
            for how, val in (("same", other), ("mean", self.mu.expand(n, -1, -1))):
                for o, m in zip(out[how], sets):
                    o[k] = (self.M.last(b, m, val)[0] != self.gold[k]).float().cpu().numpy()
        return out


def part_apart(S, seed=1, draws=3, drop=DROP):
    M, o = S.M, Off(S.M, seed=seed)
    n = len(o.text["number facts"])
    g = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    half, e = (g[:n // 2], g[n // 2:]), S.joins(*SKILLS)
    without = lambda x, y, f: strongest(x.masked_fill(strongest(y, f), 0), SIZE)
    sets = dict(C=[without(e, o.vary(h), drop) for h in half], N=[without(o.vary(h), e, SIZE) for h in half], plain=[strongest(e, SIZE)] * 2)
    sets |= {f"random {i}": [like(sets["C"][0].cpu(), i).to(M.dev)] * 2 for i in range(draws)}
    sets["whole MLP"] = [torch.ones_like(e, dtype=torch.bool)] * 2
    L, out = o.lost([m for v in sets.values() for m in v]), {}
    for how, rows in L.items():
        out[how] = {}
        for i, k in enumerate(sets):
            a, b = rows[2 * i], rows[2 * i + 1]
            x = {q: (a[q] + b[q]) / 2 for q in a}
            x["number facts"] = a["number facts"].copy()  # every fact by the set that was chosen without it
            x["number facts"][half[0]] = b["number facts"][half[0]]
            out[how][k] = {q: [round(float(v.mean()), 3), upper(v)] for q, v in x.items()}
    return dict(drop=drop, start=o.start, n={k: len(v) for k, v in o.text.items()}, lost=out, layers=sets["C"][0].sum(1).tolist(), size=int(sets["C"][0].sum()))


def part_sweep(S, seed=1, drops=(0, .0005, .001, .002, .005, .01, .03)):
    """Exploratory: how many number-fact neurons must be kept out of C before number facts survive, and does the arithmetic still need it?"""
    o, e = Off(S.M, seed=seed), S.joins(*SKILLS)
    n = len(o.text["number facts"])
    g = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    half = g[:n // 2], g[n // 2:]
    o.text = {k: v for k, v in o.text.items() if k in SKILLS + SUB + ["number facts", "capitals"]}
    v = [o.vary(h) for h in half]
    L, out = o.lost([strongest(e.masked_fill(strongest(x, d), 0) if d else e, SIZE) for d in drops for x in v]), {}
    for how, rows in L.items():
        for i, d in enumerate(drops):
            a, b = rows[2 * i], rows[2 * i + 1]
            x = {q: float((a[q].mean() + b[q].mean()) / 2) for q in a}
            f = a["number facts"].copy()
            f[half[0]] = b["number facts"][half[0]]
            out[f"{how} drop {d}"] = {q: round(z, 3) for q, z in x.items()} | {"number facts": round(float(f.mean()), 3)}
    return out


def judge(r):
    """The criteria of docs/prereg/PREREG_TCORE.md for one model."""
    out, bad = {}, [k for k, v in r["start"].items() if v < .9]
    t = names(r["table"])
    op = lambda s: s.split(".")[0]
    group = lambda f: [v for (i, j), v in t.items() if f(op(i), op(j))]
    out["left out: skills below .90"] = bad
    for x in ("add", "mul"):
        v = group(lambda i, j: i == j == x)
        out[f"R1 {x}: one computation in four forms"] = "one" if set(v) == {"shared"} else "several" if "not" in v else "unclear"
    out["R2 add and mul: no pair shared"] = "shared" not in group(lambda i, j: {i, j} == {"add", "mul"})
    out["R3 copying the answer: no pair shared with a skill"] = "shared" not in group(lambda i, j: "copy" in (i, j) and i != j)
    a = r["apart"]["lost"]
    least = lambda how, k, qs, i=0: min(a[how][k][q][i] for q in qs)
    most = lambda how, k, qs, i=0: max(a[how][k][q][i] for q in qs)
    out["R4 needed: add and mul"] = least("same", "C", SKILLS) >= .60
    out["R4 needed: sub, never used to choose"] = least("same", "C", SUB) >= .60
    out["R4 spares knowledge"] = most("same", "C", ("number facts", "capitals"), 1) <= .20
    out["R4 held at the mean"] = sum(a["mean"]["C"][q][0] for q in SKILLS) / 8 >= .50 and most("mean", "C", ("number facts", "capitals"), 1) <= .30
    out["R5 the other way round"] = a["same"]["N"]["number facts"][0] >= .20 and most("same", "N", SKILLS + SUB) <= .10
    # a skill that does not even need the whole MLP at this token cannot say anything about C
    can = [q for q in REASON if q in a["same"]["C"] and r["apart"]["start"][q] >= .60 and a["same"]["whole MLP"][q][0] >= .30]
    out["R6 other reasoning: lost without C / without the whole MLP"] = {q: (a["same"]["C"][q][0], a["same"]["whole MLP"][q][0]) for q in can}
    v = [a["same"]["C"][q][0] for q in can if q not in ("count", "most")]
    out["R6 name"] = "cannot be read" if len(v) < 2 else "arithmetic only" if max(v) <= .20 else "a core for all" if min(v) >= .50 else "partly"
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model", choices=[*REPO, "read"])
    a.add_argument("files", nargs="*")
    a.add_argument("--what", nargs="+", default=["table", "apart"], choices=["table", "apart", "sweep"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--name", default="pilot")
    a.add_argument("--drop", type=float, default=DROP, help="share of all neurons, the ones number facts use most, kept out of C")
    a.add_argument("--memory", type=float, default=.6, help="share of the card this may use; a full card makes everything on it ten times slower")
    a = a.parse_args()
    if a.model == "read":
        for f in a.files:
            print(f, *(f"  {k}: {v}" for k, v in judge(json.loads((OUT / f"{f}.json").read_text())).items()), sep="\n")
        return
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(a.memory)
    S = Swaps(Model(REPO[a.model]), seed=a.seed)
    out = dict(repo=REPO[a.model], seed=a.seed, size=SIZE, start=S.start, steady={s: S.steady(s) for s in S.skills}, layers={s: m.sum(1).tolist() for s, m in S.mask.items()})
    print(f"[{time.time() - t0:.0f}s] right {S.start}\nsteady {out['steady']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    save = lambda: (OUT / f"{a.model}_{a.name}.json").write_text(json.dumps(out))
    if "table" in a.what:
        out["table"] = S.table()
        save()
        print(f"[{time.time() - t0:.0f}s] borrowing from itself " + " ".join(f"{j} {v[j]['raw'][0]:.2f}" for j, v in out["table"].items()))
        for key in ("follow", "alike"):
            print(f"{key:9s}" + " ".join(f"{s:>9s}" for s in S.skills))
            for j in S.skills:
                print(f"{j:9s}" + " ".join(f"{out['table'][j][i][key]:9.2f}" for i in S.skills), flush=True)
    if "apart" in a.what:
        out["apart"] = part_apart(S, a.seed + 1, drop=a.drop)
        print(f"[{time.time() - t0:.0f}s] right {out['apart']['start']}")
        for how, x in out["apart"]["lost"].items():
            for k, v in x.items():
                print(f"{how} {k:9s} " + " ".join(f"{q} {z[0]:.2f}" for q, z in v.items()))
    if "sweep" in a.what:
        out["sweep"] = part_sweep(S, a.seed + 1)
        for k, v in out["sweep"].items():
            print(k, " ".join(f"{q} {z:.2f}" for q, z in v.items()))
    save()
    print(f"[{time.time() - t0:.0f}s] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
