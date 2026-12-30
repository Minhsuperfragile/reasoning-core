"""Is RCI itself designed well? Four situations with a known right answer, on trained models (docs/prereg/PREREG_TCORE.md, "audit of the design of RCI").

A  split: the union of six PRIVATE groups. Nothing is shared, so "core" is wrong.
B  condition 3 with fewer knowledge questions. The verdict should not get easier with less evidence.
C  three ways to switch a neuron off: its mean, zero, its value in some other question. The verdict should not depend on it.
D  a growing part of the planted set P swapped for random neurons of the same layers. RCI should fall step by step.
E  not RCI but a candidate to replace it: can a skill the model has NEVER seen use the planted set? (see part_e)

python -m experiments.tiny.check_rci A|B|C|D [--seeds 0 1]        -> results/tcore/check/PART.json
python -m experiments.tiny.check_rci E [--models routed-same_0]   (only models trained with --suite)
python -m experiments.tiny.check_rci F [--models ...]             the same test for the criteria of 2026-12-27: every table, and a set found by energy instead of P
python -m experiments.tiny.check_rci F --sizes [--models ...]     how small can that set get? Another file: F_sizes_MODEL.json (see part_sizes)
python -m experiments.tiny.check_rci G [--models ...]             change the table of ONE skill: which other skills change with it? (see part_g)
"""
import argparse
import functools
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from experiments.tiny.run_tcore import MODELS, OUT
from rcore.rci import like
from tcore.data import N_OPT, SKILLS, WORLD_SEED, chunks, held_out, latin, make_world
from tcore.find import choose, mean_acts, right, score, to, verdict
from tcore.model import load
from tcore.train import planted

T = len(SKILLS)


class Case:
    """One trained model with its test questions. right_of(mask, off) remembers what it has computed."""

    def __init__(self, name, dev):
        self.net, meta = load(MODELS / f"{name}.pt", dev)
        for prm in self.net.parameters():
            prm.requires_grad_(False)
        self.kind, self.dev, self.seen = meta["kind"], dev, {}
        w = make_world(meta.get("suite"))
        self.test, mixed = w.batch(w.items(400, 777, "test")), w.batch(w.items(200, 555, "train"))
        self.mu = mean_acts(self.net, mixed, dev)
        self.shape = (self.net.c.layers, self.net.c.C)
        self.every = torch.ones(self.shape, dtype=torch.bool, device=dev)
        self.task, self.akind = self.test["task"].numpy(), self.test["kind"].numpy()
        self.pool = self.values(mixed)
        self.full = self.right_of(self.every)

    @torch.no_grad()
    def values(self, b, n=4000):
        """Activations (L, n, C) at n random real tokens of mixed questions; the four layers of one entry belong together."""
        out = []
        for c in chunks(b):
            c, tr = to(c, self.dev), []
            self.net(c["ids"], c["pos"], trace=tr)
            real = torch.arange(c["ids"].shape[1], device=self.dev)[None] <= c["pos"][:, None]
            out.append(torch.stack([a[real] for a, _ in tr]))
        x = torch.cat(out, 1)
        return x[:, torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(0))[:n].to(self.dev)]

    @torch.no_grad()
    def right_of(self, keep, off="mean"):
        key = off, keep.cpu().numpy().tobytes()
        if key not in self.seen:
            if off != "other":
                r = right(self.net, self.test, keep, self.mu * (off == "mean"), self.dev)
            else:  # every question and token gets the values of one random other token; the same draw for every set
                out, g = [], torch.Generator().manual_seed(1)
                for c in chunks(self.test):
                    c = to(c, self.dev)
                    ix = torch.randint(self.pool.shape[1], c["ids"].shape, generator=g).to(self.dev)
                    z = self.net(c["ids"], c["pos"], keep=keep, mu=[p[ix] for p in self.pool]).float().gather(1, c["opts"])
                    out.append((c["opts"].gather(1, z.argmax(1, keepdim=True))[:, 0] == c["gold"]).cpu())
                r = torch.cat(out).numpy().astype(int)
            self.seen[key] = r
        return self.seen[key]

    def rci(self, k, off="mean", nr=20):
        """The three conditions for one set k, with the same random sets for every skill."""
        f = lambda m: self.right_of(m, off)
        v = verdict({s: score(f, k, self.full, self.task, self.akind, k, s, nr, seed=0) for s in range(T)})
        return dict(rci=v["rci"], ok=v["ok"], **{x: v[x] for x in ("only_skill", "lost_skill", "only_fact", "lost_fact", "rand", "per_skill")})


def part_a(seeds, dev):
    for s in seeds:
        c = Case(f"split_{s}", dev)
        k = torch.zeros(c.shape, dtype=torch.bool, device=dev)
        k[:, :T * (c.shape[1] // 10)] = True
        yield dict(model=f"split_{s}", set="all six private groups", **c.rci(k))


def spares(lk, lr, q, B=1000):
    """Condition 3 as in tcore.find.score: True if the lower 5% bound of (lost with K removed - lost with random sets removed) is not above 0."""
    ix = np.random.default_rng(0).integers(len(q), size=(B, len(q)))
    d = (lk - lr.mean(0))[q]
    return not np.quantile(d[ix].mean(1), .05) > 0


def part_b(seeds, dev, draws=200, nr=20):
    g = np.random.default_rng(0)
    for kind in ("routed", "shared", "plain"):
        for s in seeds:
            c = Case(f"{kind}_{s}", dev)
            P = planted(kind, *c.shape).to(dev)
            f = np.flatnonzero((c.task == T) & (c.full == 1))
            loss = lambda m: (1 - c.right_of(~m)[f]) / (1 - 1 / N_OPT)
            for swap in (0, .1):  # P itself, and P with a tenth of it swapped: that one does hold some knowledge neurons
                k = swapped(P, swap, 0)
                lk, lr = loss(k), np.stack([loss(like(k.cpu(), i).to(dev)) for i in range(nr)])
                passes = {n: float(np.mean([spares(lk, lr, g.choice(len(f), n, replace=False)) for _ in range(draws)])) for n in (20, 40, 80, 160)}
                yield dict(model=f"{kind}_{s}", swap=swap, lost=float(lk.mean()), rand=float(lr.mean()), questions=len(f),
                           passes={**passes, "all": float(spares(lk, lr, np.arange(len(f))))})


def part_c(seeds, dev):
    for kind in ("routed", "shared", "plain"):
        for s in seeds:
            c = Case(f"{kind}_{s}", dev)
            for off in ("mean", "zero", "other"):
                yield dict(model=f"{kind}_{s}", off=off, **c.rci(planted(kind, *c.shape).to(dev), off))


def swapped(P, x, seed):
    """P with a share x of its neurons exchanged for random ones outside it, layer by layer."""
    g, k = torch.Generator().manual_seed(seed), P.clone()
    for l in range(len(P)):
        a, b = P[l].nonzero()[:, 0], (~P[l]).nonzero()[:, 0]
        n = int(round(x * len(a)))
        k[l, a[torch.randperm(len(a), generator=g)[:n].to(P.device)]] = False
        k[l, b[torch.randperm(len(b), generator=g)[:n].to(P.device)]] = True
    return k


def part_d(seeds, dev):
    for s in seeds:
        c = Case(f"routed_{s}", dev)
        P = planted("routed", *c.shape).to(dev)
        for x in (0, .1, .25, .5, 1):
            yield dict(model=f"routed_{s}", swap=x, **c.rci(swapped(P, x, 0)))


ARMS = ("old", "new", "old without P", "old without random")


def new_skill(w, g, n, T, taught, test):
    """A seventh skill: six pairs "name digit", then "name digit": look the first operand up, the second is given. Its first token (op1)
    is in no question of a suite. Training uses only the operand pairs in `taught`, the test only the others."""
    ids, gold = [], []
    while len(ids) < n:
        ks, vs = w.pairs(g, None, 6)
        i, b = g.randrange(6), g.randrange(10)
        a = vs[i][0]
        if ((a, b) in taught) == test or held_out("new", (tuple(sorted(zip(ks, map(tuple, vs)))), ks[i], b)) != test:
            continue
        ids.append([w.id[t] for t in ["op1"] + [t for k, (v,) in zip(ks, vs) for t in (k, str(v))] + [ks[i], str(b)]])
        gold.append(T[a][b])
    return torch.tensor(ids), torch.tensor(gold)


@functools.lru_cache(maxsize=4)
def stored(suite, draw, steps, batch, n_test):
    """What teach() asks: (test, one batch per step). Each answer is stored as 10a + b, so every table and every set of neurons gets the same questions."""
    w, g = make_world(suite), random.Random(200 + draw)
    taught = set(random.Random(77 + draw).sample([(a, b) for a in range(10) for b in range(10)], 40))
    index = [[10 * a + b for b in range(10)] for a in range(10)]
    return new_skill(w, random.Random(1), n_test, index, taught, True), [new_skill(w, g, batch, index, taught, False) for _ in range(steps)]


def teach(path, T, keep, draw, dev, steps=600, batch=512, n_test=1000):
    """Teach the new skill, with table T, with every MLP weight locked; only attention and the embedding of its first token learn.
    keep: the neurons that stay active, from start to end (None: all).
    Returns the accuracy (guessing 0.10) on operand pairs that were not taught. Learning the 40 taught answers by heart does not help there."""
    net, meta = load(path, dev)
    w = make_world(meta["suite"])
    mu = mean_acts(net, w.batch(w.items(200, 555, "train")), dev)
    test, train = stored(meta["suite"], draw, steps, batch, n_test)
    flat = torch.tensor(T).flatten()
    keep = None if keep is None else keep.to(dev)
    for n, p in net.named_parameters():
        p.requires_grad_("qkv" in n or ".o." in n or n == "emb.weight")
    only = torch.zeros(len(w.vocab), 1, device=dev)
    only[w.id["op1"]] = 1
    net.emb.weight.register_hook(lambda g: g * only)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], 3e-4, betas=(.9, .98))
    digits = torch.tensor([w.id[str(i)] for i in range(10)], device=dev)

    def logits(x):
        return net(x, torch.full((len(x),), x.shape[1] - 1, device=dev), keep=keep, mu=mu).float()[:, digits]

    x1, y1 = test[0].to(dev), flat[test[1]].to(dev)
    for x, ab in train:
        x, y = x.to(dev), flat[ab].to(dev)
        with torch.autocast("cuda", torch.bfloat16, enabled=str(dev).startswith("cuda")):
            z = logits(x)
        F.cross_entropy(z, y).backward()
        opt.step()
        opt.zero_grad()
    with torch.no_grad():
        return float((logits(x1).argmax(1) == y1).float().mean()), float((z.argmax(1) == y).float().mean())


STRANGE = latin(10, random.Random(WORLD_SEED + 999))  # no model has seen this table


def part_e(models, dev, draws=3):
    for name in models:
        net, meta = load(MODELS / f"{name}.pt")
        T, P = make_world(meta["suite"]).T["mix"], planted("routed", net.c.layers, net.c.C)
        for arm in ARMS:
            keep = {"old without P": lambda d: ~P, "old without random": lambda d: ~like(P, 5 + d)}.get(arm, lambda d: None)
            v = [teach(MODELS / f"{name}.pt", STRANGE if arm == "new" else T, keep(d), d, dev) for d in range(draws)]
            yield dict(model=name, arm=arm, untaught=[round(a, 3) for a, _ in v], taught=[round(b, 3) for _, b in v])


def found(name, dev):
    """The 25% of the neurons that energy picks for the six skills together, and what its removal does to knowledge:
    (K, [lost, lost with random sets, upper 95% bound of the difference]). No planted set is used."""
    c = Case(name, dev)
    w = make_world(load(MODELS / f"{name}.pt")[1]["suite"])
    cal = w.batch(w.items(256, 901, "train", w.skills))
    K = choose(c.net, cal, c.mu, None, range(T), "energy", dev, keeps=(.25,))[.25]
    f = np.flatnonzero((c.task == T) & (c.full == 1))
    loss = lambda m: (1 - c.right_of(~m)[f]) / (1 - 1 / N_OPT)
    lk, lr = loss(K), np.mean([loss(like(K.cpu(), i).to(dev)) for i in range(20)], 0)
    ix = np.random.default_rng(0).integers(len(f), size=(1000, len(f)))
    return K.cpu(), [float(lk.mean()), float(lr.mean()), float(np.quantile((lk - lr)[ix].mean(1), .95))]


def part_f(models, dev, draws=3):
    """Every different table of the suite, and a strange one; then the table of `mix` with parts of the MLP switched off."""
    for name in models:
        path = MODELS / f"{name}.pt"
        K, fact = found(name, dev)
        tables = {}
        for s, t in make_world(load(path)[1]["suite"]).T.items():
            tables.setdefault(json.dumps(t), []).append(s)
        main = next(json.loads(t) for t, s in tables.items() if "mix" in s)
        arms = [("table of " + " ".join(s), json.loads(t), lambda d: None) for t, s in tables.items()] + [("strange table", STRANGE, lambda d: None)]
        arms += [("without K", main, lambda d: ~K), ("without random", main, lambda d: ~like(K, 5 + d)), ("only K", main, lambda d: K),
                 ("without MLP", main, lambda d: torch.zeros_like(K))]
        for arm, t, keep in arms:
            v = [teach(path, t, keep(d), d, dev) for d in range(draws)]
            yield dict(model=name, arm=arm, untaught=[round(a, 3) for a, _ in v], taught=[round(b, 3) for _, b in v], fact=fact)


PAIRS = {(a, b) for a in range(10) for b in range(10)}
NEW = "op1"  # the seventh skill; it borrows the table of an old one


def questions(w, task, n, seed, split, table=None):
    """n questions of one skill: tokens, last position, the answer of its own table, the answer of the strange table.
    The seventh skill has no table of its own: `table` says which one it is taught."""
    g = random.Random(seed)
    if task == NEW:
        ids, own = new_skill(w, g, n, table or STRANGE, *split)
        _, new = new_skill(w, random.Random(seed), n, STRANGE, *split)
        return ids, torch.full((n,), ids.shape[1] - 1), own, new
    items, ab = [], []
    for _ in range(n):
        items.append(w.make(task, g, split))
        ab.append(w.ab)
    b = w.batch(items)
    return b["ids"][:, :int(b["pos"].max()) + 1], b["pos"], *(torch.tensor([t[x][y] for x, y in ab]) for t in (w.T[task], STRANGE))


def fit(net, w, parts, learns, steps, dev, seed=0, lr=3e-4):
    """Train the weights that learns(name) picks on all parts at once: (ids, pos, answer, batch size) each."""
    for n, p in net.named_parameters():
        p.requires_grad_(learns(n))
    digits = torch.tensor([w.id[str(i)] for i in range(10)], device=dev)
    parts = [(*(t.to(dev) for t in p[:3]), p[3]) for p in parts]
    opt, g = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr, betas=(.9, .98)), torch.Generator().manual_seed(seed)
    for _ in range(steps):
        for ids, pos, y, n in parts:
            ix = torch.randint(len(ids), (n,), generator=g).to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=str(dev).startswith("cuda")):
                z = net(ids[ix], pos[ix])[:, digits]
            F.cross_entropy(z.float(), y[ix]).backward()
        opt.step()
        opt.zero_grad()


@torch.no_grad()
def answers(net, w, q, dev):
    """(share that gives the strange table's answer, share that gives the own one), only where the two differ:
    an untouched skill has 0 and 1, whatever the two tables have in common."""
    ids, pos, own, new = (t.to(dev) for t in q)
    a = net(ids, pos)[:, [w.id[str(i)] for i in range(10)]].argmax(1)
    d = own != new
    return [round(float((a == t)[d].float().mean()), 3) for t in (new, own)]


def borrow(net, w, source, dev, draw=0, steps=600, n=20000):
    """Teach the seventh skill the table of the old skill `source` with every MLP weight locked, from 40 operand pairs, while the old skills are rehearsed.
    What it knows about the other 60 pairs can only come from a computation that the MLP already had."""
    taught = set(random.Random(77 + draw).sample(sorted(PAIRS), 40))
    old = [questions(w, s, n // 5, 31, "train") for s in w.skills]
    wide = max(q[0].shape[1] for q in old)
    old = (torch.cat([F.pad(q[0], (0, wide - q[0].shape[1])) for q in old]), torch.cat([q[1] for q in old]), torch.cat([q[2] for q in old]))
    learns = lambda name: "qkv" in name or ".o." in name or name == "emb.weight"
    only = torch.zeros(len(w.vocab), 1, device=dev)
    only[w.id[NEW]] = 1
    h = net.emb.weight.register_hook(lambda g: g * only)
    fit(net, w, [(*questions(w, NEW, n, 200 + draw, (taught, False), w.T[source])[:3], 512), (*old, 512)], learns, steps, dev)
    h.remove()
    return questions(w, NEW, 1000, 1, (taught, True), w.T[source])


def lender(path, w, dev):
    """The seventh skill tries every different table of the suite. Returns the model that borrowed best, its test questions, whose table it was,
    and the accuracy for every table. Models differ in what can be borrowed, so a fixed table does not do; nothing has been changed yet here."""
    tried, best = {}, None
    for s in w.skills:
        if any(w.T[s] == w.T[t] for t in tried):
            continue
        net, _ = load(path, dev)
        q = borrow(net, w, s, dev)
        tried[s] = answers(net, w, q, dev)[1]
        if best is None or tried[s] > tried[best[2]]:
            best = net, q, s
    return *best, tried


def edit(net, w, skill, tests, facts, steps, dev, n=20000):
    """Teach ONE skill the strange table; only the MLP learns. Returns, for every skill in tests, what it answers now."""
    q = questions(w, skill, n, 9, (PAIRS, False) if skill == NEW else "train")
    fit(net, w, [(q[0], q[1], q[3], 512)], lambda name: name.split(".")[-1] in ("G", "U", "D"), steps, dev)
    return dict(ask={s: answers(net, w, t, dev) for s, t in tests.items()}, fact=float(right(net, facts, None, None, dev).mean()))


@torch.no_grad()
def private(net, w, tests, dev):
    """For models trained with kind "split": keep only the group of one skill (and the knowledge group), the rest at its mean. What part of
    its answers does every skill keep, on a scale where 0 = no skill group at all and 1 = all correct? A check of part_g that changes no weight."""
    L, C = net.c.layers, net.c.C
    g, mu = C // 10, mean_acts(net, w.batch(w.items(200, 555, "train")), dev)
    digits = [w.id[str(i)] for i in range(10)]

    def acc(k):
        m = torch.zeros(L, C, dtype=torch.bool, device=dev)
        m[:, len(w.skills) * g:] = True
        if k is not None:
            m[:, k * g:(k + 1) * g] = True
        return [float((net(t[0].to(dev), t[1].to(dev), keep=m, mu=mu)[:, digits].argmax(1).cpu() == t[2]).float().mean()) for t in tests.values()]

    base = acc(None)
    return {s: {q: round((a - b) / (1 - b), 3) for q, a, b in zip(tests, acc(k), base)} for k, s in enumerate(w.skills)}


def mutual(m):
    """{(i, j): the smaller of m[i][j] and m[j][i]}. One direction alone is not enough: a change can also force the new answers on a skill
    that computes its own (seen in a pilot), but then the change of that skill does not come back."""
    return {(i, j): min(m[i][j], m[j][i]) for i in m for j in m if i < j}


def clusters(s, names, at=0.5):
    """Skills joined by pairs of at least `at`, directly or through others."""
    out = [{n} for n in names]
    for (i, j), v in s.items():
        if v >= at:
            a, b = next(c for c in out if i in c), next(c for c in out if j in c)
            if a is not b:
                out.remove(b)
                a |= b
    return sorted((sorted(c, key=list(names).index) for c in out), key=lambda c: (-len(c), c))


def agree(s, other, high=0.5, low=0.3, least=3):
    """How often a pair that s calls shared (>= high) has a larger value in `other` than a pair that s calls not shared (<= low).
    1 = always, 0.5 = no relation, None = fewer than `least` pairs on one side."""
    a, b = [other[k] for k, v in s.items() if v >= high], [other[k] for k, v in s.items() if v <= low]
    return round(float(np.mean([(x > y) + .5 * (x == y) for x in a for y in b])), 3) if min(len(a), len(b)) >= least else None


def read_g(rows):
    """What the criteria of docs/prereg/PREREG_TCORE.md use, from the rows of part_g for one model."""
    w = make_world(rows[0]["model"].split("-")[1])
    m = {k: {r["edit"]: {q: v[0] for q, v in r["ask"].items()} for r in rows if r.get("edit") and r["with_new"] == k} for k in (False, True)}
    s, to_new = mutual(m[False]), {q: m[True][q][NEW] for q in w.skills}
    same = lambda i, j: w.T[i] == w.T[j]
    first = next(r for r in rows if r.get("edit", 0) is None and r["with_new"])
    source = first.get("source", "pick")  # seeds 4 and 5: always pick
    out = dict(model=rows[0]["model"], source=source, borrowed=first["ask"][NEW][1],
               known=to_new[source], known_others=max((v for q, v in to_new.items() if not same(q, source)), default=None),
               start=min(v[1] for r in rows if r.get("edit", 0) is None and not r["with_new"] for v in r["ask"].values()),
               edited=min(m[False][q][q] for q in w.skills), fact=min(r["fact"] for r in rows if "fact" in r),
               same={f"{i} {j}": v for (i, j), v in s.items() if same(i, j)}, other={f"{i} {j}": v for (i, j), v in s.items() if not same(i, j)},
               clusters=clusters(s, w.skills))
    if "private" in rows[-1]:
        out["agree"] = agree(s, {(i, j): max(rows[-1]["private"][i][j], rows[-1]["private"][j][i]) for i, j in s})
    return out


def part_g(models, dev, steps=300, n=600):
    """One row per change: the skill whose table was changed, and [new, old] answers of every skill afterwards.
    with_new False: the model as trained. True: after it has learned the seventh skill, which is known to use the table of the skill `source`."""
    for name in models:
        net, meta = load(MODELS / f"{name}.pt", dev)
        w = make_world(meta["suite"])
        facts = w.batch([w.fact(random.Random(1), i) for i in range(len(w.facts))])
        tests = {s: questions(w, s, n, 5, "test") for s in w.skills}
        for with_new in (False, True):
            more = {}
            if with_new:
                net, tests[NEW], source, tried = lender(MODELS / f"{name}.pt", w, dev)
                more = dict(source=source, tried=tried)
            state = {k: v.clone() for k, v in net.state_dict().items()}
            yield dict(model=name, with_new=with_new, edit=None, ask={s: answers(net, w, t, dev) for s, t in tests.items()}, fact=float(right(net, facts, None, None, dev).mean()), **more)
            for s in tests:
                net.load_state_dict(state)
                yield dict(model=name, with_new=with_new, edit=s, **edit(net, w, s, tests, facts, steps, dev))
        if meta["kind"] == "split":
            net, _ = load(MODELS / f"{name}.pt", dev)
            yield dict(model=name, private=private(net, w, {s: t for s, t in tests.items() if s != NEW}, dev))


SIZES = (.25, .15, .10, .05, .02)


def part_sizes(models, dev, draws=3, nr=5):
    """How small can the set be that still holds the table of `mix`? Energy ranks for all six skills, as in part F, but no layer has a
    minimum size: at 2% that minimum would choose the set. New task: accuracy, guessing 0.10. Old tasks (the last one is knowledge):
    0 guessing, 1 untouched. This is the size of one computation that a new task can reach, NOT of something the old skills share."""
    for name in models:
        path = MODELS / f"{name}.pt"
        c, w = Case(name, dev), make_world(load(path)[1]["suite"])
        Ks = choose(c.net, w.batch(w.items(256, 901, "train", w.skills)), c.mu, None, range(T), "energy", dev, keeps=SIZES, least=0.0)
        left = lambda m: np.array([(c.right_of(m)[(c.task == t) & (c.full == 1)].mean() - 1 / N_OPT) / (1 - 1 / N_OPT) for t in range(T + 1)])
        for size, K in Ks.items():
            R, K = [like(K.cpu(), 5 + d) for d in range(max(nr, draws))], K.cpu()
            sets = {"only K": [K] * draws, "only random": R[:draws], "without K": [~K] * draws, "without random": [~r for r in R[:draws]]}
            new = {arm: [teach(path, w.T["mix"], k, d, dev) for d, k in enumerate(ks)] for arm, ks in sets.items()}
            old = {arm: np.mean([left(k.to(dev)) for k in ks], 0).round(3).tolist() for arm, ks in
                   {"only K": [K], "only random": R[:nr], "without K": [~K], "without random": [~r for r in R[:nr]]}.items()}
            yield dict(model=name, size=size, neurons=int(K.sum()), per_layer=K.sum(1).tolist(), new={a: [round(u, 3) for u, _ in v] for a, v in new.items()},
                       taught={a: [round(t, 3) for _, t in v] for a, v in new.items()}, old=old)


def read_sizes(rows):
    """The rule of docs/prereg/PREREG_TCORE.md for one model: (enough, needed), each the smallest size that passes together with every larger one, or None.

    enough: only K >= 0.80 at this size and above, and at this size at least 0.50 more than random sets.
    needed: without K <= 0.20 at this size and above, and at this size without random sets >= 0.80."""
    rows, m = sorted(rows, key=lambda r: -r["size"]), lambda r, arm: float(np.mean(r["new"][arm]))

    def smallest(holds, control):
        best = None
        for r in rows:
            if not holds(r):
                break
            best = r["size"] if control(r) else best
        return best
    return (smallest(lambda r: m(r, "only K") >= .80, lambda r: m(r, "only K") - m(r, "only random") >= .50),
            smallest(lambda r: m(r, "without K") <= .20, lambda r: m(r, "without random") >= .80))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=tuple("ABCDEFG"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--models", nargs="+", default=["routed-same_0"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sizes", action="store_true", help="with F: the sweep over sizes instead of the tables")
    a = ap.parse_args()
    assert a.part == "F" or not a.sizes, "--sizes needs F"
    out = []
    for r in dict(A=part_a, B=part_b, C=part_c, D=part_d, E=part_e, F=part_sizes if a.sizes else part_f, G=part_g)[a.part](a.models if a.part in "EFG" else a.seeds, a.device):
        out.append(r)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k not in ("rand", "per_skill") or a.part == "B"}, flush=True)
    (OUT / "check").mkdir(parents=True, exist_ok=True)
    for name in a.models if a.sizes else []:
        print(name, "enough, needed:", read_sizes([r for r in out if r["model"] == name]))
    (OUT / "check" / (a.part + ("_sizes" if a.sizes else "") + (f"_{a.models[0]}" if a.part in "EFG" else "") + ".json")).write_text(json.dumps(out, indent=1))
