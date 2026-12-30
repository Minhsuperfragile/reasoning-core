"""The shared computation of the small models: is it shared, is it apart from knowledge? Criteria: docs/prereg/PREREG_TCORE.md (seeds 8 and 9).

python -m experiments.tiny.confirm run MODEL...     -> results/tcore/confirm/MODEL.json
python -m experiments.tiny.confirm read SEED...     the names and criteria, from those files

shared   swap.py: `follow` and `alike` for every pair of skills. plain-diff also gets the seventh skill, which is known to use an old table.
apart    K: the neurons that join a and b, pooled over the six skills. F: the same number that vary most between knowledge questions.
         "same": at the last token the set gets its values in another question OF THE SAME KIND. If knowledge does not use K, the values of K
         say nothing about the fact, and nothing is lost. "mean": the set is held at its mean. Lost = share of right answers (over the whole
         vocabulary) that become wrong. "one digit" questions need the look-up but not the table.
output   one skill learns the strange table, but only the OUTPUT weights of its own set may change. So the change cannot depend on the skill
         by reading a new input; it can only reach the skills that use the same code. (check_rci.py G may change everything and can go round.)
"""
import argparse
import json
import random
import time

import numpy as np
import torch

from experiments.tiny.check_rci import NEW, answers, clusters, fit, lender, private, questions
from rcore.rci import like
from experiments.tiny.run_tcore import MODELS, OUT
from experiments.tiny.swap import Swaps, ask_new, forward, pairs, strongest
from tcore.data import make_world
from tcore.model import load

HERE = OUT / "confirm"
HIGH, LOW = 0.65, 0.50


def batch(w, items, dev):
    b = w.batch(items)
    return b["ids"][:, :int(b["pos"].max()) + 1].to(dev), b["pos"].to(dev), b["gold"].to(dev)


def joining(S, skills):
    """(L, C): how much a neuron writes about the PAIR, each skill counted equally; noise cancels between the two halves of the questions."""
    e = [(S.part[s][0] * S.part[s][1]).mean(0).clamp_min(0) * S.D for s in skills]
    return sum(x / x.sum() for x in e)


def upper(lost, base=0, B=1000):
    """Upper 95% bound (one-sided) of mean(lost - base) over questions."""
    d = np.asarray(lost, float) - np.asarray(base, float)
    ix = np.random.default_rng(0).integers(len(d), size=(B, len(d)))
    return round(float(np.quantile(d[ix].mean(1), .95)), 3)


class Off:
    """Questions of every kind, and what is lost when a set of neurons is switched off at the last token."""

    def __init__(self, S, n=300, seed=5):
        w, g = S.w, random.Random(seed)
        self.net, self.dev = S.net, S.dev
        self.q = {s: batch(w, [w.make(s, g, "test") for _ in range(n)], S.dev) for s in w.skills}
        self.q["one digit"] = batch(w, [w.lookup(s, g) for s in w.skills for _ in range(n // 3)], S.dev)
        self.q["fact"] = batch(w, [w.fact(g, i) for i in range(len(w.facts))], S.dev)
        self.act, self.ok = {}, {}
        for k, (ids, at, gold) in self.q.items():
            z, self.act[k] = forward(self.net, ids, at)
            self.ok[k] = z.argmax(1) == gold
        self.mu = torch.cat([self.act[s][:n // 3] for s in w.skills] + [self.act["fact"]]).mean(0)
        self.vary = self.act["fact"].var(0) * S.D

    def lost(self, m, how, seed=0):
        """{kind: 0 or 1 per question that the untouched model gets right}"""
        out = {}
        for k, (ids, at, gold) in self.q.items():
            n = len(ids)
            val = self.mu.expand(n, -1, -1) if how == "mean" else self.act[k][torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(self.dev)]
            out[k] = (forward(self.net, ids, at, m, val)[0].argmax(1) != gold)[self.ok[k]].float().cpu().numpy()
        return out


def part_apart(S, draws=5):
    o, out = Off(S), {}
    e = joining(S, S.w.skills)
    for how, frac in (("same", .1), ("mean", .3)):
        K = strongest(e, frac)
        L = dict(K=o.lost(K, how), F=o.lost(strongest(o.vary, frac), how))
        r = [o.lost(like(K.cpu(), i).to(S.dev), how, i) for i in range(draws)]
        L["random"] = {k: np.mean([x[k] for x in r], 0) for k in r[0]}
        out[how] = {a: {k: round(float(v.mean()), 3) for k, v in x.items()} for a, x in L.items()}
        out[how]["fact_upper"] = upper(L["K"]["fact"])
        out[how]["fact_upper_over_random"] = upper(L["K"]["fact"], L["random"]["fact"])
        out[how]["layers"] = K.sum(1).tolist()
    # one skill at a time: whose answers need the set of whom?
    one = {i: o.lost(S.mask[i], "same") for i in S.w.skills}
    return out | dict(one={i: {k: round(float(v.mean()), 3) for k, v in x.items()} for i, x in one.items()}, start={k: round(float(v.float().mean()), 3) for k, v in o.ok.items()})


def part_output(S, steps=300, n=600):
    """{edited skill: {skill: share that answers from the strange table}}"""
    net, w = S.net, S.w
    state = {k: v.clone() for k, v in net.state_dict().items()}
    tests, out = {s: questions(w, s, n, 5, "test") for s in w.skills}, {}
    for s in w.skills:
        net.load_state_dict(state)
        hooks = [b.D.register_hook(lambda g, m=S.mask[s][l]: g * m) for l, b in enumerate(net.blocks)]
        q = questions(w, s, 20000, 9, "train")
        fit(net, w, [(q[0], q[1], q[3], 512)], lambda name: name.endswith(".D"), steps, S.dev)
        for h in hooks:
            h.remove()
        out[s] = {t: answers(net, w, x, S.dev)[0] for t, x in tests.items()}
    net.load_state_dict(state)
    return out


def run(name, dev):
    t0 = time.time()
    net, meta = load(MODELS / f"{name}.pt", dev)
    w = make_world(meta["suite"])
    S = Swaps(net, w, dev)
    out = dict(model=name, start=S.start, table=S.table(), apart=part_apart(S))
    if meta["kind"] == "split":
        out["private"] = private(net, w, {s: questions(w, s, 600, 5, "test") for s in w.skills}, dev)
    if name.startswith("plain-diff"):
        two, q, source, tried = lender(MODELS / f"{name}.pt", w, dev)
        N = Swaps(two, w, dev)
        N.add(NEW, ask_new(w, N.per, 43), w.T[source])
        out |= dict(source=source, tried=tried, learned=answers(two, w, q, dev)[1], new=N.table())
    out["output"] = part_output(S)
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / f"{name}.json").write_text(json.dumps(out))
    print(f"{name} [{time.time() - t0:.0f}s]", flush=True)


def names(table):
    """{(i, j): "shared", "not" or "unclear"}"""
    f, a = pairs(table, "follow"), pairs(table, "alike")
    return {k: "shared" if min(f[k], a[k]) >= HIGH else "not" if min(f[k], a[k]) <= LOW else "unclear" for k in f}


def apart(r):
    """The four parts of criterion 5, for one model."""
    s, m, sk = r["apart"]["same"], r["apart"]["mean"], [k for k in r["start"]]
    return dict(a=min(s["K"][k] for k in sk) >= .60, b=s["fact_upper"] <= .10,
                c=s["F"]["fact"] >= .35 and max(s["F"][k] for k in sk) <= .15,
                d=min(m["K"][k] for k in sk) >= .70 and m["fact_upper_over_random"] <= .10 and m["random"]["fact"] <= .15)


def spread(r, i, j):
    """How much of the change of i reaches j; None if i itself did not learn it."""
    return round(r["output"][i][j] / r["output"][i][i], 3) if r["output"][i][i] >= .5 else None


def seed_rule(seed):
    return int(seed) >= 20


def read(seed, d=None):
    """Every criterion for one seed, from the stored files."""
    r = {k: json.loads(((d or HERE) / f"{k}-l0.2_{seed}.json").read_text()) for k in ("plain-same", "plain-diff", "split-same", "routed-same")}
    out = {"left out": [k for k, v in r.items() if min(v["start"].values()) < .9]}
    D, P, C = r["plain-diff"], r["plain-same"], r["split-same"]
    new, sk = names(D["new"]), list(P["start"])
    mine = tuple(sorted((NEW, D["source"])))
    out["1 known shared"] = new[mine] == "shared" if D["learned"] >= .8 else None
    out["2 known apart"] = "shared" not in names(D["table"]).values() and all(v != "shared" for k, v in new.items() if NEW in k and k != mine)
    pr = C["private"]
    near = {(i, j): max(pr[i][j], pr[j][i]) for i in pr for j in pr if i != j}
    group = clusters({k: v for k, v in near.items() if k[0] < k[1]}, sk)
    same = {(i, j): any(i in g and j in g for g in group) for i, j in near}
    sn = names(C["table"])
    both = len(set(same.values())) == 2
    if seed_rule(seed):  # seeds 20 and 21: a pair that is partly shared is not judged, and no pair may be called the opposite
        same = {k: v for k, v in same.items() if v or near[k] < .20}
        judged = [k for k in sn if k in same]
        both = sum(same[k] for k in judged) >= 1 and sum(not same[k] for k in judged) >= 3
        if any(sn[k] == ("not" if same[k] else "shared") for k in judged):
            sn = dict.fromkeys(sn, "opposite")
        sn = {k: sn[k] for k in judged}
    out["3 same table, own copies"] = np.mean([sn[k] == ("shared" if same[k] else "not") for k in sn]) >= .9 if both else None
    n = list(names(P["table"]).values())
    out["4 plain-same"] = "one computation" if set(n) == {"shared"} else "several copies" if "not" in n else "unclear"
    one = C["apart"]["one"]
    out["5 control: clusters"] = np.mean([(one[i][j] >= .5) == v for (i, j), v in same.items()]) >= .9 if both else None
    if seed_rule(seed):
        out["5 control: shared is not called apart"] = not apart(json.loads(((d or HERE) / f"shared-same-l0.2_{seed}.json").read_text()))["b"]
    q = apart(r["routed-same"])
    out["5 control: routed"] = q["a"] and q["b"]
    out["5 plain-same"] = apart(P)
    out["5 plain-diff (no criterion)"] = apart(D)
    far = [spread(D, i, j) for i in sk for j in sk if i != j] + [spread(C, i, j) for (i, j), v in same.items() if not v]
    far = [x for x in far if x is not None]
    out["6 control: highest elsewhere"] = max(far) if far else None
    out["6 plain-same, from look"] = {j: spread(P, "look", j) for j in sk if j != "look"}
    out["groups"] = group
    return {k: bool(v) if isinstance(v, np.bool_) else v for k, v in out.items()}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=("run", "read"))
    a.add_argument("names", nargs="+")
    a.add_argument("--device", default="cuda")
    a = a.parse_args()
    for x in a.names:
        if a.what == "run":
            run(x, a.device)
        else:
            print("seed", x)
            for k, v in read(x).items():
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
