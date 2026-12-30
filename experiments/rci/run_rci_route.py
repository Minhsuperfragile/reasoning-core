"""Does RCI recognise a group of neurons that was trained only by reasoning questions? CPU only.

Every network has the same shape, the same full wiring and the same data. Only the gradient differs: neuron i learns from
task t if route(kind)[i, t]; on other questions it still runs in the forward pass, but nothing flows back into it.

python -m experiments.rci.run_rci_route KIND,... SEED...     one line of json per network -> results/rci/route_KIND_FIRSTSEED.jsonl (so runs can go side by side)
python -m experiments.rci.run_rci_route show
"""
import json
import sys

import numpy as np
import torch

from rcore.rci import excess, g_draws, like, parts, rci, selective
from experiments.rci.run_rci_toy import H, K, NF, OUT, T, Net, chosen, data

P = 64  # size of the special group = the size the finder keeps
KINDS = ("routed", "plain", "split", "all", "leaky", "open")


def route(kind):
    """(learns, reads): which task trains a neuron's input side / its output weights to that task. Both (H, T + 1)."""
    m = torch.zeros(H, T + 1, dtype=torch.bool)
    if kind == "plain":  # ordinary training, the group is arbitrary
        m[:] = True
    elif kind == "split":  # one group per skill
        for t in range(T):
            m[32 * t:32 * t + 32, t] = True
        m[32 * T:, T] = True
    elif kind == "all":  # the group learns every task, the rest learns nothing
        m[:P] = True
    else:
        m[:P, :T] = True
        m[P:, T] = True
        if kind == "leaky":  # the rest learns reasoning as well
            m[P:] = True
    r = m.clone()
    if kind == "open":  # knowledge may use the group but not shape it
        r[:P, T] = True
    return m, r


def planted(kind, hidden):
    k = torch.zeros(H, dtype=torch.bool)
    if kind == "split":
        for s in range(T):
            k[32 * s:32 * s + 32] = s != hidden
    else:
        k[:P] = True
    return k


def train(kind, seed, steps=2500):
    g = torch.Generator().manual_seed(seed)
    labels = torch.stack([torch.randperm(K, generator=g) for _ in range(T)]), torch.randint(0, K, (NF,), generator=g)
    net = Net("generic")
    net.m = torch.ones(H, T + 1, 1)  # full wiring
    learns, reads = (x.float() for x in route(kind))
    W0, D0 = net.W.detach().clone(), net.D.detach().clone()
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for i in range(steps):
        x, t, y = data("core", 384, g, labels)
        a, w = net.acts(x), learns[:, t].T
        a = a * w + a.detach() * (1 - w)
        D = net.D * reads[..., None] + net.D.detach() * (1 - reads[..., None])
        z = (a @ D.flatten(1)).view(len(a), T + 1, K)[torch.arange(len(a)), t]
        opt.zero_grad(); torch.nn.functional.cross_entropy(z, y).backward(); opt.step()
    assert torch.equal(net.D[reads == 0], D0[reads == 0]) and torch.equal(net.W[learns.sum(1) == 0], W0[learns.sum(1) == 0])
    return net, g, labels


def energy(net, A, t, visible, n):
    s = torch.stack([(A[t == v] ** 2).mean(0).sqrt() * net.D[:, v].norm(dim=-1) for v in visible])
    k = torch.zeros(H, dtype=torch.bool)
    k[(s / s.sum(1, keepdim=True)).mean(0).topk(n).indices] = True
    return k


def main(kind, seed, part, nr=20):
    torch.manual_seed(seed); torch.set_num_threads(1)
    net, g, labels = train(kind, seed)
    out = dict(kind=kind, seed=seed)
    with torch.no_grad():
        x, t, _ = data("core", 4000, g, labels)
        A = net.acts(x); mu = A.mean(0); p0 = net.read(A, t).softmax(-1)
        xt, tt, yt = data("core", 4000, g, labels)  # new questions
        At = net.acts(xt)
        right = lambda keep: (net.read(torch.where(keep, At, mu), tt).argmax(-1) == yt).numpy().astype(int)
        full = right(torch.ones(H, dtype=torch.bool))
        out["acc"] = [round(float(full[(tt == s).numpy()].mean()), 2) for s in range(T + 1)]
        for how in ("planted", "bound", "energy"):
            res, sel, spec, rows = {}, {}, {}, []
            for s in range(T):
                vis = [v for v in range(T) if v != s]
                k = planted(kind, s) if how == "planted" else energy(net, A, t, vis, P) if how == "energy" else chosen(net, x, t, p0, mu, vis, P / H, how="bound")
                q, f = (tt == s).numpy() & (full == 1), (tt == T).numpy() & (full == 1)
                c, cf = np.full(q.sum(), 1 / K), np.full(f.sum(), 1 / K)
                pair = lambda m: (right(m), right(~m))
                Kp, Rp = pair(k), [pair(like(k[None], 1000 * s + i)[0]) for i in range(nr)]
                on = lambda p, i: (p[0][i], p[1][i])
                res[s] = excess(on(Kp, q), [on(r, q) for r in Rp], c, seed=s, B=1000)
                sel[s] = selective(g_draws(on(Kp, q), c, B=1000, seed=s), g_draws(on(Kp, f), cf, B=1000, seed=50 + s))[1]
                ix = np.random.default_rng(s).integers(f.sum(), size=(1000, f.sum()))
                loss = lambda b: (1 - b[f][ix]).mean(-1) / (1 - 1 / K)
                spec[s] = float(np.quantile(loss(Kp[1]) - np.mean([loss(b) for _, b in Rp], 0), .05))
                _, a, b = parts(*on(Kp, q), c); _, fa, fb = parts(*on(Kp, f), cf)
                rows.append([float(v) for v in (a, b, fa, fb, k[:P].float().mean())])
            r = rci(res)
            ok = [bool(r["core"]), all(v > 0 for v in sel.values()), not any(v > 0 for v in spec.values())]
            out[how] = dict(rci=r["rci"], ok=ok, core=all(ok), only_skill=np.mean(rows, 0)[0], lost_skill=np.mean(rows, 0)[1],
                            only_fact=np.mean(rows, 0)[2], lost_fact=np.mean(rows, 0)[3], found=np.mean(rows, 0)[4])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"route_{kind}_{part}.jsonl", "a") as h:
        h.write(json.dumps(out) + "\n")
    print(kind, seed, out["acc"], *(f"| {h} {out[h]['rci']:+.2f} {out[h]['ok']}" for h in ("planted", "bound", "energy")), flush=True)


def show(first=30):
    print("network set       core | shared selective spares-knowledge | RCI   | only K: skill fact | K removed, lost: skill fact | share of the group found | accuracy skill fact")
    for kind in KINDS:
        R = [r for f in sorted(OUT.glob(f"route_{kind}_*.jsonl")) for r in map(json.loads, open(f)) if r["seed"] >= first]
        assert len({r["seed"] for r in R}) == len(R), "a seed was run twice"
        for h in ("planted", "bound", "energy"):
            m = lambda k: np.mean([r[h][k] for r in R])
            n = [sum(r[h]["ok"][i] for r in R) for i in range(3)]
            print(f"{kind:7s} {h:8s} {sum(r[h]['core'] for r in R):2d}/{len(R)} | {n[0]:6d} {n[1]:9d} {n[2]:16d} | {np.median([r[h]['rci'] for r in R]):+.2f} | {m('only_skill'):13.2f} {m('only_fact'):4.2f} | {m('lost_skill'):22.2f} {m('lost_fact'):4.2f} | {m('found'):24.2f} |"
                  f" {np.mean([r['acc'][:T] for r in R]):.2f} {np.mean([r['acc'][T] for r in R]):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "show":
        show()
    else:
        for s in sys.argv[2:]:
            for kind in sys.argv[1].split(","):
                main(kind, int(s), sys.argv[2])
