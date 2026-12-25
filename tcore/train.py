"""Train one small transformer of a given kind. Every kind: same architecture, same data, same steps; only the routing differs.

| kind    | the group P (first p of each layer) learns from | the other neurons learn from |
|---------|--------------------------------------------------|------------------------------|
| routed  | the five skills only                             | knowledge only               |
| shared  | everything                                       | nothing (stay at their random start) |
| split   | (no P) each skill has its own 10% of each layer  | knowledge only (the last 50%) |
| plain   | everything (P is an arbitrary group)             | everything                   |

leak > 0 lets the skills send that fraction of their gradient to neurons they would not train (only meaningful for routed).
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from .data import MAXLEN, SKILLS, TASKS, Stream, World, chunks
from .model import Cfg, Net

KINDS = ("routed", "shared", "split", "plain")


def table(kind, C, p=0.25, leak=0.0):
    """(tasks, C): weight of each task's gradient for each neuron."""
    T, P, g = len(SKILLS), int(p * C), C // 10
    R = torch.zeros(T + 1, C)
    if kind == "plain":
        R[:] = 1
    elif kind == "routed":
        R[:T, :P], R[T, P:] = 1, 1
    elif kind == "shared":
        R[:, :P] = 1
    elif kind == "split":
        for s in range(T):
            R[s, s * g:(s + 1) * g] = 1
        R[T, T * g:] = 1
    else:
        raise ValueError(kind)
    R[:T][R[:T] == 0] = leak
    return R


def planted(kind, L, C, hidden=None, p=0.25):
    """(L, C) bool: the set built in. split: the groups of every skill except `hidden`."""
    k = torch.zeros(C, dtype=torch.bool)
    if kind == "split":
        g = C // 10
        for s in range(len(SKILLS)):
            k[s * g:(s + 1) * g] = s != hidden
    else:
        k[:int(p * C)] = True
    return k.expand(L, C).clone()


def label(kind, leak):
    return kind if not leak else f"{kind}-leak{leak:g}"


@torch.no_grad()
def accuracy(net, b, device):
    """Per task: share of questions whose gold option has the highest logit among the 4 options."""
    ok, task = [], []
    for c in chunks(b):
        z = net(c["ids"].to(device), c["pos"].to(device)).float().gather(1, c["opts"].to(device))
        ok.append((c["opts"].to(device).gather(1, z.argmax(1, keepdim=True))[:, 0] == c["gold"].to(device)).cpu())
        task.append(c["task"])
    ok, task = torch.cat(ok).float(), torch.cat(task)
    return [round(float(ok[task == t].mean()), 3) for t in range(len(TASKS))]


def train(kind, seed, device="cuda", p=0.25, leak=0.0, cfg=None, batch=256, lr=5e-4, max_steps=40000, every=2000,
          target=0.98, workers=2, log=print):
    torch.manual_seed(seed)
    world = World()
    net = Net(cfg or Cfg(vocab=len(world.vocab), maxlen=MAXLEN)).to(device)
    R = table(kind, net.c.C, p, leak).to(device)
    start = {n: v.detach().clone() for n, v in net.named_parameters() if n.split(".")[-1] in ("G", "U", "D")}
    dev = world.batch(world.items(256, 4242, "test"))  # held-out questions for stopping; the final test uses seed 777
    opt = torch.optim.Adam(net.parameters(), lr, betas=(0.9, 0.98))
    loader = torch.utils.data.DataLoader(Stream(seed, batch), batch_size=None, num_workers=workers, persistent_workers=workers > 0)
    hist, good, t0 = [], 0, time.time()
    cuda = str(device).startswith("cuda")
    amp = lambda: torch.autocast("cuda", torch.bfloat16, enabled=cuda)
    net.train()
    for step, b in enumerate(loader, 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, step / 500)
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with amp():
            z = net(b["ids"], b["pos"], route=R[b["task"]])
        loss = F.cross_entropy(z.float(), b["gold"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % every == 0 or step == max_steps:
            net.eval()
            acc = accuracy(net, dev, device)
            net.train()
            hist.append(dict(step=step, loss=round(loss.item(), 4), acc=acc, sec=round(time.time() - t0)))
            log(f"{label(kind, leak)} seed {seed} step {step} loss {loss.item():.3f} acc {acc} {time.time() - t0:.0f}s")
            good = good + 1 if min(acc) >= target else 0
            if good >= 2 or step >= max_steps:
                break
    # neurons that no task may train must be exactly where they started (Adam without weight decay leaves them untouched)
    dead = R.sum(0) == 0
    for n, v0 in start.items():
        v = dict(net.named_parameters())[n]
        same = (v[dead] == v0[dead]) if n.endswith(("G", "U")) else (v[:, dead] == v0[:, dead])
        assert bool(same.all()), f"{n}: an untrainable neuron moved"
    return net.eval(), dict(kind=kind, seed=seed, p=p, leak=leak, steps=step, hist=hist, lr=lr, batch=batch)
