"""Layer-by-layer on-policy build. Ported from nt_avengers_build.build_avengers_core.

For each layer: advance the teacher, run the already pruned student up to this MLP, take the original
MLP on the student's input as target (plus a capped drift correction), select neurons, refit the
write weights in closed form, install, move on. No gradient step anywhere.

Left out because it is specific to Qwen4-35B: hyper-connections, PLE, shared expert, 6-bit packing.
Added: a third split C (whole traces) that takes no part in selection, ridge choice or refit.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .blocks import PrunedMLP, spec_of
from .select import energy_scores, magnitude_scores, random_scores, select_tiles
from .solve import solve_split_half

MODELS = {"qwen": "Qwen/Qwen3.5-0.8B", "granite": "ibm-granite/granite-3.1-1b-a400m-instruct"}


def load(name):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    m = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.bfloat16).cuda().eval()
    return m.requires_grad_(False), tok


def mlp_name(layer):
    return "mlp" if hasattr(layer, "mlp") else "block_sparse_moe"


class _Zero(torch.nn.Module):
    def forward(self, x):
        self.x = x
        return torch.zeros_like(x)


@torch.no_grad()
def layer_inputs(model, ids):
    """Embedding output and the keyword arguments every decoder layer receives (no padding used)."""
    got = {}

    class Stop(Exception):
        pass

    def hook(mod, args, kw):
        got["h"], got["kw"] = args[0], {k: v for k, v in kw.items() if k in ("position_embeddings", "position_ids")}
        raise Stop

    hd = model.model.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model.model(input_ids=ids, use_cache=False)
    except Stop:
        pass
    hd.remove()
    return got["h"], got["kw"]


@torch.no_grad()
def teacher_states(model, splits, bs=32):
    """Teacher hidden states after every layer, per split. Reused by every build on the same corpus."""
    out = {}
    for name, ids in splits.items():
        batches = []
        for s in range(0, len(ids), bs):
            h, kw = layer_inputs(model, ids[s:s + bs].cuda())
            hs = [h.cpu()]
            for lay in model.model.layers:
                h = lay(h, attention_mask=None, **kw)
                hs.append(h.cpu())  # kept in RAM so that two sweeps fit on one 16 GB GPU
            batches.append((hs, kw))
        out[name] = batches
    return out


@torch.no_grad()
def build(model, teacher, *, keep_frac, selector="energy", refit=True, seed=0,
          tile=16, min_live_frac=0.375, beta=0.35, cap=0.5, log=print):
    """Prune `model` in place. Returns per-layer stats. teacher: output of teacher_states (A, B, C)."""
    rs = float(getattr(model.config, "residual_multiplier", 1.0))
    hS = {k: [b[0][0].cuda() for b in bs] for k, bs in teacher.items()}
    stats = []
    for l, lay in enumerate(model.model.layers):
        nm = mlp_name(lay)
        orig = getattr(lay, nm)
        spec = spec_of(orig)
        zero = _Zero()
        setattr(lay, nm, zero)
        X, W, Y, mid = {}, {}, {}, {}
        for k, bs in teacher.items():
            X[k], W[k], Y[k], mid[k] = [], [], [], []
            for i, (hT, kw) in enumerate(bs):
                hm = lay(hS[k][i], attention_mask=None, **kw)  # residual stream just before the MLP write
                x, y = zero.x, orig(zero.x).float()
                if l > 0 and beta > 0:
                    dc = (hT[l + 1].cuda().float() - hm.float()) / rs - y
                    lim = cap * y.norm(dim=-1, keepdim=True).clamp_min(1e-3) / dc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    y = y + beta * dc * lim.clamp_max(1.0)
                w = 1.0 / hm.float().pow(2).mean(-1).sqrt().clamp_min(1e-4)
                X[k].append(x.flatten(0, 1)); W[k].append(w.flatten()); Y[k].append(y.flatten(0, 1)); mid[k].append(hm)

        ab = lambda d: d["A"] + d["B"]
        if keep_frac <= 0:
            keep = torch.zeros(spec.E, spec.C, dtype=torch.bool)
        else:
            sc = {"energy": lambda: energy_scores(spec, ab(X), ab(W)),
                  "magnitude": lambda: magnitude_scores(spec),
                  "random": lambda: random_scores(spec, 1000 * seed + l)}[selector]()
            keep = select_tiles(sc, max(1, round(keep_frac * spec.E * spec.C / tile)), tile=tile,
                                min_live=round(min_live_frac * spec.E) if spec.E > 1 else 0)
        new = PrunedMLP(spec, keep)

        def grams(k, D):
            G = torch.zeros(new.n, new.n, device="cuda"); B = torch.zeros(new.n, spec.d, device="cuda")
            r2 = y2 = 0.0
            for x, w, y in zip(X[k], W[k], Y[k]):
                for s in range(0, len(x), 8192):
                    ph = new.phi(x[s:s + 8192]) * w[s:s + 8192, None]
                    yw = y[s:s + 8192] * w[s:s + 8192, None]
                    r = yw - ph @ D
                    G += ph.T @ ph; B += ph.T @ r
                    r2 += float(r.double().pow(2).sum()); y2 += float(yw.double().pow(2).sum())
            return G, B, r2, y2

        D0 = new.D.float()
        st = dict(layer=l, kept=new.n, live_e=int(new.live.sum()), rel_raw=1.0, rel_chol=1.0, rel_test=1.0, mult=None)
        if new.n:
            GA, BA, _, _ = grams("A", D0)
            GB, BB, r2, y2 = grams("B", D0)
            st["rel_raw"] = (r2 / y2) ** 0.5
            st["rel_chol"] = st["rel_raw"]
            if refit:
                dW, gain, st["mult"] = solve_split_half(GA, BA, GB, BB, r2)
                new.D = (D0 + dW.float()).to(new.D.dtype)
                st["rel_chol"] = (r2 * (1 - gain) / y2) ** 0.5
            _, _, r2, y2 = grams("C", new.D.float())
            st["rel_test"] = (r2 / y2) ** 0.5
        setattr(lay, nm, new)
        for k in teacher:
            hS[k] = [hm + rs * new(x.view_as(hm)) for hm, x in zip(mid[k], X[k])]
        stats.append(st)
    m = lambda key: sum(s[key] for s in stats) / len(stats)
    summ = dict(rel_raw=m("rel_raw"), rel_chol=m("rel_chol"), rel_test=m("rel_test"),
                kept=sum(s["kept"] for s in stats), total=spec.E * spec.C * len(stats),
                active=(spec.top_k or 1) * spec.C * len(stats))
    log(f"  built keep={keep_frac} {selector} refit={refit}: " + " ".join(f"{k}={v:.4g}" for k, v in summ.items()))
    return summ, stats
