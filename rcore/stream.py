"""Build and test pruned models with ONE layer on the GPU at a time, so a 7B MoE runs beside other jobs.

Same method as build.py (energy pick, drift-corrected target, split-half ridge). Differences:
  * all arms of a checkpoint move through the layers together; states wait in CPU memory;
  * a norm AFTER the MLP (OLMo-2) is handled by fitting what the block writes after that norm;
  * plain "Question / Answer" text, identical for base and chat checkpoints.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .blocks import MLPSpec, PrunedMLP, spec_of
from .build import _Zero, mlp_name
from .evals import mc_items, two_step_items
from .select import energy_scores, random_scores, select_tiles
from .solve import solve_split_half

DATA = Path(__file__).parents[1] / "data"


class Weights:
    """Tensors by name, one shard open at a time: on Windows every open shard counts against the paging file."""

    def __init__(self, repo):
        self.d = Path(hf_hub_download(repo, "config.json", local_files_only=True)).parent
        self.where, self.name, self.file = {}, None, None
        for f in sorted(self.d.glob("*.safetensors")) or sorted(self.d.glob("pytorch_model*.bin")):
            self.use(f.name)
            self.where.update({k: f.name for k in self.file.keys()})

    def use(self, name):
        if name != self.name:
            self.file = None
            f = self.d / name
            self.file = torch.load(f, map_location="cpu", mmap=True, weights_only=True) if f.suffix == ".bin" else safe_open(f, "pt")
            self.name = name

    def get(self, k):
        self.use(self.where[k])
        return self.file[k] if isinstance(self.file, dict) else self.file.get_tensor(k)


class Streamed:
    """Config, tokenizer, embeddings and head on the GPU; decoder layers are read from disk on demand."""

    def __init__(self, repo):
        d = Path(hf_hub_download(repo, "config.json", local_files_only=True)).parent
        self.tok = AutoTokenizer.from_pretrained(d)
        self.cfg = AutoConfig.from_pretrained(d)
        self.files = Weights(repo)
        self.where = self.files.where
        with torch.device("meta"):
            self.m = AutoModelForCausalLM.from_config(self.cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        self.rot = type(self.m.model.rotary_emb)(config=self.cfg).cuda()
        self.emb = self.get("model.embed_tokens.weight")
        self.head = self.get("lm_head.weight") if "lm_head.weight" in self.where else self.emb
        self.norm = self.m.model.norm
        self.norm.load_state_dict({"weight": self.get("model.norm.weight")}, assign=True)
        self.L = self.cfg.num_hidden_layers
        self.rs = float(getattr(self.cfg, "residual_multiplier", 1.0))

    def get(self, k):
        return self.files.get(k).to("cuda", torch.bfloat16)

    def layer(self, l):
        lay, p, sd = self.m.model.layers[l], f"model.layers.{l}.", {}
        for k in lay.state_dict():
            if p + k in self.where:
                sd[k] = self.get(p + k)
            elif k.startswith("mlp.experts."):  # OLMoE stores each expert on its own
                g = lambda e, n: self.get(f"{p}mlp.experts.{e}.{n}.weight")
                E = range(self.cfg.num_experts)
                sd[k] = torch.stack([g(e, "down_proj") if "down" in k else torch.cat([g(e, "gate_proj"), g(e, "up_proj")]) for e in E])
            else:
                old = {"router.weight": "router.layer.weight", "experts.gate_up_proj": "input_linear.weight", "experts.down_proj": "output_linear.weight"}
                sd[k] = self.get(p + "block_sparse_moe." + old[k.removeprefix("block_sparse_moe.")])
        lay.load_state_dict(sd, assign=True)
        return lay.requires_grad_(False)

    def drop(self, l):
        self.m.model.layers[l].to("meta")

    def embed(self, ids):
        return self.emb[ids.cuda()] * float(getattr(self.cfg, "embedding_multiplier", 1.0))

    def logits(self, h):
        return (self.norm(h) @ self.head.T).float() / float(getattr(self.cfg, "logits_scaling", 1.0))


def qa(q):
    return f"Question: {q}\nAnswer:"


def calib(tok, T=384):
    """{corpus: {A,B,C: ids}}; both corpora get the same number of rows."""
    raw = json.loads((DATA / "common.json").read_text(encoding="utf-8"))
    out = {c: {} for c in raw}
    for k in "ABC":
        for c in raw:
            s = [t for q, a in raw[c][k] for t in tok(f"{qa(q)} {a}\n\n", add_special_tokens=False)["input_ids"]]
            out[c][k] = torch.tensor(s[:len(s) // T * T]).view(-1, T)
        n = min(len(out[c][k]) for c in raw)
        for c in raw:
            out[c][k] = out[c][k][:n]
    return out


class Tests:
    """Each row is one item: prompt, then every answer option; options cannot see each other."""

    def __init__(self, tok, shots, n=200, max_cells=24_000):
        self.items = mc_items(n) | two_step_items(n)
        extra = mc_items(40, seed=1234) | two_step_items(40, seed=1234)
        pre = {}
        for f in self.items:
            seen = {q for q, _, _ in self.items[f]}
            ex = [x for x in extra[f] if x[0] not in seen][:shots.get(f, 0)]
            pre[f] = "".join(f"{qa(q)} {o[g]}\n\n" for q, o, g in ex)
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        rows = [(f, i, enc(pre[f] + qa(q)), [enc(" " + o) for o in opts]) for f, its in self.items.items() for i, (q, opts, _) in enumerate(its)]
        size = lambda r: len(r[2]) + sum(map(len, r[3]))
        rows.sort(key=size)
        self.batches, cur = [], []
        for r in rows:
            if cur and size(r) * (len(cur) + 1) > max_cells:
                self.batches.append(self._pack(cur)); cur = []
            cur.append(r)
        self.batches.append(self._pack(cur))
        self.tokens = sum(map(size, rows))

    @staticmethod
    def _pack(rows):
        L = max(len(p) + sum(map(len, o)) for _, _, p, o in rows)
        ids, pos, seg = (torch.zeros(len(rows), L, dtype=torch.long) for _ in range(3))
        seg -= 1  # -1 padding, 0 prompt, 1.. options
        src, tgt, owner = [], [], []
        for r, (_, _, p, opts) in enumerate(rows):
            n = len(p)
            ids[r, :n], pos[r, :n], seg[r, :n] = torch.tensor(p), torch.arange(n), 0
            at = n
            for j, o in enumerate(opts):
                m = len(o)
                ids[r, at:at + m], pos[r, at:at + m], seg[r, at:at + m] = torch.tensor(o), torch.arange(n, n + m), j + 1
                src += [(r, n - 1)] + [(r, at + t) for t in range(m - 1)]
                tgt += o
                owner += [(r, j)] * m
                at += m
        return dict(ids=ids, pos=pos, seg=seg, src=torch.tensor(src), tgt=torch.tensor(tgt), owner=torch.tensor(owner), key=[(f, i, len(o)) for f, i, _, o in rows])

    @staticmethod
    def mask(seg):
        L = seg.shape[1]
        k, q = seg[:, None, :], seg[:, :, None]
        ok = ((k == 0) | (k == q)) & (k >= 0) & torch.ones(L, L, dtype=torch.bool, device=seg.device).tril()
        return (ok | torch.eye(L, dtype=torch.bool, device=seg.device))[:, None]

    def score(self, S, states):
        hit, self.totals = {f: [0] * len(v) for f, v in self.items.items()}, {}
        for b, h in zip(self.batches, states):
            s = b["src"].cuda()
            hs = h.cuda()[s[:, 0], s[:, 1]]
            lp = torch.cat([S.logits(x).log_softmax(-1).gather(1, t.cuda()[:, None])[:, 0] for x, t in zip(hs.split(512), b["tgt"].split(512))])
            tot = torch.full((len(b["key"]), 8), -1e9, device="cuda")
            for r, (_, _, n) in enumerate(b["key"]):
                tot[r, :n] = 0
            o = b["owner"].cuda()
            tot.index_put_((o[:, 0], o[:, 1]), lp, accumulate=True)
            self.totals.update({(f, i): t[:n].tolist() for (f, i, n), t in zip(b["key"], tot)})
            for (f, i, _), j in zip(b["key"], tot.argmax(1).tolist()):
                hit[f][i] = int(j == self.items[f][i][2])
        return hit


def split_norm(lay):
    """(function applied to the MLP output, its scale vector). Identity unless the norm follows the MLP."""
    n = getattr(lay, "post_feedforward_layernorm", None)
    if n is None:
        return (lambda y: y), None
    g = n.weight.float()
    return n, torch.where(g < 0, -1.0, 1.0) * g.abs().clamp_min(1e-3 * g.abs().max())


@torch.no_grad()
def prune(spec, gamma, X, HM, HT, orig, post, rs, *, frac, selector, first, seed, tile=16, min_live_frac=0.375, beta=0.35, cap=0.5):
    """One layer of one arm. X, HM, HT: {split: (N, d)}: MLP input, stream before the write, teacher stream after it."""
    W, V, Y = {}, {}, {}
    for k in X:
        ys = []
        vs = []
        for x, hm, ht in zip(X[k].split(16384), HM[k].split(16384), HT[k].split(16384)):
            y = orig(x[None])[0].float()
            z = post(y)
            vs.append((y.pow(2).mean(-1) + 1e-6).rsqrt() if gamma is not None else torch.ones(len(y), device="cuda"))
            if not first:
                dc = (ht.float() - hm.float()) / rs - z
                lim = cap * z.norm(dim=-1, keepdim=True).clamp_min(1e-3) / dc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                z = z + beta * dc * lim.clamp_max(1.0)
            ys.append(z)
        Y[k] = torch.cat(ys)
        W[k] = 1.0 / HM[k].float().pow(2).mean(-1).sqrt().clamp_min(1e-4)
        V[k] = W[k] * torch.cat(vs)  # weight on the neuron side: includes the teacher's norm factor
    if gamma is not None:
        spec = MLPSpec(spec.G, spec.U, spec.D.float() * gamma, spec.router, spec.top_k, spec.norm)
    sc = energy_scores(spec, [X["A"], X["B"]], [V["A"], V["B"]]) if selector == "energy" else random_scores(spec, seed)
    keep = select_tiles(sc, max(1, round(frac * spec.E * spec.C / tile)), tile=tile, min_live=round(min_live_frac * spec.E) if spec.E > 1 else 0)
    new = PrunedMLP(spec, keep)

    def grams(k, D, full=True):
        G = torch.zeros(new.n, new.n, device="cuda") if full else None
        B = torch.zeros(new.n, spec.d, device="cuda")
        r2 = y2 = 0.0
        for x, w, v, y in zip(X[k].split(8192), W[k].split(8192), V[k].split(8192), Y[k].split(8192)):
            ph, yw = new.phi(x) * v[:, None], y * w[:, None]
            r = yw - ph @ D
            if full:
                G += ph.T @ ph; B += ph.T @ r
            r2 += float(r.double().pow(2).sum()); y2 += float(yw.double().pow(2).sum())
        return G, B, r2, y2

    D0 = new.D.float()
    GA, BA, _, _ = grams("A", D0)
    GB, BB, r2, _ = grams("B", D0)
    dW, _, mult = solve_split_half(GA, BA, GB, BB, r2)
    del GA, GB
    D = D0 + dW.float()
    _, _, r2, y2 = grams("C", D, full=False)
    new.D = (D / gamma if gamma is not None else D).to(torch.bfloat16)
    return new, keep, (r2 / y2) ** 0.5


@torch.no_grad()
def run(repo, arms, shots, log=print, max_layers=None):
    """arms: [(selector, corpus, frac)]. Returns {arm or 'full': dict(hit, rel, keep)}, router use, info."""
    S = Streamed(repo)
    cal, T = calib(S.tok), Tests(S.tok, shots)
    corp = sorted({a[1] for a in arms})
    rows = {c: torch.cat([cal[c][k] for k in "ABC"]) for c in corp}
    cut = {c: [len(cal[c][k]) for k in "ABC"] for c in corp}
    pos_c = S.rot(S.emb[:1, None], torch.arange(rows[corp[0]].shape[1])[None].cuda()) if corp else None
    hT = {c: S.embed(r).cpu() for c, r in rows.items()}
    hS = {a: hT[a[1]] for a in arms}
    e0 = [S.embed(b["ids"]).cpu() for b in T.batches]
    ev = {a: e0 for a in ["full", *arms]}
    out = {a: dict(rel=[], keep=[]) for a in ["full", *arms]}
    use = {c: [] for c in corp}
    for l in range(S.L if max_layers is None else max_layers):
        lay = S.layer(l)
        nm = mlp_name(lay)
        orig, zero, spec = getattr(lay, nm), _Zero(), spec_of(getattr(lay, nm))
        post, gamma = split_norm(lay)
        setattr(lay, nm, zero)

        def mid(h, bs=16):  # calibration rows: stream before the MLP write, and the MLP input
            a, b = [], []
            for x in h.split(bs):
                a.append(lay(x.cuda(), attention_mask=None, position_embeddings=pos_c)); b.append(zero.x)
            return torch.cat(a), torch.cat(b)

        def ev_step(states, mlp):
            res = []
            for b, h in zip(T.batches, states):
                m = lay(h.cuda(), attention_mask=T.mask(b["seg"].cuda()), position_embeddings=S.rot(h[:1, :1].cuda(), b["pos"].cuda()))
                res.append((m + S.rs * post(mlp(zero.x))).cpu())
            return res

        nxt = {}
        for c in corp:
            hm, x = mid(hT[c])
            nxt[c] = torch.cat([m + S.rs * post(orig(q)) for m, q in zip(hm.split(16), x.split(16))]).cpu()
            if spec.router is not None:
                use[c].append(spec.probs(x.flatten(0, 1)).topk(spec.top_k, -1).indices.to(torch.uint8).cpu())
        ev["full"] = ev_step(ev["full"], orig)
        for a in arms:
            sel, c, frac = a
            hm, x = mid(hS[a])
            ix = lambda t: dict(zip("ABC", (p.flatten(0, 1).cuda() for p in t.split(cut[c]))))
            new, keep, rel = prune(spec, gamma, ix(x), ix(hm), ix(nxt[c]), orig, post, S.rs, frac=frac, selector=sel, first=l == 0, seed=l)
            hS[a] = torch.cat([m + S.rs * post(new(q)) for m, q in zip(hm.split(16), x.split(16))]).cpu()
            ev[a] = ev_step(ev[a], new)
            out[a]["rel"].append(rel); out[a]["keep"].append(keep)
            del new, hm, x
        hT = nxt
        setattr(lay, nm, orig)
        S.drop(l)
        del lay, orig, spec, zero
        torch.cuda.empty_cache()
        log(f"  layer {l}: " + " ".join(f"{out[a]['rel'][-1]:.3f}" for a in arms), flush=True)
    for a in out:
        out[a]["hit"] = T.score(S, ev[a])
    # sanity number: loss of the untouched model on the calibration text
    lm = {}
    for c in corp:
        h, y = hT[c][-8:, :-1].flatten(0, 1).cuda(), rows[c][-8:, 1:].flatten().cuda()
        lm[c] = float(torch.cat([torch.nn.functional.cross_entropy(S.logits(a), b, reduction="none") for a, b in zip(h.split(512), y.split(512))]).mean())
    info = dict(E=S.cfg.to_dict().get("num_experts") or S.cfg.to_dict().get("num_local_experts") or 1, test_tokens=T.tokens, fit_rows=cut, loss=lm)
    return out, use, info
