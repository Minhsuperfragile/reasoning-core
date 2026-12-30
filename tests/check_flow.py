"""Engine against numerical derivatives on tiny random models (dense Granite, MoE OLMoE), with some neurons already removed.

Usage: python tests/check_flow.py [granite|olmoe]
"""
import sys
import tempfile
from pathlib import Path

import torch
from transformers import GraniteConfig, GraniteForCausalLM, OlmoeConfig, OlmoeForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcore import flow, stream  # noqa: E402

stream.hf_hub_download = lambda repo, f, **k: str(Path(repo) / f)
stream.AutoTokenizer = type("T", (), {"from_pretrained": staticmethod(lambda d: None)})
stream.Streamed.get = lambda self, k: self.files.get(k).to("cuda", torch.float64)
stream.Streamed.logits = lambda self, h: (self.norm(h) @ self.head.T) / float(getattr(self.cfg, "logits_scaling", 1.0))
torch.multinomial = lambda p, n: p.argmax(-1, keepdim=True)  # fixed targets, so the second score can be checked too
torch.set_default_dtype(torch.float64)
torch.Tensor.float = torch.Tensor.double  # the engine works in single precision; the check needs more
base = dict(vocab_size=50, hidden_size=16, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
MODELS = {"granite": (GraniteForCausalLM, GraniteConfig(**base, intermediate_size=12, residual_multiplier=.5, logits_scaling=.5)),
          "olmoe": (OlmoeForCausalLM, OlmoeConfig(**base, intermediate_size=6, num_experts=5, num_experts_per_tok=2))}


class Tok:
    def __call__(self, s, **k):
        return {"input_ids": [ord(c) % 50 for c in s]}


for name, (cls, cfg) in MODELS.items():
    if sys.argv[1:] and name not in sys.argv[1:]:
        continue
    torch.manual_seed(0)
    cfg._experts_implementation = "eager"  # the grouped product has no double precision
    hf = cls(cfg).to(torch.float64)
    for p in hf.parameters():
        torch.nn.init.normal_(p, std=.35)
    for n, p in hf.named_parameters():
        if "norm" in n:
            torch.nn.init.ones_(p)
    with tempfile.TemporaryDirectory() as d:
        hf.save_pretrained(d)
        torch.float32 = torch.float = torch.float64  # normalisation and routing ask for single precision by name
        for hold in (0, 5):
            M = flow.Flow(d, hold)
            M.keep_ram = True
            B = flow.rows(Tok(), [("abcdef", "ghij"), ("klmno", "pqr"), ("stuvwxyz", "abc")], [0, 1, 1], 24)
            hs, far = M.run(B, [None])[0], 0.
            with torch.no_grad():
                for b, h in zip(B, hs):
                    for r in range(len(b["ids"])):
                        n = int((b["seg"][r] == 0).sum())
                        want = hf(b["ids"][r:r + 1, :n]).logits[0]
                        far = max(far, float((M.logits(h[r, :n]).cpu() - want).abs().max() / want.abs().max()))
            print(name, hold, f"forward against Hugging Face: relative difference {far:.1e}")
            assert far < 1e-5  # rotary angles were built in single precision
            M.mean_acts(B)
            keep = torch.rand(M.L, M.E, M.C, generator=torch.Generator().manual_seed(3)) > .4
            teacher = M.run(B, [None], take=flow.at_src)[0]
            r = M.score(B, [keep, None], 2, "kl", teacher)
            assert float(r[1]["value"].abs().max()) < 1e-12 and float(r[1]["first"].abs().max()) < 1e-12  # nothing removed: KL and its slope are 0
            act, gate = flow.Mlp.act, {}

            def soft(self, x, e):
                a = act(self, x, e)
                return self.mu[e] + (a - self.mu[e]) * gate[id(self)][e] if id(self) in gate else a
            flow.Mlp.act = soft

            def loss(l, e, c, dm):
                w = M.open(l).mlp_
                g = torch.ones(M.E, M.C, device="cuda"); g[e, c] += dm
                gate[id(w)] = g
                kl, lp = torch.zeros(2), []
                for b, h, h0 in zip(B, M.run(B, [keep], take=flow.at_src)[0], teacher):
                    lq, l0 = M.logits(h).log_softmax(-1), M.logits(h0).log_softmax(-1)
                    kl.index_add_(0, b["task"][b["src"][:, 0]], (l0.exp() * (l0 - lq)).sum(-1).cpu())
                    row = torch.zeros(len(b["ids"])).index_add_(0, b["src"][:, 0], lq.gather(1, ref[id(b)])[:, 0].cpu())
                    lp += list(zip(b["task"].tolist(), row.tolist()))
                gate.clear()
                return kl / torch.tensor([1., 2.]), lp
            ref = {id(b): M.logits(h).argmax(-1, keepdim=True) for b, h in zip(B, M.run(B, [keep], take=flow.at_src)[0])}
            if hold:  # numerical part needs the layers to stay in memory
              for h_ in (1e-2, 1e-3):
                worst = [0., 0.]
                pick = keep.nonzero()[torch.randperm(int(keep.sum()), generator=torch.Generator().manual_seed(1))[:25]].tolist()
                for l, e, c in pick:
                    (k1, p1), (k0, p0) = loss(l, e, c, h_), loss(l, e, c, -h_)
                    f = -(k1 - k0) / (2 * h_)
                    s = torch.zeros(2)
                    for (t, a), (_, b_) in zip(p1, p0):
                        s[t] += .5 * ((a - b_) / (2 * h_)) ** 2
                    s /= torch.tensor([1., 2.])
                    worst[0] = max(worst[0], float((r[0]["first"][:, l, e, c] - f).abs().max() / r[0]["first"].abs().max()))
                    worst[1] = max(worst[1], float((r[0]["second"][:, l, e, c] - s).abs().max() / r[0]["second"].abs().max()))
                print(f"{name} step {h_}: largest relative error, slope {worst[0]:.1e}, squared {worst[1]:.1e}")
                assert max(worst) < 40 * h_ ** 2 + 1e-6  # the error must shrink with the square of the step
                assert all((old[k] - r[0][k]).abs().max() < 1e-9 for k in ("first", "second")), "streamed and held results differ"
            old = r[0]
            flow.Mlp.act = act
            torch.manual_seed(5)
            keep_state = keep
            del M
        print(name, "ok")
