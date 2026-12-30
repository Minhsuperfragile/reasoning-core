"""Streamed scores against plain Hugging Face, option by option. Usage: python tests/check_stream.py REPO"""
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcore import stream  # noqa: E402

repo = sys.argv[1]
torch.cuda.set_per_process_memory_fraction(0.55)
t0 = time.time()
S = stream.Streamed(repo)
T = stream.Tests(S.tok, {"order": 2, "hop": 1}, n=3)
with torch.no_grad():
    st = [S.embed(b["ids"]) for b in T.batches]
    for l in range(S.L):
        lay = S.layer(l)
        st = [lay(h, attention_mask=T.mask(b["seg"].cuda()), position_embeddings=S.rot(h[:1, :1], b["pos"].cuda())) for b, h in zip(T.batches, st)]
        S.drop(l)
    T.score(S, st)
    print(f"streamed {time.time() - t0:.0f}s", flush=True)
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    d, same, n = [], 0, 0
    enc = lambda s: S.tok(s, add_special_tokens=False)["input_ids"]
    for b in T.batches:
        for r, (f, i, _) in enumerate(b["key"]):
            if f == "capital" and i > 5:
                continue
            p = b["ids"][r][b["seg"][r] == 0].tolist()
            want = []
            for o in T.items[f][i][1]:
                y = enc(" " + o)
                lp = m(torch.tensor([p + y]).cuda()).logits[0, len(p) - 1:-1].float().log_softmax(-1)
                want.append(float(lp.gather(1, torch.tensor(y).cuda()[:, None]).sum()))
            got = T.totals[f, i]
            d += [abs(a - b_) for a, b_ in zip(got, want)]
            same += max(range(len(got)), key=got.__getitem__) == max(range(len(want)), key=want.__getitem__); n += 1
d = torch.tensor(d)
print(f"{repo}: |logp diff| median {d.median():.3f} max {d.max():.3f}; same choice {same}/{n}; test tokens {T.tokens}")
