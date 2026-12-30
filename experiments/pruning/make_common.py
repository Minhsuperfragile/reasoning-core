"""One calibration text for every checkpoint: Qwen's old answers (Qwen is in none of the compared ladders), as plain Q/A.

Tool prompts are dropped. Splits A/B/C stay as they were. Usage: python -m experiments.pruning.make_common
"""
import json
import re

import torch
from transformers import AutoTokenizer

from rcore.paths import ROOT

HERE = ROOT
if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    data = torch.load(HERE / "data/corpus_qwen.pt")
    out = {}
    for corp in ("reason", "facts"):
        out[corp] = {}
        for k, ids in data[corp].items():
            text = tok.decode(ids.flatten().tolist())
            qa = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>\s*<\|im_start\|>assistant\n(.*?)<\|im_end\|>", text, re.S)
            qa = [(q.strip(), re.sub(r"<think>.*?</think>", "", a, flags=re.S).strip()) for q, a in qa]
            out[corp][k] = [x for x in qa if "tool_call" not in x[1] and "with the tool" not in x[0]]
    (HERE / "data/common.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print({c: {k: (len(v), sum(len(q) + len(a) for q, a in v)) for k, v in d.items()} for c, d in out.items()})
    print(out["reason"]["A"][0], out["facts"]["A"][0], sep="\n---\n")
