"""Prune every checkpoint of a post-training ladder the same way. Finished checkpoints are skipped.

python -m experiments.stages.run_stages granite_moe                 whole ladder
python -m experiments.stages.run_stages --probe olmo2               untouched models only, to see which tests each stage can do
Neurons kept are counted in units of what ONE token uses (MoE: top-k experts; dense: all neurons).
"""
import json
import sys
import time

import numpy as np
import torch

from rcore import stream
from rcore.paths import RESULTS

OUT = RESULTS / "stages"
G, A = "ibm-granite/granite-3.1-", "allenai/"
LADDERS = {
    "granite_moe": (8 / 32, {"base": G + "1b-a400m-base", "instruct": G + "1b-a400m-instruct"}),
    "granite_dense": (1.0, {"base": G + "2b-base", "instruct": G + "2b-instruct"}),
    "olmo2": (1.0, {"base": A + "OLMo-2-0425-1B", "sft": A + "OLMo-2-0425-1B-SFT", "dpo": A + "OLMo-2-0425-1B-DPO",
                    "rlvr1": A + "OLMo-2-0425-1B-RLVR1", "instruct": A + "OLMo-2-0425-1B-Instruct"}),
    "olmoe": (8 / 64, {"base": A + "OLMoE-1B-7B-0125", "sft": A + "OLMoE-1B-7B-0125-SFT", "dpo": A + "OLMoE-1B-7B-0125-DPO",
                       "instruct": A + "OLMoE-1B-7B-0125-Instruct"}),
}
SHOTS = {}  # worked examples did not help the untouched models (see --probe)
ARMS = [("energy", "reason", 1.0), ("energy", "reason", 0.5), ("energy", "reason", 0.25), ("energy", "facts", 0.5), ("random", "reason", 0.5),
        ("energy", "reason", 0.125), ("energy", "facts", 0.25)]


def main():
    probe = "--probe" in sys.argv
    torch.cuda.set_per_process_memory_fraction(0.55)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in [a for a in sys.argv[1:] if not a.startswith("-")]:
        name, _, only = name.partition(":")
        active, stages = LADDERS[name]
        for stage, repo in stages.items():
            path = OUT / f"{name}_{stage}.json"
            if (only and stage != only) or (path.exists() and not probe):
                continue
            if probe:
                for sh in (SHOTS,):
                    t = time.time()
                    o, _, info = stream.run(repo, [], sh, log=lambda *a, **k: None)
                    print(name, stage, {f: round(sum(h) / len(h), 2) for f, h in o["full"]["hit"].items()}, f"{time.time() - t:.0f}s", flush=True)
                continue
            t = time.time()
            arms = [(s, c, m * active) for s, c, m in ARMS if m < 1 or active < 1]
            print(f"== {name} {stage}: {len(arms)} arms", flush=True)
            half = 4  # states wait in CPU memory, so at most four arms per pass
            res, keep, route = {}, {}, {}
            for s in range(0, len(arms), half):
                o, use, info = stream.run(repo, arms[s:s + half], SHOTS)
                for a, v in o.items():
                    if a == "full" and "full" in res:
                        continue
                    k = "full" if a == "full" else f"{a[0]}:{a[1]}:{a[2] / active:g}"
                    res[k] = dict(hit=v["hit"], rel=v["rel"])
                    if v["keep"]:
                        keep[k] = np.packbits(np.stack(v["keep"]).reshape(len(v["keep"]), -1), axis=1)
                route.update({c: torch.stack(u).numpy() for c, u in use.items() if u})
            np.savez_compressed(OUT / f"{name}_{stage}.npz", **{f"keep|{k}": v for k, v in keep.items()}, **{f"route|{c}": v for c, v in route.items()})
            path.write_text(json.dumps(dict(repo=repo, active=active, info=info, secs=time.time() - t, runs=res)), encoding="utf-8")
            print(f"== {name} {stage} done in {time.time() - t:.0f}s loss {info['loss']}", {k: {f: round(sum(h) / len(h), 2) for f, h in v["hit"].items()} for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
