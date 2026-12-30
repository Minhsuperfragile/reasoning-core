"""Build and evaluate pruned models. One JSON per run in results/, finished runs are skipped.

python -m experiments.pruning.run_sweep --model qwen --runs energy:reason:1:0 random:reason:1:0 --keep 0.5 0.25
A run is selector:corpus:refit:seed. Use --dense for the untouched model.
"""
import argparse
import json
import time

import torch

from rcore.build import build, load, mlp_name, teacher_states
from rcore.evals import chance, mc_items, run_gen, run_mc
from rcore.paths import ROOT

HERE = ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--keep", nargs="*", type=float, default=[])
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--tokens-frac", type=float, default=1.0, help="use only this share of the A and B rows")
    ap.add_argument("--vram", type=float, default=0.7, help="share of GPU memory this process may use")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.vram)  # spilling into shared RAM is far slower than recomputing
    model, tok = load(a.model)
    items = mc_items()
    layers = model.model.layers
    orig = [getattr(l, mlp_name(l)) for l in layers]
    data = torch.load(HERE / f"data/corpus_{a.model}.pt")

    def evaluate(tag, info, stats):
        t = time.time()
        acc, hit = run_mc(model, tok, items)
        gen, rows = run_gen(model, tok)
        (HERE / f"results/{tag}.json").write_text(json.dumps(
            dict(tag=tag, model=a.model, **info, acc=acc, chance=chance(items), gen=gen, hit=hit, layers=stats, samples=rows), ensure_ascii=False), encoding="utf-8")
        print(f"{tag} eval {time.time() - t:.0f}s", {k: round(v, 2) for k, v in {**acc, **gen}.items()}, flush=True)

    if a.dense:
        evaluate(f"{a.model}_dense", dict(selector="dense", corpus="-", refit=False, seed=0, keep_frac=1.0), [])
    cache = {}
    for run in a.runs:
        sel, corp, refit, seed = run.split(":")
        for kf in a.keep:
            tag = f"{a.model}_{sel}_{corp}_r{refit}_s{seed}_k{kf:g}" + (f"_t{a.tokens_frac:g}" if a.tokens_frac < 1 else "")
            if (HERE / f"results/{tag}.json").exists():
                continue
            if corp not in cache:
                cache.clear()
                cut = lambda k, v: v if k == "C" else v[:max(1, round(len(v) * a.tokens_frac))]
                cache[corp] = teacher_states(model, {k: cut(k, v) for k, v in data[corp].items()})
            t = time.time()
            summ, stats = build(model, cache[corp], keep_frac=kf, selector=sel, refit=refit == "1", seed=int(seed))
            evaluate(tag, dict(selector=sel, corpus=corp, refit=refit == "1", seed=int(seed), keep_frac=kf,
                               tokens_frac=a.tokens_frac, build_s=time.time() - t, **summ), stats)
            for l, m in zip(layers, orig):
                setattr(l, mlp_name(l), m)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
