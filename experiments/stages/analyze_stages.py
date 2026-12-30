"""Does post-training create the gap between facts and in-context work? Usage: python -m experiments.stages.analyze_stages

Scores: 0 = guessing, 1 = the SAME checkpoint untouched. A test counts for a ladder only if every
checkpoint in it beats guessing by 0.2 untouched, so all stages are judged on the same tests.
Brackets: 95% interval from resampling questions (paired across stages). They do not cover the
choice of calibration text.
"""
import json

import numpy as np

from rcore.paths import RESULTS

OUT = RESULTS / "stages"
KNOW = ("capital", "sciq_closed")
CTX = ("sciq_open", "order", "rule", "lookup", "arith", "csv", "copy", "hop", "word")
CHANCE = dict(capital=1 / 4, sciq_closed=1 / 4, sciq_open=1 / 4, order=1 / 3, rule=1 / 2, lookup=1 / 6, arith=1 / 4, csv=1 / 4, copy=1 / 4, hop=1 / 4, word=1 / 4)
ORDER = ["base", "sft", "dpo", "rlvr1", "instruct"]
MARGIN = 0.2
# The published OLMo-2 1B base is NOT the parent of its SFT checkpoint (weight cosine 0.00), so its ladder starts at SFT.
REF = dict(olmo2="sft")


def ladder(name):
    d = {s: json.loads((OUT / f"{name}_{s}.json").read_text(encoding="utf-8")) for s in ORDER if (OUT / f"{name}_{s}.json").exists()}
    H = {s: {a: {f: np.array(h) for f, h in v["hit"].items()} for a, v in x["runs"].items()} for s, x in d.items()}
    fam = [f for f in KNOW + CTX if all(H[s]["full"][f].mean() - CHANCE[f] >= MARGIN for s in H)]
    return d, H, fam


def share(h, full, fam, ix):
    """Mean over tests of the kept share of above-chance accuracy; both parts use the same resampled questions."""
    v = []
    for f in fam:
        a, b = h[f][ix[f]].mean() - CHANCE[f], full[f][ix[f]].mean() - CHANCE[f]
        v.append(max(0.0, a / max(b, 0.05)))
    return float(np.mean(v))


def boot(H, fam, fn, n=1000):
    rng = np.random.default_rng(0)
    some = next(iter(H.values()))["full"]
    whole = {f: np.arange(len(some[f])) for f in fam}
    b = [fn({f: rng.integers(0, len(some[f]), len(some[f])) for f in fam}) for _ in range(n)]
    return fn(whole), np.percentile(b, [2.5, 97.5])


def main():
    out = {}
    for name in ("granite_moe", "granite_dense", "olmoe", "olmo2"):
        d, H, fam = ladder(name)
        if not H:
            continue
        k, c = [f for f in fam if f in KNOW], [f for f in fam if f in CTX]
        print(f"\n=== {name}  tests counted: {k} | {c}")
        for s in H:
            print(f"  untouched {s:9}", " ".join(f"{f}={H[s]['full'][f].mean():.2f}" for f in KNOW + CTX), " loss", {q: round(v, 2) for q, v in d[s]["info"]["loss"].items()})
        out[name] = dict(tests=fam, rows=[])
        for arm in next(iter(H.values())):
            if arm == "full":
                continue
            for s in H:
                g = lambda ix, s=s: share(H[s][arm], H[s]["full"], c, ix) - share(H[s][arm], H[s]["full"], k, ix)
                gap, (lo, hi) = boot(H, fam, g)
                w = {f: np.arange(len(H[s]["full"][f])) for f in fam}
                row = dict(arm=arm, stage=s, know=share(H[s][arm], H[s]["full"], k, w), ctx=share(H[s][arm], H[s]["full"], c, w), gap=gap, lo=lo, hi=hi, rel=float(np.mean(d[s]["runs"][arm]["rel"])))
                txt = f"  {arm:20}{s:9} facts {row['know']:.2f}  in-context {row['ctx']:.2f}  gap {gap:+.2f} [{lo:+.2f},{hi:+.2f}]  err {row['rel']:.2f}"
                ref = REF.get(name, "base")
                if s not in ("base", ref) and ref in H:
                    z = lambda ix, s=s: g(ix, s) - g(ix, ref)
                    dv, (l2, h2) = boot(H, fam, z)
                    row.update(ref=ref, change=dv, clo=l2, chi=h2)
                    txt += f"   change from {ref} {dv:+.2f} [{l2:+.2f},{h2:+.2f}]"
                print(txt)
                out[name]["rows"].append(row)
        inner(name, H)
    same_tests(out)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def same_tests(out):
    """MoE against dense on the tests that every checkpoint of every ladder can do untouched."""
    L = {n: ladder(n) for n in out}
    fam = [f for f in KNOW + CTX if all(f in x[2] for x in L.values())]
    k, c = [f for f in fam if f in KNOW], [f for f in fam if f in CTX]
    print(f"\n=== all ladders on the same tests: {k} | {c}")
    out["same_tests"] = dict(tests=fam, rows=[])
    for arm in ("energy:reason:1", "energy:reason:0.5", "energy:reason:0.25", "energy:reason:0.125", "random:reason:0.5", "energy:facts:0.5"):
        for n, (_, H, _) in L.items():
            for s in H:
                if arm not in H[s]:
                    continue
                w = {f: np.arange(len(H[s]["full"][f])) for f in fam}
                a, b = (share(H[s][arm], H[s]["full"], q, w) for q in (k, c))
                v, (lo, hi) = boot({s: H[s]}, fam, lambda ix: share(H[s][arm], H[s]["full"], c, ix) - share(H[s][arm], H[s]["full"], k, ix), 400)
                print(f"  {arm:20}{n:14}{s:9} facts {a:.2f}  in-context {b:.2f}  gap {v:+.2f} [{lo:+.2f},{hi:+.2f}]")
                out["same_tests"]["rows"].append(dict(arm=arm, ladder=n, stage=s, know=a, ctx=b, gap=v, lo=lo, hi=hi))


def aligned(name, stage, corpus):
    """Row numbers of the same token in this checkpoint's and the base's calibration text.

    Granite's base and instruct tokenizers split a few strings differently, which shifts everything after them.
    """
    from difflib import SequenceMatcher
    from transformers import AutoTokenizer
    from rcore.stream import calib
    from experiments.stages.run_stages import LADDERS
    a, b = (calib(AutoTokenizer.from_pretrained(LADDERS[name][1][s], local_files_only=True))[corpus] for s in (stage, "base"))
    ia, ib, at = [], [], 0
    for k in "ABC":
        x, y = a[k].flatten().tolist(), b[k].flatten().tolist()
        blocks = [(0, 0, len(x))] if x == y else SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks()
        for i, j, n in blocks:
            if n >= 8:
                ia += range(at + i, at + i + n); ib += range(at + j, at + j + n)
        at += len(x)
    return np.array(ia), np.array(ib)


def inner(name, H):
    """What changed inside: which neurons are picked for reasoning and for facts, and which experts tokens go to."""
    Z = {s: np.load(OUT / f"{name}_{s}.npz") for s in H}
    base = Z.get("base")
    for s, z in Z.items():
        a, b = (np.unpackbits(z[f"keep|energy:{c}:0.5"], axis=1).astype(bool) for c in ("reason", "facts"))
        t = [f"overlap of reasoning and facts neurons {np.logical_and(a, b).sum() / a.sum():.2f} (chance {a.mean():.2f})"]
        if base is not None and s != "base":
            o = np.unpackbits(base["keep|energy:reason:0.5"], axis=1).astype(bool)
            t.append(f"reasoning neurons shared with base {np.logical_and(a, o).sum() / a.sum():.2f}")
        if "route|reason" in z:
            E = int(max(z["route|reason"].max(), z["route|facts"].max())) + 1
            use = {c: np.stack([np.bincount(x.ravel(), minlength=E) / x.shape[0] for x in z[f"route|{c}"]]) for c in ("reason", "facts")}
            p, q = (use[c] / use[c].sum(1, keepdims=True) for c in ("reason", "facts"))
            t.append(f"expert use differs between topics by {0.5 * np.abs(p - q).sum(1).mean():.2f} (0 same, 1 disjoint)")
            if base is not None and s != "base":
                for c in ("reason", "facts"):
                    ia, ib = aligned(name, s, c)
                    x, y = z[f"route|{c}"][:, ia], base[f"route|{c}"][:, ib]
                    t.append(f"{c} tokens keep {(x[..., :, None] == y[..., None, :]).any(-1).mean():.2f} of base experts")
        print(f"  inside {s:9}", "; ".join(t))


if __name__ == "__main__":
    main()
