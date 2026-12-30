"""Tables and figure from results/*.json. Usage: python -m experiments.pruning.analyze"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rcore.evals import CTX, KNOW  # noqa: E402
from rcore.paths import ROOT  # noqa: E402

HERE = ROOT
MIN_MARGIN = 0.2  # a family counts only if the untouched model beats chance by this much
ARMS = {("energy", "reason", True): "energy, reasoning traces", ("energy", "wiki", True): "energy, Wikipedia",
        ("energy", "facts", True): "energy, facts in chat",
        ("magnitude", "reason", True): "weight size", ("random", "reason", True): "random",
        ("energy", "reason", False): "energy, no refit"}


def load(model):
    R = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((HERE / "results").glob(f"{model}_*.json"))]
    dense = next(r for r in R if r["selector"] == "dense")
    return dense, [r for r in R if r["selector"] != "dense"]


def scores(r, dense, rng=None):
    """Share of the untouched model's above-chance accuracy that is left: (facts, in-context)."""
    out = {}
    for name, fams in (("know", KNOW), ("ctx", CTX)):
        v = []
        for f in fams:
            c, d = dense["chance"][f], dense["acc"][f]
            if d - c >= MIN_MARGIN:
                h = np.array(r["hit"][f])
                a = h[rng.integers(0, len(h), len(h))].mean() if rng is not None else h.mean()
                # Below-chance scores are an answer bias, not negative ability (csv falls to 0.07), so floor at 0.
                v.append(max(0.0, (a - c) / (d - c)))
        out[name] = float(np.mean(v))
    return out


def ci(fn, n=1000):
    rng = np.random.default_rng(0)
    b = [fn(rng) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def rank(v):
    v = np.asarray(v, float)
    return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])


def main():
    summary = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for row, (model, title) in enumerate((("qwen", "Qwen3.5-0.8B (dense)"), ("granite", "Granite-3.1-1B-A400M (MoE, 8 of 32 experts)"))):
        dense, R = load(model)
        used = [f for f in KNOW + CTX if dense["acc"][f] - dense["chance"][f] >= MIN_MARGIN]
        print(f"\n=== {title}\nuntouched:", {k: round(v, 2) for k, v in dense["acc"].items()}, {k: round(v, 2) for k, v in dense["gen"].items()})
        print("families counted:", used)
        print(f"{'arm':26}{'keep%':>7}{'x active':>9}{'rel_chol':>9}{'rel_test':>9}{'facts':>7}{'in-ctx':>7}{'ctx-facts [95% CI]':>22}   cap right/abst/wrong/degen  call trust")
        R.sort(key=lambda r: (list(ARMS).index((r["selector"], r["corpus"], r["refit"])), r["seed"], -r["keep_frac"]))
        for r in R:
            r["s"] = scores(r, dense)
            lo, hi = ci(lambda g: (lambda s: s["ctx"] - s["know"])(scores(r, dense, g)))
            g = r["gen"]
            print(f"{ARMS[r['selector'], r['corpus'], r['refit']] + (' s1' if r['seed'] else ''):26}{100 * r['keep_frac']:7.2f}{r['kept'] / r['active']:9.2f}{r['rel_chol']:9.3f}{r['rel_test']:9.3f}"
                  f"{r['s']['know']:7.2f}{r['s']['ctx']:7.2f}{r['s']['ctx'] - r['s']['know']:+8.2f} [{lo:+.2f},{hi:+.2f}]"
                  f"   {g['cap_right']:.2f}/{g['cap_abstain']:.2f}/{g['cap_wrong']:.2f}/{g['cap_degenerate']:.2f}   {g['tool_call']:.2f}  {g['tool_trust']:.2f}")
        # Errors are comparable only on the same test traces, so the Wikipedia and facts arms are left out.
        ref = [r for r in R if r["corpus"] == "reason" and r["kept"]]
        main_ = [r for r in ref if r["selector"] == "energy" and r["refit"]]
        lx, ly = np.log([r["kept"] for r in main_]), np.log([r["rel_test"] for r in main_])
        fit = np.polyfit(lx, ly, 1)
        r2 = 1 - ((ly - np.polyval(fit, lx)) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
        # Does error predict ability once the number of kept neurons is fixed? Rank within each keep level.
        x, y = [], []
        for k in sorted({r["keep_frac"] for r in ref}):
            g = [r for r in ref if r["keep_frac"] == k]
            if len(g) >= 4:
                a, b = rank([r["rel_test"] for r in g]), rank([r["s"]["ctx"] for r in g])
                x += list(a - a.mean()); y += list(b - b.mean())
        within = float(np.corrcoef(x, y)[0, 1]) if x else float("nan")
        allr = float(np.corrcoef(rank([r["rel_test"] for r in ref]), rank([r["s"]["ctx"] for r in ref]))[0, 1])
        print(f"power law rel_test ~ kept^{fit[0]:.2f}, R2={r2:.3f} | rank corr(error, in-context): all {allr:+.2f}, same budget {within:+.2f}")
        summary[model] = dict(exponent=float(fit[0]), r2=float(r2), corr_all=allr, corr_same_budget=within,
                              runs=[{k: r[k] for k in ("selector", "corpus", "refit", "seed", "keep_frac", "kept", "active", "rel_chol", "rel_test", "acc", "gen", "s")} for r in R])

        for (sel, corp, refit), color in zip(ARMS, ("#1f5fbf", "#1d9a6c", "#7b4fb5", "#c98a00", "#8a8a8a", "#c0392b")):
            g = sorted((r for r in R if (r["selector"], r["corpus"], r["refit"], r["seed"]) == (sel, corp, refit, 0) and r["kept"]), key=lambda r: r["keep_frac"])
            if not g:
                continue
            k = [100 * r["keep_frac"] for r in g]
            lab = ARMS[sel, corp, refit]
            axes[row, 0].plot(k, [r["s"]["ctx"] for r in g], "o-", color=color, label=lab)
            if (sel, corp, refit) == ("energy", "reason", True):
                axes[row, 1].plot(k, [r["s"]["ctx"] for r in g], "o-", color=color, label="in-context tasks")
                axes[row, 1].plot(k, [r["s"]["know"] for r in g], "s--", color="#c0392b", label="facts from memory")
                axes[row, 1].plot(k, [r["gen"]["cap_abstain"] for r in g], "^:", color="#555555", label="says 'I don't know' (capitals)")
            if corp == "reason":
                axes[row, 2].scatter([r["rel_test"] for r in g], [r["s"]["ctx"] for r in g], color=color, s=28)
        for c, (t, xl) in enumerate((("In-context tasks, by how neurons are picked", "neurons kept, %"), ("Energy pick: facts against in-context", "neurons kept, %"),
                                     ("In-context against error (colours as on the left)", "relative error on unseen traces"))):
            ax = axes[row, c]
            if c < 2:
                ax.set_xscale("log", base=2); ax.set_xticks([3.125, 6.25, 12.5, 25, 50]); ax.set_xticklabels(["3", "6", "12.5", "25", "50"])
            ax.set(title=f"{title.split(' (')[0]}\n{t}", xlabel=xl, ylim=(-0.15, 1.08)); ax.grid(alpha=0.25)
            ax.axhline(0, color="k", lw=0.6)
        axes[row, 0].set_ylabel("share of untouched ability\n(0 = guessing, 1 = untouched)")
    for c in range(2):
        axes[0, c].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "results/figure.png", dpi=130)
    (HERE / "results/summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
