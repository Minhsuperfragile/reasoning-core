"""Check the thread's claims against the logs and transcripts in the original folder. No model needed."""
import json
import re
from pathlib import Path

import numpy as np

from rcore.origin import DECOMP

SRC = DECOMP / "avengers_results"
# mean rel_chol for the builds without a build log comes from FIELD_LOG.md
FIELD = dict(av1b=0.7252, av2=0.7544, av3=0.7235, av4=0.6781, av11=0.7164)


def rankcorr(a, b):
    def rk(v):
        v = np.asarray(v, float)
        return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def main():
    built = {}
    for p in (SRC / "build_logs").glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        built[re.search(r"av\d+b?", p.name)[0]] = (d["meta"], sum(v["ok"] for v in d["probes"].values()), len(d["probes"]))
    rows = []
    for p in sorted((SRC / "transcripts").glob("*.md")):
        t = p.read_text(encoding="utf-8")
        k = re.search(r"av\d+b?", p.name)[0]
        ok = re.findall(r"`(V\d+)_\w+` \| \w+ \| \*\*PASS", t)
        rel = built[k][0]["mean_rel_chol"] if k in built else FIELD.get(k)
        rows.append(dict(build=k, passed=ok, n=len(ok), rel_chol=rel, ple_on="ple_off=False" in t,
                         ple_rows=int(re.search(r"min_ple_rows=(\d+)", t)[1]),
                         kept_pct=round(100 * built[k][0]["channels"] / (40 * 256 * 512), 2) if k in built else None,
                         probes=f"{built[k][1]}/{built[k][2]}" if k in built else None))
    rows.sort(key=lambda r: int(re.search(r"\d+", r["build"])[0]) + 0.5 * r["build"].endswith("b"))
    print("build  passed/12  rel_chol  kept%  probes  PLE rows  tasks passed")
    for r in rows:
        print(f"{r['build']:6} {r['n']:>5}      {r['rel_chol'] or '-':<8}  {r['kept_pct'] or '-':<5}  {r['probes'] or '-':<6}  {r['ple_rows']:>7}  {' '.join(r['passed'])}")
    z = [r for r in rows if r["rel_chol"]]
    rc = rankcorr([r["rel_chol"] for r in z], [r["n"] for r in z])
    rng = np.random.default_rng(0)
    n = np.array([r["n"] for r in z])
    x = [r["rel_chol"] for r in z]
    pv = np.mean([abs(rankcorr(x, rng.permutation(n))) >= abs(rc) - 1e-12 for _ in range(5000)])
    ever = sorted({t for r in rows for t in r["passed"]}, key=lambda s: int(s[1:]))
    out = dict(builds=rows, best=max(r["n"] for r in rows), mean=float(np.mean([r["n"] for r in rows])), passed_by_any=ever,
               spearman_relchol_vs_passed=rc, permutation_p=float(pv), n_builds=len(z), all_runs_used_ple=all(r["ple_on"] and r["ple_rows"] > 0 for r in rows))
    print(f"\nbest build {out['best']}/12, mean {out['mean']:.1f}/12; passed by at least one build: {' '.join(ever)}")
    print(f"Spearman(rel_chol, tasks passed) = {rc:+.2f}, p = {pv:.2f}, n = {len(z)}  (the thread's law needs a clearly negative value)")
    print("every run read the 20.5B-parameter PLE table:", out["all_runs_used_ple"])
    Path(__file__).with_name("results").joinpath("audit_original.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
