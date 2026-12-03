"""RQ1 across seeds (gold corpus, d=100, main setting): seg vs lem and lem vs lid.

For every model and seed with all three views, on the items the three views
cover: Spearman rho and synonym accuracy per view, and exact McNemar tests on
synonyms (lem vs seg, lid vs lem). p-values are Holm-adjusted within each seed
over its tests. Summary: mean +- sd of the differences over seeds and the
number of seeds with p_Holm < 0.05.

usage: python scripts/rq1_seeds.py
Writes results/all_nolex+np/rq1_seeds@clean.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pravaala import benchmarks as bm  # noqa: E402

R = ROOT / "results" / "all_nolex+np"
y = np.array([t for *_, t in bm.load_relatedness(ROOT / "data" / "evalsan_clean", "test")])
MODELS = [("ppmi_svd", "ours"), ("sgns", "ours+center"), ("fasttext", "ours+center"), ("glove_ref", "ours")]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


per_seed = {}
for seed in (0, 1, 2):
    tests, rows = [], {}
    for m, proto in MODELS:
        f = lambda v: R / f"{m}_{v}_d100_w5_m5_s{seed}" / f"items_{proto}+spell@clean.json"
        if not all(f(v).exists() for v in ("seg", "lem", "lid")):
            continue
        I = {v: json.load(open(f(v))) for v in ("seg", "lem", "lid")}
        rel = sorted(set.intersection(*(set(I[v]["relatedness_test"]) for v in I)), key=int)
        syn = sorted(set.intersection(*(set(I[v]["synonym_mcq"]) for v in I)), key=int)
        yy = y[[int(i) for i in rel]]
        row = {v: {"rho": spearmanr([I[v]["relatedness_test"][i] for i in rel], yy).statistic,
                   "mcq": float(np.mean([I[v]["synonym_mcq"][i] for i in syn]))} for v in I}
        for a_, b_ in (("lem", "seg"), ("lid", "lem")):
            b = sum(I[a_]["synonym_mcq"][i] > I[b_]["synonym_mcq"][i] for i in syn)
            c = sum(I[a_]["synonym_mcq"][i] < I[b_]["synonym_mcq"][i] for i in syn)
            tests.append((m, f"{a_}-{b_}", b, c, binomtest(b, b + c).pvalue if b + c else 1.0))
        rows[m] = {"n_rel": len(rel), "n_syn": len(syn), **row}
    adj = holm(np.array([t[-1] for t in tests])) if tests else []
    for (m, cmp_, b, c, p), q in zip(tests, adj):
        rows[m][cmp_] = {"b": b, "c": c, "p": p, "p_holm": float(q)}
    per_seed[seed] = rows

summary = {}
for m, _ in MODELS:
    seeds = [s for s in per_seed if m in per_seed[s]]
    if not seeds:
        continue
    d = lambda k, a_, b_: [per_seed[s][m][a_][k] - per_seed[s][m][b_][k] for s in seeds]
    summary[m] = {"seeds": seeds,
                  "drho_lem_seg": [float(np.mean(d("rho", "lem", "seg"))), float(np.std(d("rho", "lem", "seg")))],
                  "dmcq_lem_seg": [float(np.mean(d("mcq", "lem", "seg"))), float(np.std(d("mcq", "lem", "seg")))],
                  "drho_lid_lem": [float(np.mean(d("rho", "lid", "lem"))), float(np.std(d("rho", "lid", "lem")))],
                  "dmcq_lid_lem": [float(np.mean(d("mcq", "lid", "lem"))), float(np.std(d("mcq", "lid", "lem")))],
                  "seeds_sig_lem_seg": sum(per_seed[s][m]["lem-seg"]["p_holm"] < 0.05 for s in seeds),
                  "seeds_sig_lid_lem": sum(per_seed[s][m]["lid-lem"]["p_holm"] < 0.05 for s in seeds)}
    r = summary[m]
    print(f"{m:9s} seeds {seeds}: lem-seg  drho {r['drho_lem_seg'][0]:+.3f}±{r['drho_lem_seg'][1]:.3f} "
          f"dsyn {100*r['dmcq_lem_seg'][0]:+.1f}±{100*r['dmcq_lem_seg'][1]:.1f} (sig in {r['seeds_sig_lem_seg']}/{len(seeds)}) | "
          f"lid-lem drho {r['drho_lid_lem'][0]:+.3f}±{r['drho_lid_lem'][1]:.3f} "
          f"dsyn {100*r['dmcq_lid_lem'][0]:+.1f}±{100*r['dmcq_lid_lem'][1]:.1f} (sig in {r['seeds_sig_lid_lem']}/{len(seeds)})")
json.dump({"per_seed": per_seed, "summary": summary}, open(R / "rq1_seeds@clean.json", "w"), indent=1, default=float)
