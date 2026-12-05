"""Gold vs gold+silver: what the silver GRETIL data buys.

For each model and view, compares the gold-only run (all_nolex+np) with the
gold+silver run (all_nolex_gretil+np), both in the main setting (respelling
on; word2vec and FastText centred, as chosen on dev), on the cleaned test set:
  * on each run's own coverage, and
  * on the items both runs cover (same items), with an exact McNemar test on
    synonym items and a paired bootstrap 95% interval for the change in rho.

usage: python scripts/compare_silver.py
Writes results/all_nolex_gretil+np/compare_silver@clean.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pravaala import benchmarks as bm  # noqa: E402

G, GS = ROOT / "results" / "all_nolex+np", ROOT / "results" / "all_nolex_gretil+np"
MODELS = [("ppmi_svd", "ours"), ("sgns", "ours+center"), ("fasttext", "ours+center"), ("glove_ref", "ours")]
y = np.array([t for *_, t in bm.load_relatedness(ROOT / "data" / "evalsan_clean", "test")])
rng = np.random.default_rng(0)
out = {}
for m, proto in MODELS:
    for v in ("lem", "seg"):
        run = f"{m}_{v}_d100_w5_m5_s0"
        tag = f"{proto}+spell@clean"
        if not (GS / run / f"items_{tag}.json").exists():
            continue
        Eg = json.load(open(G / run / f"eval_{tag}.json")); Es = json.load(open(GS / run / f"eval_{tag}.json"))
        Ig = json.load(open(G / run / f"items_{tag}.json")); Is = json.load(open(GS / run / f"items_{tag}.json"))
        rel = sorted(set(Ig["relatedness_test"]) & set(Is["relatedness_test"]), key=int)
        syn = sorted(set(Ig["synonym_mcq"]) & set(Is["synonym_mcq"]), key=int)
        sg = np.array([Ig["relatedness_test"][i] for i in rel]); ss = np.array([Is["relatedness_test"][i] for i in rel])
        yy = y[[int(i) for i in rel]]
        boots = []
        for _ in range(1000):
            b = rng.integers(0, len(rel), len(rel))
            boots.append(spearmanr(ss[b], yy[b]).statistic - spearmanr(sg[b], yy[b]).statistic)
        b_ = sum(Is["synonym_mcq"][i] > Ig["synonym_mcq"][i] for i in syn)
        c_ = sum(Is["synonym_mcq"][i] < Ig["synonym_mcq"][i] for i in syn)
        own = lambda E: {"rel_cov": E["relatedness_test"]["coverage"], "rho": E["relatedness_test"]["spearman"],
                         "auc20": E["relatedness_test"]["auc_2v0"], "auc10": E["relatedness_test"]["auc_1v0"],
                         "f1": E["relatedness_test"]["macroF1_3way"], "mcq_cov": E["synonym_mcq"]["coverage"],
                         "mcq": E["synonym_mcq"]["acc"], "cat_nmi": E.get("cat_sem", {}).get("nmi"),
                         "ak_nmi": E["ak_varga_kmeans"]["nmi"]}
        out[f"{m}_{v}"] = {
            "gold": own(Eg), "gold+silver": own(Es),
            "same_items": {"n_rel": len(rel), "n_syn": len(syn),
                           "rho_gold": spearmanr(sg, yy).statistic, "rho_gs": spearmanr(ss, yy).statistic,
                           "delta_rho_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                           "mcq_gold": float(np.mean([Ig["synonym_mcq"][i] for i in syn])),
                           "mcq_gs": float(np.mean([Is["synonym_mcq"][i] for i in syn])),
                           "mcq_better_worse": [int(b_), int(c_)],
                           "mcnemar_p": binomtest(b_, b_ + c_).pvalue if b_ + c_ else 1.0}}
        r = out[f"{m}_{v}"]
        print(f"{m:9s} {v}: cov {r['gold']['rel_cov']:.1%}->{r['gold+silver']['rel_cov']:.1%} | "
              f"own rho {r['gold']['rho']:.3f}->{r['gold+silver']['rho']:.3f} mcq {r['gold']['mcq']:.1%}->{r['gold+silver']['mcq']:.1%} | "
              f"same items rho {r['same_items']['rho_gold']:.3f}->{r['same_items']['rho_gs']:.3f} "
              f"CI[{r['same_items']['delta_rho_ci95'][0]:+.3f},{r['same_items']['delta_rho_ci95'][1]:+.3f}] "
              f"mcq {r['same_items']['mcq_gold']:.1%}->{r['same_items']['mcq_gs']:.1%} p={r['same_items']['mcnemar_p']:.3g}")
# RQ1 with more data: does lemmatisation still help? lem vs seg within each data
# condition, on the items both views cover in that condition.
rq1 = {}
for m, proto in MODELS:
    tag = f"{proto}+spell@clean"
    for name, R in (("gold", G), ("gold+silver", GS)):
        f = lambda v: R / f"{m}_{v}_d100_w5_m5_s0" / f"items_{tag}.json"
        if not (f("lem").exists() and f("seg").exists()):
            continue
        L, S_ = json.load(open(f("lem"))), json.load(open(f("seg")))
        rel = sorted(set(L["relatedness_test"]) & set(S_["relatedness_test"]), key=int)
        syn = sorted(set(L["synonym_mcq"]) & set(S_["synonym_mcq"]), key=int)
        yy = y[[int(i) for i in rel]]
        rl = spearmanr([L["relatedness_test"][i] for i in rel], yy).statistic
        rs = spearmanr([S_["relatedness_test"][i] for i in rel], yy).statistic
        b_ = sum(L["synonym_mcq"][i] > S_["synonym_mcq"][i] for i in syn)
        c_ = sum(L["synonym_mcq"][i] < S_["synonym_mcq"][i] for i in syn)
        rq1[f"{m}:{name}"] = {"n_rel": len(rel), "n_syn": len(syn), "rho_seg": rs, "rho_lem": rl,
                               "mcq_seg": float(np.mean([S_["synonym_mcq"][i] for i in syn])),
                               "mcq_lem": float(np.mean([L["synonym_mcq"][i] for i in syn])),
                               "lem_better_worse": [int(b_), int(c_)],
                               "mcnemar_p": binomtest(b_, b_ + c_).pvalue if b_ + c_ else 1.0}
        r = rq1[f"{m}:{name}"]
        print(f"RQ1 {m:9s} {name:11s} n={len(rel)}/{len(syn)}: rho seg {rs:.3f} lem {rl:.3f} (+{rl - rs:.3f}) | "
              f"mcq seg {r['mcq_seg']:.1%} lem {r['mcq_lem']:.1%} b/c {b_}/{c_} p={r['mcnemar_p']:.3g}")
out["_rq1_lem_vs_seg"] = rq1
json.dump(out, open(GS / "compare_silver@clean.json", "w"), indent=1, default=float)
