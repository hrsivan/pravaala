"""Final benchmark results: gold+silver corpus, lem view, dev-chosen settings.

Settings (decision log): PPMI-SVD window 10, d=300, p=0.5; word2vec d=300,
window 5, 15 epochs, 10 negatives, centred; FastText d=300, window 5, 5 epochs,
centred; GloVe (reference) d=300, window 5, 50 iterations. Minimum count 5;
respelling on; cleaned EvalSan test set; 3 seeds (mean and sd).

Also: the minimum-count-2 variant (higher coverage), the gold-only d=100 grid of
the mid-submission report for reference, and the comparison with Sandhan et al.
under their own protocol and original files (seed 0).

usage: python scripts/final_results.py
Writes results/all_nolex_gretil+np/final_results@clean.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GS, G = ROOT / "results" / "all_nolex_gretil+np", ROOT / "results" / "all_nolex+np"
FINAL = {  # model: (run pattern, protocol)
    "PPMI-SVD": ("ppmi_svd_lem_d300_w10_m{m}_s{s}", "ours"),
    "word2vec": ("sgns_lem_d300_w5_m{m}_s{s}_e15n10", "ours+center"),
    "FastText": ("fasttext_lem_d300_w5_m{m}_s{s}", "ours+center"),
    "GloVe": ("glove_ref_lem_d300_w5_m{m}_s{s}", "ours"),
}
GOLD = {"PPMI-SVD": ("ppmi_svd", "ours"), "word2vec": ("sgns", "ours+center"),
        "FastText": ("fasttext", "ours+center"), "GloVe": ("glove_ref", "ours")}
KEYS = ["rel_cov", "rho", "auc20", "auc10", "f1", "mcq_cov", "mcq", "cat_nmi", "ak_nmi"]


def metrics(E):
    r, s = E["relatedness_test"], E["synonym_mcq"]
    return {"rel_cov": r["coverage"], "rho": r["spearman"], "auc20": r["auc_2v0"], "auc10": r["auc_1v0"],
            "f1": r["macroF1_3way"], "mcq_cov": s["coverage"], "mcq": s["acc"],
            "cat_nmi": E.get("cat_sem", {}).get("nmi"), "ak_nmi": E["ak_varga_kmeans"]["nmi"],
            "ak_null": E["ak_varga_kmeans"].get("nmi_null")}


def load(path):
    return json.load(open(path)) if path.exists() else None


out = {"final": {}, "mincount2": {}, "gold_d100": {}, "subword": {}, "evalsan_protocol": {}}
for M, (pat, proto) in FINAL.items():
    runs = [load(GS / pat.format(m=5, s=s) / f"eval_{proto}+spell@clean.json") for s in (0, 1, 2)]
    runs = [metrics(e) for e in runs if e]
    if runs:
        out["final"][M] = {"n_seeds": len(runs),
                           **{k: {"mean": float(np.mean([r[k] for r in runs])),
                                  "sd": float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0}
                              for k in KEYS if runs[0][k] is not None}}
    e2 = load(GS / pat.format(m=2, s=0) / f"eval_{proto}+spell@clean.json")
    if e2:
        out["mincount2"][M] = metrics(e2)
    g, gp = GOLD[M]
    eg = load(G / f"{g}_lem_d100_w5_m5_s0" / f"eval_{gp}+spell@clean.json")
    if eg:
        out["gold_d100"][M] = metrics(eg)
    if M == "FastText":
        sw = load(GS / pat.format(m=5, s=0) / "eval_ours+subword+spell@clean.json")
        if sw:
            out["subword"]["clean"] = {"mcq": sw["synonym_mcq"]["acc"], "mcq_cov": sw["synonym_mcq"]["coverage"],
                                       "rho": sw["relatedness_test"]["spearman"],
                                       "rel_cov": sw["relatedness_test"]["coverage"]}
        so = load(GS / pat.format(m=5, s=0) / "eval_ours+subword.json")
        if so:
            out["subword"]["original"] = {"mcq": so["synonym_mcq"]["acc"], "n": so["synonym_mcq"]["n"]}
    es = load(GS / pat.format(m=5, s=0) / "eval_evalsan.json")
    if es:
        out["evalsan_protocol"][M] = {"rel_f1": es["relatedness_test"]["macroF1"],
                                      "cat_sem_purity": es["cat_sem"]["purity_best_of_6"],
                                      "mcq": es["synonym_mcq"]["accuracy"], "mcq_n": es["synonym_mcq"]["n"]}
json.dump(out, open(GS / "final_results@clean.json", "w"), indent=1, default=float)

fmt = lambda d, k, p=3: (f"{d[k]['mean']:.{p}f}±{d[k]['sd']:.{p}f}" if isinstance(d.get(k), dict)
                         else (f"{d[k]:.{p}f}" if d.get(k) is not None else "--"))
print("FINAL (gold+silver, lem, d300, 3 seeds; test, cleaned EvalSan)")
for M, d in out["final"].items():
    print(f"  {M:9s} seeds={d['n_seeds']} cov {fmt(d,'rel_cov')} rho {fmt(d,'rho')} AUC20 {fmt(d,'auc20')} "
          f"AUC10 {fmt(d,'auc10')} F1 {fmt(d,'f1')} | syn cov {fmt(d,'mcq_cov')} acc {fmt(d,'mcq')} | "
          f"cat {fmt(d,'cat_nmi')} varga {fmt(d,'ak_nmi')}")
for name in ("mincount2", "gold_d100"):
    print(name)
    for M, d in out[name].items():
        print(f"  {M:9s} cov {d['rel_cov']:.3f} rho {d['rho']:.3f} AUC20 {d['auc20']:.3f} F1 {d['f1']:.3f} | "
              f"syn cov {d['mcq_cov']:.3f} acc {d['mcq']:.3f} | varga {d['ak_nmi']:.3f}")
print("subword", out["subword"])
print("EvalSan protocol", out["evalsan_protocol"])
