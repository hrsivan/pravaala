"""RQ3: does ID-lemmatisation help where it can, i.e. on homographs?

A benchmark word is a *homograph* if its lemma string has at least two lemma
IDs that each occur >= 5 times in the gold corpus (so lid has separate vectors
for them). On the test items involving at least one homograph, compares lem
and lid (gold, d=100, main setting), per model and seed: Spearman rho and
synonym accuracy on the items both views cover, with exact McNemar tests.

usage: python scripts/rq3_homographs.py
Writes results/all_nolex+np/rq3_homographs@clean.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pravaala import benchmarks as bm  # noqa: E402
from pravaala.normalise import canon_nasal  # noqa: E402

R = ROOT / "results" / "all_nolex+np"
E = ROOT / "data" / "evalsan_clean"
ids = defaultdict(Counter)
for line in open(ROOT / "data" / "corpora" / "all_nolex+np" / "lid.txt", encoding="utf-8"):
    for t in line.split():
        lem, _, i = t.partition("_")
        ids[lem][i] += 1
homo = {l for l, c in ids.items() if sum(v >= 5 for v in c.values()) >= 2}
test = bm.load_relatedness(E, "test")
mcq = bm.load_synonym_mcq(E)
H = lambda w: canon_nasal(w) in homo
rel_h = {str(i) for i, (a, b, _) in enumerate(test) if H(a) or H(b)}
syn_h = {str(i) for i, (q, o) in enumerate(mcq) if H(q) or any(H(x) for x in o)}
y = np.array([t for *_, t in test])
out = {"homograph_lemmas": len(homo),
       "share_rel_items_with_homograph": len(rel_h) / len(test),
       "share_syn_items_with_homograph": len(syn_h) / len(mcq), "runs": {}}
print(f"{len(homo)} homograph lemma strings; test items involving one: "
      f"relatedness {len(rel_h)}/{len(test)} ({len(rel_h)/len(test):.1%}), synonyms {len(syn_h)}/{len(mcq)} ({len(syn_h)/len(mcq):.1%})")
MODELS = [("ppmi_svd", "ours"), ("sgns", "ours+center"), ("fasttext", "ours+center"), ("glove_ref", "ours")]
for m, proto in MODELS:
    for seed in (0, 1, 2):
        f = lambda v: R / f"{m}_{v}_d100_w5_m5_s{seed}" / f"items_{proto}+spell@clean.json"
        if not (f("lem").exists() and f("lid").exists()):
            continue
        L, I = json.load(open(f("lem"))), json.load(open(f("lid")))
        rel = sorted(set(L["relatedness_test"]) & set(I["relatedness_test"]) & rel_h, key=int)
        syn = sorted(set(L["synonym_mcq"]) & set(I["synonym_mcq"]) & syn_h, key=int)
        yy = y[[int(i) for i in rel]]
        rl = spearmanr([L["relatedness_test"][i] for i in rel], yy).statistic
        ri = spearmanr([I["relatedness_test"][i] for i in rel], yy).statistic
        b = sum(I["synonym_mcq"][i] > L["synonym_mcq"][i] for i in syn)
        c = sum(I["synonym_mcq"][i] < L["synonym_mcq"][i] for i in syn)
        r = {"n_rel": len(rel), "n_syn": len(syn), "rho_lem": rl, "rho_lid": ri,
             "mcq_lem": float(np.mean([L["synonym_mcq"][i] for i in syn])) if syn else None,
             "mcq_lid": float(np.mean([I["synonym_mcq"][i] for i in syn])) if syn else None,
             "lid_better_worse": [int(b), int(c)], "mcnemar_p": binomtest(b, b + c).pvalue if b + c else 1.0}
        out["runs"][f"{m}_s{seed}"] = r
        print(f"{m:9s} seed {seed}: n={len(rel)}/{len(syn)}  rho lem {rl:.3f} lid {ri:.3f}  "
              f"syn lem {r['mcq_lem']:.1%} lid {r['mcq_lid']:.1%}  b/c {b}/{c} p={r['mcnemar_p']:.2f}")
json.dump(out, open(R / "rq3_homographs@clean.json", "w"), indent=1, default=float)
