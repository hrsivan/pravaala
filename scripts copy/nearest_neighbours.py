"""Nearest neighbours of a few words, for qualitative comparison of models.

Cosine neighbours among words seen at least 20 times (lemma IDs merged);
word2vec vectors are mean-centred, as in its evaluation.

usage: python scripts/nearest_neighbours.py
Writes results/all_nolex_gretil+np/neighbours.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pravaala.embed import Space  # noqa: E402
from pravaala.normalise import canon_nasal  # noqa: E402
from pravaala.translit import iast_to_slp1, slp1_to_iast  # noqa: E402

RUNS = {"PPMI-SVD": ("all_nolex_gretil+np/ppmi_svd_lem_d300_w10_m5_s0", False),
        "word2vec": ("all_nolex_gretil+np/sgns_lem_d300_w5_m5_s0_e15n10", True),
        "PPMI-SVD, gold": ("all_nolex+np/ppmi_svd_lem_d100_w5_m5_s0", False)}
WORDS = ["agni", "jala", "krodha", "suvarṇa", "vṛkṣa", "mṛtyu", "dharma", "buddhi"]
out = {}
for name, (run, center) in RUNS.items():
    s = Space.load(ROOT / "results" / run / "vectors.npz")
    s.canon = canon_nasal
    X = s.X - (s.X.mean(0) if center else 0)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(n > 0, n, 1)
    freq = np.asarray(s.counts)
    out[name] = {}
    for w in WORDS:
        k = s._k(iast_to_slp1(w))
        if k not in s.senses:
            continue
        i = s.senses[k][0]
        sims = X @ X[i]
        sims[s.senses[k]] = -9
        sims[freq < 20] = -9
        out[name][w] = [slp1_to_iast(s.words[j].split("_")[0]) for j in np.argsort(-sims)[:6]]
    print(name, out[name])
json.dump(out, open(ROOT / "results" / "all_nolex_gretil+np" / "neighbours.json", "w"), indent=1, ensure_ascii=False)
