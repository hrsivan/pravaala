"""Continue the learning curve (scripts/learning_curve.py) with silver data.

Same model and protocol as the gold curve: PPMI-SVD, d=300, window 5,
minimum count 5, no respelling; scored on the items covered by the smallest
gold sample (1/8 of the gold sentences, same shuffle), so the new points are
directly comparable with the gold points. The new points add nested shares of
the silver GRETIL sentences (shuffled once, seed 0) to the full gold corpus.

usage: python scripts/learning_curve_silver.py
Writes results/all_nolex_gretil+np/learning_curve_silver@clean.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pravaala import benchmarks as bm, embed, evaluate as ev  # noqa: E402
from pravaala.normalise import canon_nasal  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gold", default="all_nolex+np")
ap.add_argument("--silver", default="gretil+np")
ap.add_argument("--evalsan", type=Path, default=ROOT / "data" / "evalsan_clean")
ap.add_argument("--tag", default="clean")
ap.add_argument("--silver_fractions", type=float, nargs="+", default=[0.25, 0.5, 1.0])
ap.add_argument("--dim", type=int, default=300)
a = ap.parse_args()

read = lambda sub: open(ROOT / "data" / "corpora" / sub / "lem.txt", encoding="utf-8").read().split("\n")
gold, silver = read(a.gold), read(a.silver)
random.Random(0).shuffle(gold)
random.Random(0).shuffle(silver)
test = bm.load_relatedness(a.evalsan, "test")
mcq = bm.load_synonym_mcq(a.evalsan)


def train(lines):
    sents = lambda: (l.split() for l in lines)
    vocab, counts = embed.build_vocab(sents, 5)
    X = embed.svd_embeddings(embed.cooccurrence(sents, vocab, 5), a.dim, p=0.5)
    s = embed.Space(list(vocab), X, counts)
    s.canon = canon_nasal
    return s, sum(len(l.split()) for l in lines)


small, _ = train(gold[: int(len(gold) * 0.125)])          # defines the common items, as in the gold curve
rel = [(u, v, y) for u, v, y in test if u in small and v in small]
items = [(q, o) for q, o in mcq if q in small and all(x in small for x in o)]
del small
out = {"common_rel_n": len(rel), "common_mcq_n": len(items), "points": []}
for f in [0.0] + a.silver_fractions:
    s, ntok = train(gold + silver[: int(len(silver) * f)])
    r, _ = ev.relatedness(s, rel)
    m = ev.synonym_mcq(s, items)
    fr, _ = ev.relatedness(s, test)
    fm = ev.synonym_mcq(s, mcq)
    pt = {"silver_fraction": f, "tokens": ntok, "rho_common": r["spearman"], "auc20_common": r["auc_2v0"],
          "mcq_common": m["acc"], "rel_coverage": fr["coverage"], "mcq_coverage": fm["coverage"]}
    out["points"].append(pt)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in pt.items()}, flush=True)
    json.dump(out, open(ROOT / "results" / "all_nolex_gretil+np" / f"learning_curve_silver@{a.tag}.json", "w"), indent=1)
