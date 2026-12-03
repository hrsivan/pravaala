# Silver (machine-annotated) data

Optional and removable: nothing outside `data/silver/`, `scripts/prepare_gretil.py`,
`scripts/build_silver_corpus.py`, `scripts/gretil_check.py`, `notebooks/silver_annotate.ipynb`
and the corpus folders `data/corpora/gretil+*` / `*_gretil+*` depends on it.

1. `python scripts/prepare_gretil.py --gretil <GRETIL-mirror>/gretil.sub.uni-goettingen.de/gretil/1_sanskr`
   (GRETIL mirror: https://github.com/INDOLOGY/GRETIL-mirror) writes `gretil/units.tsv`,
   `gretil/shards/`, `gretil/stats.json`.
2. Run `notebooks/silver_annotate.ipynb` on Colab (T4); put its `annotated/` folder here
   as `gretil/annotated/`.
3. `python scripts/build_silver_corpus.py --base all_nolex --profile np`.

`sanskrit_tags.tsv` is the tag table of the ByT5-Sanskrit analysers
(github.com/sebastian-nehrdich/byt5-sanskrit-analyzers; Nehrdich, Hellwig & Keutzer 2024),
released under the Apache licence 2.0 according to the paper.

## Status (December 2026)

All 1,800,243 units were annotated on Kaggle (2 × T4, about 7 hours); 29,356 malformed
outputs (1.6%) are dropped by `build_silver_corpus.py`, leaving 14.8M lemma tokens.
Results: `results/all_nolex_gretil+np/` (`silver_quality.json`, `compare_silver@clean.json`,
`learning_curve_silver@clean.json`), produced by `scripts/compare_silver.py` and
`scripts/learning_curve_silver.py`. The annotations themselves (`annotated/`, ~276 MB) are
not in git; keep `annotated.zip` (85 MB) outside the repository, e.g. as a GitHub release asset.
