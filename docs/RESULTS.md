# Pravaala — results

Final state of the experiments (December 2026). Every number below is read from a JSON file
in `results/`; the script that writes it is named in each section. Test data: the cleaned
EvalSan benchmark (`data/evalsan_clean`, 4,509 relatedness pairs, 2,922 synonym items) unless
stated otherwise. All decisions were taken on dev data (`results/all_nolex+np/decisions@clean.json`).

## 1. Final setting

| | |
|---|---|
| Training data | DCS without the Amarakośa and eight other lexicons (5.7M lemma tokens, gold) + GRETIL annotated by ByT5-Sanskrit (14.8M, silver) = **20.5M lemma tokens** (`all_nolex_gretil+np`) |
| Normalisation | profile `np`: nasal canonicalisation, participles to nominal stems |
| View | `lem` (lemma strings); `lid` exists for gold only |
| Lookup | MaxSim; respelling of OOV benchmark words (optional alternations of the grammar) |
| PPMI-SVD | window 10, d = 300, context smoothing α = 0.75, eigenvalue weight p = 0.5 |
| word2vec | skip-gram with negative sampling, d = 300, window 5, 15 epochs, 10 negatives, mean-centred |
| FastText | d = 300, window 5, 5 epochs, mean-centred |
| GloVe | reference implementation, d = 300, window 5, 50 iterations, x_max = 10 |
| Minimum count | 5 (main); 2 as a high-coverage variant |
| Seeds | 3 (GloVe: 1) |

## 2. Benchmark results (final)

`scripts/final_results.py` → `results/all_nolex_gretil+np/final_results@clean.json`.
Mean ± sd over seeds; each model on its own coverage.

| Model | Rel. coverage | Spearman ρ | AUC₂₀ | AUC₁₀ | 3-way F1 | Syn. coverage | Syn. accuracy | Cat. NMI | Varga NMI |
|---|---|---|---|---|---|---|---|---|---|
| **PPMI-SVD** | 60.5% | **0.508** ± .000 | **0.856** | 0.577 | **0.522** | 31.2% | 66.8% | 0.713 | 0.231 |
| **word2vec** | 59.7% | 0.495 ± .000 | 0.846 | 0.583 | 0.513 ± .006 | 29.8% | **69.6%** ± 0.2 | 0.713 | **0.237** |
| **FastText** | 59.7% | 0.499 ± .003 | 0.847 | **0.590** | 0.515 ± .005 | 29.8% | 67.6% ± 0.4 | 0.694 | 0.187 |
| GloVe | 60.5% | 0.356 | 0.752 | 0.524 | 0.454 | 31.2% | 54.0% | 0.540 | 0.088 |
| FastText + subword vectors | 99.7% | 0.403 | | | | **99.7%** | 58.4% | | |
| *min. count 2:* PPMI-SVD | 68.9% | 0.461 | 0.822 | | 0.494 | 41.4% | 64.0% | | 0.215 |
| *min. count 2:* word2vec | 67.9% | 0.478 | 0.830 | | 0.514 | 39.7% | 67.4% | | 0.214 |
| *mid-submission (gold, d = 100):* PPMI-SVD | 49.3% | 0.499 | 0.845 | | 0.509 | 18.7% | 64.0% | | 0.231 |

Chance: synonym accuracy 25%; AUC 0.5; varga NMI under the permutation null 0.018.

Since the mid-submission report: relatedness coverage 49% → 60% (69% with minimum count 2),
synonym coverage 19% → 30% (41%), word2vec synonyms 61.0% → 69.6%, and full-coverage
synonyms with subword vectors 54.0% → 58.4%.

## 3. Against Sandhan et al. (their protocol, their original files)

Their protocol: fixed cosine thresholds, mean vector for OOV words, synonym items with an OOV
word skipped, categorisation purity = best of six configurations. Published numbers:
arXiv:2104.00270, Table 3. Ours: final models, seed 0 (syntactic categorisation: `seg` view,
d = 100, gold+silver).

| | Relatedness F1 | Semantic cat. purity | Syntactic cat. purity | Synonyms |
|---|---|---|---|---|
| Sandhan et al. word2vec | 30.9 | 0.41 | 0.22 | 37.3 (all items) |
| Sandhan et al. FastText | 31.2 | **0.47** | 0.14 | 37.9 (all items) |
| Sandhan et al. ELMo (their best) | 37.2 | 0.41 | **0.86** | 42.2 (all items) |
| **ours word2vec** | 35.2 | **0.60** | 0.15 | 65.8 (926 items) |
| **ours FastText** | **39.2** | 0.59 | **0.24** | 62.4 (926 items) |
| ours PPMI-SVD | 27.7 | 0.59 | 0.17 | 65.1 (926 items) |
| **ours FastText + subwords** | | | | **58.0 (3,024 of 3,034 items)** |

We now exceed their best model, including the contextual ELMo, on relatedness F1, semantic
categorisation and synonyms (+15.8 points at full coverage). We lose on syntactic
categorisation (inflected forms), which lemmatisation discards by design. PPMI-SVD's low F1
here is an artefact of the fixed thresholds (its cosine scale differs); with thresholds tuned
on dev its F1 is the best of all models (0.522, §2). Their training corpus contained the
Amarakośa; ours does not.

## 4. What the silver data adds

`scripts/compare_silver.py`, `scripts/learning_curve_silver.py`. Same settings (d = 100), gold
vs gold+silver, on the items both cover (95% bootstrap interval for the change in ρ; exact
McNemar test on synonyms):

| Model | ρ gold → +silver | 95% CI of Δρ | Synonyms gold → +silver | p |
|---|---|---|---|---|
| PPMI-SVD | 0.499 → 0.519 | −0.004 … +0.042 | 64.0 → 64.8% | 0.76 |
| word2vec | 0.460 → 0.509 | +0.024 … +0.073 | 61.0 → 69.2% | < 0.001 |
| FastText | 0.464 → 0.508 | +0.016 … +0.069 | 61.2 → 66.2% | 0.03 |
| GloVe | 0.300 → 0.424 | +0.086 … +0.158 | 51.4 → 60.7% | < 0.001 |

Learning curve (PPMI-SVD, d = 300, fixed items): 5.7M tokens ρ 0.497 → 9.4M 0.519 → 13.1M
0.527 → 20.5M 0.533; relatedness coverage 48.5 → 53.3 → 56.1 → 59.7%.

Silver quality (`silver_quality.json`): on word forms also found in gold, the silver lemma
agrees with gold's usual lemma 97.0% of the time (99.0% on forms unambiguous in gold);
pronoun lemma conventions differ (~1.3% of silver tokens, function words only).

## 5. RQ1: lemmatisation and ID-lemmatisation

`scripts/rq1_seeds.py` (gold, d = 100, 3 seeds for word2vec and FastText), common support of
the three views, change of `lem` over `seg` and of `lid` over `lem`:

| Model | Δρ lem − seg | Δ synonyms lem − seg | Δρ lid − lem | Δ synonyms lid − lem |
|---|---|---|---|---|
| PPMI-SVD | +0.075 | +8.9 | −0.008 | 0.0 |
| word2vec | +0.119 ± .002 | +7.5 ± 0.7 | −0.021 ± .004 | −5.5 ± 0.7 |
| FastText | +0.109 ± .006 | +7.2 ± 1.7 | −0.001 ± .001 | +1.3 ± 2.1 |
| GloVe | +0.172 | +13.7 | −0.027 | −4.4 |

* **Lemmatisation helps every model**, consistently across seeds; on synonyms the paired test
  is significant (Holm) for PPMI-SVD and GloVe, and for word2vec and FastText in some seeds
  (the three-view common support has only ~230 synonym items).
* **With more data the gain shrinks** (gold+silver, `compare_silver@clean.json`): Δρ lem − seg
  word2vec 0.116 → 0.060, FastText 0.101 → 0.029, PPMI-SVD 0.075 → 0.058, GloVe 0.172 → 0.129.
  Lemmatisation partly substitutes for data, and FastText's subwords already pool inflected forms.
* **Lemma IDs never help**, also when restricted to the 32% of relatedness and 57% of synonym
  items that involve a homograph (`rq3_homographs@clean.json`); for word2vec they hurt
  (synonyms −3.5 to −5.7 points on homograph items, p < 0.05 in 2 of 3 seeds). Splitting a
  lemma divides its occurrences between sparser vectors.

## 6. RQ2: the Amarakośa vargas

* Varga NMI 0.19–0.24 for the three good models (null 0.018).
* Word level (`scripts/rq2_words.py`, final PPMI-SVD, 5,668 single-varga words, k = 10): 42% of a
  word's nearest Amarakośa neighbours share its varga, lift +0.35 over the size-matched
  expectation (p = 0.001, the smallest attainable with 1,000 permutations). Best: plants (*vanauṣadhi*, lift 0.52), animals, water, heaven; worst:
  adjectives (*viśeṣyanighna*), śūdras, sky, miscellany (*saṅkīrṇa*).
* **Concrete vs abstract:** abstract-varga words have lift 0.164 lower (cluster-robust t = −2.8;
  permutation over whole vargas p = 0.041), controlling for frequency. word2vec agrees
  (t = −2.6, p = 0.12). The varga-level analysis of the mid-submission had too little power.
* **Divergences:** mutual nearest neighbours across varga lines mostly pair an adjective of the
  *viśeṣyanighna* chapter with a noun of a topical chapter (*dveṣaṇa*/*nirākariṣṇu*,
  *kovida*/*nipuṇa*, *veśyā*/*kāmuka*): the space groups by meaning across parts of speech, the
  lexicon by part of speech. Others reflect the lexicon's social filing (vessels and blades in
  the *vaiśya* chapter next to plant names).

## 7. RQ3: what OOV and ambiguity consist of

* OOV of relatedness test words (full DCS, original files, τ = 5): naive 89.7% = encoding 14.1
  + sandhi 30.0 + inflection 10.5 − ID splitting 0.8 + residual 36.0 (`scripts/oov_report.py`).
* Ambiguity: H(lem | seg) = 0.10, H(lid | lem) = 0.11 bits/token; lemmatisation discards
  H(seg | lem) = 2.40 bits of morphology; H(sense | lid) = 0.94 bits where senses are labelled:
  most ambiguity is polysemy within a lemma ID, which ID-lemmatisation cannot resolve — consistent
  with §5.

## 8. Limits and open items

* Relatedness is bounded by the benchmark: same-varga vs unrelated stays near AUC 0.58 for all
  models (syntagmatic relations in a paradigmatic measure); 80% of synonym distractors come
  from the question's own varga.
* Not done, as they need people or resources outside this project: the human ceiling study,
  the review of the 2,448 proposed compound splits (`data/compose/`), retrofitting to a
  lexical resource independent of the Amarakośa.
* GloVe: one seed. Silver data has no lemma IDs, so `lid` results are gold-only.
