"""Generate the tables and the figure data of the final report from results/.

usage: python report/final/make_final_tables.py
Writes report/final/tables/*.tex and tables/facts.json.

  final.tex      final benchmark results (gold+silver, lem, d=300, 3 seeds)
  compare.tex    Sandhan et al. vs ours under their protocol and original files
  rq1.tex        lemmatisation and ID-lemmatisation (gold, seeds; gold+silver)
  silver.tex     gold vs gold+silver on the same items (d=100)
  curve.tex      learning-curve coordinates for pgfplots
  decisions.tex  dev decision log (appendix)
  vargas.tex     per-varga word-level recovery (appendix)
  gold_grid.tex  gold grid, all views, d=100, seed 0 (appendix)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pravaala.translit import slp1_to_iast  # noqa: E402

OUT = Path(__file__).parent / "tables"
OUT.mkdir(exist_ok=True)
G, GS = ROOT / "results" / "all_nolex+np", ROOT / "results" / "all_nolex_gretil+np"
J = lambda p: json.load(open(p))
f = lambda x, p=3: "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"
pct = lambda x, p=1: "--" if x is None else f"{100 * x:.{p}f}"
facts = {}


def table(name, colspec, head, rows):
    import re
    rows = [re.sub(r"(?<![\w$\-])-(?=[\d.])", "$-$", r) for r in rows]    # proper minus signs
    (OUT / name).write_text("\n".join([rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *head, r"\midrule",
                                       *rows, r"\bottomrule", r"\end{tabular}"]) + "\n")


# ------------------------------------------------------------- final results
F = J(GS / "final_results@clean.json")
MODELS = ["PPMI-SVD", "word2vec", "FastText", "GloVe"]
best = {k: max(F["final"][m][k]["mean"] for m in MODELS) for k in ("rho", "auc20", "auc10", "f1", "mcq", "cat_nmi", "ak_nmi")}
B = lambda m, k, s: rf"\textbf{{{s}}}" if abs(F["final"][m][k]["mean"] - best[k]) < 1e-9 else s
rows = []
for m in MODELS:
    d = F["final"][m]
    sd = lambda k, p=3, scale=1: (rf"$\pm${scale * d[k]['sd']:.{p}f}" if d["n_seeds"] > 1 else "")
    rows.append(" & ".join([m + ("$^\\dagger$" if d["n_seeds"] == 1 else ""), pct(d["rel_cov"]["mean"]),
                            B(m, "rho", f(d["rho"]["mean"])), B(m, "auc20", f(d["auc20"]["mean"])),
                            B(m, "auc10", f(d["auc10"]["mean"])), B(m, "f1", f(d["f1"]["mean"])),
                            pct(d["mcq_cov"]["mean"]), B(m, "mcq", pct(d["mcq"]["mean"])),
                            B(m, "cat_nmi", f(d["cat_nmi"]["mean"])), B(m, "ak_nmi", f(d["ak_nmi"]["mean"]))]) + r"\\")
sw = F["subword"]["clean"]
rows += [r"\midrule",
         " & ".join(["FastText + subwords", pct(sw["rel_cov"]), f(sw["rho"]), "", "", "", pct(sw["mcq_cov"]),
                     pct(sw["mcq"]), "", ""]) + r"\\"]
for m in ("PPMI-SVD", "word2vec"):
    d = F["mincount2"][m]
    rows.append(" & ".join([f"{m}, min.\\ count 2", pct(d["rel_cov"]), f(d["rho"]), f(d["auc20"]), f(d["auc10"]),
                            f(d["f1"]), pct(d["mcq_cov"]), pct(d["mcq"]), f(d["cat_nmi"]), f(d["ak_nmi"])]) + r"\\")
d = F["gold_d100"]["PPMI-SVD"]
rows += [r"\midrule", " & ".join(["PPMI-SVD, gold, $d{=}100$", pct(d["rel_cov"]), f(d["rho"]), f(d["auc20"]),
                                  f(d["auc10"]), f(d["f1"]), pct(d["mcq_cov"]), pct(d["mcq"]), f(d["cat_nmi"]),
                                  f(d["ak_nmi"])]) + r"\\"]
table("final.tex", "lrrrrrrrrr",
      [r" & \multicolumn{5}{c}{Relatedness} & \multicolumn{2}{c}{Synonyms} & Cat. & Varga\\",
       r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}\cmidrule(lr){10-10}",
       r"Model & cov & $\rho$ & AUC$_{20}$ & AUC$_{10}$ & F1 & cov & acc & NMI & NMI\\"], rows)
facts["final"] = F
sds = [F["final"][m][k]["sd"] for m in MODELS if F["final"][m]["n_seeds"] > 1 for k in ("rho",)]
facts["max_sd_rho"] = max(sds)
facts["max_sd_mcq"] = max(F["final"][m]["mcq"]["sd"] for m in MODELS if F["final"][m]["n_seeds"] > 1)

# ------------------------------------------------------- vs Sandhan et al.
PUB = [("word2vec", 30.90, 0.41, 0.22, 37.34), ("FastText", 31.20, 0.47, 0.14, 37.87),
       ("ELMo", 37.17, 0.41, 0.86, 42.15)]
key = {"PPMI-SVD": "ppmi_svd", "word2vec": "sgns", "FastText": "fasttext", "GloVe": "glove_ref"}
rows = [r"\multicolumn{6}{l}{\textit{Sandhan et al.\ (published)}}\\"]
rows += [" & ".join([n, f(a, 1), f(b, 2), f(c, 2), f(e, 1), "all"]) + r"\\" for n, a, b, c, e in PUB]
rows += [r"\midrule", r"\multicolumn{6}{l}{\textit{Ours (gold+silver, no lexicons)}}\\"]
es = F["evalsan_protocol"]
for m in MODELS:
    syn = J(GS / f"{key[m]}_seg_d100_w5_m5_s0" / "eval_evalsan.json")["cat_syn"]["purity_best_of_6"]
    rows.append(" & ".join([m, f(100 * es[m]["rel_f1"], 1), f(es[m]["cat_sem_purity"], 2), f(syn, 2),
                            f(100 * es[m]["mcq"], 1), str(es[m]["mcq_n"])]) + r"\\")
so = F["subword"]["original"]
rows.append(" & ".join(["FastText + subwords", "", "", "", rf"\textbf{{{100 * so['mcq']:.1f}}}", str(so["n"])]) + r"\\")
table("compare.tex", "lrrrrr",
      [r" & Rel. & \multicolumn{2}{c}{Cat.\ purity} & \multicolumn{2}{c}{Synonyms}\\",
       r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r"Model & F1 & sem & syn & acc & items\\"], rows)

# ------------------------------------------------------------------- RQ1
R1 = J(G / "rq1_seeds@clean.json")
CS = J(GS / "compare_silver@clean.json")
R3 = J(G / "rq3_homographs@clean.json")
facts["rq3"] = {k: R3[k] for k in R3 if k != "runs"}
rows = []
for m, k in (("PPMI-SVD", "ppmi_svd"), ("word2vec", "sgns"), ("FastText", "fasttext"), ("GloVe", "glove_ref")):
    s = R1["summary"][k]
    seeds = s["seeds"]
    mean_view = lambda v, met: np.mean([R1["per_seed"][str(sd)][k][v][met] for sd in seeds])
    gs = CS["_rq1_lem_vs_seg"][f"{k}:gold+silver"]
    h = [R3["runs"][f"{k}_s{sd}"] for sd in seeds if f"{k}_s{sd}" in R3["runs"]]
    hd = np.mean([x["mcq_lid"] - x["mcq_lem"] for x in h])
    pm = lambda a: f"{a[0]:+.3f}" + (rf"$\pm${a[1]:.3f}" if len(seeds) > 1 else "")
    pp = lambda a: f"{100 * a[0]:+.1f}" + (rf"$\pm${100 * a[1]:.1f}" if len(seeds) > 1 else "")
    rows.append(" & ".join([m, str(len(seeds)), f(mean_view("seg", "rho")), f(mean_view("lem", "rho")),
                            f(mean_view("lid", "rho")), pm(s["drho_lem_seg"]), pp(s["dmcq_lem_seg"]),
                            f"{gs['rho_lem'] - gs['rho_seg']:+.3f}", pm(s["drho_lid_lem"]), pp(s["dmcq_lid_lem"]),
                            f"{100 * hd:+.1f}"]) + r"\\")
table("rq1.tex", "lrrrrrrrrrr",
      [r" & & \multicolumn{3}{c}{$\rho$ (gold)} & \multicolumn{3}{c}{\vk{lem} $-$ \vk{seg}} & \multicolumn{3}{c}{\vk{lid} $-$ \vk{lem}}\\",
       r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
       r"Model & seeds & \vk{seg} & \vk{lem} & \vk{lid} & $\Delta\rho$ & $\Delta$syn & $\Delta\rho$, +silv. & $\Delta\rho$ & $\Delta$syn & $\Delta$syn, hom.\\"],
      rows)
facts["rq1"] = R1["summary"]

# ---------------------------------------------------------------- silver
rows = []
for m, k in (("PPMI-SVD", "ppmi_svd"), ("word2vec", "sgns"), ("FastText", "fasttext"), ("GloVe", "glove_ref")):
    d = CS[f"{k}_lem"]
    s = d["same_items"]
    p = s["mcnemar_p"]
    rows.append(" & ".join([m, f(s["rho_gold"]), f(s["rho_gs"]),
                            "[" + r",\,".join(f"{x:.3f}".replace("0.", ".", 1) for x in s["delta_rho_ci95"]) + "]",
                            pct(s["mcq_gold"]), pct(s["mcq_gs"]),
                            "$<$.001" if p < 0.001 else f"{p:.2f}"]) + r"\\")
table("silver.tex", "lrrcrrr",
      [r" & \multicolumn{3}{c}{Spearman $\rho$} & \multicolumn{3}{c}{Synonyms (\%)}\\",
       r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
       r"Model & gold & +silv. & CI$_{95}$ of $\Delta$ & gold & +silv. & $p$\\"], rows)
facts["silver"] = {k: v for k, v in CS.items() if not k.startswith("_")}
facts["silver_quality"] = J(GS / "silver_quality.json")
facts["silver_build"] = J(GS / "silver_build_stats.json")

# ----------------------------------------------------------------- curve
lg, ls = J(G / "learning_curve@clean.json"), J(GS / "learning_curve_silver@clean.json")
pts = [(p["tokens"], p["rho_common"], p["rel_coverage"], p["mcq_coverage"], "gold") for p in lg["points"]]
pts += [(p["tokens"], p["rho_common"], p["rel_coverage"], p["mcq_coverage"], "silver") for p in ls["points"][1:]]
coords = lambda idx, kind: " ".join(f"({t / 1e6:.2f},{(v if idx == 1 else 100 * v):.3f})"
                                     for t, *vals, k in pts for v in [vals[idx - 1]] if k in kind)
(OUT / "curve.tex").write_text(
    "% learning-curve coordinates: tokens (M) vs value\n"
    f"\\def\\curveRhoGold{{{coords(1, ('gold',))}}}\n"
    f"\\def\\curveRhoSilver{{({pts[3][0] / 1e6:.2f},{pts[3][1]:.3f}) {coords(1, ('silver',))}}}\n"
    f"\\def\\curveCovGold{{{coords(2, ('gold',))}}}\n"
    f"\\def\\curveCovSilver{{({pts[3][0] / 1e6:.2f},{100 * pts[3][2]:.3f}) {coords(2, ('silver',))}}}\n"
    f"\\def\\curveSynGold{{{coords(3, ('gold',))}}}\n"
    f"\\def\\curveSynSilver{{({pts[3][0] / 1e6:.2f},{100 * pts[3][3]:.3f}) {coords(3, ('silver',))}}}\n")
facts["curve"] = pts

# ------------------------------------------------------- decisions (appendix)
D = J(G / "decisions@clean.json")
P = "ppmi_svd"
lx, pr, vw, ce, sm, mc, hy = (D["lexicons"][P], D["profile"][P], D["view"][P], D["centring"],
                              D["smoothing"], D["min_count"], D["ppmi_hyper"])
hk = [k for k in hy if k.startswith("selected")][0]
tq = {k: v for k, v in D["technique"].items() if not k.startswith("_")}
base_t = next(v for k, v in tq.items() if "baseline" in k)
best_t = max((v for k, v in tq.items() if k.startswith("PPMI") and "baseline" not in k),
             key=lambda v: v["dev_rho"] + v["dev_mcq"])
w5 = next(v for k, v in tq.items() if k.startswith("SGNS 5"))
w15 = next(v for k, v in tq.items() if k.startswith("SGNS 15"))
rs = D["respelling"][P]
SS = J(GS / "sweep_smoothing_lem@clean.json")["rows"]
gs5 = next(r["dev"] for r in SS if r["min_count"] == 5)
gs2 = next(r["dev"] for r in SS if r["min_count"] == 2)
rq = lambda d: f"{d['rho']:.3f}/{100 * d['mcq']:.1f}"
rows = [
    rf"Lexicons in training & with {rq(lx['with lexicons'])}; without {rq(lx['without lexicons'])} & remove (leak)\\",
    rf"Normalisation profile & coverage {pct(pr['none']['rel_cov'])}/{pct(pr['n']['rel_cov'])}/{pct(pr['np']['rel_cov'])}/{pct(pr['npc']['rel_cov'])}\% (none/\vk{{n}}/\vk{{np}}/\vk{{npc}}); $\rho$ {f(pr['none']['rho'])}--{f(pr['npc']['rho'])} & \vk{{np}}\\",
    rf"View & \vk{{seg}} {rq(vw['seg'])}; \vk{{lem}} {rq(vw['lem'])}; \vk{{lid}} {rq(vw['lid'])} & \vk{{lem}}\\",
    rf"PPMI-SVD settings & $w5,d100$: {f(hy['default (w5, d100, p=.5)']['dev_rho'])}/{pct(hy['default (w5, d100, p=.5)']['dev_mcq'])}; best of {hy['n_configs']}: {f(hy[hk]['dev_rho'])}/{pct(hy[hk]['dev_mcq'])} & $w10,d300,p{{=}}0.5$\\",
    rf"Technique variants & PMI shift, $w{{+}}c$, ABTT, dep.\ contexts: baseline {f(base_t['dev_rho'])}/{pct(base_t['dev_mcq'])}; best variant {f(best_t['dev_rho'])}/{pct(best_t['dev_mcq'])} & none\\",
    rf"word2vec training & 5 ep./5 neg.\ {f(w5['dev_rho'])}/{pct(w5['dev_mcq'])}; 15 ep./10 neg.\ {f(w15['dev_rho'])}/{pct(w15['dev_mcq'])} & 15/10\\",
    rf"Mean-centring & $\Delta\rho$: PPMI {ce['ppmi_svd']['centred']['rho'] - ce['ppmi_svd']['raw']['rho']:+.3f}, w2v {ce['sgns']['centred']['rho'] - ce['sgns']['raw']['rho']:+.3f}, FT {ce['fasttext']['centred']['rho'] - ce['fasttext']['raw']['rho']:+.3f}, GloVe {ce['glove_ref']['centred']['rho'] - ce['glove_ref']['raw']['rho']:+.3f} & w2v, FastText\\",
    rf"PMI smoothing & none {f(sm['a75']['rho'])}/{pct(sm['a75']['mcq'])}; discount {f(sm['a75+D']['rho'])}/{pct(sm['a75+D']['mcq'])}; KN cont.\ {f(sm['cont']['rho'])}/{pct(sm['cont']['mcq'])} & none\\",
    rf"Min.\ count, gold & coverage {pct(mc['5']['rel_cov'])}/{pct(mc['2']['rel_cov'])}\% (5/2); $\rho$ on old items {f(mc['5']['base_rho'])}/{f(mc['2']['base_rho'])} & 5\\",
    rf"Min.\ count, gold+silver & coverage {pct(gs5['rel_cov'])}/{pct(gs2['rel_cov'])}\%; $\rho$ on old items {f(gs5['base_rho'])}/{f(gs2['base_rho'])}; syn.\ {pct(gs5['base_mcq'])}/{pct(gs2['base_mcq'])} & 5 (2 as variant)\\",
    rf"Respelling at lookup & coverage {pct(rs['exact lookup']['rel_cov'])}$\to${pct(rs['+ respelling']['rel_cov'])}\%; quality unchanged & adopt\\",
]
table("decisions.tex", r">{\raggedright\arraybackslash}p{3.3cm}>{\raggedright\arraybackslash}p{9.15cm}>{\raggedright\arraybackslash}p{2.65cm}",
      [r"Decision & Dev evidence ($\rho$ / synonym acc.\ on common support) & Choice\\"], rows)

# -------------------------------------------------------- vargas (appendix)
GL = {"vanOzaDi": "plants", "siMhAdi": "animals", "vAri": "water", "svarga": "heaven", "kAla": "time",
      "dig": "directions", "naraka": "hells", "manuzya": "humans", "nAwya": "drama",
      "pAtAlaBogi": "underworld", "SEla": "mountains", "pura": "towns", "vESya": "merchants",
      "kzatriya": "rulers", "brahma": "brahmins", "SabdAdi": "sound", "DI": "intellect",
      "BUmi": "earth", "SUdra": "labourers", "viSezyaniGna": "adjectives", "vyoma": "sky",
      "saNkIrRa": "miscellany"}
grp_cfg = J(ROOT / "config" / "varga_groups.json")
grp = {v: g for g in ("concrete", "abstract", "cosmological") for v in grp_cfg[g]}
W = J(GS / "ppmi_svd_lem_d300_w10_m5_s0" / "rq2_words.json")
rows = []
for v, d in W["by_varga"].items():
    stem = v[:-len("vargaH")]
    rows.append(" & ".join([rf"\emph{{{slp1_to_iast(stem)}}}", GL.get(stem, ""), grp.get(v, "-")[0],
                            str(d["n"]), f(d["same_at_k"], 2), f(d["mean_lift"], 2)]) + r"\\")
half = (len(rows) + 1) // 2
left, right = rows[:half], rows[half:] + [r"& & & & & \\"] * (2 * half - len(rows))
rows = [a[:-2] + " & " + b for a, b in zip(left, right)]
table("vargas.tex", r"llcrrr@{\hspace{2.2em}}llcrrr",
      [r"Varga & gloss & gr. & words & same@10 & lift & Varga & gloss & gr. & words & same@10 & lift\\"], rows)
facts["rq2_words"] = W

# ------------------------------------------------------ gold grid (appendix)
rows = []
for m, k, proto in (("PPMI-SVD", "ppmi_svd", "ours"), ("word2vec", "sgns", "ours+center"),
                    ("FastText", "fasttext", "ours+center"), ("GloVe", "glove_ref", "ours")):
    for i, v in enumerate(("seg", "lem", "lid")):
        E = J(G / f"{k}_{v}_d100_w5_m5_s0" / f"eval_{proto}+spell@clean.json")
        r, s = E["relatedness_test"], E["synonym_mcq"]
        rows.append(" & ".join([m if i == 0 else "", rf"\vk{{{v}}}", pct(r["coverage"]), f(r["spearman"]),
                                f(r["auc_2v0"]), f(r["macroF1_3way"]), pct(s["coverage"]), pct(s["acc"]),
                                f(E["ak_varga_kmeans"]["nmi"])]) + r"\\")
    rows.append(r"\midrule")
table("gold_grid.tex", "llrrrrrrr",
      [r"Model & view & rel.\ cov & $\rho$ & AUC$_{20}$ & F1 & syn.\ cov & acc & varga NMI\\"], rows[:-1])

# ------------------------------------------------------------ neighbours
NB = J(GS / "neighbours.json")
GLOSS = {"agni": "fire", "jala": "water", "krodha": "anger", "suvarṇa": "gold", "vṛkṣa": "tree",
         "mṛtyu": "death", "dharma": "law, duty", "buddhi": "intellect"}
rows = []
for w in ["agni", "jala", "krodha", "suvarṇa", "mṛtyu", "dharma"]:
    for m, tag in (("PPMI-SVD", "P"), ("word2vec", "W")):
        head = rf"\emph{{{w}}}" if tag == "P" else rf"({GLOSS[w].split(',')[0]})"
        rows.append(rf"{head} & {tag} & " + ", ".join(rf"\emph{{{x}}}" for x in NB[m][w][:4]) + r"\\")
    rows.append(r"\addlinespace[2pt]")
rows.pop()
table("neighbours.tex", r"@{}ll>{\raggedright\arraybackslash}p{5.6cm}@{}", [r"Word & & Nearest neighbours\\"], rows)
facts["neighbours"] = NB

json.dump(facts, open(OUT / "facts.json", "w"), indent=1, default=float, ensure_ascii=False)
print("tables:", sorted(p.name for p in OUT.glob("*.tex")))
