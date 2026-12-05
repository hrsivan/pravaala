r"""RQ2 at the word level: which Amarakosa words find their varga in the vector space?

For every Amarakosa word with exactly one varga (nAnArTa and avyaya excluded)
that the space covers:
  same@k(w)  share of its k nearest Amarakosa neighbours (cosine) in its varga
  base(w)    (n_g - 1) / (N - 1): the share expected if vargas were assigned at
             random with the same sizes
  lift(w)    same@k(w) - base(w), so large vargas are not favoured
Tests
  overall    mean lift, against 1,000 permutations of the varga labels
  groups     lift ~ group (concrete / abstract / cosmological, config/varga_groups.json)
             + log2 corpus frequency, OLS with standard errors clustered by
             varga (words of one varga are not independent), plus a
             permutation test that relabels whole vargas
Qualitative: varga pairs that most often meet as mutual nearest neighbours
across varga lines, with example words.

usage: python scripts/rq2_words.py results/<subset>/<run> --amara CSV [--k 10]
Writes <run>/rq2_words.json
"""
import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pravaala import benchmarks as bm  # noqa: E402
from pravaala.embed import Space  # noqa: E402
from pravaala.normalise import canon_nasal  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--amara", type=Path, required=True)
ap.add_argument("--groups", type=Path, default=ROOT / "config" / "varga_groups.json")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--n_perm", type=int, default=1000)
a = ap.parse_args()
rng = np.random.default_rng(0)

space = Space.load(a.run / "vectors.npz")
if "n" in (a.run.parent.name.split("+", 1) + [""])[1]:
    space.canon = canon_nasal
space.use_respelling()
w2v, _ = bm.ak_partitions(bm.load_amarakosa(a.amara))
EXCL = {"nAnArTavargaH", "avyayavargaH"}
words, vargas = [], []
for w, vs in w2v.items():
    vs = set(vs) - EXCL
    if len(vs) == 1 and w in space:
        words.append(w); vargas.append(next(iter(vs)))
vargas = np.array(vargas)
X = np.stack([space.X[space.senses[space._k(w)]].mean(0) for w in words])
X /= np.linalg.norm(X, axis=1, keepdims=True)
S = X @ X.T
np.fill_diagonal(S, -np.inf)
nn = np.argsort(-S, axis=1)[:, : a.k]
N = len(words)
size = Counter(vargas)


def lifts(lab):
    same = (lab[nn] == lab[:, None]).mean(1)
    base = np.array([(size[g] - 1) / (N - 1) for g in lab])
    return same - base


lift = lifts(vargas)
null = np.array([lifts(rng.permutation(vargas)).mean() for _ in range(a.n_perm)])
G = json.load(open(a.groups))
grp_of = {v: g for g in ("concrete", "abstract", "cosmological") for v in G[g]}
grp = np.array([grp_of.get(v, "other") for v in vargas])
cnt = Counter()
counts = dict(zip(space.words, space.counts))
freq = np.array([np.log2(max(space.counts[space.senses[space._k(w)]].sum(), 1)) for w in words])

# OLS lift ~ abstract + cosmological + log2 freq (concrete = reference), clustered by varga
keep = grp != "other"
y = lift[keep]
D = np.column_stack([np.ones(keep.sum()), (grp[keep] == "abstract").astype(float),
                     (grp[keep] == "cosmological").astype(float), freq[keep] - freq[keep].mean()])
beta, *_ = np.linalg.lstsq(D, y, rcond=None)
res = y - D @ beta
bread = np.linalg.inv(D.T @ D)
cl = vargas[keep]
meat = sum(np.outer(D[cl == c].T @ res[cl == c], D[cl == c].T @ res[cl == c]) for c in np.unique(cl))
nc, n, p = len(np.unique(cl)), len(y), D.shape[1]
V = bread @ meat @ bread * nc / (nc - 1) * (n - 1) / (n - p)
se = np.sqrt(np.diag(V))
names = ["intercept (concrete)", "abstract - concrete", "cosmological - concrete", "log2 frequency"]
# permutation over whole vargas: relabel the groups of vargas, keep words in their varga
vlist = sorted(set(cl))
vgrp = {v: grp_of[v] for v in vlist}


def group_diff(mapping):
    g = np.array([mapping[v] for v in cl])
    Dg = D.copy(); Dg[:, 1] = g == "abstract"; Dg[:, 2] = g == "cosmological"
    b, *_ = np.linalg.lstsq(Dg, y, rcond=None)
    return b[1]


obs = beta[1]
labels = [vgrp[v] for v in vlist]
perm = [group_diff(dict(zip(vlist, rng.permutation(labels)))) for _ in range(a.n_perm)]
p_perm = float(np.mean(np.abs(perm) >= abs(obs)))

# qualitative: mutual nearest neighbours across varga lines
first = nn[:, 0]
pairs = Counter(); ex = defaultdict(list)
for i in range(N):
    j = first[i]
    if first[j] == i and i < j and vargas[i] != vargas[j]:
        key = tuple(sorted((vargas[i], vargas[j])))
        pairs[key] += 1
        if len(ex[key]) < 4:
            ex[key].append(f"{words[i]} / {words[j]}")
mutual = sum(1 for i in range(N) if first[first[i]] == i) // 2
mutual_same = sum(1 for i in range(N) if first[first[i]] == i and vargas[i] == vargas[first[i]] and i < first[i])
by_varga = {g: {"n": int((vargas == g).sum()), "mean_lift": float(lift[vargas == g].mean()),
                "same_at_k": float((vargas[nn[vargas == g]] == g).mean())} for g in sorted(size)}
out = {"run": str(a.run.name), "k": a.k, "n_words": N, "mean_lift": float(lift.mean()),
       "mean_same_at_k": float((vargas[nn] == vargas[:, None]).mean()),
       "null_mean_lift": float(null.mean()), "null_sd": float(null.std()),
       "p_overall": float((np.sum(null >= lift.mean()) + 1) / (a.n_perm + 1)),
       "regression": {nm: {"coef": float(b), "se_cluster": float(s), "t": float(b / s)}
                      for nm, b, s in zip(names, beta, se)},
       "group_permutation_p_abstract_minus_concrete": p_perm,
       "by_varga": dict(sorted(by_varga.items(), key=lambda kv: -kv[1]["mean_lift"])),
       "mutual_nn_pairs": mutual, "mutual_nn_same_varga": mutual_same,
       "cross_varga_mutual_nn": [{"vargas": list(k), "n": n, "examples": ex[k]} for k, n in pairs.most_common(12)]}
json.dump(out, open(a.run / "rq2_words.json", "w"), indent=1, ensure_ascii=False)
print(f"{N} words, k={a.k}: same-varga share {out['mean_same_at_k']:.3f}, lift {out['mean_lift']:+.3f} "
      f"(null {out['null_mean_lift']:+.4f} +- {out['null_sd']:.4f}, p={out['p_overall']:.4f})")
for nm, r in out["regression"].items():
    print(f"  {nm:26s} {r['coef']:+.4f}  (cluster se {r['se_cluster']:.4f}, t {r['t']:+.2f})")
print(f"  abstract - concrete, permutation over vargas: p = {p_perm:.3f}")
print(f"mutual nearest-neighbour pairs: {mutual}, same varga: {mutual_same}")
for r in out["cross_varga_mutual_nn"][:8]:
    print("  ", r["n"], " / ".join(r["vargas"]), "|", "; ".join(r["examples"][:3]))
