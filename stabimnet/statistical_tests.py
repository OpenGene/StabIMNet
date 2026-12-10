#!/usr/bin/env python3
"""Bootstrap 95% CIs + pairwise significance tests for the paper's key numbers.

Recomputes the load-bearing out-of-fold predictions exactly as the original
scripts do (eval_features_tesla.py / compute_denovo_features.py /
validate_nepdb_denovo.py / analyze_allele_seen_ood.py), then attaches:

  * paired bootstrap 95% CI on ROC-AUC and PR-AUC for every headline number
  * pairwise tests (bootstrap difference + analytic DeLong) for the comparisons
    that carry the argument: de-novo/feature vs deep, fusion vs feature-only
    (redundancy), and seen-vs-OOD equivalence.

Everything here is post-hoc on already-computed predictions/features — no model
retraining, no mhcflurry re-prediction (binding scores are precomputed in the
denovo_features / benchmark CSVs).

Usage:
    python statistical_tests.py            # TESLA 608 + NEPdb + OOD-vs-seen
    python statistical_tests.py --n-boot 2000 --seed 0
"""
import os
import csv
import argparse

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Full data / precomputed predictions are NOT bundled with this code-only
# release. _FULL_MAIN points at the sibling ImmunoStruct-main checkout
# (see ../ImmunoStruct-main/DATA_AND_WEIGHTS.md); adjust if unpacked elsewhere.
_PROJ_ROOT = os.path.dirname(os.path.realpath(__file__))          # stabimnet/
_FULL_MAIN = os.path.join(os.path.dirname(os.path.dirname(_PROJ_ROOT)), "ImmunoStruct-main")
DATA = os.path.join(_FULL_MAIN, "StructIM", "data")
TESLA_DIR = os.path.join(DATA, "TESLA")

# ---------------------------------------------------------------- bootstrap ---

def _bootstrap_metric(y, s, metric, n_boot, rng):
    n = len(y)
    point = metric(y, s)
    vals = np.full(n_boot, np.nan)
    for b in range(n_boot):
        bi = rng.randint(0, n, n)
        if len(np.unique(y[bi])) < 2:
            continue
        vals[b] = metric(y[bi], s[bi])
    vals = vals[~np.isnan(vals)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, lo, hi


def bootstrap_ci(y, s, metric=roc_auc_score, n_boot=2000, seed=0):
    """Point estimate + percentile 95% CI for a metric on fixed scores."""
    return _bootstrap_metric(np.asarray(y), np.asarray(s), metric, n_boot,
                             np.random.RandomState(seed))


def bootstrap_diff(y, s1, s2, metric=roc_auc_score, n_boot=2000, seed=0):
    """Paired bootstrap of AUC(s1)-AUC(s2) -> (diff, lo, hi, two-sided p)."""
    y = np.asarray(y)
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    rng = np.random.RandomState(seed)
    n = len(y)
    d_point = metric(y, s1) - metric(y, s2)
    vals = np.full(n_boot, np.nan)
    for b in range(n_boot):
        bi = rng.randint(0, n, n)
        if len(np.unique(y[bi])) < 2:
            continue
        vals[b] = metric(y[bi], s1[bi]) - metric(y[bi], s2[bi])
    vals = vals[~np.isnan(vals)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p = 2.0 * min(float(np.mean(vals <= 0)), float(np.mean(vals >= 0)))
    p = min(p, 1.0)
    return d_point, lo, hi, p


def delong_roc(y_true, s1, s2):
    """Two-sided DeLong test for equality of two ROC-AUCs (same samples).

    Returns (z, p). Structural-component estimator of DeLong et al. (1988).
    """
    y = np.asarray(y_true, dtype=int)
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan

    def structural(s):
        V = np.zeros(n)
        s_pos = s[y == 1]
        s_neg = s[y == 0]
        for i in np.where(y == 1)[0]:
            V[i] = (1.0 / n_neg) * np.sum((s[i] > s_neg) + 0.5 * (s[i] == s_neg))
        for i in np.where(y == 0)[0]:
            V[i] = (1.0 / n_pos) * np.sum((s_pos > s[i]) + 0.5 * (s_pos == s[i]))
        return V

    V1 = structural(s1)
    V2 = structural(s2)
    auc1 = V1.mean()
    auc2 = V2.mean()
    S = np.cov(V1, V2, ddof=1)
    var_diff = (S[0, 0] + S[1, 1] - 2 * S[0, 1]) / n
    if not np.isfinite(var_diff) or var_diff <= 0:
        return np.nan, np.nan
    z = (auc1 - auc2) / np.sqrt(var_diff)
    p = 2.0 * (1.0 - norm.cdf(abs(z)))
    return z, p


def orient(y, s):
    """Flip a univariate score so higher == more positive (label 1)."""
    s = np.asarray(s, dtype=float)
    if roc_auc_score(y, s) < 0.5:
        return -s
    return s


# ------------------------------------------------------------- helpers (data) --

def tofloat(v):
    if v == "" or v is None:
        return np.nan
    return float(v)


def dedup_tesla(rows):
    seen, out = {}, []
    for r in rows:
        k = (r["hla"], r["peptide"])
        if k in seen:
            continue
        seen[k] = r
        out.append(r)
    return out


def loo_logistic(X, y, max_iter=2000):
    """Leave-one-out OOF predictions of a logistic regression."""
    if len(np.unique(y)) < 2:
        return None
    Xs = StandardScaler().fit_transform(X)
    oof = np.zeros(len(y))
    clf = LogisticRegression(max_iter=max_iter)
    for tr, te in LeaveOneOut().split(Xs):
        clf.fit(Xs[tr], y[tr])
        oof[te] = clf.predict_proba(Xs[te])[0, 1]
    return oof


def loo_gbm(X, y):
    if len(np.unique(y)) < 2:
        return None
    Xs = StandardScaler().fit_transform(X)
    oof = np.zeros(len(y))
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=2, random_state=0)
    for tr, te in LeaveOneOut().split(Xs):
        clf.fit(Xs[tr], y[tr])
        oof[te] = clf.predict_proba(Xs[te])[0, 1]
    return oof


def cv5_logistic(X, y):
    if len(np.unique(y)) < 2:
        return None
    oof = np.zeros(len(y))
    clf = LogisticRegression(max_iter=3000)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        Xs = StandardScaler().fit(X[tr])
        clf.fit(Xs.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(Xs.transform(X[te]))[:, 1]
    return oof


# ------------------------------------------------------------- TESLA loading --

FEATURES_ALL = [  # name, deployable?
    ("binding_score", True), ("tumor_abundance", True), ("binding_stability", True),
    ("frac_hydrophobic", True), ("agretopicity", True), ("foreignness", True),
    ("mutation_position", True), ("pep_len", True), ("number_predicting", False),
]
DENOVO_TIER1 = ["binding_score", "frac_hydrophobic", "net_charge", "pep_len"]


def load_tesla_features(split):
    rows = dedup_tesla(load_csv(os.path.join(TESLA_DIR, f"tesla_{split}_features.csv")))
    y = np.array([int(r["label"]) for r in rows], dtype=float)
    cols, names = [], []
    for name, dep in FEATURES_ALL:
        if name == "binding_score":
            aff = np.array([tofloat(r["binding_affinity"]) for r in rows])
            aff = np.where(np.isfinite(aff) & (aff > 0), aff, np.nan)
            col = -np.log10(aff)
        else:
            col = np.array([tofloat(r[name]) for r in rows])
        cols.append(col)
        names.append(name)
    X = np.stack(cols, axis=1)
    keep = ~np.all(np.isnan(X), axis=0)
    X = X[:, keep]
    names = [n for n, k in zip(names, keep) if k]
    return rows, y, X, names


def load_tesla_denovo(split):
    rows = dedup_tesla(load_csv(os.path.join(TESLA_DIR, f"tesla_{split}_denovo_features.csv")))
    y = np.array([int(r["label"]) for r in rows], dtype=float)
    X = np.stack([np.array([tofloat(r[n]) for r in rows]) for n in DENOVO_TIER1], axis=1)
    return rows, y, X


def load_tesla_deep(split, tag):
    # tag: 'v2' -> tesla_{split}_v2_diag.csv (col v2_pred)
    #      'v6' -> tesla_{split}_foreignness_diag.csv (col v6_pred)
    if tag == "v2":
        path = os.path.join(TESLA_DIR, f"tesla_{split}_v2_diag.csv")
        col = "v2_pred"
    else:
        path = os.path.join(TESLA_DIR, f"tesla_{split}_foreignness_diag.csv")
        col = "v6_pred"
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r["hla"], r["peptide"])] = tofloat(r[col])
    return d


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- reporting --

def fmt_ci(point, lo, hi):
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def report_metric_table(title, models, metric=roc_auc_score, n_boot=2000, seed=0):
    print(f"\n{'=' * 92}")
    print(f"  {title}")
    print(f"{'=' * 92}")
    print(f"  {'model':34s} {'n':>5s} {'pos':>4s} {'AUC':>8s} {'95% CI':>22s}")
    print("  " + "-" * 80)
    for name, y, s in models:
        m = np.isfinite(s)
        y2, s2 = y[m], s[m]
        if len(np.unique(y2)) < 2:
            continue
        pt, lo, hi = bootstrap_ci(y2, s2, metric=metric, n_boot=n_boot, seed=seed)
        print(f"  {name:34s} {len(y2):5d} {int(y2.sum()):4d} "
              f"{pt:8.3f} {fmt_ci(pt, lo, hi):>22s}")


def report_diff_tests(title, pairs, n_boot=2000, seed=0):
    print(f"\n{'=' * 92}")
    print(f"  {title}")
    print(f"{'=' * 92}")
    print(f"  {'comparison':40s} {'dAUC':>7s} {'boot 95% CI':>22s} "
          f"{'p(boot)':>8s} {'p(DeLong)':>9s}")
    print("  " + "-" * 92)
    for a_name, b_name, y, s1, s2 in pairs:
        m = np.isfinite(s1) & np.isfinite(s2)
        y2, s1b, s2b = y[m], s1[m], s2[m]
        if len(np.unique(y2)) < 2:
            continue
        d, lo, hi, p = bootstrap_diff(y2, s1b, s2b, n_boot=n_boot, seed=seed)
        z, p_d = delong_roc(y2, s1b, s2b)
        ps = f"{p:.4f}" if np.isfinite(p) else "  n/a"
        pd_ = f"{p_d:.4f}" if np.isfinite(p_d) else "  n/a"
        print(f"  {a_name+' vs '+b_name:40s} {d:7.3f} {fmt_ci(d, lo, hi):>22s} "
              f"{ps:>8s} {pd_:>9s}")


# ------------------------------------------------------------------- TESLA ----

def run_tesla(n_boot, seed):
    split = "608"
    rows, y, Xf, feat_names = load_tesla_features(split)
    rows_d, y_d, Xd = load_tesla_denovo(split)
    v2 = load_tesla_deep(split, "v2")
    v6 = load_tesla_deep(split, "v6")

    # align: build a row-keyed index for deep scores
    keys = [(r["hla"], r["peptide"]) for r in rows]
    s_v2 = np.array([v2.get(k, np.nan) for k in keys])
    s_v6 = np.array([v6.get(k, np.nan) for k in keys])

    # de-novo: mhcflurry binding score + 4-feature logistic (LOO) on all-finite
    bs_denovo = Xd[:, 0]  # binding_score
    fin_d = np.all(np.isfinite(Xd), axis=1)
    Xd_f, y_d_f = Xd[fin_d], y_d[fin_d]
    oof_denovo = np.full(len(y_d), np.nan)
    oof_denovo[fin_d] = loo_logistic(Xd_f, y_d_f)

    # feature-only logistic + GBM (LOO) on all-finite 9-feature subset
    fin_f = np.all(np.isfinite(Xf), axis=1)
    Xf_f, y_f = Xf[fin_f], y[fin_f]
    oof_feat = np.full(len(y), np.nan)
    oof_feat[fin_f] = loo_logistic(Xf_f, y_f)
    oof_gbm = np.full(len(y), np.nan)
    oof_gbm[fin_f] = loo_gbm(Xf_f, y_f)

    # deployable (drop number_predicting) logistic
    rows_f = load_csv(os.path.join(TESLA_DIR, f"tesla_{split}_features.csv"))
    rows_f = dedup_tesla(rows_f)
    cols_dep, names_dep = [], []
    for name, dep in FEATURES_ALL:
        if not dep:
            continue
        if name == "binding_score":
            aff = np.array([tofloat(r["binding_affinity"]) for r in rows_f])
            aff = np.where(np.isfinite(aff) & (aff > 0), aff, np.nan)
            col = -np.log10(aff)
        else:
            col = np.array([tofloat(r[name]) for r in rows_f])
        cols_dep.append(col)
        names_dep.append(name)
    Xdep = np.stack(cols_dep, axis=1)
    keep = ~np.all(np.isnan(Xdep), axis=0)
    Xdep = Xdep[:, keep]
    fin_dep = np.all(np.isfinite(Xdep), axis=1)
    oof_dep = np.full(len(y), np.nan)
    oof_dep[fin_dep] = loo_logistic(Xdep[fin_dep], y[fin_dep])

    # fusion: features + deep score (LOO logistic) on finite subset
    def fusion(deep_score):
        Xf2 = np.column_stack([Xf, deep_score])
        fin = np.all(np.isfinite(Xf2), axis=1)
        oof = np.full(len(y), np.nan)
        oof[fin] = loo_logistic(Xf2[fin], y[fin])
        return oof

    oof_fus_v2 = fusion(s_v2)
    oof_fus_v6 = fusion(s_v6)

    # oriented binding (univariate)
    bs_oriented = orient(y_d, bs_denovo)

    print(f"\nTESLA 608: n={len(y)} pos={int(y.sum())} "
          f"(feature-finite n={int(fin_f.sum())}, de-novo-finite n={int(fin_d.sum())})")

    models = [
        ("mhcflurry binding (de-novo)", y_d, bs_oriented),
        ("de-novo logistic (LOO)", y_d, oof_denovo),
        ("feature-only logistic (LOO)", y, oof_feat),
        ("feature-only GBM (LOO)", y, oof_gbm),
        ("deployable logistic (LOO)", y, oof_dep),
        ("deep v2 (zero-shot)", y, s_v2),
        ("deep v6 (zero-shot)", y, s_v6),
        ("fusion v2+features (LOO)", y, oof_fus_v2),
        ("fusion v6+features (LOO)", y, oof_fus_v6),
    ]
    report_metric_table("TESLA 608 — ROC-AUC bootstrap 95% CI", models,
                        metric=roc_auc_score, n_boot=n_boot, seed=seed)
    report_metric_table("TESLA 608 — PR-AUC bootstrap 95% CI", models,
                        metric=average_precision_score, n_boot=n_boot, seed=seed)

    pairs = [
        ("de-novo logistic", "deep v2", y_d, oof_denovo, s_v2),
        ("de-novo logistic", "deep v6", y_d, oof_denovo, s_v6),
        ("feature logistic", "deep v2", y, oof_feat, s_v2),
        ("feature logistic", "deep v6", y, oof_feat, s_v6),
        ("mhcflurry binding", "deep v2", y_d, bs_oriented, s_v2),
        ("mhcflurry binding", "deep v6", y_d, bs_oriented, s_v6),
        ("fusion v2+feat", "feature logistic", y, oof_fus_v2, oof_feat),
        ("fusion v6+feat", "feature logistic", y, oof_fus_v6, oof_feat),
    ]
    report_diff_tests("TESLA 608 — pairwise AUC difference tests", pairs,
                      n_boot=n_boot, seed=seed)


# ------------------------------------------------------------------- NEPdb ----

def run_nepdb(n_boot, seed):
    path = os.path.join(DATA, "NEPdb", "nepdb_denovo_features.csv")
    rows = load_csv(path)
    y = np.array([1.0 if r["label"] == "P" else 0.0 for r in rows], dtype=float)
    X = np.stack([np.array([tofloat(r[n]) for r in rows]) for n in DENOVO_TIER1], axis=1)
    fin = np.all(np.isfinite(X), axis=1)
    Xf, yf = X[fin], y[fin]
    bs = orient(yf, Xf[:, 0])
    oof_log = cv5_logistic(Xf, yf)

    print(f"\nNEPdb: n={len(y)} pos={int(y.sum())} (finite n={int(fin.sum())})")
    models = [
        ("mhcflurry binding (de-novo)", yf, bs),
        ("de-novo logistic (5-fold)", yf, oof_log),
    ]
    report_metric_table("NEPdb — ROC-AUC bootstrap 95% CI", models,
                        metric=roc_auc_score, n_boot=n_boot, seed=seed)
    report_metric_table("NEPdb — PR-AUC bootstrap 95% CI", models,
                        metric=average_precision_score, n_boot=n_boot, seed=seed)


# ------------------------------------------------------------ OOD vs seen ----

def run_ood_seen(n_boot, seed):
    bench = load_csv(os.path.join(DATA, "allele_balanced_benchmark.csv"))
    iedb_path = os.path.join(DATA, "ImmunoStruct_IEDB_data.csv")
    seen_alleles = set()
    with open(iedb_path) as f:
        for r in csv.DictReader(f):
            seen_alleles.add(r["allele"].strip())

    def strata(key):
        return [r for r in bench if (r["allele"] in seen_alleles) == (key == "seen")]

    def binding_score_vec(rs):
        return np.array([tofloat(r["binding_score"]) for r in rs])

    def y_vec(rs):
        return np.array([int(r["label"]) for r in rs], dtype=float)

    print(f"\nOOD-vs-seen (allele-balanced benchmark, {len(bench)} rows):")
    print(f"  {'stratum':8s} {'n':>6s} {'pos':>5s} {'bind ROC':>22s} {'logistic ROC':>22s}")
    print("  " + "-" * 72)
    for key in ("seen", "ood"):
        rs = strata(key)
        y = y_vec(rs)
        bs = binding_score_vec(rs)
        m = np.isfinite(bs)
        bs_or = orient(y[m], bs[m])
        pt, lo, hi = bootstrap_ci(y[m], bs_or, n_boot=n_boot, seed=seed)
        bind_str = f"{fmt_ci(pt, lo, hi)}"
        # logistic 5-fold on 4 features
        X = np.stack([np.array([tofloat(r[n]) for r in rs]) for n in DENOVO_TIER1], axis=1)
        fin = np.all(np.isfinite(X), axis=1)
        if fin.sum() >= 10 and len(np.unique(y[fin])) >= 2:
            oof = cv5_logistic(X[fin], y[fin])
            pt2, lo2, hi2 = bootstrap_ci(y[fin], oof, n_boot=n_boot, seed=seed)
            log_str = fmt_ci(pt2, lo2, hi2)
        else:
            log_str = "n/a"
        print(f"  {key:8s} {len(y):6d} {int(y.sum()):5d} {bind_str:>22s} {log_str:>22s}")

    # HLA-C pooled (OOD C only)
    rs_c = [r for r in bench if r["locus"] == "C" and r["allele"] not in seen_alleles]
    y_c = y_vec(rs_c)
    bs_c = binding_score_vec(rs_c)
    m = np.isfinite(bs_c)
    bs_c_or = orient(y_c[m], bs_c[m])
    pt, lo, hi = bootstrap_ci(y_c[m], bs_c_or, n_boot=n_boot, seed=seed)
    print(f"\n  HLA-C (OOD, pooled binding): n={int(m.sum())} pos={int(y_c[m].sum())} "
          f"ROC {fmt_ci(pt, lo, hi)}")


# --------------------------------------------------------------------- main ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_tesla(args.n_boot, args.seed)
    run_nepdb(args.n_boot, args.seed)
    run_ood_seen(args.n_boot, args.seed)
    print("\ndone.")


if __name__ == "__main__":
    main()
