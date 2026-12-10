#!/usr/bin/env python3
"""Clean BA-vs-deep comparison on the NEPdb 9-11mer paired subset (361 pairs, 104 pos).

The deep models were evaluated here via analyze_nepdb_911.py: single-branch
score(mut) ROC vs `response` label -> dec3_cedar 0.673, orig_cedar 0.515
(nepdb911_delta_analysis.csv). This script computes mhcflurry BA (-log10 IC50)
on the SAME 361 (allele, mut_pep) pairs and reports ROC/PR/bootstrap CI, plus
DeLong vs the per-sample deep scores (nepdb911_{dec3,orig}_cedar_preds.csv).

Note: mut peptides are already 9-11mer minimal epitopes, so no best-binding
sub-peptide reduction is needed (unlike validate_nepdb_denovo.py on full NEPdb).
"""
import os
import csv
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from statistical_tests import bootstrap_ci, bootstrap_diff, delong_roc

# Full data / precomputed predictions are NOT bundled with this code-only
# release. _FULL_MAIN points at the sibling ImmunoStruct-main checkout
# (see ../ImmunoStruct-main/DATA_AND_WEIGHTS.md); adjust if unpacked elsewhere.
_PROJ_ROOT = os.path.dirname(os.path.realpath(__file__))          # stabimnet/
_FULL_MAIN = os.path.join(os.path.dirname(os.path.dirname(_PROJ_ROOT)), "ImmunoStruct-main")
_FULL_DATA = os.path.join(_FULL_MAIN, "StructIM", "data")
EB = os.path.join(_FULL_DATA, "external_benchmark")
PAIRS = os.path.join(EB, "nepdb_911_pairs.csv")


def load_pairs():
    rows = []
    with open(PAIRS) as f:
        for r in csv.DictReader(f):
            rows.append((r["allele"].strip(), r["mut_pep"].strip().upper(),
                         r["wt_pep"].strip().upper(), int(r["response"])))
    return rows


def deep_mut_scores(name):
    """Map (allele, mut_pep) -> deep single-branch pred_score from the 717-row preds CSV."""
    path = os.path.join(EB, f"nepdb911_{name}_cedar_preds.csv")
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r["allele"].strip(), r["peptide"].strip().upper())] = float(r["pred_score"])
    return d


def main():
    from mhcflurry import Class1AffinityPredictor
    pred = Class1AffinityPredictor.load()

    pairs = load_pairs()
    alleles = [p[0] for p in pairs]
    muts = [p[1] for p in pairs]
    wts = [p[2] for p in pairs]
    y = np.array([p[3] for p in pairs], dtype=int)

    am = pred.predict(muts, alleles=alleles).astype(float)
    aw = pred.predict(wts, alleles=alleles).astype(float)
    ba_mut = -np.log10(np.where(np.isfinite(am) & (am > 0), am, np.nan))
    ba_wt = -np.log10(np.where(np.isfinite(aw) & (aw > 0), aw, np.nan))
    ba_delta = ba_mut - ba_wt

    print(f"NEPdb 9-11mer paired subset: n={len(y)} pos={int(y.sum())}\n")

    deeps = {}
    for name in ("dec3", "orig"):
        smap = deep_mut_scores(name)
        s = np.array([smap.get((a, m), np.nan) for a, m in zip(alleles, muts)])
        deeps[name] = s

    print("  ROC / PR / bootstrap CI (single-branch score(mut) vs response):")
    print(f"  {'model':20s} {'ROC':>7s} {'95% CI':>22s} {'PR':>7s}")
    print("  " + "-" * 58)
    models = {"BA (mhcflurry)": ba_mut,
              "deep dec3_cedar": deeps["dec3"],
              "deep orig_cedar": deeps["orig"]}
    for name, s in models.items():
        m = np.isfinite(s)
        pt, lo, hi = bootstrap_ci(y[m], s[m], n_boot=2000, seed=0)
        pr = average_precision_score(y[m], s[m])
        print(f"  {name:20s} {pt:7.3f} {pt:.3f}[{lo:.3f},{hi:.3f}] {pr:7.3f}")

    print("\n  BA delta (mut - wt) vs response:")
    m = np.isfinite(ba_delta)
    pt, lo, hi = bootstrap_ci(y[m], ba_delta[m], n_boot=2000, seed=0)
    print(f"    BA_delta  ROC {pt:.3f}[{lo:.3f},{hi:.3f}]  PR {average_precision_score(y[m], ba_delta[m]):.3f}")

    print("\n  pairwise DeLong / bootstrap-diff (BA_mut vs deep score_mut):")
    for name, s in deeps.items():
        mm = np.isfinite(ba_mut) & np.isfinite(s)
        d, lo, hi, pb = bootstrap_diff(y[mm], ba_mut[mm], s[mm], n_boot=2000, seed=0)
        z, pd = delong_roc(y[mm], ba_mut[mm], s[mm])
        print(f"    BA vs {name:12s}: dAUC(BA-other)={d:+.3f} [{lo:+.3f},{hi:+.3f}] "
              f"p_boot={pb:.4f}  p_delong={pd:.4f}")


if __name__ == "__main__":
    main()
