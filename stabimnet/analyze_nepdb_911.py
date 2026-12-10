#!/usr/bin/env python3
"""Analyze the NEPdb 9-11mer paired feasibility probe.

For each single-branch model's predictions over the 717 mut+wt pMHCs, pair the
scores back up into (mut, wt) and test whether the mutation-delta signal
``delta = score(mut) - score(wt)`` predicts T-cell response better than the
single-branch ``score(mut)`` alone. This is the external analogue of the CEDAR
comparative-learning objective.

Reports per model: n_pairs (matched), ROC of score_mut / score_wt / delta,
mean delta for pos vs neg (with Mann-Whitney U), and per-allele ROC(delta).
"""
import os
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu

# Full data / precomputed predictions are NOT bundled with this code-only
# release. _FULL_MAIN points at the sibling ImmunoStruct-main checkout
# (see ../ImmunoStruct-main/DATA_AND_WEIGHTS.md); adjust if unpacked elsewhere.
_PROJ_ROOT = os.path.dirname(os.path.realpath(__file__))          # stabimnet/
_FULL_MAIN = os.path.join(os.path.dirname(os.path.dirname(_PROJ_ROOT)), "ImmunoStruct-main")
DATA = os.path.join(_FULL_MAIN, "StructIM", "data")


def roc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True, help="preds CSVs (allele,peptide,pred_score)")
    ap.add_argument("--names", nargs="+", required=True, help="labels for each preds file")
    ap.add_argument("--out-dir", default=os.path.join(DATA, "external_benchmark"))
    args = ap.parse_args()
    assert len(args.preds) == len(args.names)

    pairs = pd.read_csv(os.path.join(DATA, "external_benchmark", "nepdb_911_pairs.csv"))
    rows = []
    for name, pf in zip(args.names, args.preds):
        preds = pd.read_csv(pf)[["allele", "peptide", "pred_score"]]
        smap = dict(zip(zip(preds["allele"], preds["peptide"]), preds["pred_score"]))
        p = pairs.copy()
        p["smut"] = [smap.get((a, q), np.nan) for a, q in zip(p["allele"], p["mut_pep"])]
        p["swt"] = [smap.get((a, q), np.nan) for a, q in zip(p["allele"], p["wt_pep"])]
        p["delta"] = p["smut"] - p["swt"]
        ok = p["smut"].notna() & p["swt"].notna()
        pp = p[ok].reset_index(drop=True)
        y = pp["response"].values.astype(int)
        pos = y == 1
        dpos, dneg = pp.loc[pos, "delta"].values, pp.loc[~pos, "delta"].values
        u = mannwhitneyu(dpos, dneg, alternative="two-sided") if (len(dpos) and len(dneg)) else None
        rows.append({
            "model": name,
            "n_pairs": int(ok.sum()),
            "n_pos": int(pos.sum()),
            "roc_score_mut": roc(y, pp["smut"].values),
            "roc_score_wt": roc(y, pp["swt"].values),
            "roc_delta": roc(y, pp["delta"].values),
            "mean_delta_pos": float(np.mean(dpos)) if len(dpos) else float("nan"),
            "mean_delta_neg": float(np.mean(dneg)) if len(dneg) else float("nan"),
            "mw_u_p": float(u.pvalue) if u else float("nan"),
        })
        # per-allele delta ROC (only alleles with >=1 pos and >=1 neg)
        per = []
        for a, g in pp.groupby("allele"):
            if (g["response"] == 1).sum() >= 1 and (g["response"] == 0).sum() >= 1:
                per.append((a, len(g), roc(g["response"].values, g["delta"].values)))
        if per:
            print(f"\n[{name}] per-allele delta ROC (n, roc):")
            for a, n, r in sorted(per, key=lambda t: -t[1]):
                print(f"  {a:14s} n={n:3d}  ROC(delta)={r:.3f}")

    out = pd.DataFrame(rows)
    print("\n=== NEPdb 9-11mer paired feasibility (delta = score_mut - score_wt) ===")
    print(out.to_string(index=False))
    out.to_csv(os.path.join(args.out_dir, "nepdb911_delta_analysis.csv"), index=False)
    print(f"\n[saved] {os.path.join(args.out_dir, 'nepdb911_delta_analysis.csv')}")


if __name__ == "__main__":
    main()
