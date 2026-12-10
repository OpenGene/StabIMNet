#!/usr/bin/env python3
"""BA vs deep on external Tier1 (4789 pMHC, 443 pos, peptide-disjoint from IEDB+CEDAR).
Bootstrap CI + DeLong. Deep preds are precomputed (orig/dec3, IEDB and CEDAR weights)."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from statistical_tests import bootstrap_ci, bootstrap_diff, delong_roc

# Full data / precomputed predictions are NOT bundled with this code-only
# release. _FULL_MAIN points at the sibling ImmunoStruct-main checkout
# (see ../ImmunoStruct-main/DATA_AND_WEIGHTS.md); adjust if unpacked elsewhere.
_PROJ_ROOT = os.path.dirname(os.path.realpath(__file__))          # stabimnet/
_FULL_MAIN = os.path.join(os.path.dirname(os.path.dirname(_PROJ_ROOT)), "ImmunoStruct-main")
_FULL_DATA = os.path.join(_FULL_MAIN, "StructIM", "data")
EB = os.path.join(_FULL_DATA, "external_benchmark")


def main():
    base = pd.read_csv(os.path.join(EB, "tier1_baselines_preds.csv"))
    y = base["immunogenicity"].values.astype(float)
    ba = base["mhcflurry_score"].values

    deep_files = {
        "deep original (IEDB)": "tier1_orig_preds.csv",
        "deep original (CEDAR)": "tier1_orig_cedar_preds.csv",
        "deep dec3 (IEDB)": "tier1_dec3_preds.csv",
        "deep dec3 (CEDAR)": "tier1_dec3_cedar_preds.csv",
    }
    print(f"Tier1: n={len(y)} pos={int(y.sum())}\n")
    print(f"  {'model':22s} {'ROC':>7s} {'95% CI':>20s}")
    print("  " + "-" * 52)
    for name, f in [("BA (mhcflurry)", None)] + [(k, v) for k, v in deep_files.items()]:
        s = ba if f is None else pd.read_csv(os.path.join(EB, f))["pred_score"].values
        m = np.isfinite(s)
        pt, lo, hi = bootstrap_ci(y[m], s[m], n_boot=2000, seed=0)
        print(f"  {name:22s} {pt:7.3f} {pt:.3f}[{lo:.3f},{hi:.3f}]")

    print("\n  pairwise (DeLong / bootstrap-diff) vs BA:")
    for name, f in deep_files.items():
        s = pd.read_csv(os.path.join(EB, f))["pred_score"].values
        m = np.isfinite(s) & np.isfinite(ba)
        d, lo, hi, pb = bootstrap_diff(y[m], ba[m], s[m], n_boot=2000, seed=0)
        z, pd_ = delong_roc(y[m], ba[m], s[m])
        print(f"    BA vs {name:22s}: dAUC={d:+.3f} [{lo:+.3f},{hi:+.3f}] "
              f"p_boot={pb:.4f}  p_delong={pd_:.4f}")


if __name__ == "__main__":
    main()
