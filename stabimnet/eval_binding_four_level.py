#!/usr/bin/env python3
"""
Four-level evaluation of the mhcflurry *binding* modality, mirroring the exact
four-level framework used for the sequence+structure deep models (dec3/v2):

  ① IEDB      immunogenicity classification (in-distribution)
  ② CEDAR     cancer-epitope immunogenicity (in-distribution after finetune)
  ③ Clinical  survival analysis (semi-transfer: per-patient aggregate -> OS/PFS)
  ④ External  zero-shot TESLA / NEPdb / Tier1 (cross-domain)

For every level we report the binding signal in TWO modes:
  - ZERO-SHOT: rank purely by the mhcflurry score (presentation_score for
    IEDB/CEDAR/Tier1/clinical; -log10(IC50) binding_score for TESLA/NEPdb).
    No immunogenicity label is touched -> the modality's *intrinsic* signal.
  - REFIT: 5-fold CV logistic over [binding_score, frac_hydrophobic, net_charge,
    pep_len] -> the deployable "de-novo feature" model (same refit privilege the
    paper gives the deep model, but only 4 sequence-computable features).

Pure numpy/pandas/sklearn/lifelines — no torch, runs in seconds. All mhcflurry
scores are already precomputed (no predictor call here).

Usage:
    python eval_binding_four_level.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test

# Full data / precomputed predictions are NOT bundled with this code-only
# release. _FULL_MAIN points at the sibling ImmunoStruct-main checkout
# (see ../ImmunoStruct-main/DATA_AND_WEIGHTS.md); adjust if unpacked elsewhere.
_PROJ_ROOT = os.path.dirname(os.path.realpath(__file__))          # stabimnet/
_FULL_MAIN = os.path.join(os.path.dirname(os.path.dirname(_PROJ_ROOT)), "ImmunoStruct-main")
DATA = os.path.join(_FULL_MAIN, "StructIM", "data")
BASELINES = os.path.join(_FULL_MAIN, "StructIM-tumor", "baselines")
CLINICAL_CSV = os.path.join(_FULL_MAIN, "StructIM-hla", "clinical_per_patient_consolidated.csv")
TESLA_CSV = os.path.join(DATA, "TESLA", "tesla_608_denovo_features.csv")
NEPDB_CSV = os.path.join(DATA, "NEPdb", "nepdb_denovo_features.csv")
TIER1_CSV = os.path.join(DATA, "external_benchmark", "tier1_baselines_preds.csv")

SEEDS = [42, 43, 44, 45, 46]
HYDROPHOBIC = set("ACFILMVWY")


def seq_features(pep):
    pep = str(pep).upper()
    hydro = sum(1 for c in pep if c in HYDROPHOBIC) / max(len(pep), 1)
    charge = pep.count("R") + pep.count("K") - pep.count("D") - pep.count("E")
    return hydro, charge, len(pep)


def roc(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    m = np.isfinite(s)
    if m.sum() < 2 or len(np.unique(y[m])) < 2:
        return float("nan")
    return roc_auc_score(y[m], s[m])


def pr(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    m = np.isfinite(s)
    if m.sum() < 2 or len(np.unique(y[m])) < 2:
        return float("nan")
    return average_precision_score(y[m], s[m])


def cv_logistic(X, y, n_splits=5, seed=0):
    """Stratified 5-fold CV logistic -> OOF scores -> ROC/PR."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="liblinear")
        clf.fit(scaler.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(scaler.transform(X[te]))[:, 1]
    return roc_auc_score(y, oof), average_precision_score(y, oof)


def agg(vals):
    v = [x for x in vals if not np.isnan(x)]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), float("nan"))


def level_iedb_cedar(tag):
    """Level ①②: per-seed zero-shot binding ROC + 5-fold CV logistic refit."""
    zs, r_roc, r_pr = [], [], []
    for seed in SEEDS:
        csv = os.path.join(BASELINES, f"preds_751015_{tag}_seed{seed}_mhcflurry.csv")
        df = pd.read_csv(csv)
        y = df["immunogenicity"].values.astype(float)
        s = df["mhcflurry_score"].values
        zs.append(roc(y, s))
        feats = np.array([seq_features(p) for p in df["peptide"]])
        X = np.column_stack([s, feats[:, 0], feats[:, 1], feats[:, 2]])
        rr, rp = cv_logistic(X, y)
        r_roc.append(rr); r_pr.append(rp)
    z = agg(zs)
    return z, agg(r_roc), agg(r_pr)


def level_clinical():
    """Level ③: median split on baseline_mhcflurry -> log-rank + Cox OS/PFS."""
    df = pd.read_csv(CLINICAL_CSV).dropna(subset=["OS.Time", "OS.Event", "PFS.Time", "PFS.Event"])
    df["load"] = df["baseline_mhcflurry"].astype(float)
    med = np.percentile(df["load"], 50)
    df["high"] = (df["load"] >= med).astype(int)
    out = {}
    for tag, t, e in [("OS", "OS.Time", "OS.Event"), ("PFS", "PFS.Time", "PFS.Event")]:
        low = df[df["high"] == 0]; high = df[df["high"] == 1]
        lr = logrank_test(low[t], high[t], event_observed_A=low[e], event_observed_B=high[e])
        d = df[[t, e, "high"]].rename(columns={t: "T", e: "E"})
        cph = CoxPHFitter().fit(d, duration_col="T", event_col="E")
        hr = float(np.exp(cph.params_["high"]))
        lo, hi = np.exp(cph.confidence_intervals_.loc["high"].values)
        p = float(cph.summary.loc["high", "p"])
        out[tag] = (hr, lo, hi, p, lr.p_value)
    return out


def level_external():
    """Level ④: zero-shot binding on TESLA / NEPdb / Tier1 (+ NEPdb refit)."""
    res = {}
    tesla = pd.read_csv(TESLA_CSV)
    res["tesla"] = (roc(tesla["label"], tesla["binding_score"]),
                    pr(tesla["label"], tesla["binding_score"]))

    nep = pd.read_csv(NEPDB_CSV)
    ny = (nep["label"] == "P").astype(float).values
    res["nepdb"] = (roc(ny, nep["binding_score"]), pr(ny, nep["binding_score"]))
    Xn = nep[["binding_score", "frac_hydrophobic", "net_charge", "pep_len"]].values
    res["nepdb_refit"] = cv_logistic(Xn, ny)

    tier = pd.read_csv(TIER1_CSV)
    res["tier1"] = (roc(tier["immunogenicity"], tier["mhcflurry_score"]),
                    pr(tier["immunogenicity"], tier["mhcflurry_score"]))
    return res


def main():
    print("=" * 78)
    print("  Four-level evaluation of the mhcflurry BINDING modality")
    print("  (zero-shot = no immunogenicity label; refit = 5-fold CV logistic)")
    print("=" * 78)

    print("\n  --- Level ①②: in-distribution (per-seed 75/10/15 test fold, 5 seeds) ---")
    for tag, name in [("iedb", "① IEDB"), ("cedar", "② CEDAR")]:
        z, rr, rp = level_iedb_cedar(tag)
        print(f"  {name:12s} zero-shot binding   ROC={z[0]:.4f}±{z[1]:.4f}")
        print(f"  {'':12s} refit (4-seq logistic) ROC={rr[0]:.4f}±{rr[1]:.4f}  PR={rp[0]:.4f}±{rp[1]:.4f}")

    print("\n  --- Level ③: clinical survival (median split on per-patient binding load) ---")
    clin = level_clinical()
    for tag in ("OS", "PFS"):
        hr, lo, hi, p, lr = clin[tag]
        print(f"  {tag}: log-rank p={lr:.4f}  Cox HR={hr:.3f} [{lo:.3f},{hi:.3f}] p={p:.4f}")

    print("\n  --- Level ④: external zero-shot (cross-domain) ---")
    ext = level_external()
    print(f"  TESLA 608  zero-shot binding   ROC={ext['tesla'][0]:.4f}  PR={ext['tesla'][1]:.4f}")
    print(f"  NEPdb      zero-shot binding   ROC={ext['nepdb'][0]:.4f}  PR={ext['nepdb'][1]:.4f}")
    print(f"  NEPdb      refit (4-seq)       ROC={ext['nepdb_refit'][0]:.4f}  PR={ext['nepdb_refit'][1]:.4f}")
    print(f"  Tier1      zero-shot binding   ROC={ext['tier1'][0]:.4f}  PR={ext['tier1'][1]:.4f}")


if __name__ == "__main__":
    main()
