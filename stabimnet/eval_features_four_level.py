#!/usr/bin/env python3
"""
Four-level evaluation of the DEPLOYABLE FEATURE modality (the "integration"
candidate), extending eval_binding_four_level.py in two directions:

  (1) refit model: logistic -> logistic AND gradient boosting (GBM), to test
      whether non-linear / interaction structure lifts the de-novo ceiling.
  (2) feature breadth: the 4 de-novo sequence features are used everywhere;
      on TESLA we additionally evaluate the RICH consortium feature set
      (binding_stability, agretopicity, foreignness, tumor_abundance,
      mutation_position) to ask whether signals BEYOND binding affinity add
      anything cross-domain.

Four levels (same framework as the deep-model audit):
  ① IEDB      immunogenicity classification (in-distribution)
  ② CEDAR     cancer-epitope immunogenicity (in-distribution)
  ③ Clinical  survival analysis (per-patient binding load -> OS/PFS)
  ④ External  TESLA / NEPdb / Tier1 (cross-domain)

Pure numpy/pandas/sklearn/lifelines. Usage: python eval_features_four_level.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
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
TESLA_DENOVO = os.path.join(DATA, "TESLA", "tesla_608_denovo_features.csv")
TESLA_RICH = os.path.join(DATA, "TESLA", "tesla_608_features.csv")
NEPDB_CSV = os.path.join(DATA, "NEPdb", "nepdb_denovo_features.csv")
TIER1_CSV = os.path.join(DATA, "external_benchmark", "tier1_baselines_preds.csv")

SEEDS = [42, 43, 44, 45, 46]
HYDROPHOBIC = set("ACFILMVWY")


def seq_features(pep):
    pep = str(pep).upper()
    hydro = sum(1 for c in pep if c in HYDROPHOBIC) / max(len(pep), 1)
    charge = pep.count("R") + pep.count("K") - pep.count("D") - pep.count("E")
    return hydro, charge, len(pep)


def logistic_factory():
    return LogisticRegression(max_iter=2000, C=1.0, solver="liblinear")


def gbm_factory():
    return GradientBoostingClassifier(n_estimators=200, max_depth=2, random_state=0)


def cv_predict(X, y, clf_factory, n_splits=5, seed=0, loo=False):
    """OOF predictions; stratified k-fold (or LOO). Returns (oof, n_eff)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n = len(y)
    oof = np.zeros(n)
    if loo:
        splits = [(np.arange(n) != i, np.array([i])) for i in range(n)]
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(X, y))
    for tr, te in splits:
        scaler = StandardScaler().fit(X[tr])
        clf = clf_factory()
        clf.fit(scaler.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(scaler.transform(X[te]))[:, 1]
    return oof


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


def agg(vals):
    v = [x for x in vals if not np.isnan(x)]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), float("nan"))


def level_iedb_cedar(tag):
    """Level ①②: zero-shot binding + 4-seq-feature refit (logistic & GBM)."""
    zs, lr_roc, gb_roc = [], [], []
    for seed in SEEDS:
        df = pd.read_csv(os.path.join(BASELINES, f"preds_751015_{tag}_seed{seed}_mhcflurry.csv"))
        y = df["immunogenicity"].values.astype(float)
        s = df["mhcflurry_score"].values
        zs.append(roc(y, s))
        feats = np.array([seq_features(p) for p in df["peptide"]])
        X = np.column_stack([s, feats[:, 0], feats[:, 1], feats[:, 2]])
        y_int = y.astype(int)
        lr_roc.append(roc_auc_score(y_int, cv_predict(X, y_int, logistic_factory, seed=seed)))
        gb_roc.append(roc_auc_score(y_int, cv_predict(X, y_int, gbm_factory, seed=seed)))
    return agg(zs), agg(lr_roc), agg(gb_roc)


def level_clinical():
    """Level ③: median split on per-patient binding load -> OS/PFS."""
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


def tesla_features(rich=False):
    """Return (rows, X4, y, Xrich, rich_names). rich requires consortium csv."""
    den = pd.read_csv(TESLA_DENOVO)
    seen, rows = set(), []
    for _, r in den.iterrows():
        k = (r["hla"], r["peptide"])
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    y = np.array([int(r["label"]) for r in rows])
    X4 = np.column_stack([
        [r["binding_score"] for r in rows],
        [r["frac_hydrophobic"] for r in rows],
        [r["net_charge"] for r in rows],
        [r["pep_len"] for r in rows],
    ]).astype(float)
    if not rich:
        return rows, X4, y, None, None
    rich_csv = pd.read_csv(TESLA_RICH)
    rmap = {(r["hla"], r["peptide"]): r for _, r in rich_csv.iterrows()}
    names = ["binding_score", "binding_stability", "agretopicity", "foreignness",
             "tumor_abundance", "mutation_position", "frac_hydrophobic", "pep_len"]
    cols = []
    for name in names:
        col = []
        for r in rows:
            rr = rmap.get((r["hla"], r["peptide"]))
            if name == "binding_score":
                aff = float(rr["binding_affinity"]) if rr is not None else np.nan
                col.append(-np.log10(aff) if np.isfinite(aff) and aff > 0 else np.nan)
            else:
                v = rr[name] if rr is not None else np.nan
                try:
                    col.append(float(v))
                except (TypeError, ValueError):
                    col.append(np.nan)
        cols.append(np.array(col))
    Xrich = np.column_stack(cols)
    keep = ~np.all(np.isnan(Xrich), axis=0)
    return rows, X4, y, Xrich[:, keep], [n for n, k in zip(names, keep) if k]


def level_external():
    res = {}
    # TESLA: 4-feature + rich (LOO logistic & GBM)
    rows, X4, y, Xrich, rich_names = tesla_features(rich=True)
    y_int = y.astype(int)
    res["tesla_zs"] = (roc(y, X4[:, 0]), pr(y, X4[:, 0]))
    res["tesla_4_log"] = (roc_auc_score(y_int, cv_predict(X4, y_int, logistic_factory, loo=True)),
                          average_precision_score(y_int, cv_predict(X4, y_int, logistic_factory, loo=True)))
    oof4g = cv_predict(X4, y_int, gbm_factory, loo=True)
    res["tesla_4_gbm"] = (roc_auc_score(y_int, oof4g), average_precision_score(y_int, oof4g))
    fin = np.all(np.isfinite(Xrich), axis=1)
    Xr, yr = Xrich[fin], y_int[fin]
    res["tesla_rich_n"] = int(fin.sum())
    res["tesla_rich_names"] = rich_names
    res["tesla_rich_log"] = (roc_auc_score(yr, cv_predict(Xr, yr, logistic_factory, loo=True)),
                             average_precision_score(yr, cv_predict(Xr, yr, logistic_factory, loo=True)))
    oofrg = cv_predict(Xr, yr, gbm_factory, loo=True)
    res["tesla_rich_gbm"] = (roc_auc_score(yr, oofrg), average_precision_score(yr, oofrg))

    # NEPdb: 4 features (5-fold CV)
    nep = pd.read_csv(NEPDB_CSV)
    ny = (nep["label"] == "P").astype(int).values
    Xn = nep[["binding_score", "frac_hydrophobic", "net_charge", "pep_len"]].values
    res["nepdb_zs"] = (roc(ny, Xn[:, 0]), pr(ny, Xn[:, 0]))
    res["nepdb_4_log"] = (roc_auc_score(ny, cv_predict(Xn, ny, logistic_factory, seed=42)),
                          average_precision_score(ny, cv_predict(Xn, ny, logistic_factory, seed=42)))
    res["nepdb_4_gbm"] = (roc_auc_score(ny, cv_predict(Xn, ny, gbm_factory, seed=42)),
                          average_precision_score(ny, cv_predict(Xn, ny, gbm_factory, seed=42)))

    # Tier1: binding + 3 seq features (5-fold CV)
    tier = pd.read_csv(TIER1_CSV)
    ty = tier["immunogenicity"].values.astype(int)
    s = tier["mhcflurry_score"].values
    feats = np.array([seq_features(p) for p in tier["peptide"]])
    Xt = np.column_stack([s, feats[:, 0], feats[:, 1], feats[:, 2]])
    res["tier1_zs"] = (roc(ty, s), pr(ty, s))
    res["tier1_4_log"] = (roc_auc_score(ty, cv_predict(Xt, ty, logistic_factory, seed=42)),
                          average_precision_score(ty, cv_predict(Xt, ty, logistic_factory, seed=42)))
    res["tier1_4_gbm"] = (roc_auc_score(ty, cv_predict(Xt, ty, gbm_factory, seed=42)),
                          average_precision_score(ty, cv_predict(Xt, ty, gbm_factory, seed=42)))
    return res


def main():
    print("=" * 80)
    print("  Four-level evaluation of the DEPLOYABLE FEATURE modality")
    print("  (refit = 5-fold/LOO CV logistic AND gradient boosting)")
    print("=" * 80)

    print("\n  --- Level ①②: in-distribution (5 seeds, 75/10/15 test fold) ---")
    for tag, name in [("iedb", "① IEDB"), ("cedar", "② CEDAR")]:
        z, lr, gb = level_iedb_cedar(tag)
        print(f"  {name:12s} zero-shot binding       ROC={z[0]:.4f}±{z[1]:.4f}")
        print(f"  {'':12s} 4-seq-feature logistic  ROC={lr[0]:.4f}±{lr[1]:.4f}")
        print(f"  {'':12s} 4-seq-feature GBM       ROC={gb[0]:.4f}±{gb[1]:.4f}")

    print("\n  --- Level ③: clinical survival (median split on per-patient binding) ---")
    clin = level_clinical()
    for tag in ("OS", "PFS"):
        hr, lo, hi, p, lr = clin[tag]
        print(f"  {tag}: log-rank p={lr:.4f}  Cox HR={hr:.3f} [{lo:.3f},{hi:.3f}] p={p:.4f}")

    print("\n  --- Level ④: external (cross-domain) ---")
    ext = level_external()
    print(f"  TESLA 608  zero-shot binding   ROC={ext['tesla_zs'][0]:.4f}  PR={ext['tesla_zs'][1]:.4f}")
    print(f"  TESLA 608  4-feature logistic  ROC={ext['tesla_4_log'][0]:.4f}  PR={ext['tesla_4_log'][1]:.4f}")
    print(f"  TESLA 608  4-feature GBM       ROC={ext['tesla_4_gbm'][0]:.4f}  PR={ext['tesla_4_gbm'][1]:.4f}")
    print(f"  TESLA 608  rich-feature (n={ext['tesla_rich_n']}) names={ext['tesla_rich_names']}")
    print(f"    rich logistic               ROC={ext['tesla_rich_log'][0]:.4f}  PR={ext['tesla_rich_log'][1]:.4f}")
    print(f"    rich GBM                    ROC={ext['tesla_rich_gbm'][0]:.4f}  PR={ext['tesla_rich_gbm'][1]:.4f}")
    print(f"  NEPdb      zero-shot binding   ROC={ext['nepdb_zs'][0]:.4f}  PR={ext['nepdb_zs'][1]:.4f}")
    print(f"  NEPdb      4-feature logistic  ROC={ext['nepdb_4_log'][0]:.4f}  PR={ext['nepdb_4_log'][1]:.4f}")
    print(f"  NEPdb      4-feature GBM       ROC={ext['nepdb_4_gbm'][0]:.4f}  PR={ext['nepdb_4_gbm'][1]:.4f}")
    print(f"  Tier1      zero-shot binding   ROC={ext['tier1_zs'][0]:.4f}  PR={ext['tier1_zs'][1]:.4f}")
    print(f"  Tier1      4-feature logistic  ROC={ext['tier1_4_log'][0]:.4f}  PR={ext['tier1_4_log'][1]:.4f}")
    print(f"  Tier1      4-feature GBM       ROC={ext['tier1_4_gbm'][0]:.4f}  PR={ext['tier1_4_gbm'][1]:.4f}")


if __name__ == "__main__":
    main()
