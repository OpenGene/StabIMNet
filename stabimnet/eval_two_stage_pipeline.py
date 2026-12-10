#!/usr/bin/env python3
"""Deployment-level (recall@k / precision@k / enrichment) evaluation of the
two-stage neoepitope prioritization tool:

    Stage 1  mhcflurry binding-affinity (BA) prefilter   -- drop weak binders
    Stage 2  StabIMNet ranking of survivors             -- immunogenicity rank

Compared against single-model baselines (BA-only, StabIMNet-only, v2-only) on
the three clean cross-domain external sets: TESLA 608, Tier1, NEPdb 911.

Every BA score is "higher = stronger binder" (TESLA binding_score = -log10 IC50,
Tier1 mhcflurry_score in [0,1], NEPdb computed fresh as -log10 IC50). StabIMNet
= dec3 (presentation-pretrained, CEDAR weight); v2 = faithful HybridModelv2
(CEDAR weight). The prefilter keeps the top-F% peptides by BA (percentile rank,
the NetMHCpan %rank notion).

Outputs a markdown table per dataset.
"""
import os
import csv
import numpy as np

# Full data / precomputed predictions are NOT bundled with this code-only
# release. _FULL_MAIN points at the sibling ImmunoStruct-main checkout
# (see ../ImmunoStruct-main/DATA_AND_WEIGHTS.md); adjust if unpacked elsewhere.
_PROJ_ROOT = os.path.dirname(os.path.realpath(__file__))          # stabimnet/
_FULL_MAIN = os.path.join(os.path.dirname(os.path.dirname(_PROJ_ROOT)), "ImmunoStruct-main")
_FULL_DATA = os.path.join(_FULL_MAIN, "StructIM", "data")
EB = os.path.join(_FULL_DATA, "external_benchmark")
TESLA_DIR = os.path.join(_FULL_DATA, "TESLA")

KS = [10, 20, 50, 100]
PRE_FILTER_FRACS = [0.02, 0.05, 0.10, 0.20, 0.50]   # keep top-F% by BA


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def rank_metrics(y, score, ks):
    """score higher = more likely positive. Returns {k: (recall, precision)}."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    m = np.isfinite(score)
    y, score = y[m], score[m]
    npos = int(y.sum())
    order = np.argsort(-score, kind="stable")
    ys = y[order]
    out = {}
    for k in ks:
        kk = min(k, len(ys))
        top = ys[:kk]
        out[k] = (top.sum() / npos if npos else np.nan, top.sum() / kk)
    return out


def two_stage_metrics(y, ba, stage2, frac, ks):
    """Prefilter top-frac% by BA, rank survivors by stage2."""
    y = np.asarray(y, dtype=float)
    ba = np.asarray(ba, dtype=float)
    stage2 = np.asarray(stage2, dtype=float)
    m = np.isfinite(ba) & np.isfinite(stage2)
    y, ba, stage2 = y[m], ba[m], stage2[m]
    npos = int(y.sum())
    cutoff = np.percentile(ba, 100.0 * (1.0 - frac))
    keep = np.where(ba >= cutoff)[0]
    if len(keep) == 0:
        keep = np.array([int(np.argmax(ba))])
    order = keep[np.argsort(-stage2[keep], kind="stable")]
    ys = y[order]
    out = {}
    for k in ks:
        kk = min(k, len(ys))
        top = ys[:kk]
        out[k] = (top.sum() / npos if npos else np.nan, top.sum() / kk)
    return out, len(keep)


def prevalence(y):
    y = np.asarray(y, dtype=float)
    return float(y.mean())


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def load_tesla():
    """Return keys, y, ba, stab, v2."""
    ba = {}
    with open(os.path.join(TESLA_DIR, "tesla_608_denovo_features.csv")) as f:
        for r in csv.DictReader(f):
            ba[(r["hla"].strip(), r["peptide"].strip().upper())] = (
                float(r["label"]), float(r["binding_score"]))
    stab = {}
    with open(os.path.join(TESLA_DIR, "tesla_608_stabnet_diag.csv")) as f:
        for r in csv.DictReader(f):
            stab[(r["hla"].strip(), r["peptide"].strip().upper())] = (
                float(r["stabnet_pred"]))
    v2 = {}
    with open(os.path.join(TESLA_DIR, "tesla_608_v2_repro_diag.csv")) as f:
        for r in csv.DictReader(f):
            v2[(r["hla"].strip(), r["peptide"].strip().upper())] = (
                float(r["v2_repro_pred"]))
    keys = [k for k in ba if k in stab and k in v2]
    y = np.array([ba[k][0] for k in keys])
    return keys, y, np.array([ba[k][1] for k in keys]), \
        np.array([stab[k] for k in keys]), np.array([v2[k] for k in keys])


def load_tier1():
    """CEDAR-weight deep variants (canonical deployment model)."""
    base = {}
    with open(os.path.join(EB, "tier1_baselines_preds.csv")) as f:
        for r in csv.DictReader(f):
            base[(r["allele"].strip(), r["peptide"].strip().upper())] = (
                float(r["immunogenicity"]), float(r["mhcflurry_score"]))
    deep = {}
    for name, path in [("stab", "tier1_dec3_cedar_preds.csv"),
                       ("v2", "tier1_orig_cedar_preds.csv")]:
        d = {}
        with open(os.path.join(EB, path)) as f:
            for r in csv.DictReader(f):
                d[(r["allele"].strip(), r["peptide"].strip().upper())] = (
                    float(r["pred_score"]))
        deep[name] = d
    keys = [k for k in base if k in deep["stab"] and k in deep["v2"]]
    y = np.array([base[k][0] for k in keys])
    return keys, y, np.array([base[k][1] for k in keys]), \
        np.array([deep["stab"][k] for k in keys]), \
        np.array([deep["v2"][k] for k in keys])


def load_nepdb(compute_ba=True):
    """361 paired 9-11mer; BA computed fresh (cached to nepdb911_ba_scores.csv)."""
    cache = os.path.join(EB, "nepdb911_ba_scores.csv")
    pairs = []
    with open(os.path.join(EB, "nepdb_911_pairs.csv")) as f:
        for r in csv.DictReader(f):
            pairs.append((r["allele"].strip(), r["mut_pep"].strip().upper(),
                          r["wt_pep"].strip().upper(), int(r["response"])))
    keys = [(a, m) for a, m, _, _ in pairs]
    y = np.array([p[3] for p in pairs])

    ba = {}
    if os.path.exists(cache) and not compute_ba:
        with open(cache) as f:
            for r in csv.DictReader(f):
                ba[(r["allele"].strip(), r["mut_pep"].strip().upper())] = (
                    float(r["ba_mut"]))
    else:
        from mhcflurry import Class1AffinityPredictor
        print("  [NEPdb] loading mhcflurry + computing BA on 361 mut/wt pairs ...",
              flush=True)
        pred = Class1AffinityPredictor.load()
        alleles = [p[0] for p in pairs]
        muts = [p[1] for p in pairs]
        wts = [p[2] for p in pairs]
        am = pred.predict(muts, alleles=alleles).astype(float)
        aw = pred.predict(wts, alleles=alleles).astype(float)
        ba_mut = -np.log10(np.where(np.isfinite(am) & (am > 0), am, np.nan))
        ba_wt = -np.log10(np.where(np.isfinite(aw) & (aw > 0), aw, np.nan))
        ba_delta = ba_mut - ba_wt
        with open(cache, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["allele", "mut_pep", "wt_pep", "response",
                        "ba_mut", "ba_wt", "ba_delta"])
            for p, bm, bw, bd in zip(pairs, ba_mut, ba_wt, ba_delta):
                w.writerow([p[0], p[1], p[2], p[3], bm, bw, bd])
        for p, bm in zip(pairs, ba_mut):
            ba[(p[0], p[1])] = bm

    stab, v2 = {}, {}
    for name, path, d in [("stab", "nepdb911_dec3_cedar_preds.csv", stab),
                          ("v2", "nepdb911_orig_cedar_preds.csv", v2)]:
        with open(os.path.join(EB, path)) as f:
            for r in csv.DictReader(f):
                d[(r["allele"].strip(), r["peptide"].strip().upper())] = (
                    float(r["pred_score"]))

    ba_arr = np.array([ba.get(k, np.nan) for k in keys])
    stab_arr = np.array([stab.get(k, np.nan) for k in keys])
    v2_arr = np.array([v2.get(k, np.nan) for k in keys])
    return keys, y, ba_arr, stab_arr, v2_arr


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def fmt_metrics(metrics, ks):
    cells = []
    for k in ks:
        r, p = metrics[k]
        cells.append(f"{r:.2f}/{p:.2f}")
    return cells


def report(name, y, ba, stab, v2):
    n, pos = len(y), int(y.sum())
    prev = prevalence(y)
    print(f"\n{'=' * 92}")
    print(f"  {name}   (n={n}, pos={pos}, prevalence={prev:.3f})")
    print(f"{'=' * 92}")

    # single models
    singles = [("BA-only", ba), ("StabIMNet-only", stab), ("v2-only", v2)]
    header = "  {:<22s}".format("method") + "".join(f"{'k=' + str(k):>14s}" for k in KS)
    print(header)
    print("  " + "-" * 88)
    for mname, s in singles:
        m = rank_metrics(y, s, KS)
        cells = fmt_metrics(m, KS)
        print("  {:<22s}".format(mname) +
              "".join(f"{c:>14s}" for c in cells))
    print("  (each cell = recall@k / precision@k)")

    # two-stage sweep (BA prefilter -> stage2)
    for stage2_name, stage2 in [("StabIMNet", stab), ("v2", v2)]:
        print(f"\n  Two-stage: BA prefilter (top-F%) -> {stage2_name} rank")
        print("  {:<8s} {:<8s}" .format("F", "kept") +
              "".join(f"{'k=' + str(k):>14s}" for k in KS))
        print("  " + "-" * 88)
        for frac in PRE_FILTER_FRACS:
            m, nkeep = two_stage_metrics(y, ba, stage2, frac, KS)
            cells = fmt_metrics(m, KS)
            print("  {:<8.0%} {:<8d}".format(frac, nkeep) +
                  "".join(f"{c:>14s}" for c in cells))


def main():
    print("Loading datasets ...", flush=True)

    tesla = load_tesla()
    report("TESLA 608", *tesla[1:])

    tier1 = load_tier1()
    report("Tier1", *tier1[1:])

    nepdb = load_nepdb(compute_ba=True)
    report("NEPdb 911 (paired 9-11mer)", *nepdb[1:])

    print("\nDone.")


if __name__ == "__main__":
    main()
