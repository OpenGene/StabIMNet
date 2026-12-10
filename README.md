# StabIMNet — Reproducibility Release Package

This directory contains the **code** needed to reproduce the core result groups of
the StabIMNet paper (*"StabIMNet improves reproducibility and clinical
stratification in pMHC immunogenicity prediction"*), plus **one seed-42
three-stage weight set** and a **small smoke dataset** to prove the pipeline runs
end-to-end. The **full datasets, all remaining weights and the precomputed
external-cohort predictions are NOT included** — see
[`DATA_AND_WEIGHTS.md`](../ImmunoStruct-main/DATA_AND_WEIGHTS.md) in the sibling
repo for the complete manifest and hosting plan.

The paper's contributions are organized here into five experiment classes:

1. **Four-level audit** (in-distribution IEDB + external ITSNdb / TESLA / NEPdb)
   → `stabimnet/`
2. **StabIMNet model architecture + benchmark results** (IEDB / CEDAR / clinical)
   → `stabimnet/`
3. **Two-stage prioritization protocol** (binding prefilter + StabIMNet re-ranking)
   → `stabimnet/`
4. **De-novo (sequence-only) feature predictors** → `generalization/`
5. **TCR-pMHC binding evaluation** → `tcr/`

---

## 1. Quick start (smoke test)

```bash
bash run_smoke.sh
```

This runs the StabIMNet **stage-2 (IEDB) training** for 2 epochs on the
`data_smoke/` subset, warm-started from the provided stage-1 VAE weights. It
exercises the full code path — graph loading, the Phase-1 VAE transfer
(`input_dim = 283 × 21 = 5943`), the `HybridModelOpt` forward/backward, and the
paper's 14-metric evaluation — and should finish in a few minutes on CPU or GPU.

Requirements: the `esm` conda environment (torch 2.5.1+cu124, DGL 2.1.0 CPU-only,
PyG 2.8.0, esm 3.3.0). Override the interpreter with
`ESP=/path/to/python bash run_smoke.sh`.

**Expected output** — the smoke run is a *plumbing* test, not a results test. With
2 epochs on 400 samples you will see `IEDB n=400 input_dim=5943` (the VAE
dimension matching the stage-1 weights), a `[phase1] transferred 14 VAE tensors`
line, two training epochs, all 14 metrics printed, and a checkpoint under
`results_smoke/opt_phase2/`. The metrics will be near chance (ROC ≈ 0.5) and the
single-seed s.d. prints `nan` — both expected. Paper numbers require the full
data + 5 seeds via the sibling repo.

---

## 2. Directory layout

```
ImmunoStruct_release/
├── build_smoke_data.py          # rebuilds data_smoke/ from the full IEDB tree
├── run_smoke.sh                 # end-to-end stage-2 smoke run
├── weights/                     # ONE seed-42 three-stage weight set
│   ├── stage1_vae_presentation.pt   # Phase-1 VAE (presentation, vae_presentation_vae.pt)
│   ├── stage2_iedb_seed42.pt        # Phase-2 IEDB (opt_phase2_seed42_best.pt)
│   └── stage3_cedar_seed42.pt       # Phase-3 CEDAR (opt_phase3_seed42_best.pt)
├── data_smoke/                  # ~400-row stratified IEDB subset + 400 graphs
├── stabimnet/                   # StabIMNet 3-stage model + four-level audit + two-stage
│   ├── base/                    #   (tumor base: optimized_models, egnn_opt, comparative)
│   ├── train_opt_phase{1,2,3}_*.py   # 3-stage training (VAE / IEDB / CEDAR+clinical)
│   ├── eval_*_paper3500.py, eval_original_*.py   # IEDB/CEDAR benchmark evals
│   ├── infer_clinical_dec3.py   # per-patient survival loads (Fig. 5)
│   ├── eval_stabnet_itsndb.py   # four-level audit L2 (ITSNdb, stage-2 presentation)
│   ├── eval_stabnet_tesla.py    # four-level audit L3 (TESLA, single-branch head)
│   ├── analyze_nepdb_911.py     # L4 (NEPdb 9–11-mer paired subset)
│   ├── eval_two_stage_pipeline.py    # two-stage protocol (Table 3)
│   ├── eval_binding_four_level.py    # binding-affinity four-level (Supp.)
│   ├── eval_features_four_level.py   # deployable-feature four-level (Supp.)
│   ├── eval_ba_vs_deep_{nepdb,tier1}.py + statistical_tests.py  # BA-vs-deep (Supp.)
│   └── aggregate_seeds.py       # mean ± s.d. across seeds
├── generalization/              # de-novo (sequence-only) feature predictors
│   ├── extract_tesla_features.py     # build TESLA consortium feature tables
│   ├── compute_denovo_features.py    # MHCflurry binding + hydrophobicity + charge + length
│   ├── eval_features_tesla.py        # TESLA feature-model LOO-CV (Supp. Table features)
│   └── validate_nepdb_denovo.py      # NEPdb full HLA-I de-novo validation
└── tcr/                         # TCR-pMHC binding scripts
    └── base/                    #   (hla base: hybrid_models, CrossModalAttentionBlock)
```

There are **two distinct** `base` packages, and they must NOT be merged:

- **tumor** base (`stabimnet/base/`) — `optimized_models.py`, `egnn_opt.py`,
  `comparative_models.py`, `optimized_models_clinical.py`,
  `utils/optimized_loss.py`, … used by the 3-stage StabIMNet and external-audit
  scripts.
- **hla** base (`tcr/base/`) — `hybrid_models.py`, `layers.py`
  (`CrossModalAttentionBlock`), … used by the TCR scripts.

Each script group is self-contained: its `base/` subpackage is added to `sys.path`
by the scripts themselves (`_PROJ_ROOT/base`), so run them from their own directory
with no extra `PYTHONPATH`.

---

## 3. The StabIMNet three-stage model (`stabimnet/`)

| Stage | Script | Model | Data | Paper | Provided weight |
|---|---|---|---|---|---|
| 1 | `train_opt_phase1.py` | Presentation VAE (`HybridModelOpt.vae`) | IEDB | Fig. 1(a) VAE | `weights/stage1_vae_presentation.pt` |
| 2 | `train_opt_phase2_paper.py` | `HybridModelOpt` (IEDB) | IEDB | Fig. 1(b); Table 1 (IEDB) | `weights/stage2_iedb_seed42.pt` |
| 3 | `train_opt_phase3_paper.py` | `HybridModelOpt_Comparative` (CEDAR) | CEDAR | Fig. 1(b); Table 1 (CEDAR); Fig. 3 | `weights/stage3_cedar_seed42.pt` |
| 3 (clinical) | `train_opt_phase3_clinical.py` | clinical fine-tune | 70-patient cohort | Fig. 1 (purple warm-start); Table 1 (clinical) | — |

The `run_opt_phase2_paper_751015.sh` / `run_opt_phase3_paper.sh` launchers run the
stage-2 / stage-3 training above across the 5 seeds.

Evaluation / aggregation:

- `eval_opt_phase2_test.py`, `eval_opt_phase2_multi.py` — held-out IEDB metrics
  (Table 1 / Fig. 2, IEDB column).
- `eval_original_paper.py`, `eval_original_cedar.py`, `eval_dec3_paper3500.py` —
  Original (`HybridModelv2`) vs StabIMNet (`HybridModelOpt`) on the fixed
  3500-sample test set: IEDB → Table 1 / Fig. 2; CEDAR → Table 1 / Fig. 3.
- `train_comparative_ImmunoCancer.py` — trains the reproduced reference baseline
  `HybridModelv2_Comparative` (cancer/wildtype paired CEDAR) behind the Table 1 /
  Fig. 3 reference column.
- `infer_clinical_dec3.py` — per-patient survival loads (Table 1 clinical / Fig. 5).
- `run_opt_phase2_ablate.sh`, `run_opt_phase3_ablate_delta.sh` — the two-sided
  ablation of Figure 4 (reversion from / addition to the reference config).
- `run_opt_phase3_paper_cc1*.sh` — the tested-and-rejected contrastive (SupCon,
  `cc=1.0`) configuration documented in Methods; the standard config is `cc=0`.
- `aggregate_seeds.py` — mean ± s.d. across seeds (Table 1 / Table 2).

> The faithful "Original" (`HybridModelv2`) IEDB baseline reproduction lives in
> the sibling `ImmunoStruct-orig/ImmunoStruct-main/` repo; this package carries
> the **StabIMNet** (`HybridModelOpt`) lineage plus the reference-baseline
> comparison scripts (`eval_original_*.py`, `train_comparative_ImmunoCancer.py`)
> needed for the Table 1 / Fig. 3 reference column.

---

## 4. Four-level audit & two-stage protocol (`stabimnet/`)

The paper evaluates StabIMNet against the reproduced reference across a four-level
audit — in-distribution IEDB plus three external neoantigen cohorts — and then
defines a two-stage prioritization protocol from the binding prior.

| Level | Cohort | StabIMNet script | Reference script | Paper |
|---|---|---|---|---|
| L1 | IEDB (in-distribution, held-out test) | `train_opt_phase2_paper.py` + `eval_opt_phase2_test.py` | sibling repo | Table 2 (L1); Table 1 (IEDB) |
| L2 | ITSNdb (external neoantigen) | `eval_stabnet_itsndb.py` (`HybridModelOpt`, stage-2 presentation) | sibling repo | Table 2 (L2) |
| L3 | TESLA 608 (external, T-cell-validated) | `eval_stabnet_tesla.py` (`HybridModelOpt_ComparativeSingle`) | sibling repo | Table 2 (L3); Table S6 |
| L4 | NEPdb 9–11-mer (external neoantigen) | `analyze_nepdb_911.py` | sibling repo | Table 2 (L4) |

The two-stage protocol (Table 3) — an MHCflurry binding-affinity prefilter followed
by StabIMNet re-ranking, reported as recall@k / precision@k on TESLA / Tier1 /
NEPdb — is implemented by `eval_two_stage_pipeline.py`. Supporting analyses:

- `eval_binding_four_level.py` — the binding-affinity modality across all four
  levels (Methods: binding-only AUROC 0.754 on TESLA — the only transferable
  modality).
- `eval_features_four_level.py` — the deployable de-novo feature model (logistic /
  GBM) across the four levels → Table S7.
- `eval_ba_vs_deep_{nepdb,tier1}.py` + `statistical_tests.py` — binding-vs-deep
  ROC comparisons with paired bootstrap and DeLong tests (Methods; Supplementary).

> These scripts read **precomputed predictions and the external-cohort tables
> (ITSNdb / TESLA / NEPdb / Tier1), which are NOT bundled**. Each script points
> `_FULL_MAIN` at the sibling `../ImmunoStruct-main/` checkout; adjust it (or set
> the relevant `--*-dir` / `--*-path` flags) to wherever the full data manifest
> from `DATA_AND_WEIGHTS.md` is unpacked.

---

## 5. De-novo (sequence-only) feature predictors (`generalization/`)

The paper's Supplementary "feature" tables come from predictors built purely from
peptide + HLA sequence (MHCflurry binding affinity, hydrophobicity, net charge,
length), in contrast to TESLA's precomputed consortium features:

- `extract_tesla_features.py` — build the TESLA consortium feature tables (Table S7 input).
- `compute_denovo_features.py` — recompute the deployable de-novo features (Table S7 input).
- `eval_features_tesla.py` — TESLA leave-one-out logistic / GBM evaluation → Table S7.
- `validate_nepdb_denovo.py` — full NEPdb HLA-I de-novo validation → Table 2 (L4
  de-novo); incl. the MHCflurry sliding-window best-binding 8–11-mer extraction.

These are pure numpy / pandas / sklearn scripts and read the same full external
tables as §4 (`data/TESLA`, `data/NEPdb` under the sibling repo).

---

## 6. TCR-pMHC binding (`tcr/`)

All scripts in this section feed Table S8 (TCR-pMHC binding, VDJdb):

| Script | Role |
|---|---|
| `preprocess_vdjdb_tcr.py` | Build paired TCR-pMHC splits from VDJdb |
| `tcr_model.py` / `tcr_model_fullseq.py` / `tcr_model_esm*.py` / `tcr_model_contrastive.py` | TCR binding encoders |
| `train_tcr_pmhc.py` / `train_tcr_pmhc_sup.py` / `train_tcr_pmhc_contrastive.py` / `train_tcr_pmhc_esm*.py` | Training variants |
| `eval_tcr_pmhc.py`, `predict_tcr_pmhc*.py`, `inventory_tcr_pmhc.py` | Evaluation / prediction |
| `run_tcr_multiseed.sh` | 5-seed launcher |

The swap-decoy evaluation (honest negative control) is the paper's headline
TCR result (Table S8); see `tcr/tcr_pmhc_results.md` in the sibling repo for the
numbers.

---

## 7. Rebuilding the smoke data

```bash
python build_smoke_data.py
```

Reads the full IEDB table + graph dir (paths at the top of the script) and writes
a ~400-row stratified subset that preserves the ~22% positive rate, the 9/10/11
peptide-length mix (**including ≥1 11-mer so the VAE `input_dim` stays 5943** and
the stage-1 weights load), and ≥5 HLA alleles.

---

## 8. Full reproduction

The complete paper reproduction (all 5 seeds, all tables/figures, all sections)
is orchestrated by [`reproduce_all.sh`](../ImmunoStruct-main/reproduce_all.sh) and
documented in [`REPRODUCIBILITY.md`](../ImmunoStruct-main/REPRODUCIBILITY.md) in
the sibling `ImmunoStruct-main/` repo. That path requires the full datasets,
weights and precomputed external-cohort predictions enumerated in
`DATA_AND_WEIGHTS.md`.
