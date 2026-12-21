# StabIMNet — Reproducibility Release Package

This directory contains the **code** needed to reproduce the core result groups of
the StabIMNet paper (*"StabIMNet improves reproducibility and clinical
stratification in pMHC immunogenicity prediction"*), plus a **five-seed
three-stage weight set** (`weights_5seed/`, also archived on Zenodo) and a
**small smoke dataset** to prove the pipeline runs end-to-end. The **full
datasets and the precomputed external-cohort predictions are NOT included**.

The paper's contributions are organized here into five experiment classes:

1. **Four-level audit** (in-distribution IEDB + external ITSNdb / TESLA / NEPdb)
   → `stabimnet/`
2. **StabIMNet model architecture + benchmark results** (IEDB / CEDAR / clinical)
   → `stabimnet/`
3. **Two-stage prioritization protocol** (binding prefilter + StabIMNet re-ranking)
   → `stabimnet/`
4. **De-novo (sequence-only) feature predictors** → `generalization/`
5. **TCR-pMHC binding evaluation** → `tcr/`

The ESMFold2 structure-preprocessing scripts that produce the pMHC input graphs
are in `preprocessing/` (see §8).

---

## 1. Deployment workflow (whole project)

```
environment (§1.2) → weights (§1.3) → data (§1.4)
  → ESMFold2 structure graphs (§8, only for new cohorts)
  → smoke test (§2) → training / evaluation (§4–§7)
```

### 1.1 Hardware and disk

- Linux with an NVIDIA GPU (CUDA 12.4; reference: A800 80 GB). CPU is
  sufficient for the smoke test and for the numpy/sklearn feature scripts.
- Disk: ~26 GB for the ESMFold2/ESMC-6B checkpoints (only needed if structure
  prediction is run), ~0.8 GB for the bundled model weights, ~21 MB for
  `data_smoke/`.

### 1.2 Clone the repository and create the environment

```bash
git clone https://github.com/OpenGene/StabIMNet.git
cd StabIMNet
conda env create -f environment.yml
conda activate stabimnet
```

(With pip only: `pip install -r requirements.txt`.) Verify the two key stacks:

```bash
python -c "import torch, torch_geometric, dgl, lifelines, mhcflurry; print(torch.__version__)"
python -c "from esm.models.esmfold2 import ESMFold2InputBuilder; from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model; print('ESMFold2 OK')"
```

- `transformers` MUST be the Biohub fork pinned in `requirements.txt` (plain
  PyPI `transformers` has no `models.esmfold2`).
- MHCflurry downloads its pretrained affinity models on first use; to prefetch
  run `mhcflurry-downloads fetch`.

### 1.3 Model weights

- `weights_5seed/` contains the full five-seed weight set (16 checkpoints:
  stage-1 VAE, stage-2 IEDB seeds 42–46, stage-3 CEDAR seeds 42–46, stage-3
  clinical seeds 42–46) with `MANIFEST.tsv` and `SHA256SUMS`; it is also
  archived on Zenodo: https://doi.org/10.5281/zenodo.25487497. The smoke test
  uses the seed-42 checkpoints from this directory
  (`stage1_vae/stage1_vae_presentation.pt`,
  `stage2_iedb/opt_phase2_seed42_best.pt`,
  `stage3_cedar/opt_phase3_seed42_best.pt`). Verify checksums:

  ```bash
  (cd weights_5seed && sha256sum -c SHA256SUMS)
  ```

  Checkpoints keep the filenames expected by the training scripts
  (`opt_phase2_seed{seed}_best.pt`, `opt_phase3_seed{seed}_best.pt`, …), so
  `stage1_vae/stage1_vae_presentation.pt` can be passed to `--phase1-ckpt` and
  the stage-2/stage-3 subdirectories directly to `--phase2-dir` /
  `--warmstart-dir`.
- ESMFold2 weights (`biohub/ESMFold2`, `biohub/ESMC-6B`, `ccd.pkl`) are only
  needed for structure prediction — see §8.

### 1.4 Data

- `data_smoke/` (bundled): ~400-row stratified IEDB subset with the property
  CSV, `HLA_allele_sequences.csv`, and 400 ESMFold2-derived PyG graphs
  (`graph_pyg_IEDB_esmfold2/`). Sufficient to run the smoke test.
- Full datasets (IEDB, CEDAR, ITSNdb, TESLA, NEPdb, Tier1, the 70-patient
  clinical cohort, VDJdb) and the precomputed external-cohort predictions are
  NOT bundled. Scripts read a property CSV (at least `allele`, `peptide`,
  `immunogenicity` plus the engineered feature columns, see
  `data_smoke/ImmunoStruct_IEDB_data.csv`), an HLA sequence CSV, and a
  directory of graph `.pt` files named `HLA_A_02_01_PEPTIDE.pt`.
- Script defaults (`_PROJ_ROOT/data/...`) assume the full-data layout under
  `stabimnet/data/`; for the smoke data or a custom layout pass
  `--graph-dir` / `--property-path` / `--hla-path` explicitly (as in
  `run_smoke.sh`). External-audit scripts additionally need `_FULL_MAIN`
  (default: sibling `ImmunoStruct-main/`) adjusted to the unpacked full data.

### 1.5 Structure prediction (only for new cohorts)

Deploy ESMFold2 and ESMC-6B, fold the (allele, peptide) pairs to PDB and
convert them to PyG graphs with the two scripts in `preprocessing/` — full
instructions in §8.

### 1.6 Smoke test

```bash
bash run_smoke.sh
```

Expected: `IEDB n=400 input_dim=5943`, `[phase1] transferred 14 VAE tensors`,
2 training epochs, 14 metrics, checkpoint in `results_smoke/opt_phase2/`
(details in §2).

### 1.7 Training and evaluation

Run each script from its own directory (each finds its `base/` package
automatically). The full protocol follows the three-stage chain:

1. **Stage 1 (presentation VAE)** — `stabimnet/train_opt_phase1.py` →
   `weights_5seed/stage1_vae/stage1_vae_presentation.pt`.
2. **Stage 2 (IEDB)** — `stabimnet/train_opt_phase2_paper.py` with
   `--phase1-ckpt` and explicit data paths (complete example command in
   `run_smoke.sh`); best checkpoints `opt_phase2_seed{seed}_best.pt` land in
   `--save-dir`.
3. **Stage 3 (CEDAR / clinical)** — `train_opt_phase3_paper.py` with
   `--phase2-dir <stage-2 save dir>`; `train_opt_phase3_clinical.py` with
   `--warmstart-dir weights_5seed/stage3_cedar` (expects
   `opt_phase3_seed{seed}_best.pt`).
4. **Evaluation and audits** — §5 (IEDB/CEDAR benchmarks, four-level audit,
   two-stage protocol), §6 (de-novo feature models), §7 (TCR-pMHC).

Notes:

- The multi-GPU launchers (`run_opt_phase*.sh`, `run_tcr_multiseed.sh`)
  distribute seeds over 4 GPUs via `(seed-42) % 4`; on 1–2 GPUs call the
  Python scripts directly with `--device cuda:0` or edit the launcher.
- `ESP=/path/to/python` selects the interpreter for the launchers (`python`
  from the active conda environment by default).

---

## 2. Quick start (smoke test)

```bash
bash run_smoke.sh
```

This runs the StabIMNet **stage-2 (IEDB) training** for 2 epochs on the
`data_smoke/` subset, warm-started from the provided stage-1 VAE weights. It
exercises the full code path — graph loading, the Phase-1 VAE transfer
(`input_dim = 283 × 21 = 5943`), the `HybridModelOpt` forward/backward, and the
paper's 14-metric evaluation — and should finish in a few minutes on CPU or GPU.

Requirements: Python 3.12 with the pinned packages in `requirements.txt` /
`environment.yml` (torch 2.5.1+cu124, PyG 2.8.0.post1, DGL 2.1.0 CPU-only,
lifelines, mhcflurry, plus esm 3.3.0 and the Biohub `transformers` fork for
ESMFold2). Create the environment with
`conda env create -f environment.yml` (or `pip install -r requirements.txt`).
Override the interpreter with `ESP=/path/to/python bash run_smoke.sh`.

**Expected output** — the smoke run is a *plumbing* test, not a results test. With
2 epochs on 400 samples you will see `IEDB n=400 input_dim=5943` (the VAE
dimension matching the stage-1 weights), a `[phase1] transferred 14 VAE tensors`
line, two training epochs, all 14 metrics printed, and a checkpoint under
`results_smoke/opt_phase2/`. The metrics will be near chance (ROC ≈ 0.5) and the
single-seed s.d. prints `nan` — both expected. Paper numbers require the full
data + 5 seeds, which are outside this package.

---

## 3. Directory layout

```
ImmunoStruct_release/
├── requirements.txt             # pinned Python dependencies (pip)
├── environment.yml              # conda environment (python 3.12 + pip deps)
├── build_smoke_data.py          # rebuilds data_smoke/ from the full IEDB tree
├── run_smoke.sh                 # end-to-end stage-2 smoke run
├── weights_5seed/               # full 5-seed weight set (also on Zenodo)
│   ├── stage1_vae/  stage2_iedb/  stage3_cedar/  stage3_clinical/
│   ├── MANIFEST.tsv             # stage/seed/sha256/purpose per checkpoint
│   └── SHA256SUMS               # seed-42 checkpoints also drive the smoke run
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
├── preprocessing/               # ESMFold2 pMHC structure prediction → PyG graphs
│   ├── esmfold2_predict.py          # CSV → PDB (two-chain MHC + peptide)
│   └── step6_pdb_to_pyg_esmfold2.py # PDB → PyG .pt graph (k-NN, 179-residue MHC)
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

## 4. The StabIMNet three-stage model (`stabimnet/`)

| Stage | Script | Model | Data | Paper | Provided weight |
|---|---|---|---|---|---|
| 1 | `train_opt_phase1.py` | Presentation VAE (`HybridModelOpt.vae`) | IEDB | Fig. 1(a) VAE | `weights_5seed/stage1_vae/stage1_vae_presentation.pt` |
| 2 | `train_opt_phase2_paper.py` | `HybridModelOpt` (IEDB) | IEDB | Fig. 1(b); Table 1 (IEDB) | `weights_5seed/stage2_iedb/opt_phase2_seed{42..46}_best.pt` |
| 3 | `train_opt_phase3_paper.py` | `HybridModelOpt_Comparative` (CEDAR) | CEDAR | Fig. 1(b); Table 1 (CEDAR); Fig. 3 | `weights_5seed/stage3_cedar/opt_phase3_seed{42..46}_best.pt` |
| 3 (clinical) | `train_opt_phase3_clinical.py` | clinical fine-tune | 70-patient cohort | Fig. 1 (purple warm-start); Table 1 (clinical) | `weights_5seed/stage3_clinical/opt_phase3_clinical_seed{42..46}_best.pt` |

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

> The faithful "Original" (`HybridModelv2`) IEDB baseline reproduction is not
> bundled; this package carries the **StabIMNet** (`HybridModelOpt`) lineage plus
> the reference-baseline comparison scripts (`eval_original_*.py`,
> `train_comparative_ImmunoCancer.py`) needed for the Table 1 / Fig. 3 reference
> column.

---

## 5. Four-level audit & two-stage protocol (`stabimnet/`)

The paper evaluates StabIMNet against the reproduced reference across a four-level
audit — in-distribution IEDB plus three external neoantigen cohorts — and then
defines a two-stage prioritization protocol from the binding prior.

| Level | Cohort | StabIMNet script | Reference script | Paper |
|---|---|---|---|---|
| L1 | IEDB (in-distribution, held-out test) | `train_opt_phase2_paper.py` + `eval_opt_phase2_test.py` | not bundled | Table 2 (L1); Table 1 (IEDB) |
| L2 | ITSNdb (external neoantigen) | `eval_stabnet_itsndb.py` (`HybridModelOpt`, stage-2 presentation) | not bundled | Table 2 (L2) |
| L3 | TESLA 608 (external, T-cell-validated) | `eval_stabnet_tesla.py` (`HybridModelOpt_ComparativeSingle`) | not bundled | Table 2 (L3); Table S6 |
| L4 | NEPdb 9–11-mer (external neoantigen) | `analyze_nepdb_911.py` | not bundled | Table 2 (L4) |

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
> `_FULL_MAIN` at the full-data checkout on disk; adjust it (or set the relevant
> `--*-dir` / `--*-path` flags) to wherever the full datasets and predictions are
> unpacked.

---

## 6. De-novo (sequence-only) feature predictors (`generalization/`)

The paper's Supplementary "feature" tables come from predictors built purely from
peptide + HLA sequence (MHCflurry binding affinity, hydrophobicity, net charge,
length), in contrast to TESLA's precomputed consortium features:

- `extract_tesla_features.py` — build the TESLA consortium feature tables (Table S7 input).
- `compute_denovo_features.py` — recompute the deployable de-novo features (Table S7 input).
- `eval_features_tesla.py` — TESLA leave-one-out logistic / GBM evaluation → Table S7.
- `validate_nepdb_denovo.py` — full NEPdb HLA-I de-novo validation → Table 2 (L4
  de-novo); incl. the MHCflurry sliding-window best-binding 8–11-mer extraction.

These are pure numpy / pandas / sklearn scripts and read the same full external
tables as §5 (`data/TESLA`, `data/NEPdb`), which are not bundled.

---

## 7. TCR-pMHC binding (`tcr/`)

All scripts in this section feed Table S8 (TCR-pMHC binding, VDJdb):

| Script | Role |
|---|---|
| `preprocess_vdjdb_tcr.py` | Build paired TCR-pMHC splits from VDJdb |
| `tcr_model.py` / `tcr_model_fullseq.py` / `tcr_model_esm*.py` / `tcr_model_contrastive.py` | TCR binding encoders |
| `train_tcr_pmhc.py` / `train_tcr_pmhc_sup.py` / `train_tcr_pmhc_contrastive.py` / `train_tcr_pmhc_esm*.py` | Training variants |
| `eval_tcr_pmhc.py`, `predict_tcr_pmhc*.py`, `inventory_tcr_pmhc.py` | Evaluation / prediction |
| `run_tcr_multiseed.sh` | 5-seed launcher |

The swap-decoy evaluation (honest negative control) is the paper's headline
TCR result (Table S8).

---

## 8. ESMFold2 structure preprocessing (`preprocessing/`)

StabIMNet consumes `graph_pyg_*` `.pt` files built from ESMFold2-predicted pMHC
structures (paper Methods: "Input graphs"; Supplementary Methods: "Structure
preprocessing"). The graphs in `data_smoke/graph_pyg_IEDB_esmfold2/` were
produced with the two scripts below.

In addition to the core environment, folding requires the ESMFold2 prediction
code (`esm.models.esmfold2` and `transformers.models.esmfold2`) and the local
ESMFold2 weights plus `ccd.pkl`.

### ESMFold2 deployment

ESMFold2 is loaded through the Biohub `esm` package and a Biohub fork of
`transformers` that adds `transformers.models.esmfold2`; both are pinned in
`requirements.txt` / `environment.yml`.

1. **Create the environment** (Python 3.12, CUDA GPU):

   ```bash
   conda env create -f environment.yml
   conda activate stabimnet
   ```

   Note that `transformers` must be the Biohub fork, not PyPI `transformers`.

2. **Download the model weights** (~26 GB total) from Hugging Face:

   ```bash
   huggingface-cli download biohub/ESMFold2 --local-dir checkpoints/esmfold2
   huggingface-cli download biohub/ESMC-6B   --local-dir checkpoints/esmc-6b
   ```

   - `biohub/ESMFold2` contains `config.json`, `model.safetensors` and
     `ccd.pkl` (the chemical-component dictionary, ~417 MB).
   - `biohub/ESMC-6B` is the frozen protein language model (~24 GB) that
     ESMFold2 is built on. The downloaded `checkpoints/esmfold2/config.json`
     points its `esmc_id` field at `biohub/ESMC-6B`; for an offline setup edit
     that field to the local path:

     ```json
     "esmc_id": "/absolute/path/to/checkpoints/esmc-6b"
     ```

   - The script sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` and runs
     fully locally once the weights are present.
   - Pass `--model-path checkpoints/esmfold2` and
     `--ccd-path checkpoints/esmfold2/ccd.pkl` (or export `ESMCFOLD_CCD_PATH`).
     If no CCD path is given, `esm` tries to download `ccd.pkl` from
     `biohub/ESMFold2` into the Hugging Face cache.

3. **Verify the setup** on a tiny input (e.g. the first few rows of
   `data_smoke/ImmunoStruct_IEDB_data.csv`) with `--start 0 --end 2`; one
   complex should fold in ~5 s on an A800-class GPU.

### Step 1 — fold pMHC complexes (CSV → PDB)

The input CSV needs one row per (allele, peptide) pair with `allele` and
`peptide` columns (same schema as `data_smoke/ImmunoStruct_IEDB_data.csv`);
`HLA_allele_sequences.csv` supplies the 272-aa mature MHC chain sequences.
Paper settings: 4 recycling loops, 20 diffusion sampling steps, 1 diffusion
sample, seed 42.

```bash
cd preprocessing
python esmfold2_predict.py \
    --input-csv ../data_smoke/ImmunoStruct_IEDB_data.csv \
    --output-dir ../data_smoke/esmfold2_pdb \
    --allele-sequence-csv ../data_smoke/HLA_allele_sequences.csv \
    --allele-col-name allele --peptide-col-name peptide \
    --model-path /path/to/esmfold2 \
    --ccd-path /path/to/esmfold2/ccd.pkl \
    --num-loops 4 --num-sampling-steps 20 --seed 42
```

- Folds each complex as two chains (A = MHC mature chain, B = peptide) and
  writes `HLA_A_02_01_PEPTIDE.pdb`.
- MHC sequences come from `--allele-sequence-csv`, the curated
  `MISSING_HLA_SEQS` dictionary in the script (13 common HLA-A/B/C alleles not
  in the training CSV) and, optionally, IMGT/HLA protein FASTA files via
  `--mhc-fasta-dir` (`A_prot.fasta`, `B_prot.fasta`, `C_prot.fasta`). Alleles
  with no sequence are skipped (≈11 alleles in the paper's cohorts).
- `--start/--end` slice the pair list for sharded multi-GPU folding;
  `--overwrite` re-folds existing PDBs.

### Step 2 — PDB → PyG graph

```bash
python step6_pdb_to_pyg_esmfold2.py \
    --input-dir ../data_smoke/esmfold2_pdb \
    --output-dir ../data_smoke/graph_pyg_IEDB_esmfold2_rebuilt \
    --knn 8
```

- Extracts Cα coordinates, deduplicates residue IDs, truncates the MHC chain
  to its first 179 residues (α1/α2 peptide-binding groove) and appends the
  peptide chain.
- Node features `x` are 20-AA one-hot plus 2 placeholder H-bond columns (the
  loader strips the last 2 columns and concatenates the 3 coordinates, giving
  23-dim node features); `coords` stores the 3D positions; `edge_index` holds
  bidirectional k=8 nearest-neighbour edges; `data.name` is restored as
  `HLA-A*02:01_PEPTIDE` to match the property CSV keys.
- Output files are `HLA_A_02_01_PEPTIDE.pt`, matching the convention in
  `data_smoke/graph_pyg_IEDB_esmfold2/`. The downstream EGNN builds the
  Gaussian RBF edge features (8 basis functions, 20-Å cutoff) from distances.
- Pass the output directory to training/evaluation via `--graph-dir`
  (e.g. `train_opt_phase2_paper.py --graph-dir ...`).

ESMFold2 folding is the expensive step (≈5 s per pMHC complex on one A800,
measured without fused-attention kernels, so an upper bound).

---

## 9. Rebuilding the smoke data

```bash
python build_smoke_data.py
```

Reads the full IEDB table + graph dir (paths at the top of the script) and writes
a ~400-row stratified subset that preserves the ~22% positive rate, the 9/10/11
peptide-length mix (**including ≥1 11-mer so the VAE `input_dim` stays 5943** and
the stage-1 weights load), and ≥5 HLA alleles.

---

## 10. Full reproduction

The complete paper reproduction (all 5 seeds, all tables/figures, all sections)
requires the full datasets and the precomputed external-cohort predictions that
are excluded from this code-only package, together with the five-seed weight
set (bundled in `weights_5seed/`, Zenodo
https://doi.org/10.5281/zenodo.25487497) and the ESMFold2 checkpoints (§8).
