#!/usr/bin/env python3
"""
Evaluate StabNet (dec3) — HybridModelOpt_ComparativeSingle, the single-branch
clinical scorer — on the TESLA external benchmark (Wells et al. 2020 Cell),
5-seed (42--46), to test whether StabNet's reduced seed variance (shown on
IEDB/CEDAR) is CEDAR-specific or generalizes to an external T-cell-validated
neoantigen cohort.

This mirrors eval_v2_tesla.py (the original HybridModelv2 TESLA eval) but swaps
in the StabNet single-pMHC head. Same graph preprocessing (23-dim node feat =
20 one-hot + 3 coords), same full-MHC+peptide one-hot sequence (5943), same
[0.38, 0.42] placeholder property, same 608/310 + seen/unseen-HLA breakdown.

Reports per-seed ROC mean +/- s.d. so the variance can be compared directly
against the original's 0.618 +/- 0.040 on the same benchmark.

Usage:
    python -u eval_stabnet_tesla.py --seeds 42 43 44 45 46 --device cuda:0
    python -u eval_stabnet_tesla.py --split 608 --device cuda:1
"""

import os
import sys
import csv
import types
import argparse
import logging

# DGL compatibility patches (mirror infer_clinical_dec3.py / eval_v2_tesla.py)
_dgl_gb = types.ModuleType("dgl.graphbolt")
_dgl_gb.load_graphbolt = lambda: None
sys.modules["dgl.graphbolt"] = _dgl_gb

_wandb = types.ModuleType("wandb")
_wandb.init = lambda *a, **k: None
_wandb.log = lambda *a, **k: None
sys.modules["wandb"] = _wandb

import torch
_orig_torch_load = torch.load
def _patched_load(f, *a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_torch_load(f, *a, **kw)
torch.load = _patched_load

import numpy as np
import dgl

# Keep dgl graphs on CPU (DGL wheel is CPU-only); the dec3 EGNNConvOpt moves
# node/edge tensors to the training device internally.
_dgl_orig_graph_to = dgl.DGLGraph.to
def _dgl_graph_to_cpu(self, device=None, *args, **kwargs):
    return self
dgl.DGLGraph.to = _dgl_graph_to_cpu

from sklearn.metrics import (roc_auc_score, average_precision_score)

# Full data / checkpoints / precomputed predictions are NOT bundled with this
# code-only release. _FULL_MAIN points at the sibling ImmunoStruct-main checkout
# (see ../ImmunoStruct-main/DATA_AND_WEIGHTS.md); adjust if unpacked elsewhere.
_PROJ_ROOT = os.path.dirname(os.path.realpath(__file__))          # stabimnet/
_FULL_MAIN = os.path.join(os.path.dirname(os.path.dirname(_PROJ_ROOT)), "ImmunoStruct-main")
_FULL_DATA = os.path.join(_FULL_MAIN, "StructIM", "data")
_FULL_RESULTS = os.path.join(_FULL_MAIN, "StructIM", "results")

_BASE = os.path.join(_PROJ_ROOT, "base")
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

from models.optimized_models_clinical import HybridModelOpt_ComparativeSingle
from procedures.metric import mean_PPVn

TESLA_DIR = os.path.join(_FULL_DATA, "TESLA")
GRAPH_DIR = os.path.join(TESLA_DIR, "graph_pyg_tesla_esmfold2")
IEDB_HLA_CSV = os.path.join(_FULL_DATA, "HLA_allele_sequences.csv")
CKPT_DIR = os.path.join(_FULL_RESULTS, "opt_phase3_clinical_751015")

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PADDING_CHAR = "J"
MHC_LEN = 272
MAX_PEP = 11
VAE_INPUT_DIM = (MHC_LEN + MAX_PEP) * (len(AMINO_ACIDS) + 1)   # 5943

DEFAULT_MPROP1 = 0.38
DEFAULT_MPROP2 = 0.42

# 3 TESLA alleles absent from IEDB's 27 (mature 272-aa sequences).
UNSEEN_SEQS = {
    "HLA-B*27:05": ("SHSMRYFHTSVSRPGRGEPRFITVGYVDDTLFVRFDSDAASPREEPRAPWIEQEGPEYWDRETQICKAKAQTDREDLRTLLRYYNQSEAGSHTLQNM"
                    "YGCDVGPDGRLLRGYHQDAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGECVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
                    "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"),
    "HLA-C*05:01": ("SHSMRYFYTAVSRPGRGEPRFIAVGYVDDTQFVQFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQTDRVNLRKLRGYYNQSEAGSHTLQRM"
                    "YGCDLGPDGRLLRGYNQFAYDGKDYIALNEDLRSWTAADKAAQITQRKWEAAREAEQRRAYLEGTCVEWLRRYLENGKKTLQRAEHPKTHVTHHPVS"
                    "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLR"),
    "HLA-C*06:02": ("SHSMRYFDTAVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQADRVNLRKLRGYYNQSEDGSHTLQWM"
                    "YGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQWRAYLEGTCVEWLRRYLENGKETLQRAEHPKTHVTHHPVS"
                    "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLR"),
}


def load_hla_seqs():
    seqs = {}
    with open(IEDB_HLA_CSV) as f:
        for r in csv.DictReader(f):
            seqs[r["allele"].strip()] = r["seqs"].strip()
    seqs.update(UNSEEN_SEQS)
    return seqs


def load_tesla(split):
    samples = []
    with open(os.path.join(TESLA_DIR, f"tesla_{split}.csv")) as f:
        for row in csv.DictReader(f):
            samples.append({
                "hla": row["hla"].strip(),
                "peptide": row["peptide"].strip(),
                "label": float(row["label"]),
                "patient": row["patient"].strip(),
            })
    return samples


def dedup_samples(samples):
    seen_keys, deduped = {}, []
    for s in samples:
        k = (s["hla"], s["peptide"])
        if k in seen_keys:
            continue
        seen_keys[k] = s
        deduped.append(s)
    return deduped


def load_graphs(graph_dir):
    graph_map = {}
    for fname in os.listdir(graph_dir):
        if not fname.endswith(".pt"):
            continue
        g = torch.load(os.path.join(graph_dir, fname), map_location="cpu")
        graph_map[g.name] = g
    return graph_map


def preprocess_graph_to_dgl(graph, max_nodes, feature_size=23):
    graph = graph.clone()
    if graph.x.shape[1] == 22:
        graph.x = graph.x[:, :-2]                        # strip 2 H-bond cols
    graph.x = torch.cat([graph.x, graph.coords], dim=-1)  # 20 one-hot + 3 coords
    graph.x = graph.x.to(dtype=torch.float32)

    n_pad = max_nodes - graph.num_nodes
    if n_pad > 0:
        zero_feat = torch.zeros(n_pad, feature_size, dtype=torch.float32)
        graph.x = torch.cat([graph.x, zero_feat], dim=0)
        graph.num_nodes = max_nodes

    num_edges = graph.edge_index.size(1)
    src, dst = graph.edge_index
    dgl_graph = dgl.graph((src, dst), num_nodes=graph.num_nodes)
    dgl_graph.ndata["x"] = graph.x
    dgl_graph.edata["edge_attr"] = torch.ones(num_edges, 1)
    return dgl_graph


def one_hot(seq):
    char_to_int = {c: i for i, c in enumerate(AMINO_ACIDS + PADDING_CHAR)}
    mat = np.zeros((len(seq), len(char_to_int)), dtype=np.float32)
    for i, c in enumerate(seq):
        if c in char_to_int:
            mat[i, char_to_int[c]] = 1.0
    return mat


def build_full_sequence(mhc_seq, peptide):
    pep = peptide[:MAX_PEP].ljust(MAX_PEP, PADDING_CHAR)
    return one_hot(mhc_seq + pep).flatten()


def evaluate(model, samples, graph_map, hla_seqs, device, batch_size=150):
    seen_alleles = set(hla_seqs.keys()) - set(UNSEEN_SEQS.keys())
    max_nodes = max(g.num_nodes for g in graph_map.values())

    graphs, seqs, props, labels, hlas, peptides = [], [], [], [], [], []
    for s in samples:
        gname = f"{s['hla']}_{s['peptide']}"
        if gname not in graph_map or s["hla"] not in hla_seqs:
            continue
        graphs.append(preprocess_graph_to_dgl(graph_map[gname], max_nodes))
        seqs.append(build_full_sequence(hla_seqs[s["hla"]], s["peptide"]))
        props.append([DEFAULT_MPROP1, DEFAULT_MPROP2])
        labels.append(s["label"])
        hlas.append(s["hla"])
        peptides.append(s["peptide"])

    seq_t = torch.tensor(np.stack(seqs), dtype=torch.float32)
    prop_t = torch.tensor(np.array(props), dtype=torch.float32)
    labels = np.array(labels, dtype=float)

    all_preds = []
    idx = list(range(len(graphs)))
    for i in range(0, len(idx), batch_size):
        batch_idx = idx[i:i + batch_size]
        bg = dgl.batch([graphs[j] for j in batch_idx])
        with torch.no_grad():
            _, _, _, out = model(
                bg,
                seq_t[batch_idx].to(device),
                prop_t[batch_idx].to(device),
            )
            all_preds.append(torch.sigmoid(out.squeeze(-1)).cpu().numpy())
    preds = np.concatenate(all_preds)
    preds = np.nan_to_num(preds, nan=0.5, posinf=1.0, neginf=0.0)

    return preds, labels, hlas, peptides, seen_alleles


def report(name, labels, score):
    if len(np.unique(labels)) < 2:
        print(f"  {name:28s}: n={len(labels)} pos={int(labels.sum())} (insufficient)")
        return
    print(f"  {name:28s}: n={len(labels)} pos={int(labels.sum())} "
          f"ROC={roc_auc_score(labels, score):.4f} "
          f"PR={average_precision_score(labels, score):.4f} "
          f"PPVn={mean_PPVn(labels, score):.4f} "
          f"PPVn@30={mean_PPVn(labels, score, topk=30):.4f}")


def main():
    parser = argparse.ArgumentParser(description="StabNet (dec3 single-branch) TESLA eval")
    parser.add_argument("--split", nargs="+", default=["608", "310"], choices=["608", "310"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=150)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    logger = logging.getLogger(__name__)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"device={device} | seeds={args.seeds}")

    hla_seqs = load_hla_seqs()
    graph_map = load_graphs(GRAPH_DIR)
    logger.info(f"hla seqs: {len(hla_seqs)} | graphs: {len(graph_map)}")

    samples_by_split = {s: dedup_samples(load_tesla(s)) for s in args.split}

    # per-split accumulator: preds[n_seed][n_sample]
    results = {s: {"preds": [], "labels": None, "hlas": None, "peptides": None,
                   "seen": None} for s in args.split}

    for seed in args.seeds:
        ckpt = os.path.join(args.ckpt_dir, f"opt_phase3_clinical_seed{seed}_best.pt")
        model = HybridModelOpt_ComparativeSingle(
            VAE_INPUT_DIM, device,
            gcn_layers=5, vae_hidden_dim=768, vae_latent_dim=64,
            gat_hidden_channels=64, property_embedding_dim=16,
            egnn_type="opt", decoder_layers=3).to(device)
        state = torch.load(ckpt, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        model.eval()
        logger.info(f"[seed {seed}] loaded {os.path.basename(ckpt)} "
                    f"(missing={len(missing)} unexpected={len(unexpected)})")

        for split in args.split:
            preds, labels, hlas, peptides, seen_alleles = evaluate(
                model, samples_by_split[split], graph_map, hla_seqs, device, args.batch_size)
            r = results[split]
            r["preds"].append(preds)
            r["labels"] = labels
            r["hlas"] = hlas
            r["peptides"] = peptides
            r["seen"] = seen_alleles
        del model

    for split in args.split:
        r = results[split]
        labels, hlas, peptides = r["labels"], r["hlas"], r["peptides"]
        seen_alleles = r["seen"]
        P = np.stack(r["preds"])          # (n_seeds, n_samples)
        ens = P.mean(axis=0)

        out_csv = os.path.join(TESLA_DIR, f"tesla_{split}_stabnet_diag.csv")
        with open(out_csv, "w") as f:
            f.write("hla,peptide,label,stabnet_pred\n")
            for h, p, l, pr in zip(hlas, peptides, labels, ens):
                f.write(f"{h},{p},{int(l)},{pr:.6f}\n")
        logger.info(f"saved ensemble -> {out_csv}")

        print(f"\n{'=' * 64}")
        print(f"  StabNet (dec3 single-branch) — TESLA {split}: n={len(labels)} "
              f"pos={int(labels.sum())} ({len(args.seeds)}-seed)")
        print(f"{'=' * 64}")
        report("ensemble", labels, ens)

        rocs = [roc_auc_score(labels, p) for p in P]
        prs = [average_precision_score(labels, p) for p in P]
        print(f"  per-seed ROC: {np.mean(rocs):.4f} ± {np.std(rocs):.4f}   "
              f"PR: {np.mean(prs):.4f} ± {np.std(prs):.4f}")
        print(f"  per-seed ROC list: {[round(x, 4) for x in rocs]}")

        seen_mask = np.array([h in seen_alleles for h in hlas])
        unseen_mask = ~seen_mask
        for grp, m in [("seen", seen_mask), ("unseen", unseen_mask)]:
            if m.sum() == 0:
                continue
            report(f"{grp} (HLA)", labels[m], ens[m])


if __name__ == "__main__":
    main()
