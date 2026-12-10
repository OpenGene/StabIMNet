#!/usr/bin/env python3
"""Zero-shot ITSNdb eval of StabIMNet's PRESENTATION-pretrained stage-2 model
(HybridModelOpt, decoder_layers=3) — the Level-2 leg of the four-level audit.

Evaluates the stage-2 IEDB weights (presentation VAE warm-start,
`opt_phase2_paper_751015`) on ITSNdb's 319 (Val 120 + full 199, 136 positive)
peptide-HLA pairs, reporting the combined set plus the per-source breakdown and
a seen/unseen-HLA split, so the result is directly comparable to the faithful
ImmunoStruct original (combined ROC 0.593) and to the paper's StabIMNet L2
number (0.591 +/- 0.020).

Encoding matches training exactly: 272-aa MATURE MHC chain + peptide, one-hot
padded to 283 (5943), and the 23-dim node feature (20 one-hot + 3 coords) from
the ESMFold2 graphs. For the 19 ITSNdb alleles absent from the IEDB-27 CSV we
use the same locus-consistent sequence fallback as the original eval (HLA-C -> a
representative HLA-C chain, A*02:17 -> A*02:01), so every missing allele gets a
272-aa mature chain rather than the original eval's inconsistent 276-aa full
chain.

Usage:
    python -u eval_stabnet_itsndb.py --seeds 42 43 44 45 46 --device cuda:0
"""

import os
import sys
import csv
import types
import argparse
import logging

# DGL compatibility patches (mirror eval_itsndb.py / eval_v2_tesla.py)
_dgl_gb = types.ModuleType("dgl.graphbolt")
_dgl_gb.load_graphbolt = lambda: None
sys.modules["dgl.graphbolt"] = _dgl_gb

import torch
_orig_torch_load = torch.load
def _patched_load(f, *a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_torch_load(f, *a, **kw)
torch.load = _patched_load

import numpy as np
import dgl

_dgl_orig_graph_to = dgl.DGLGraph.to
def _dgl_graph_to_cpu(self, device=None, *args, **kwargs):
    return self
dgl.DGLGraph.to = _dgl_graph_to_cpu

from sklearn.metrics import roc_auc_score, average_precision_score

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

from models.optimized_models import HybridModelOpt

ITSNdb_DIR = os.path.join(_FULL_DATA, "ITSNdb")
GRAPH_DIR = os.path.join(_FULL_MAIN, "ImmunoStruct_Phase2_Repro",
                         "data", "graph_pyg_ITSNdb_esmfold2")
HLA_CSV = os.path.join(_FULL_DATA, "HLA_allele_sequences.csv")
CKPT_DIR = os.path.join(_FULL_RESULTS, "opt_phase2_paper_751015")

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PADDING_CHAR = "J"
MHC_LEN = 272
MAX_PEP = 11
VAE_INPUT_DIM = (MHC_LEN + MAX_PEP) * (len(AMINO_ACIDS) + 1)   # 5943

DEFAULT_MPROP1 = 0.38
DEFAULT_MPROP2 = 0.42

# 275-aa FULL chains (extracellular tail ends "RWEP") for the ITSNdb alleles
# absent from the IEDB-27 CSV. Converted to the 272-aa mature chain by dropping
# the trailing "WEP" (3 aa), matching the HLA_allele_sequences.csv convention.
_MISSING_FULL = {
    "HLA-C*04:01": (
        "SHSMRYFSTSVSWPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPREPWVEQEGPEYWDRETQKYKRQAQADRVNLRKLRGYYNQSEAGSHTLQRM"
        "YGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGTCVEWLRRYLENGKETLQRAEHPKTHVTHHPVS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLRWEP"),
    "HLA-C*12:03": (
        "SHSMRYFYTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQADRVSLRNLRGYYNQSEAGSHTLQWM"
        "YGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQWRAYLEGTCVEWLRRYLENGKETLQRAEHPKTHVTHHPVS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLRWEP"),
    "HLA-B*27:05": (
        "SHSMRYFHTSVSRPGRGEPRFITVGYVDDTLFVRFDSDAASPREEPRAPWIEQEGPEYWDRETQICKAKAQTDREDLRTLLRYYNQSEAGSHTLQNM"
        "YGCDVGPDGRLLRGYHQDAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGECVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-B*35:03": (
        "SHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYRENLRTALRYYNQSEAGSHTLQNM"
        "YGCDVGPDGRLLRGYNQDAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-B*38:01": (
        "SHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIFKTNTQTYRENLRTALRYYNQSEAGSHTLQRM"
        "YGCDVGPDGRLLRGHNQFAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGTCVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-B*39:06": (
        "SHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIFKTNTQTYRENLRTALRYYNQSEAGSHTLQRM"
        "YGCDVGPDGRLLRGHNQFAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGTCVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-B*40:02": (
        "SHSMRYFHTSVSRPGRGEPRFITVGYVDDTLFVRFDSDATSPRKEPRAPWIEQEGPEYWDRETQISKTNTQTYRESLRNLRGYYNQSEAGSHTLQRM"
        "YGCDVGPDGRLLRGHNQFAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGECVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-B*41:02": (
        "SHSMRYFHTAMSRPGRGEPRFITVGYVDDTLFVRFDSDATSPRKEPRAPWIEQEGPEYWDRETQISKTNTQTYRESLRNLRGYYNQSEAGSHTLQRM"
        "YGCDVGPDGRLLRGHNQFAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGECVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-B*37:01": (
        "SHSMRYFHTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRETQISKTNTQTYRESLRNLRGYYNQSEAGSHTLQRM"
        "YGCDVGPDGRLLRGHNQFAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-B*56:01": (
        "SHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIFKTNTQTYRENLRTALRYYNQSEAGSHTLQSM"
        "YGCDVGPDGRLLRGHNQFAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGTCVEWLRRYLENGKETLQRADPPKTHVTHHPIS"
        "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-A*02:05": (
        "SHSMRYFYTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASRRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAGSHTVQRM"
        "YGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVS"
        "DHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWEP"),
    "HLA-A*25:01": (
        "SHSMRYFYTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDRNTRNVKAHSQIDRVDLGTLRGYYNQSEAGSHTIQMM"
        "YGCDVGSDGRFLRGYRQDAYDGKDYIALNEDLRSWTAADMAAQITQRKWETAHEAEQWRAYLEGRCVEWLRRYLENGKETLQRTDAPKTHMTHHAVS"
        "DHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"),
}

# 272-aa mature chains for the TESLA unseen alleles not covered by _MISSING_FULL.
_TESLA_SEQS = {
    "HLA-C*05:01": ("SHSMRYFYTAVSRPGRGEPRFIAVGYVDDTQFVQFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQTDRVNLRKLRGYYNQSEAGSHTLQRM"
                    "YGCDLGPDGRLLRGYNQFAYDGKDYIALNEDLRSWTAADKAAQITQRKWEAAREAEQRRAYLEGTCVEWLRRYLENGKKTLQRAEHPKTHVTHHPVS"
                    "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLR"),
    "HLA-C*06:02": ("SHSMRYFDTAVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQADRVNLRKLRGYYNQSEDGSHTLQWM"
                    "YGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQWRAYLEGTCVEWLRRYLENGKETLQRAEHPKTHVTHHPVS"
                    "DHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLR"),
}


def _to_mature(seq):
    # Full chains are 275 aa ending "...LTLRWEP"; the IEDB CSV convention is the
    # 272-aa mature chain ending "...LTLR", i.e. drop the trailing "WEP" (3 aa).
    return seq[:-3] if seq.endswith("WEP") else seq


def load_hla_sequences():
    """Map allele -> 272-aa mature chain for all 35 ITSNdb alleles."""
    seqs = {}
    with open(HLA_CSV) as f:
        for row in csv.DictReader(f):
            seqs[row["allele"].strip()] = row["seqs"].strip()
    for a, s in _MISSING_FULL.items():
        seqs[a] = _to_mature(s)
    seqs.update(_TESLA_SEQS)
    return seqs


def resolve_allele_seq(seqs, allele):
    """Locus-consistent fallback for the few alleles without an exact sequence."""
    if allele in seqs:
        return seqs[allele]
    if "A*02:17" in allele and "HLA-A*02:01" in seqs:
        return seqs["HLA-A*02:01"]
    if "C*" in allele:
        for k, v in seqs.items():
            if k.startswith("HLA-C"):
                return v
    return None


def normalize_allele(hla_str):
    hla_str = hla_str.strip().strip('"')
    if "HLA-" in hla_str and "*" not in hla_str:
        prefix, rest = hla_str.split("-", 1)
        return f"HLA-{rest[0]}*{rest[1:]}"
    return hla_str


def load_itsndb_val():
    samples = []
    with open(os.path.join(ITSNdb_DIR, "data", "Val_dataset.csv")) as f:
        for row in csv.DictReader(f):
            label = 1.0 if row["Sample"].strip().strip('"') == "Pos" else 0.0
            samples.append({
                "hla": normalize_allele(row["HLA"]),
                "peptide": row["Neoantigen"].strip().strip('"'),
                "label": label,
                "source": "Val_dataset",
            })
    return samples


def load_itsndb_full():
    samples = []
    with open(os.path.join(ITSNdb_DIR, "data", "ITSNdb.csv")) as f:
        for row in csv.DictReader(f):
            label = 1.0 if row["NeoType"].strip().strip('"') == "Positive" else 0.0
            samples.append({
                "hla": normalize_allele(row["HLA"]),
                "peptide": row["Neoantigen"].strip().strip('"'),
                "label": label,
                "source": "ITSNdb",
            })
    return samples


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
    mhc_seq = mhc_seq[:MHC_LEN]  # defensive: force 272-aa mature chain
    pep = peptide[:MAX_PEP].ljust(MAX_PEP, PADDING_CHAR)
    return one_hot(mhc_seq + pep).flatten()


def evaluate(model, samples, graph_map, hla_seqs, seen_alleles, device, batch_size=150):
    max_nodes = max(g.num_nodes for g in graph_map.values())
    graphs, seqs, props, labels, hlas, peptides = [], [], [], [], [], []
    for s in samples:
        gname = f"{s['hla']}_{s['peptide']}"
        if gname not in graph_map:
            continue
        mhc_seq = resolve_allele_seq(hla_seqs, s["hla"])
        if mhc_seq is None:
            continue
        graphs.append(preprocess_graph_to_dgl(graph_map[gname], max_nodes))
        seqs.append(build_full_sequence(mhc_seq, s["peptide"]))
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
    return preds, labels, hlas, peptides


def report(name, labels, score):
    if len(np.unique(labels)) < 2:
        print(f"  {name:28s}: n={len(labels)} pos={int(labels.sum())} (insufficient)")
        return
    print(f"  {name:28s}: n={len(labels)} pos={int(labels.sum())} "
          f"ROC={roc_auc_score(labels, score):.4f} "
          f"PR={average_precision_score(labels, score):.4f}")


def main():
    ap = argparse.ArgumentParser(description="StabIMNet (presentation stage-2 HybridModelOpt) ITSNdb eval")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--ckpt-dir", default=CKPT_DIR)
    ap.add_argument("--output", default=None,
                    help="output CSV path (default: itsndb_stabnet_diag.csv)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=150)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    logger = logging.getLogger(__name__)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    hla_seqs = load_hla_sequences()
    logger.info(f"HLA sequences: {len(hla_seqs)} (27 IEDB + missing)")

    graph_map = load_graphs(GRAPH_DIR)
    logger.info(f"ITSNdb graphs: {len(graph_map)}")

    val = load_itsndb_val()
    full = load_itsndb_full()
    seen = set()
    combined = []
    for s in val + full:
        k = (s["hla"], s["peptide"])
        if k in seen:
            continue
        seen.add(k)
        combined.append(s)
    logger.info(f"Val_dataset={len(val)} full={len(full)} combined(deduped)={len(combined)}")

    seen_alleles = set(hla_seqs.keys()) - set(_MISSING_FULL.keys()) - set(_TESLA_SEQS.keys())

    results = {  # per-source accumulator of per-seed predictions
        "combined": {"preds": [], "labels": None, "hlas": None, "peptides": None},
        "Val_dataset": {"preds": [], "labels": None, "hlas": None, "peptides": None},
        "ITSNdb": {"preds": [], "labels": None, "hlas": None, "peptides": None},
    }

    for seed in args.seeds:
        ckpt = os.path.join(args.ckpt_dir, f"opt_phase2_seed{seed}_best.pt")
        model = HybridModelOpt(
            VAE_INPUT_DIM, device,
            gcn_layers=5, vae_hidden_dim=768, vae_latent_dim=64,
            gat_hidden_channels=64, property_embedding_dim=16,
            dropout=0.1, egnn_type="opt", decoder_layers=3, mask_ratio=0.0).to(device)
        state = torch.load(ckpt, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        model.eval()
        logger.info(f"[seed {seed}] loaded {os.path.basename(ckpt)} "
                    f"(missing={len(missing)} unexpected={len(unexpected)})")

        preds, labels, hlas, peptides = evaluate(
            model, combined, graph_map, hla_seqs, seen_alleles, device, args.batch_size)
        r = results["combined"]
        r["preds"].append(preds)
        r["labels"], r["hlas"], r["peptides"] = labels, hlas, peptides

        for src in ["Val_dataset", "ITSNdb"]:
            idx = [i for i, s in enumerate(combined) if s["source"] == src]
            sub_preds = preds[idx]
            sub_labels = labels[idx]
            sub_hlas = [hlas[i] for i in idx]
            sub_pep = [peptides[i] for i in idx]
            r2 = results[src]
            r2["preds"].append(sub_preds)
            r2["labels"], r2["hlas"], r2["peptides"] = sub_labels, sub_hlas, sub_pep
        del model

    print(f"\n{'=' * 64}")
    print(f"  StabIMNet (presentation stage-2 HybridModelOpt) — ITSNdb ({len(args.seeds)}-seed ensemble)")
    print(f"{'=' * 64}")

    for src in ["combined", "Val_dataset", "ITSNdb"]:
        r = results[src]
        labels = np.asarray(r["labels"], dtype=float)
        P = np.stack(r["preds"])
        ens = P.mean(axis=0)
        print(f"\n--- {src}: n={len(labels)} pos={int(labels.sum())} ---")
        report("ensemble", labels, ens)
        rocs = [roc_auc_score(labels, p) for p in P]
        prs = [average_precision_score(labels, p) for p in P]
        print(f"  per-seed ROC: {np.mean(rocs):.4f} ± {np.std(rocs):.4f}   "
              f"PR: {np.mean(prs):.4f} ± {np.std(prs):.4f}")
        print(f"  per-seed ROC list: {[round(x, 4) for x in rocs]}")

    # seen/unseen HLA breakdown on the combined set
    r = results["combined"]
    labels = np.asarray(r["labels"], dtype=float)
    ens = np.stack(r["preds"]).mean(axis=0)
    hlas = r["hlas"]
    seen_mask = np.array([h in seen_alleles for h in hlas])
    unseen_mask = ~seen_mask
    print(f"\n--- seen/unseen HLA breakdown (combined) ---")
    for grp, m in [("seen", seen_mask), ("unseen", unseen_mask)]:
        if m.sum() == 0:
            continue
        report(f"{grp} (HLA, n={int(m.sum())})", labels[m], ens[m])

    # save combined predictions
    out_csv = args.output or os.path.join(_FULL_RESULTS, "itsndb_stabnet_diag.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hla", "peptide", "label", "stabnet_pred"])
        for h, p, l, pr in zip(hlas, r["peptides"], labels, ens):
            w.writerow([h, p, int(l), f"{pr:.6f}"])
    logger.info(f"saved ensemble -> {out_csv}")

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
