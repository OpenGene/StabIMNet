"""
Convert ESMFold2 PDB files to PyTorch Geometric (PyG) graph objects.

Extracts C-alpha coordinates from PDB files, truncates the MHC chain to
the first 179 residues (alpha-1/alpha-2 peptide-binding groove), and
constructs a k-NN graph with bidirectional edges.

Usage:
    python step6_pdb_to_pyg_esmfold2.py \
        --input-dir ../data_smoke/esmfold2_pdb \
        --output-dir ../data_smoke/graph_pyg_IEDB_esmfold2_new \
        --knn 8
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm

# Standard amino acid order matching the project constants
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def parse_pdb(pdb_path):
    """Parse a PDB file and extract C-alpha atom coordinates and residue info.

    Returns:
        chains: dict mapping chain_id -> list of (resname, resid, x, y, z)
    """
    chains = {}
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                atom_name = line[12:16].strip()
                if atom_name != "CA":
                    continue
                chain_id = line[21].strip()
                res_name = line[17:20].strip()
                try:
                    res_id = int(line[22:26].strip())
                except ValueError:
                    continue
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])

                if chain_id not in chains:
                    chains[chain_id] = []
                chains[chain_id].append((res_name, res_id, x, y, z))
    return chains


def three_to_one(res_name):
    """Convert three-letter amino acid code to one-letter code."""
    mapping = {
        "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
        "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
        "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
        "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    }
    return mapping.get(res_name.upper(), "X")


def one_hot_encode(aa):
    """One-hot encode a single amino acid (20 standard AA)."""
    vec = np.zeros(20, dtype=np.int64)
    idx = AA_TO_IDX.get(aa)
    if idx is not None:
        vec[idx] = 1
    return vec


def build_knn_graph(coords, k=8):
    """Build k-nearest neighbors graph edges (bidirectional).

    Args:
        coords: (N, 3) tensor of coordinates
        k: number of nearest neighbors

    Returns:
        edge_index: (2, E) tensor of directed edges
    """
    n = coords.shape[0]
    # Compute pairwise distances
    dists = torch.cdist(coords, coords)  # (N, N)

    # Set self-distance to infinity
    dists.fill_diagonal_(float("inf"))

    # Get k nearest neighbors for each node
    _, indices = torch.topk(dists, k, dim=1, largest=False)  # (N, k)

    # Build edge list
    src = torch.arange(n).repeat_interleave(k)
    dst = indices.flatten()

    edge_index = torch.stack([src, dst], dim=0)  # (2, N*k)

    return edge_index


def build_graph_from_pdb(pdb_path, mhc_chain="A", pep_chain="B", knn_k=8):
    """Build a PyG Data object from a PDB file.

    Args:
        pdb_path: path to PDB file
        mhc_chain: chain ID for MHC (default 'A')
        pep_chain: chain ID for peptide (default 'B')
        knn_k: number of nearest neighbors for edge construction

    Returns:
        PyG Data object with attributes: x, coords, edge_index, node_id, name
        or None if parsing fails
    """
    chains = parse_pdb(pdb_path)

    if mhc_chain not in chains or pep_chain not in chains:
        return None

    mhc_residues = chains[mhc_chain]
    pep_residues = chains[pep_chain]

    # Remove duplicate residue IDs (keep first occurrence)
    seen = set()
    mhc_dedup = []
    for r in mhc_residues:
        if r[1] not in seen:
            seen.add(r[1])
            mhc_dedup.append(r)
    mhc_residues = mhc_dedup

    seen = set()
    pep_dedup = []
    for r in pep_residues:
        if r[1] not in seen:
            seen.add(r[1])
            pep_dedup.append(r)
    pep_residues = pep_dedup

    # Truncate MHC chain to first 179 residues (alpha-1/alpha-2 domain)
    mhc_residues = mhc_residues[:179]

    if len(mhc_residues) < 50 or len(pep_residues) == 0:
        return None

    # Collect all residues: chain A first, then chain B
    all_residues = [(res, "A") for res in mhc_residues] + [(res, "B") for res in pep_residues]

    n_nodes = len(all_residues)
    coords = torch.zeros(n_nodes, 3)
    x = torch.zeros(n_nodes, 22, dtype=torch.int64)  # 20 AA + 2 H-bond (placeholder)
    node_id = []

    for i, (res, chain_label) in enumerate(all_residues):
        res_name, res_id, cx, cy, cz = res
        aa = three_to_one(res_name)

        # One-hot encode (cols 0-19)
        onehot = one_hot_encode(aa)
        x[i, :20] = torch.tensor(onehot, dtype=torch.int64)
        # H-bond features (cols 20-21): placeholder zeros
        x[i, 20:] = 0

        coords[i] = torch.tensor([cx, cy, cz], dtype=torch.float32)
        node_id.append(f"{chain_label}:{res_name}:{res_id}")

    # Build k-NN graph
    edge_index = build_knn_graph(coords, k=knn_k)

    # Create PyG Data object
    data = Data(
        x=x,
        coords=coords,
        edge_index=edge_index,
        node_id=node_id,
        num_nodes=n_nodes,
    )

    # Extract name from filename
    basename = os.path.splitext(os.path.basename(pdb_path))[0]
    # Convert back to standard format: HLA_A_02_01_PEPTIDE -> HLA-A*02:01_PEPTIDE
    parts = basename.split("_", 3)  # ['HLA', 'A', '02', '01_PEPTIDE']
    if len(parts) >= 4 and parts[0] == "HLA":
        allele = f"HLA-{parts[1]}*{parts[2]}:{parts[3].split('_', 1)[0]}"
        peptide = parts[3].split("_", 1)[1] if "_" in parts[3] else ""
        data.name = f"{allele}_{peptide}"
    else:
        data.name = basename

    return data


def main():
    parser = argparse.ArgumentParser(description="PDB to PyG graph conversion for ESMFold2 structures")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--knn", type=int, default=8, help="Number of nearest neighbors for graph edges")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Get sorted list of PDB files
    pdb_files = sorted([f for f in os.listdir(args.input_dir) if f.endswith(".pdb")])
    total = len(pdb_files)
    print(f"Found {total} PDB files in {args.input_dir}")

    start_idx = args.start or 0
    end_idx = args.end or total
    pdb_files = pdb_files[start_idx:end_idx]
    print(f"Processing files {start_idx}:{end_idx} ({len(pdb_files)} files)")

    done = 0
    skipped = 0

    for pdb_file in tqdm(pdb_files, desc="Converting"):
        pdb_path = os.path.join(args.input_dir, pdb_file)
        out_name = os.path.splitext(pdb_file)[0] + ".pt"
        out_path = os.path.join(args.output_dir, out_name)

        if os.path.exists(out_path) and not args.overwrite:
            done += 1
            continue

        try:
            data = build_graph_from_pdb(pdb_path, knn_k=args.knn)
            if data is None:
                skipped += 1
                continue
            torch.save(data, out_path)
            done += 1
        except Exception as e:
            print(f"\nError converting {pdb_file}: {e}")
            skipped += 1

    print(f"\nDone! Converted: {done}, Skipped/Errors: {skipped}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
