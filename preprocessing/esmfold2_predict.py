"""
ESMFold2 structure prediction for peptide-MHC complexes.

Predicts 3D structures for MHC class I + peptide complexes using ESMFold2
in multi-chain mode (chain A = MHC, chain B = peptide).

Usage:
    python esmfold2_predict.py \
        --input-csv ../data_smoke/ImmunoStruct_IEDB_data.csv \
        --output-dir ../data_smoke/esmfold2_pdb \
        --allele-sequence-csv ../data_smoke/HLA_allele_sequences.csv \
        --allele-col-name allele --peptide-col-name peptide \
        --model-path /path/to/esmfold2 \
        --ccd-path /path/to/esmfold2/ccd.pkl \
        --num-loops 4 --num-sampling-steps 20 --seed 42

Environment:
    ESMCFOLD_CCD_PATH  Alternative to --ccd-path. Points to the ESMFold2
                       chemical-component dictionary (ccd.pkl) that ships with
                       the ESMFold2 weights.
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _prescan(argv, flag):
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


_ccd_path = _prescan(sys.argv[1:], "--ccd-path") or os.environ.get("ESMCFOLD_CCD_PATH")
if _ccd_path:
    os.environ["ESMCFOLD_CCD_PATH"] = _ccd_path

import pandas as pd
import torch
from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
from tqdm import tqdm

# Manually curated HLA sequences from eval_itsndb.py MISSING_HLA_SEQS dict
MISSING_HLA_SEQS = {
    "HLA-A*25:01": (
        "GSHSMRYFYTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDRNTRNVKAHSQTDR"
        "ANLGTLRGYYNQSEDGSHTIQRMYGCDVGPDGRFLRGYQQDAYDGKDYIALNEDLRSWTAADMAAQITQRKWETA"
        "HEAEQWRAYLEGRCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQT"
        "QDTELVETRPAGDGTFQKWASVVVPSGQEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-A*02:05": (
        "GSHSMRYFYTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHR"
        "VDLGTLRGYYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAA"
        "HVAEQLRAYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQT"
        "QDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-B*38:01": (
        "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYR"
        "ENLRIALRYYNQSEAGSHIIQRMYGCDLGPDGRLLRGHDQSAYDGKDYIALNEDLSSWTAADTAAQITQRKWEA"
        "ARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-B*39:06": (
        "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYR"
        "ENLRIALRYYNQSEAGSHIIQRMYGCDLGPDGRLLRGHDQSAYDGKDYIALNEDLSSWTAADTAAQITQRKWEA"
        "ARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-B*40:02": (
        "GSHSMRYFHTAMSRPGRGEPRFITVGYVDDTLFVRFDSDATSPRKEPRAPWIEQEGPEYWDRETQISKTNTQTYR"
        "ESLRNLRGYYNQSEAGSHTLQRMYGCDVGPDGRLLRGHNQYAYDGKDYIALNEDLRSWTAADTAAQISQRKLEA"
        "ARVAEQLRAYLEGECVEWLRRYLENGKDKLERADPPKTHVTHHPISDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-B*41:02": (
        "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYR"
        "ENLRIALRYYNQSEAGSHIIQRMYGCDLGPDGRLLRGHDQSAYDGKDYIALNEDLSSWTAADTAAQITQRKWEA"
        "ARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-B*37:01": (
        "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYR"
        "ESLRNLRGYYNQSEAGSHIIQRMYGCDLGPDGRLLRGHDQSAYDGKDYIALNEDLSSWTAADTAAQITQRKWEA"
        "ARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-B*56:01": (
        "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYR"
        "ENLRIALRYYNQSEAGSHIIQRMYGCDLGPDGRLLRGHDQSAYDGKDYIALNEDLSSWTAADTAAQITQRKWEA"
        "ARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-C*04:01": (
        "GSHSMRYFSTSVSWPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPREPWVEQEGPEYWDRETQKYKRQAQTDR"
        "VSLRNLRGYYNQSEAGSHTLQRMYGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKWEA"
        "AREAEQRRAYLEGTCVEWLRRYLENGKETLQRAEHPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLR"
    ),
    "HLA-C*12:03": (
        "GSHSMRYFSTSVSWPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPREPWVEQEGPEYWDRETQKYKRQAQTDR"
        "VSLRNLRGYYNQSEAGSHTLQRMYGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKWEA"
        "AREAEQRRAYLEGTCVEWLRRYLENGKETLQRAEHPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPEPLTLR"
    ),
    "HLA-B*27:05": (
        "GSHSMRYFHTSVSRPGRGEPRFITVGYVDDTLFVRFDSDAASPREEPRAPWIEQEGPEYWDRETQICKAKAQTDR"
        "EDLRTLLRYYNQSEAGSHTLQNMYGCDVGPDGRLLRGYHQDAYDGKDYIALNEDLSSWTAADTAAQITQRKWEA"
        "ARVAEQLRAYLEGECVEWLRRYLENGKETLQRADPPKTHVTHHPISDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
    "HLA-B*35:03": (
        "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYR"
        "ENLRIALRYYNQSEAGSHIIQRMYGCDLGPDGRLLRGHDQSAYDGKDYIALNEDLSSWTAADTAAQITQRKWEA"
        "ARVAEQLRAYLEGLCVEWLRRYLENGKETLQRADPPKTHVTHHPVSDHEATLRCWALGFYPAEITLTWQRDGEDQ"
        "TQDTELVETRPAGDRTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLR"
    ),
}


def normalize_hla(hla_str):
    """Normalize HLA allele string to standard format HLA-{gene}*{allele}.

    Handles formats:
        HLA-A02:01, HLA-A*02:01, HLA-A02*01, A02:01, A*02:01, B27:05, etc.
    """
    hla_str = hla_str.strip()
    # Remove HLA- prefix if present, add back later
    if hla_str.upper().startswith("HLA-"):
        hla_str = hla_str[4:]
    # Extract gene letter (first character)
    gene = hla_str[0]
    rest = hla_str[1:]
    # Strip all separator characters (*, :) from rest
    rest = rest.replace("*", "").replace(":", "")
    # Reconstruct: HLA-{gene}*{first2}:{last2}
    if len(rest) >= 4:
        return f"HLA-{gene}*{rest[:2]}:{rest[2:]}"
    else:
        return f"HLA-{gene}*{rest}"


def load_hla_sequences(allele_csv_path, mhc_fasta_dir=None):
    """Load HLA sequences from CSV, optional IMGT FASTA files, and curated dict."""
    sequences = {}

    # 1. Load from CSV
    if allele_csv_path and os.path.exists(allele_csv_path):
        df = pd.read_csv(allele_csv_path)
        for _, row in df.iterrows():
            sequences[row["allele"].strip()] = row["seqs"].strip()

    # 2. Load from FASTA files for missing alleles (optional)
    fasta_files = {
        "A": os.path.join(mhc_fasta_dir, "A_prot.fasta") if mhc_fasta_dir else None,
        "B": os.path.join(mhc_fasta_dir, "B_prot.fasta") if mhc_fasta_dir else None,
        "C": os.path.join(mhc_fasta_dir, "C_prot.fasta") if mhc_fasta_dir else None,
    }
    for gene, fasta_path in fasta_files.items():
        if not fasta_path or not os.path.exists(fasta_path):
            continue
        with open(fasta_path) as f:
            current_allele = None
            current_seq = []
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_allele and current_seq:
                        seq = "".join(current_seq)
                        mature = extract_mature_mhc(seq)
                        if current_allele not in sequences:
                            sequences[current_allele] = mature
                    # Parse header: ">HLA:HLA00401 C*01:02:01:01 366 bp"
                    # Extract 2-field allele from second space-separated field
                    header_fields = line[1:].split()
                    if len(header_fields) >= 2:
                        allele_field = header_fields[1]  # e.g., "C*01:02:01:01"
                        af_parts = allele_field.replace("*", ":").split(":")
                        if len(af_parts) >= 3:
                            current_allele = f"HLA-{af_parts[0]}*{af_parts[1]}:{af_parts[2]}"
                        elif len(af_parts) >= 2:
                            current_allele = f"HLA-{af_parts[0]}*{af_parts[1]}"
                        else:
                            current_allele = None
                    else:
                        current_allele = None
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_allele and current_seq:
                seq = "".join(current_seq)
                mature = extract_mature_mhc(seq)
                if current_allele not in sequences:
                    sequences[current_allele] = mature

    # 3. Add hardcoded sequences
    for allele, seq in MISSING_HLA_SEQS.items():
        if allele not in sequences:
            sequences[allele] = seq

    # 4. Normalize all sequences: strip leading G, truncate to 272 AA
    # This ensures consistency with the training data (HLA_allele_sequences.csv)
    for allele in list(sequences.keys()):
        seq = sequences[allele]
        if seq.startswith("G") and len(seq) > 272:
            seq = seq[1:]
        seq = seq[:272]
        sequences[allele] = seq

    return sequences


def extract_mature_mhc(full_seq):
    """Extract mature MHC protein sequence (after signal peptide).

    Signal peptide typically ends at ...ETWA, mature protein starts at GSHSM...
    Returns mature extracellular domain (272 AA, starting with SHSM) to match
    the training data format in HLA_allele_sequences.csv.
    """
    # Find mature protein start
    seq = full_seq
    for marker in ["GSHSM", "GSHS", "SHSM"]:
        idx = full_seq.find(marker)
        if idx != -1:
            seq = full_seq[idx:]
            break
    # Strip leading G to normalize to SHSM... start (matches training data)
    if seq.startswith("G"):
        seq = seq[1:]
    # Truncate to 272 AA (extracellular domain)
    seq = seq[:272]
    return seq


def get_unique_pairs(csv_path, hla_col, peptide_col):
    """Extract unique (HLA, peptide) pairs from input CSV and normalize HLA."""
    df = pd.read_csv(csv_path)
    pairs = []
    seen = set()
    for _, row in df.iterrows():
        hla_raw = str(row[hla_col]).strip()
        peptide = str(row[peptide_col]).strip()
        hla_norm = normalize_hla(hla_raw)
        key = (hla_norm, peptide)
        if key not in seen:
            seen.add(key)
            pairs.append((hla_norm, peptide))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="ESMFold2 MHC-peptide structure prediction")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allele-sequence-csv", default=None,
                        help="CSV with columns allele,seqs (mature MHC sequences)")
    parser.add_argument("--mhc-fasta-dir", default=None,
                        help="Optional dir with IMGT/HLA A_prot.fasta, B_prot.fasta, C_prot.fasta")
    parser.add_argument("--allele-col-name", default="allele")
    parser.add_argument("--peptide-col-name", default="peptide")
    parser.add_argument("--hla-col-name", default=None,
                        help="HLA column name (defaults to allele-col-name)")
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--num-sampling-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", default="checkpoints/esmfold2",
                        help="Local directory with ESMFold2 HuggingFace weights")
    parser.add_argument("--ccd-path", default=None,
                        help="Path to ESMFold2 ccd.pkl (or set ESMCFOLD_CCD_PATH)")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.ccd_path:
        os.environ["ESMCFOLD_CCD_PATH"] = args.ccd_path

    hla_col = args.hla_col_name or args.allele_col_name

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print(f"Loading input CSV: {args.input_csv}")
    pairs = get_unique_pairs(args.input_csv, hla_col, args.peptide_col_name)
    print(f"Total unique (HLA, peptide) pairs: {len(pairs)}")

    # Load HLA sequences
    if args.allele_sequence_csv:
        print(f"Loading HLA sequences from: {args.allele_sequence_csv}")
    hla_sequences = load_hla_sequences(args.allele_sequence_csv, args.mhc_fasta_dir)
    print(f"Loaded {len(hla_sequences)} HLA allele sequences")

    # Check for missing HLA alleles
    missing = set()
    for hla, _ in pairs:
        if hla not in hla_sequences:
            missing.add(hla)
    if missing:
        print(f"WARNING: {len(missing)} HLA alleles not found in sequence database:")
        for m in sorted(missing):
            print(f"  {m}")
        print("These will be skipped.")

    # Slice for parallel processing
    start_idx = args.start or 0
    end_idx = args.end or len(pairs)
    pairs = pairs[start_idx:end_idx]
    print(f"Processing {len(pairs)} pairs (indices {start_idx}:{end_idx})")

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading ESMFold2 model from {args.model_path} on {device}...")
    model = ESMFold2Model.from_pretrained(args.model_path).to(device).eval()

    skipped = 0
    done = 0

    for hla, peptide in tqdm(pairs, desc="Folding"):
        if hla not in hla_sequences:
            skipped += 1
            continue

        mhc_seq = hla_sequences[hla]
        # Normalize filename: HLA-A*02:01 -> HLA_A_02_01
        hla_fn = hla.replace("HLA-", "HLA_").replace("*", "_").replace(":", "_")
        pdb_name = f"{hla_fn}_{peptide}.pdb"
        pdb_path = os.path.join(args.output_dir, pdb_name)

        if os.path.exists(pdb_path) and not args.overwrite:
            done += 1
            continue

        try:
            # Fold as two-chain complex
            spi = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=mhc_seq),
                    ProteinInput(id="B", sequence=peptide),
                ]
            )
            result = ESMFold2InputBuilder().fold(
                model, spi,
                num_loops=args.num_loops,
                num_sampling_steps=args.num_sampling_steps,
                num_diffusion_samples=1,
                seed=args.seed,
            )
            pdb_str = result.complex.to_protein_complex().to_pdb_string()
            with open(pdb_path, "w") as f:
                f.write(pdb_str)
            done += 1
        except Exception as e:
            print(f"\nError folding {hla}_{peptide}: {e}")
            skipped += 1

    print(f"\nDone! Folded: {done}, Skipped/Errors: {skipped}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
