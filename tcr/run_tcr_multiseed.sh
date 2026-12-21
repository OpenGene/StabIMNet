#!/usr/bin/env bash
# 5-seed (42-46) swap-negative TCR-pMHC training, parallelized across 2 free GPUs.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
ESP="${ESP:-python}"

SEEDS=(42 43 44 45 46)
GPUS=(${GPUS:-cuda:0 cuda:1})

mkdir -p logs_tcr

for i in "${!SEEDS[@]}"; do
  s=${SEEDS[$i]}
  gpu=${GPUS[$((i % 2))]}
  out="data/tcr_pmhc_s${s}"
  (
    "$ESP" -u preprocess_vdjdb_tcr.py --vdjdb-dir /tmp/vdjdb_cache/vdjdb-db-master \
        --out "$out" --negative swap --seed "$s" \
      && "$ESP" -u train_tcr_pmhc.py --data "$out" --epochs 15 --device "$gpu" --seed "$s" \
      && "$ESP" -u eval_tcr_pmhc.py --data "$out" --device "$gpu"
  ) > "logs_tcr/seed${s}.log" 2>&1 &
done

wait
echo "ALL SEEDS DONE"
