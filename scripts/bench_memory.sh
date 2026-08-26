#!/usr/bin/env bash
# Confronto strategie di memoria per i punti sorgente (tutte in FP32):
#   global (baseline) vs constant vs shared (tiling).
# Verifica correttezza (devono coincidere col global) e confronta i tempi kernel.
#
# Uso: bash scripts/bench_memory.sh [N] [W] [H] [power]
# (per --const serve N <= 5461; per N piu' grandi usare solo global/shared)
set -e
cd "$(dirname "$0")/.."
mkdir -p data

N=${1:-5000}; W=${2:-1024}; H=${3:-1024}; POWER=${4:-2.0}
echo "### N=$N griglia=${W}x${H} power=$POWER (tutte FP32)"

echo -e "\n### GLOBAL (baseline FP32):"
./idw_gpu "$N" "$W" "$H" "$POWER" 42 --float  --xyz data/gpu_global.xyz | grep -E "IDW CUDA|KERNEL"

echo -e "\n### CONSTANT memory:"
./idw_gpu "$N" "$W" "$H" "$POWER" 42 --const  --xyz data/gpu_const.xyz  | grep -E "IDW CUDA|KERNEL"

echo -e "\n### SHARED memory (tiling):"
./idw_gpu "$N" "$W" "$H" "$POWER" 42 --shared --xyz data/gpu_shared.xyz | grep -E "IDW CUDA|KERNEL"

echo -e "\n### Correttezza CONSTANT vs GLOBAL (atteso: identici):"
python3 scripts/compare_xyz.py data/gpu_global.xyz data/gpu_const.xyz || true
echo -e "\n### Correttezza SHARED vs GLOBAL (atteso: identici):"
python3 scripts/compare_xyz.py data/gpu_global.xyz data/gpu_shared.xyz || true
