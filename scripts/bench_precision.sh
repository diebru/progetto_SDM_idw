#!/usr/bin/env bash
# Confronto precisioni sul kernel GPU: FP64 (double) vs FP32 (float) vs FP16 (half storage).
# Misura lo speedup e l'errore introdotto dalla precisione ridotta.
#
# Uso: bash scripts/bench_precision.sh [N] [W] [H] [power]
set -e
cd "$(dirname "$0")/.."
mkdir -p data

N=${1:-5000}; W=${2:-1024}; H=${3:-1024}; POWER=${4:-2.0}
echo "### N=$N griglia=${W}x${H} power=$POWER"

echo -e "\n### FP64 (double) — riferimento:"
./idw_gpu "$N" "$W" "$H" "$POWER" 42 --xyz data/gpu_double.xyz | sed -n '3,4p'

echo -e "\n### FP32 (float):"
./idw_gpu "$N" "$W" "$H" "$POWER" 42 --float --xyz data/gpu_float.xyz | sed -n '3,4p'

echo -e "\n### FP16 (half storage + float compute):"
./idw_gpu "$N" "$W" "$H" "$POWER" 42 --half --xyz data/gpu_half.xyz | sed -n '3,4p'

echo -e "\n### Accuratezza FP32 vs FP64:"
python3 scripts/compare_xyz.py data/gpu_double.xyz data/gpu_float.xyz || true

echo -e "\n### Accuratezza FP16 vs FP64:"
echo "   (una differenza NON e' un errore: e' il trade-off precisione/prestazioni)"
python3 scripts/compare_xyz.py data/gpu_double.xyz data/gpu_half.xyz || true
