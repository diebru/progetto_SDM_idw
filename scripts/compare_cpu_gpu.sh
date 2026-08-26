#!/usr/bin/env bash
# Confronto diretto CPU (baseline) vs GPU (CUDA) sugli stessi identici parametri.
# Verifica che il kernel produca gli stessi valori della baseline e mostra i tempi.
#
# Prerequisiti: make (idw_cpu) && make gpu (idw_gpu). Da eseguire sul server con GPU.
# Uso: bash scripts/compare_cpu_gpu.sh [N] [W] [H] [power]

set -e
cd "$(dirname "$0")/.."
mkdir -p data

N=${1:-5000}
W=${2:-1024}
H=${3:-1024}
POWER=${4:-2.0}

echo "### Parametri: N=$N griglia=${W}x${H} power=$POWER"

echo -e "\n### CPU (baseline sequenziale):"
./idw_cpu "$N" "$W" "$H" "$POWER" 42 --xyz data/cpu.xyz | tail -2

echo -e "\n### GPU (CUDA naïve, global memory):"
./idw_gpu "$N" "$W" "$H" "$POWER" 42 --xyz data/gpu.xyz | tail -3

echo -e "\n### Correttezza GPU vs CPU (cella per cella):"
python3 scripts/compare_xyz.py data/cpu.xyz data/gpu.xyz
