#!/usr/bin/env bash
# Studio di scaling (Fase 5): speedup e throughput al variare della dimensione
# della griglia e del numero di punti N.
#   GPU = kernel migliore (idw_gpu_fast --shared).
#   CPU = baseline sequenziale, eseguita solo se il lavoro non e' troppo grande.
# Produce una tabella a schermo + un CSV (data/scaling.csv) per i grafici.
#
# Prerequisiti: make && make gpu-fast
# Uso: [GPU=1] [CPU_CAP=6000000000] bash scripts/scaling.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p data
GPU=${GPU:-1}                       # CUDA_VISIBLE_DEVICES
CPU_CAP=${CPU_CAP:-6000000000}      # nodes*N max per cui eseguire la CPU (~10s)
CSV=data/scaling.csv
echo "sweep,N,W,H,nodes,cpu_ms,gpu_ms,speedup,gpu_Gnps" > "$CSV"

measure() {   # sweep N W H
  local sweep=$1 N=$2 W=$3 H=$4
  local nodes=$((W * H)) work
  work=$(python3 -c "print($nodes*$N)")
  local gms cms=NA sp=NA
  gms=$(CUDA_VISIBLE_DEVICES=$GPU ./idw_gpu_fast "$N" "$W" "$H" 2.0 --shared | awk '/KERNEL/{print $3}')
  if python3 -c "exit(0 if $work<=$CPU_CAP else 1)"; then
    local cs
    cs=$(./idw_cpu "$N" "$W" "$H" 2.0 | awk '/calcolo/{print $4}')
    cms=$(python3 -c "print(f'{$cs*1000:.1f}')")
    sp=$(python3 -c "print(f'{$cs*1000/$gms:.1f}')")
  fi
  local gnps
  gnps=$(python3 -c "print(f'{$nodes*$N/($gms*1e-3)/1e9:.1f}')")
  printf "%-5s N=%-7s %5sx%-5s CPU=%9s ms  GPU=%8s ms  speedup=%7s  %6s Gnp/s\n" \
         "$sweep" "$N" "$W" "$H" "$cms" "$gms" "$sp" "$gnps"
  echo "$sweep,$N,$W,$H,$nodes,$cms,$gms,$sp,$gnps" >> "$CSV"
}

echo "=== A) Scaling dimensione griglia (N=5000 fisso) — saturazione GPU ==="
for wh in 128 256 512 1024 2048 4096; do measure grid 5000 "$wh" "$wh"; done

echo -e "\n=== B) Scaling numero punti N (griglia 512x512 fissa) — comportamento O(N) ==="
for n in 500 2000 5000 20000 100000; do measure npts "$n" 512 512; done

echo -e "\nCSV salvato in $CSV (colonne per i grafici: dimensione, tempi, speedup, throughput)"
