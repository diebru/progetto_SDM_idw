# Accelerazione CUDA dell'interpolazione IDW di GDAL

Progetto per l'esame di **Sistemi Digitali M** (Architetture Parallele). Obiettivo:
accelerare su GPU l'interpolazione spaziale **IDW** (Inverse Distance Weighting) della
libreria [GDAL](https://github.com/OSGeo/gdal), nella variante *NoSearch* della funzione
`GDALGridInverseDistanceToAPowerNoSearch` (usata da `gdal_grid`).

Per ogni nodo di una griglia raster di output si calcola una media dei punti sorgente
pesata sull'inverso della distanza elevata a una potenza *p*:

```
Z(x,y) = Σ ( Zᵢ / dᵢᵖ ) / Σ ( 1 / dᵢᵖ )
```

I nodi di output sono indipendenti → un thread CUDA per nodo, con una riduzione sui punti.

## Risultati

Griglia 1024x1024, 5000 punti, *p* = 2, su NVIDIA RTX A6000:

| Versione | Tempo | Speedup | Errore relativo massimo |
|---|--:|--:|--:|
| CPU sequenziale (FP64) | 8712 ms | 1x | riferimento |
| GPU FP64 | 231 ms | 38x | 0 |
| GPU FP32 | 9,52 ms | 915x | 5e-5 |
| GPU FP32, shared memory | 8,44 ms | 1032x | 5e-5 |
| GPU FP32, shared memory, fast-math | **6,70 ms** | **circa 1300x** | 5e-5 |

Provate e scartate: FP16 (10,41 ms, errore 2,2%) e constant memory (62,76 ms).

I tempi GPU sono quelli del solo kernel, misurati con `cudaEvent` su 3 esecuzioni, senza i trasferimenti.
Lo speedup è calcolato rispetto a un singolo thread CPU: GDAL ha anche una versione multi-thread e SIMD,
non inclusa nel confronto.

La versione più veloce si ottiene con:

```bash
make gpu-fast
./idw_gpu_fast 5000 1024 1024 2.0 --shared
```

## Struttura

```
src/idw_cpu.c     baseline sequenziale (fedele a GDAL NoSearch)
src/dataset.c/.h  generatore punti + I/O CSV
src/timer.h       misura wall-clock
scripts/verify_vs_gdal.sh   oracolo di correttezza vs gdal_grid reale
scripts/compare_xyz.py      confronto XYZ per coordinata
```

## Build & run

```bash
make
./idw_cpu                      # default: N=2000, 512x512, power=2
./idw_cpu 5000 1024 1024 2.0   # N W H power [seed]
```

Opzioni: `--points file.csv` (salva i punti), `--xyz file.xyz` (salva la griglia).

## Correttezza (oracolo vs GDAL)

```bash
sudo apt install -y gdal-bin          # una volta
bash scripts/verify_vs_gdal.sh 500 150 150 2.0
```

Confronta la baseline con il **vero `gdal_grid`** (stessi punti/parametri, path *NoSearch*).
Risultato atteso: **PASS** (diff ~1e-6, dovuta solo all'arrotondamento del GeoTIFF Float64).

## Versione GPU (CUDA) — Fase 3 (naïve)

Kernel naïve: **1 thread = 1 nodo**, punti sorgente in **global memory**, double.
Da compilare **sul server con GPU** (RTX A6000, `sm_86`):

```bash
make gpu                       # produce ./idw_gpu (richiede nvcc)
./idw_gpu 5000 1024 1024 2.0   # stessa CLI della baseline
```

Verifiche (sul server):
```bash
# correttezza GPU vs gdal_grid reale (stesso oracolo della baseline)
BIN=./idw_gpu bash scripts/verify_vs_gdal.sh 500 150 150 2.0

# confronto diretto CPU vs GPU (correttezza + tempi/speedup)
bash scripts/compare_cpu_gpu.sh 5000 1024 1024 2.0
```

Profiling (Nsight Compute):
```bash
# 'ncu' spesso non e' nel PATH e richiede permessi ai counter (sudo):
sudo env PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  /usr/local/cuda/bin/ncu --set full -o data/idw_naive_report ./idw_gpu 5000 512 512 2.0
```
Verdetto sul naïve (double): **compute-bound** (SM ~84%, memoria ~2.6%) → il collo di bottiglia
e' l'aritmetica (FP64 + divisione), non la memoria.

### Ottimizzazioni di precisione (v1 FP32, v3 FP16)
Precisione selezionabile a runtime:
```bash
./idw_gpu 5000 1024 1024 2.0            # FP64 (double, riferimento)
./idw_gpu 5000 1024 1024 2.0 --float    # FP32
./idw_gpu 5000 1024 1024 2.0 --half     # FP16 (storage half + calcolo float, allevia L1)
bash scripts/bench_precision.sh 5000 1024 1024 2.0   # confronta le 3 precisioni: speedup + accuratezza
```
Nota FP16: calcolo promosso a float per evitare l'overflow del range half (dist² ~1e6 > 65504);
l'errore deriva dalla memorizzazione a mezza precisione dei punti.

### Ottimizzazioni di memoria (v5): constant / shared
Punti sorgente (FP32) in memorie diverse per alleviare la pressione su L1/TEX (riuso 256× per blocco):
```bash
./idw_gpu 5000 1024 1024 2.0 --const     # constant memory (broadcast; max 5461 punti, limite 64KB)
./idw_gpu 5000 1024 1024 2.0 --shared    # shared memory con tiling (qualsiasi N; no bank conflict)
bash scripts/bench_memory.sh 5000 1024 1024 2.0   # global vs const vs shared: correttezza + tempi
```

## Fedeltà a GDAL
- Convenzione griglia a **centro-cella**: `dx=(xMax-xMin)/W`, nodo `(i,j)` in
  `xMin+(i+0.5)·dx`, `yMin+(j+0.5)·dy` (come `GDALGridContextProcess`).
- Gestione singolarità (nodo coincidente con un punto) col `break`, come in GDAL.
- Precisione **double**.
