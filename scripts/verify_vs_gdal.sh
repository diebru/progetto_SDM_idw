#!/usr/bin/env bash
# Oracolo di correttezza: confronta la baseline C con il VERO gdal_grid.
#
# 1) la baseline genera i punti (CSV) e la propria griglia (XYZ)
# 2) gdal_grid interpola gli STESSI punti/parametri, forzando la variante
#    NoSearch (radius1=0:radius2=0), output Float64
# 3) confronto cella-per-cella (per coordinata) con compare_xyz.py
#
# Prerequisiti: baseline compilata (make) + gdal-bin installato.
# Uso: bash scripts/verify_vs_gdal.sh [N] [W] [H] [power]

set -e
cd "$(dirname "$0")/.."          # radice progetto_idw
mkdir -p data

N=${1:-500}
W=${2:-150}
H=${3:-150}
POWER=${4:-2.0}
XMIN=0; XMAX=1000; YMIN=0; YMAX=1000
BIN=${BIN:-./idw_cpu}      # binario da validare (./idw_cpu oppure ./idw_gpu)

PTS=data/verify_points.csv
VRT=data/verify_points.vrt
OURS=data/ours.xyz
TIF=data/gdal.tif
GXYZ=data/gdal.xyz

echo "### Parametri: N=$N griglia=${W}x${H} power=$POWER dominio [$XMIN,$XMAX]x[$YMIN,$YMAX]"

# --- 1) baseline: genera punti + griglia XYZ ---
echo -e "\n### [1/4] Eseguo $BIN ..."
"$BIN" "$N" "$W" "$H" "$POWER" 42 --points "$PTS" --xyz "$OURS"

# --- 2) VRT per far leggere il CSV a gdal_grid ---
cat > "$VRT" <<EOF
<OGRVRTDataSource>
    <OGRVRTLayer name="verify_points">
        <SrcDataSource relativeToVRT="1">verify_points.csv</SrcDataSource>
        <GeometryType>wkbPoint</GeometryType>
        <GeometryField encoding="PointFromColumns" x="X" y="Y" z="Z"/>
    </OGRVRTLayer>
</OGRVRTDataSource>
EOF

# --- 3) gdal_grid (NoSearch, Float64) sugli stessi punti ---
# Forzo il path SCALARE di GDAL (GDAL_USE_AVX/SSE=NO): per power==2 senza
# smoothing GDAL userebbe una variante SIMD che somma in ordine diverso e
# differisce di ~1e-5 per NON-ASSOCIATIVITA' del floating-point. Il path
# scalare e' il riferimento esatto per validare la nostra baseline.
echo -e "\n### [2/4] gdal_grid reale (invdist NoSearch, path scalare)..."
GDAL_USE_AVX=NO GDAL_USE_SSE=NO \
gdal_grid -q -zfield Z \
  -a "invdist:power=${POWER}:radius1=0:radius2=0:nodata=-9999" \
  -txe $XMIN $XMAX -tye $YMIN $YMAX -outsize "$W" "$H" \
  -ot Float64 -of GTiff "$VRT" "$TIF"

echo -e "\n### [3/4] Converto il raster gdal in XYZ..."
gdal_translate -q -of XYZ "$TIF" "$GXYZ"

# --- 4) confronto ---
echo -e "\n### [4/4] Confronto baseline vs gdal_grid:"
python3 scripts/compare_xyz.py "$OURS" "$GXYZ"
