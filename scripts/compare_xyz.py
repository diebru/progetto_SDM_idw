#!/usr/bin/env python3
"""Confronta due file XYZ ("x y valore" per riga) per coordinata.
Uso: compare_xyz.py ours.xyz gdal.xyz
Stampa numero di celle confrontate e differenza massima assoluta/relativa."""
import sys

def load(path):
    d = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            # chiave a coordinate arrotondate (robusto a differenze di formato)
            key = (round(float(p[0]), 3), round(float(p[1]), 3))
            d[key] = float(p[2])
    return d

a = load(sys.argv[1])
b = load(sys.argv[2])
common = set(a) & set(b)
if not common:
    print("ERRORE: nessuna cella in comune (coordinate non allineate)")
    sys.exit(2)

max_abs = 0.0
max_rel = 0.0
for k in common:
    da = abs(a[k] - b[k])
    if da > max_abs:
        max_abs = da
    denom = max(1e-9, abs(b[k]))
    r = da / denom
    if r > max_rel:
        max_rel = r

print(f"celle confrontate : {len(common)}  (ours={len(a)}, gdal={len(b)})")
print(f"max diff assoluta : {max_abs:.3e}")
print(f"max diff relativa : {max_rel:.3e}")
ok = (max_abs < 1e-4) and (max_rel < 1e-6)
print("ESITO             :", "PASS ✅" if ok else "DA VERIFICARE ⚠️")
sys.exit(0 if ok else 1)
