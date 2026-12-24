"""Renders any area of the sheet with the same merge as the mosaic, at a higher resolution.

Usage: 33_zona.py X0 Y0 X1 Y1 PPMM OUTPUT [WORK]    mm of the paper frame, PPMM up to 20
Writes: OUTPUT_colore.png, OUTPUT_inchiostro.png, OUTPUT.json (pixel -> mm: X = X0 + (column + 0.5)/PPMM)
Needs 30, 31, 31b and 32 already run (WORK defaults to the work folder next to pipeline).
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *
import time

T0 = time.time()
a = tuple(float(v) for v in sys.argv[1:5])
ppm = float(sys.argv[5])
us = sys.argv[6]
wk = (
    sys.argv[7]
    if len(sys.argv) > 7
    else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")
)
U = Fusione(wk)
w, h = round((a[2] - a[0]) * ppm), round((a[3] - a[1]) * ppm)
col, ink = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
L = max(1, round(100 * ppm))
viste = set()
for j in range(0, h, L):
    for i in range(0, w, L):
        k, l = min(L, h - j), min(L, w - i)
        z = (a[0] + i / ppm, a[1] + j / ppm, a[0] + (i + l) / ppm, a[1] + (j + k) / ppm)
        o, r, u = U.zona(z, ppm)
        col[j : j + k, i : i + l] = U.colore(o)
        ink[j : j + k, i : i + l] = U.inchiostro(o, z)
        viste |= set(u)
cv2.imwrite(us + "_colore.png", col)
cv2.imwrite(us + "_inchiostro.png", ink)
json.dump(
    dict(zona_mm=a, px_per_mm=ppm, dimensioni_px=[w, h], viste=sorted(viste)),
    open(us + ".json", "w"),
    indent=1,
)
print("%d x %d px, %d viste, %.1f s" % (w, h, len(viste), time.time() - T0))
