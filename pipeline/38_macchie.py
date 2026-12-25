"""Stains of the paper (small brown spots): mask and box, so that they are not read as colour or ink.

On the colour mosaic at 5 px/mm: local darkness (5 mm morphological closing minus the image, on luminance smoothed at 0.3 mm) above SOGLIA, compact components (area 0.25-20 mm2, elongation below 3.5) or merged spots above 20 mm2; then density per cm2 smoothed at 12 mm:
the stained area is where the density exceeds DENS. Nothing is searched inside stains.exclude_mm (parts drawn with small strokes: tiles, glass, capitals, lettering).
Usage: 38_macchie.py WORK OUT [CHECK.jpg] [SOGLIA=0.02] [DENS=1.5]   writes WORK/macchie.png (5 px/mm on the canvas of the mosaic: 255 stain, 90 stained area, 0 rest) and WORK/macchie.json
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *

wk, out = sys.argv[1:3]
ck = sys.argv[3] if len(sys.argv) > 3 else None
SO = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02
DE = float(sys.argv[5]) if len(sys.argv) > 5 else 1.5
P = 5
col = cv2.imread(os.path.join(out, "mosaico_colore_10ppmm.png"))
h, w = col.shape[0] * P // 10, col.shape[1] * P // 10
a = cv2.resize(col, (w, h), interpolation=cv2.INTER_AREA)
L = (a.astype(np.float32) / (np.load(os.path.join(wk, "luce.npz"))["carta"] * 1.12).astype(np.float32)) @ PESI
L = G(L, 0.3 * P)
th = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5 * P + 1,) * 2)) - L
no = np.zeros((h, w), np.uint8)
[
    cv2.fillPoly(no, [np.round((np.array(p, float) - AREA[:2]) * P).astype(np.int32)], 1)
    for p in progetto("stains.exclude_mm")
]
m = ((th > SO) & (no == 0)).astype(np.uint8)
n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
buone = np.zeros(n, bool)
dati = []
for i in range(1, n):
    ar = st[i, 4] / P**2
    if ar < 0.25:
        continue
    # spots merged together: they count by area
    if ar > 20:
        buone[i] = True
        dati += [[ce[i][0] / P + AREA[0], ce[i][1] / P + AREA[1], 1.5]] * int(ar / 3)
        continue
    x, y, b, c = st[i, :4]
    q = lab[y : y + c, x : x + b] == i
    yy, xx = np.where(q)
    cv_ = np.cov(np.c_[xx, yy].T) + np.eye(2) * 0.08
    e = np.linalg.eigvalsh(cv_)
    if np.sqrt(e[1] / e[0]) < 3.5:
        buone[i] = True
        dati.append([ce[i][0] / P + AREA[0], ce[i][1] / P + AREA[1], ar])
dati = np.array(dati)
d = np.zeros((h // P + 1, w // P + 1), np.float32)
np.add.at(d, ((dati[:, 1] - AREA[1]).astype(int), (dati[:, 0] - AREA[0]).astype(int)), 1)
si = cv2.resize((no == 0).astype(np.float32), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)
D = G(d, 12) / np.maximum(G(si, 12), 0.25) * 100
z = (D > DE).astype(np.uint8)
nz, lz, sz, _ = cv2.connectedComponentsWithStats(z, 8)
g = 1 + int(sz[1:, 4].argmax())
zona = lz == g
yy, xx = np.where(zona)
box = [
    float(AREA[0] + xx.min()),
    float(AREA[1] + yy.min()),
    float(AREA[0] + xx.max() + 1),
    float(AREA[1] + yy.max() + 1),
]
Z = cv2.resize(zona.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
M = np.where(buone[lab], 255, np.where(Z, 90, 0)).astype(np.uint8)
cv2.imwrite(os.path.join(wk, "macchie.png"), M)
sp = buone[lab] & Z
toni = [float(v) for v in np.median(a[sp], 0)]
fo = [float(v) for v in np.median(a[Z & ~(buone[lab])], 0)]
altre = [
    [
        float(AREA[0] + sz[i, 0]),
        float(AREA[1] + sz[i, 1]),
        float(AREA[0] + sz[i, 0] + sz[i, 2]),
        float(AREA[1] + sz[i, 1] + sz[i, 3]),
    ]
    for i in range(1, nz)
    if i != g and sz[i, 4] > 400
]
de = zona[
    np.clip((dati[:, 1] - AREA[1]).astype(int), 0, d.shape[0] - 1),
    np.clip((dati[:, 0] - AREA[0]).astype(int), 0, d.shape[1] - 1),
]
r = dict(
    px_per_mm=P,
    origine_mm=list(AREA[:2]),
    riquadro_mm=box,
    area_zona_cm2=float(zona.sum() / 100),
    macchie_nella_zona=int(de.sum()),
    area_mediana_mm2=float(np.median(dati[de, 2])),
    quota_coperta=float(sp.sum() / Z.sum()),
    colore_macchia_bgr=toni,
    colore_intorno_bgr=fo,
    altre_zone_mm=altre,
    soglia=SO,
    densita_per_cm2=DE,
)
json.dump(r, open(os.path.join(wk, "macchie.json"), "w"), indent=1)
print(json.dumps(r))
if ck:
    b = a.copy()
    b[buone[lab]] = (40, 40, 220)
    cn, _ = cv2.findContours(Z.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(b, cn, -1, (200, 90, 0), 6)
    cv2.imwrite(ck, cv2.resize(b, (1800, round(h * 1800 / w)), interpolation=cv2.INTER_AREA), [1, 86])
