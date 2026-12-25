"""Weights of the views (4 mm cells) and whole mosaic at 10 px/mm, in 100 mm tiles.

Weight = (sharpness x resolution/(resolution + 15) x absence of glare)^8, normalised. Bright glare (positive maximum of the deviation above 0.16): view excluded. Glare: deviation of the view from the consensus at a scale of 1.5 mm; above about 0.04 the view is dropped (threshold four times wider in the close-ups, where the glare is blurred and does not enter the high frequencies).
With mosaic.drop_shifted_views, the shifted views in WORK/fuori_consenso.npz (31c) have zero weight in the marked cells.
Usage: 32_fondi.py WORK OUT [solo_pesi]   writes WORK/pesi.npy, OUT/mosaico_colore_10ppmm.png, mosaico_inchiostro_10ppmm.png, copertura.png, mosaico.json, JPG previews
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *
import time

# wider threshold where there is a stroke
wk, out = sys.argv[1:3]
T0 = time.time()
GV = progetto("mosaic.view_glint")
U = Fusione(wk)
gh, gw = U.sp[U.N[0]].shape[:2]
S = 8
P = []
Q = dict(zip(U.N, np.load(os.path.join(wk, "fine.npz"))["Q"]))
C = np.asarray(U.C, np.float32) / 40000
Cb = G(C, 3)
Ct = np.sqrt(np.maximum(G(C.mean(-1) ** 2, 6) - G(C.mean(-1), 6) ** 2, 0))
T = np.zeros((gh * S, gw * S), np.float32)
T[:HB, :WB] = Ct
so = 0.04 + 0.35 * cv2.resize(T, (gw, gh), interpolation=cv2.INTER_AREA)
Cg = cv2.dilate(G(C.mean(-1), 1), np.ones((3, 3), np.uint8))
tg = []
for n in U.N:
    z = np.load(os.path.join(wk, "campioni", n + ".npz"))
    j0, i0 = int(z["j0"]), int(z["i0"])
    h, w = z["v"].shape
    J = z["im"] / np.maximum(alza(U.F[n], 5, j0, i0, h, w, PB), 5)
    v = z["v"]
    J = np.where(v[..., None], J, C[j0 : j0 + h, i0 : i0 + w])
    d = G(J.astype(np.float32), 3) - Cb[j0 : j0 + h, i0 : i0 + w]
    bri = d.mean(-1)
    d = np.abs(d).mean(-1)
    T = np.zeros((gh * S, gw * S), np.float32)
    T[j0 : j0 + h, i0 : i0 + w] = d
    ce = lambda t: cv2.resize(t, (gw, gh), interpolation=cv2.INTER_AREA)
    R = cv2.dilate(ce(T), np.ones((3, 3), np.uint8))
    T[:] = 0
    T[j0 : j0 + h, i0 : i0 + w] = bri
    X = cv2.dilate(T.reshape(gh, S, gw, S).max((1, 3)), np.ones((3, 3), np.uint8))
    T[:] = 0
    T[j0 : j0 + h, i0 : i0 + w] = z["b"]
    b = cv2.erode(ce(T), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
    T[:] = 0
    T[j0 : j0 + h, i0 : i0 + w] = z["res"].astype(np.float32) * v
    r = ce(T)
    fr = np.minimum(r, 40) / (np.minimum(r, 40) + 15)
    P.append(
        np.clip(Q[n], 0.2, 1)
        * fr
        * np.exp(-((R / (so * (1 + 3 * np.clip((r * NORM - 20) / 20, 0, 1)))) ** 2) / 2 - (X / 0.16) ** 4)
        * np.minimum(1, b * 4 + 0.02)
        * (b > 0)
        + 1e-3 * (r > 0) * fr
    )
    # thin light marks of a single view: compared at 0.5 mm with the lightest consensus within 0.75 mm (so a
    # residual shift does not count)
    if GV is not None:
        # .45: gives way to another nearby photo, not to a wide one with five times less resolution
        g = G(J.astype(np.float32), 1).mean(-1) - Cg[j0 : j0 + h, i0 : i0 + w]
        g[cv2.erode(v.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) == 0] = 0
        T[:] = 0
        T[j0 : j0 + h, i0 : i0 + w] = g
        X = T.reshape(gh, S, gw, S).max((1, 3))
        P[-1] = P[-1] * np.maximum(np.exp(-((np.maximum(X, 0) / GV) ** 4)), 0.45)
        tg.append((n, 100 * float((X > GV)[r > 0].mean())))
if tg:
    print("celle con segni chiari di una vista sola, % per vista: " + " ".join("%s %.1f" % t for t in tg))
P = np.stack(P)
fc = os.path.join(wk, "fuori_consenso.npz")
# 31c: views still shifted from the consensus, kept out of the high frequencies in that area
if progetto("mosaic.drop_shifted_views"):
    z = np.load(fc)
    assert [str(n) for n in z["nomi"]] == U.N
    P[z["fuori"]] = 0
    print("celle tolte da 31c: %d" % z["fuori"].sum())
P = P**8.0
P /= np.maximum(P.max(0), 1e-30)
P[P < 0.01] = 0
P = np.stack([G(p, 0.8) for p in P])
P /= np.maximum(P.sum(0), 1e-9)
np.save(os.path.join(wk, "pesi.npy"), P.astype(np.float32))
np.save(os.path.join(wk, "fondo_inchiostro.npy"), fondo_inchiostro(C))
print(
    "pesi: %.0f s; viste efficaci (mediana) %.1f"
    % (time.time() - T0, np.median(1 / np.maximum((P**2).sum(0), 1e-9))),
    flush=True,
)
if len(sys.argv) > 3:
    sys.exit()
U = Fusione(wk)
ppm = 10
w, h = round((AREA[2] - AREA[0]) * ppm), round((AREA[3] - AREA[1]) * ppm)
col, ink, ris = (
    np.zeros((h, w, 3), np.uint8),
    np.zeros((h, w), np.uint8),
    np.zeros((-(-h // 20), -(-w // 20)), np.float32),
)
L = 100
for y in np.arange(AREA[1], AREA[3], L):
    for x in np.arange(AREA[0], AREA[2], L):
        a = (x, y, min(x + L, AREA[2]), min(y + L, AREA[3]))
        o, r, us = U.zona(a, ppm)
        j, i = round((y - AREA[1]) * ppm), round((x - AREA[0]) * ppm)
        k, l = o.shape[:2]
        col[j : j + k, i : i + l] = U.colore(o)
        ink[j : j + k, i : i + l] = U.inchiostro(o, a)
        q = r[::20, ::20]
        ris[j // 20 : j // 20 + q.shape[0], i // 20 : i // 20 + q.shape[1]] = q
    print("riga y %d: %.0f s" % (y, time.time() - T0), flush=True)
os.makedirs(out, exist_ok=True)
f = lambda n: os.path.join(out, n)
cv2.imwrite(f("mosaico_colore_10ppmm.png"), col)
cv2.imwrite(f("mosaico_inchiostro_10ppmm.png"), ink)
np.save(os.path.join(wk, "risoluzione_dominante.npy"), ris)
for a, b in ((col, "anteprima_colore.jpg"), (ink, "anteprima_inchiostro.jpg")):
    cv2.imwrite(f(b), cv2.resize(a, (3000, round(h * 3000 / w)), interpolation=cv2.INTER_AREA), [1, 90])
json.dump(
    dict(
        origine_mm=[AREA[0], AREA[1]],
        px_per_mm=ppm,
        dimensioni_px=[w, h],
        area_mm=list(AREA),
        formula="X = %g + (colonna + 0,5) / 10; Y = %g + (riga + 0,5) / 10  (centro del pixel; y verso il basso; origine del sistema nell'angolo esterno in alto a sinistra della cornice)"
        % (AREA[0], AREA[1]),
        colore_carta_bgr=[float(v) for v in U.carta * 1.12],
        inchiostro="255 = carta, 0 = 40% della luce della carta; fuori dalle zone con disegno (sheet.drawing_zones_mm) il fondo locale e' tolto",
    ),
    open(f("mosaico.json"), "w"),
    indent=1,
    ensure_ascii=False,
)
print("fatto %.0f s" % (time.time() - T0))
