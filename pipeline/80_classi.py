"""Map of the colour classes of the building, one index per pixel (10 px/mm, axes of the drawing).

Usage: 80_classi.py
Reads work/disegno_colore.png; writes work/classi.png (indices), work/classi.json (palette, origin), checks/11a_classi.jpg.

Colour and texture are measured WITHOUT the printed lines: the sepia line (local red higher than its surroundings) is removed from the mean.
Then each pixel goes to the nearest class (one Gaussian per class, on a, b, L and grain, samples in CAMPIONI).
The waves of the paper change only L, and slightly: in the distance L counts with a minimum deviation of 2.5, a and b do not.

"""

import sys, os, json, time

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "6")
import numpy as np, cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from comune import progetto, ORIGINE

cv2.setNumThreads(6)
from tavola import R

t0 = time.time()
OX, OY, P = *ORIGINE, 10
ZONE = {"edificio": progetto("classes.areas_mm.building"), "chiave": progetto("classes.areas_mm.key")}
NOMI = [
    "fuori",
    "carta",
    "sezione",
    "grafite_chiara",
    "grafite_media",
    "grafite_scura",
    "legno",
    "vetro",
    "parete_rosa",
    "fascia_verde",
    "cartiglio_azzurro",
    "poltrona_arancio",
    "terreno",
    "linea_seppia",
]
COL = {
    "fuori": "ffffff",
    "carta": "f3ecdc",
    "sezione": "ef7d92",
    "grafite_chiara": "c9ccd0",
    "grafite_media": "8f959c",
    "grafite_scura": "4e545c",
    "legno": "d9a441",
    "vetro": "6fb7ea",
    "parete_rosa": "c04fb0",
    "fascia_verde": "7fc99a",
    "cartiglio_azzurro": "1f7fb8",
    "poltrona_arancio": "f0641e",
    "terreno": "b98a72",
    "linea_seppia": "6b1f14",
}
# centre x, y and sides in mm, chosen by eye
CAMPIONI = {c["class"]: list(c["boxes"]) for c in progetto("classes.samples_mm")}


def campi(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    # reddish
    lg = np.log(np.maximum(img.astype(np.float32), 3))
    S = lg[..., 2] - lg[..., 1]
    S = cv2.GaussianBlur(S, (0, 0), 1.2)
    s = S - cv2.medianBlur(S, 5) * 0
    fondo = (
        cv2.resize(
            cv2.medianBlur(
                (
                    np.clip(cv2.resize(S, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) + 0.1, 0, 0.5)
                    * 500
                ).astype(np.uint8),
                15,
            ),
            (S.shape[1], S.shape[0]),
        ).astype(np.float32)
        / 500
        - 0.1
    )
    Lm = cv2.GaussianBlur(lab[..., 0], (0, 0), 8)
    linea = ((s - fondo) > 0.030) & (lab[..., 0] < Lm + 1)
    linea = cv2.morphologyEx(linea.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, e, st, _ = cv2.connectedComponentsWithStats(linea, connectivity=8)  # only things at least 2 mm long
    ok = np.maximum(st[:, 2], st[:, 3]) >= 20
    ok[0] = False
    linea = ok[e]
    w = 1 - cv2.dilate(linea.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)

    def media(c, sg):
        return cv2.GaussianBlur(c * w, (0, 0), sg) / np.maximum(cv2.GaussianBlur(w, (0, 0), sg), 1e-3)

    L, a, b = [media(lab[..., i], 4) for i in range(3)]
    d = lab[..., 0] - media(lab[..., 0], 8)
    gr = np.sqrt(np.maximum(media(d * d, 6), 0.02))
    return np.stack([L, a, b, np.log(gr)], -1), linea


# classes that exist only where the object exists: colour alone confuses them with thin graphite (glass) or
# with their own margins (green)
DOVE = {c["class"]: list(c["boxes"]) for c in progetto("classes.only_in_mm")}


def ritaglio(im, z):
    x0, y0, x1, y1 = z
    return im[round((y0 - OY) * P) : round((y1 - OY) * P), round((x0 - OX) * P) : round((x1 - OX) * P)]


im = cv2.imread(R + "/work/disegno_colore.png")
C = {}
F, linea = campi(ritaglio(im, ZONE["edificio"]))
z = ZONE["edificio"]
modelli = []
for k, rr in CAMPIONI.items():
    X = np.concatenate(
        [
            F[
                round((y - h / 2 - z[1]) * P) : round((y + h / 2 - z[1]) * P) or 1,
                round((x - w / 2 - z[0]) * P) : round((x + w / 2 - z[0]) * P),
            ][::2, ::2].reshape(-1, 4)
            for x, y, w, h in rr
        ]
    )
    m = np.median(X, 0)
    X = X[(np.abs(X - m) / (1.48 * np.median(np.abs(X - m), 0) + 0.05) < 4).all(1)]
    S = np.cov(X.T) + np.diag([2.5**2, 0.35**2, 0.5**2, 0.25**2])
    m = X.mean(0)
    modelli.append((NOMI.index(k.split("|")[0]), m, np.linalg.inv(S), np.linalg.slogdet(S)[1]))
    print("%-18s" % k, np.round(m, 2), len(X))


def classifica(F, linea, z, dove=True):
    H, W = F.shape[:2]
    D = np.full((len(NOMI), H, W), 1e6, np.float32)
    for i, m, Q, ld in modelli:
        d = np.empty((H, W), np.float32)
        for r in range(0, H, 500):
            A = F[r : r + 500] - m.astype(np.float32)
            d[r : r + 500] = np.einsum("...i,ij,...j", A, Q.astype(np.float32), A) + ld
        D[i] = np.minimum(D[i], d)
    if dove:
        for n, rr in DOVE.items():
            m = np.ones((H, W), bool)
            for x0, y0, x1, y1 in rr:
                m[
                    round((y0 - z[1]) * P) : round((y1 - z[1]) * P),
                    round((x0 - z[0]) * P) : round((x1 - z[0]) * P),
                ] = False
            D[NOMI.index(n)][m] = 1e6
    D = np.minimum(D, 60)
    for i in range(1, len(NOMI)):
        D[i] = cv2.GaussianBlur(D[i], (0, 0), 4)  # vote of the neighbours
    c = (np.argmin(D[1:-1], 0) + 1).astype(np.uint8)
    return c, D


esito = np.zeros(im.shape[:2], np.uint8)


def scrivi(z, c):
    esito[
        round((z[1] - OY) * P) : round((z[1] - OY) * P) + c.shape[0],
        round((z[0] - OX) * P) : round((z[0] - OX) * P) + c.shape[1],
    ] = c


def pulisci(c, minimo):
    """spots smaller than minimo mm2 take the class around them"""
    for k in range(1, len(NOMI) - 1):
        n, e, st, _ = cv2.connectedComponentsWithStats((c == k).astype(np.uint8), connectivity=4)
        for j in np.flatnonzero(st[:, 4] < minimo * P * P):
            if j == 0:
                continue
            x, y, w, h = st[j, :4]
            s = np.s_[max(0, y - 3) : y + h + 3, max(0, x - 3) : x + w + 3]
            m = (e[s] == j).astype(np.uint8)
            an = (cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0) & (m == 0)
            v = c[s][an]
            if len(v):
                c[s][m > 0] = np.bincount(v).argmax()
    return c


c, D = classifica(F, linea, z)
terra = NOMI.index("terreno")
sez = NOMI.index("sezione")
yy, xx = np.mgrid[0 : c.shape[0], 0 : c.shape[1]].astype(np.float32) / P
xx += z[0]
yy += z[1]
# ground and cut walls have almost the same pink: the ground is only under the floor
sotto = yy > np.interp(xx, progetto("classes.ground_line_x_mm"), progetto("classes.ground_line_y_mm"))
c[(c == terra) & ~sotto] = sez
c[sotto] = np.where(
    np.isin(c[sotto], (sez, terra, NOMI.index("parete_rosa"), NOMI.index("legno"))),
    terra,
    NOMI.index("carta"),
)
c = pulisci(c, 0.6)
c[linea] = len(NOMI) - 1
scrivi(z, c)
Fk, lk = campi(ritaglio(im, ZONE["chiave"]))
ck, _ = classifica(Fk, lk, ZONE["chiave"], False)
ck = pulisci(ck, 0.6)
ck[lk] = len(NOMI) - 1
scrivi(ZONE["chiave"], ck)
cv2.imwrite(R + "/work/classi.png", esito, [cv2.IMWRITE_PNG_COMPRESSION, 4])
q = {n: round(float((c == i).sum()) / P / P, 1) for i, n in enumerate(NOMI)}
# separation: on the samples themselves, share of pixels (lines excluded) with the right class
giusti = {}
for k, rr in CAMPIONI.items():
    v = np.concatenate(
        [
            c[
                round((y - h / 2 - z[1]) * P) : round((y + h / 2 - z[1]) * P),
                round((x - w / 2 - z[0]) * P) : round((x + w / 2 - z[0]) * P),
            ].ravel()
            for x, y, w, h in rr
        ]
    )
    v = v[v != len(NOMI) - 1]
    n = np.bincount(v, minlength=len(NOMI)) / len(v)
    giusti[k] = {NOMI[i]: round(float(n[i]), 3) for i in np.argsort(-n)[:3] if n[i] > 0.01}
json.dump(
    {
        "classi": NOMI,
        "colori": COL,
        "origine_mm": [OX, OY],
        "px_per_mm": P,
        "zone_mm": ZONE,
        "area_mm2_edificio": q,
        "campioni": giusti,
    },
    open(R + "/work/classi.json", "w"),
    indent=1,
)
for k, v in giusti.items():
    print("%-18s" % k, v)
pal = np.array([[int(COL[n][j : j + 2], 16) for j in (4, 2, 0)] for n in NOMI], np.uint8)


def rid(a, w):
    return cv2.resize(a, (w, round(a.shape[0] * w / a.shape[1])), interpolation=cv2.INTER_AREA)


A, B = rid(ritaglio(im, z), 1800), rid(pal[c], 1800)
le = np.full((46, 1800, 3), 255, np.uint8)
x = 10
for i, n in enumerate(NOMI[1:], 1):
    cv2.rectangle(le, (x, 14), (x + 18, 32), pal[i].tolist(), -1)
    cv2.putText(
        le, n.replace("_", " "), (x + 23, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA
    )
    x += 32 + 8 * len(n)
cv2.imwrite(R + "/checks/11a_classi.jpg", np.vstack([A, le, B]), [cv2.IMWRITE_JPEG_QUALITY, 86])
print("%.0f s" % (time.time() - t0))
