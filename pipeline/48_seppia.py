"""Sepia channel at 20 px/mm.

Usage: 48_seppia.py stima | figura | mappa
Colour as a logarithm relative to the paper. The direction mu of the printed ink comes from long sepia
lines of the building, the covariance C of the grain from five graphite tones. Weight that maximises the
print and cancels the graphite: w = C^-1 mu, normalised with w.mu = 1 (linear discriminant). The first pass
used w = (0, 1, -1) on B, G, R.
stima: work/seppia.json. mappa: work/sep20.npy (int16, units of noise x 100, channel N = sepia) and
work/scu20.npy (dark), on the finished tiles of work/col20.npy. figura: checks/07a_seppia.jpg
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *

O = np.array(ORIGINE)
P20 = 20
GRANE = dict(
    torre=progetto("drawing.graphite_samples_mm.stage_tower"),
    fondo=progetto("drawing.graphite_samples_mm.back_wall"),
    palco=progetto("drawing.graphite_samples_mm.box"),
    sala=progetto("drawing.graphite_samples_mm.room"),
    sotto=progetto("drawing.graphite_samples_mm.understage"),
)


def logc(col):
    return -np.log(np.maximum(col.astype(np.float32), 3) / CARTA)


def stima():
    L = logc(cv2.imread("work/disegno_colore.png"))
    hv = json.load(open("work/prima_3a/linee_hv.json"))
    es = {}

    def tinta(sel):
        V = []
        for s in sel:
            p, q = [((np.array([s["x" + k], s["y" + k]]) - O) * 10 - 0.5) for k in "12"]
            Z = []
            for c in range(3):
                t, e, z = striscia(L[..., c], p, q, semi=10)
                Z.append(np.median(z, 0))
            Z = np.array(Z)
            i = np.where(np.abs(e) <= 2)[0]
            k = i[Z[:, i].sum(0).argmax()]
            V.append(Z[:, k] - np.minimum(np.median(Z[:, e < -4], 1), np.median(Z[:, e > 4], 1)))
        return np.median(V, 0)

    lung = lambda s: s["x2"] - s["x1"] + s["y2"] - s["y1"]
    mu = tinta([s for s in hv if s["zona"] == "edificio" and s["colore"] == "seppia" and lung(s) > 40])
    tab = tinta([s for s in hv if s["zona"] == "tabella" and lung(s) > 40])
    C = []
    d = lambda w, C: float(w @ mu / np.sqrt(w @ C @ w))
    es["separazione"] = {}
    for n, z in GRANE.items():
        a = [int(round((v - O[i % 2]) * 10)) for i, v in enumerate(z)]
        b = L[a[1] : a[3], a[0] : a[2]]
        h = (b - cv2.GaussianBlur(b, (0, 0), 6)).reshape(-1, 3)
        C.append(np.cov(h.T))
    Cm = np.mean(C, 0)
    w = np.linalg.solve(Cm, mu)
    w /= w @ mu
    for n, c in list(zip(GRANE, C)) + [("media", Cm)]:
        es["separazione"][n] = dict(
            scuro=d(np.array([0, 0, 1.0]), c), verde_meno_rosso=d(np.array([0, 1.0, -1]), c), seppia=d(w, c)
        )
    es.update(
        inchiostro_bgr=mu.tolist(),
        inchiostro_tabella_bgr=tab.tolist(),
        pesi_bgr=w.tolist(),
        nota="separazione = contrasto di una linea stampata diviso la deviazione della grana, per pixel a 10 px/mm",
    )
    json.dump(es, open("work/seppia.json", "w"), indent=1)
    print(json.dumps(es, indent=1))


def norma(X, sig, minimo):
    X = X - cv2.GaussianBlur(X, (0, 0), sig)
    return np.clip(X / _r(X, minimo), -150, 150)


def _r(X, minimo):
    """the noise of ricalco (1.5 mm kernels) is read at half scale"""
    from ricalco import _rumore

    m = cv2.resize(X, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return cv2.resize(_rumore(m, minimo), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_LINEAR)


def due(col):
    """N sepia, D dark, in units of local noise, from a crop at 20 px/mm"""
    w = np.array(json.load(open("work/seppia.json"))["pesi_bgr"], np.float32)
    L = logc(col)
    N = L @ w * 0.15
    return norma(cv2.GaussianBlur(N, (0, 0), 0.8), 40, 0.004), norma(L[..., 2], 40, 0.006)


def taglio(z, bordo=0):
    a = [int(round((v - O[i % 2]) * P20)) for i, v in enumerate(z)]
    return max(0, a[0] - bordo), max(0, a[1] - bordo), a[2] + bordo, a[3] + bordo


def mappa():
    R = np.load("work/col20.npy", mmap_mode="r")
    h, w = R.shape[:2]
    G = [
        np.lib.format.open_memmap(
            "work/" + n, mode="r+" if os.path.exists("work/" + n) else "w+", dtype=np.int16, shape=(h, w)
        )
        for n in ("sep20.npy", "scu20.npy")
    ]
    f = "work/sep20_fatte.json"
    gia = [tuple(z) for z in json.load(open(f))] if os.path.exists(f) else []
    pronte = [tuple(z) for z in json.load(open("work/col20_fatte.json"))]
    for i, j in pronte:
        vic = [(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        k = sum(v in pronte for v in vic)
        if [i, j, k] in [list(z) for z in gia]:
            continue
        a, b, c, d = i * 1600, j * 1400, min(w, (i + 1) * 1600), min(h, (j + 1) * 1400)
        a0, b0, c0, d0 = max(0, a - 160), max(0, b - 160), min(w, c + 160), min(h, d + 160)
        col = np.array(R[b0:d0, a0:c0])
        vuoto = col.sum(2) == 0
        if vuoto.any():
            col[vuoto] = np.median(col[~vuoto], 0)
        for g, m in zip(G, due(col)):
            g[b:d, a:c] = np.round(m[b - b0 : b - b0 + d - b, a - a0 : a - a0 + c - a] * 100).astype(np.int16)
        gia = [z for z in gia if z[:2] != (i, j)] + [(i, j, k)]
        json.dump(gia, open(f, "w"))


def figura():
    from PIL import Image, ImageDraw, ImageFont

    R = np.load("work/col20.npy", mmap_mode="r")
    T = cv2.imread("work/tratti.png", 0)
    righe = []
    for nome, z in progetto("checks.sepia_figure"):
        a = taglio(z, 60)
        col = np.array(R[a[1] : a[3], a[0] : a[2]])
        N, D = due(col)
        s = np.s_[60:-60, 60:-60]
        g = lambda M: cv2.cvtColor(
            np.clip(255 - np.clip(cv2.GaussianBlur(M[s], (0, 0), 1), 0, 14) * 17, 0, 255).astype(np.uint8),
            cv2.COLOR_GRAY2BGR,
        )
        t = T[
            int((z[1] + SCARTO[1]) * 10) : int((z[3] + SCARTO[1]) * 10),
            int((z[0] + SCARTO[0]) * 10) : int((z[2] + SCARTO[0]) * 10),
        ]
        v = np.full(t.shape + (3,), 255, np.uint8)
        v[t == 1] = (60, 70, 160)
        v[t == 2] = (90, 90, 90)
        v = cv2.resize(v, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        r = np.hstack(
            [col[s], np.full((400, 12, 3), 255, np.uint8), v, np.full((400, 12, 3), 255, np.uint8), g(N)]
        )
        righe += [(nome, r)]
    W = righe[0][1].shape[1]
    o = []
    for nome, r in righe:
        t = Image.fromarray(np.full((34, W, 3), 255, np.uint8))
        d = ImageDraw.Draw(t)
        f = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 19)
        for x, s in zip((4, 616, 1228), (nome, "Mappa dei tratti della 3A", "Canale seppia nuovo, 20 px/mm")):
            d.text((x, 4), s, fill=(30, 30, 30), font=f)
        o += [np.array(t), r]
    cv2.imwrite("checks/07a_seppia.jpg", np.vstack(o), [1, 90])


if __name__ == "__main__":
    dict(stima=stima, figura=figura, mappa=mappa)[sys.argv[1]]()
