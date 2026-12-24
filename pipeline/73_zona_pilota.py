"""Builds a zone, reads its tones, renders it, measures it and writes the three-panel sheet.
Also imported as a module by 77_zona.py.

Usage: 73_zona_pilota.py pilota_a|pilota_b SHEET.jpg
Writes: work/pilota/ZONE.json (shapes), ZONE_misure.json, SHEET
"""

import sys, os, json, importlib.util, time

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def carica(n, f):
    s = importlib.util.spec_from_file_location(n, f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


E = carica("elementi", R + "/pipeline/70_elementi.py")
from comune import SCARTO
import numpy as np, cv2

cv2.setNumThreads(4)
from PIL import Image, ImageDraw, ImageFont


# hatched pastel: the paper shows between the strokes and the median comes out grey. The pigment is read
# instead: median of the pixels beyond the given percentile, counted along the hue (Lab a, b) that separates
# the class from the paper
PASTELLI = dict(
    vetro=85,
    cartiglio_azzurro=85,
    rosetta_rosa=75,
    fascia_verde=75,
    parete_rosa=75,
    linea_rossa=60,
    sezione=60,
)
# strokes 0.5-0.8 mm wide, with no interior 0.3 mm from the edge: the darker half of the pixels at the centre
# is read
TRATTI = ("girale_ocra", "matita_scura")


MEDIANE = {}


def toni(zone):
    """tone of every class: median of the mosaic pixels at 16 px/mm inside the shapes, 0.3 mm away from the
    edge; for the shapes with grad two tones read along the axis
    """
    acc = {k: [] for k in E.CLASSI}
    for z, F in zone:
        r = z.riq
        pm = 16
        et = E.etichette(F, r, pm)
        w, h = et.shape[::-1]
        x0, y0 = [int(round((r[i] - z.ori[i]) * z.ppm)) for i in (0, 1)]
        im = z.img[y0 : y0 + round((r[3] - r[1]) * z.ppm), x0 : x0 + round((r[2] - r[0]) * z.ppm)]
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        bordo = np.zeros((h, w), np.uint8)
        d = et[:, 1:] != et[:, :-1]
        bordo[:, 1:] |= d
        bordo[:, :-1] |= d
        d = et[1:] != et[:-1]
        bordo[1:] |= d
        bordo[:-1] |= d
        dentro = cv2.distanceTransform(1 - bordo, cv2.DIST_L2, 5)
        for i, q in enumerate(F):
            if not q["classe"]:
                continue
            m = et == i
            n = m & (dentro > 5)
            n = n if n.sum() > 20 else m & (dentro > 2)
            if n.sum() < 5:
                continue
            p = im[n].astype(np.float32)
            acc[q["classe"]].append(p)
            q["tono_letto"] = [round(float(v), 1) for v in np.median(p, 0)]
            if q["grad"]:
                if q["grad"] == "auto":  # axis along which the tone changes most
                    U = np.nonzero(n)
                    g = p.mean(1)
                    q["grad"] = (
                        "x" if abs(np.corrcoef(U[1], g)[0, 1]) > abs(np.corrcoef(U[0], g)[0, 1]) else "y"
                    )
                ax = 1 if q["grad"] == "x" else 0
                u = np.nonzero(n)[ax] / pm + (r[0] if ax else r[1])
                a, b = np.percentile(u, (4, 96))
                s = (b - a) / 6
                q["toni"] = dict(
                    asse=q["grad"],
                    a=(float(a), [float(v) for v in np.median(p[u < a + s], 0)]),
                    b=(float(b), [float(v) for v in np.median(p[u > b - s], 0)]),
                )
    c = np.median(np.concatenate(acc["carta"]), 0)
    o = {}
    for k, v in acc.items():
        if v:
            q = np.concatenate(v)
            MEDIANE[k] = np.median(q, 0).tolist()
            if k in PASTELLI:
                la = lambda u: cv2.cvtColor(
                    (np.atleast_2d(u)[None] / 255).astype(np.float32), cv2.COLOR_BGR2LAB
                )[0][:, 1:]
                d = la(q) - la(c)
                m = np.median(d, 0) if k != "vetro" else np.array([-0.3, -1.0])
                d = d @ m
                q = q[d >= np.percentile(d, PASTELLI[k])]
            if k in TRATTI:
                d = q.sum(1)
                q = q[d <= np.median(d)]
            o[k] = np.median(q, 0).tolist()
    for z, F in zone:
        for q in F:
            # the half shadow of the column starts from the paper
            if q.get("toni") and q["tipo"] == "ombra della colonna":
                q["toni"]["a"] = (q["toni"]["a"][0], o["carta"])
    return o


def misura(z, F):
    """ink explained by the edges, and edges with ink underneath; recall on the stroke map and on the sepia
    channel, 10 px/mm
    """
    r = z.riq
    tr = cv2.imread(R + "/work/tratti.png", 0)
    x0, y0 = int(round((r[0] + SCARTO[0]) * 10)), int(round((r[1] + SCARTO[1]) * 10))
    w, h = round((r[2] - r[0]) * 10), round((r[3] - r[1]) * 10)
    tr = tr[y0 : y0 + h, x0 : x0 + w] > 0
    a, b = [int(round((r[i] - z.ori[i]) * z.ppm)) for i in (0, 1)]
    k = z.ppm
    S = z.S - cv2.GaussianBlur(z.S, (0, 0), 1.5 * k)
    S = cv2.GaussianBlur(S, (0, 0), 0.06 * k)[b : b + round(h * k / 10), a : a + round(w * k / 10)]
    se = cv2.resize(S, (w, h), interpolation=cv2.INTER_AREA) > 0.03
    n, lab, st, _ = cv2.connectedComponentsWithStats(se.astype(np.uint8), connectivity=8)
    se = np.isin(lab, np.nonzero(st[:, 4] > 25)[0][1:]) if n > 1 else se
    et = E.etichette(F, r, 10)
    B = np.zeros((h, w), bool)
    d = et[:, 1:] != et[:, :-1]
    B[:, 1:] |= d
    d = et[1:] != et[:-1]
    B[1:] |= d
    P = np.zeros((h, w), np.uint8)
    for q in F:
        if q["penna"]:
            cv2.polylines(
                P, [np.round((E.appiana(q["c"]) - np.array(r[:2])) * 10 - 0.5).astype(np.int32)], True, 1, 1
            )
    # a pen stroke covered by a shape of a higher level is not visible: it stays only if it lies on a visible
    # edge or on an unfilled area
    V = B | (P.astype(bool) & (cv2.dilate(B.astype(np.uint8), np.ones((3, 3))) > 0))
    dt = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) / 10
    dv = dt(V)
    lum = cv2.cvtColor(z.img, cv2.COLOR_BGR2GRAY)[b : b + round(h * k / 10), a : a + round(w * k / 10)]
    lum = cv2.resize(lum, (w, h), interpolation=cv2.INTER_AREA)
    # the red and pink pastel enters the sepia channel but it is a fill, not a line
    rosso = np.zeros((h, w), np.uint8)
    for q in F:
        if q["classe"] in ("linea_rossa", "rosetta_rosa"):
            cv2.fillPoly(
                rosso, [np.round((E.appiana(q["c"]) - np.array(r[:2])) * 10 - 0.5).astype(np.int32)], 1
            )
    rosso = (
        cv2.distanceTransform(cv2.copyMakeBorder(rosso, 0, 0, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[
            :, 1:-1
        ]
        > 2
    )
    se &= ~rosso
    tr &= ~rosso
    ink = tr | se
    di = dt(ink)
    g = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), 2.5)
    gr = np.hypot(cv2.Sobel(g, 5, 1, 0), cv2.Sobel(g, 5, 0, 1))
    dg = dt(gr > 14)
    q = lambda D, m, t: round(float((D[m] <= t).mean()) * 100, 1)
    Bv = V.copy()
    Bv[:3] = Bv[-3:] = False
    Bv[:, :3] = Bv[:, -3:] = False
    o = dict(
        tratti={t: q(dv, tr, t) for t in (0.3, 0.5)},
        seppia={t: q(dv, se, t) for t in (0.3, 0.5)},
        bordi_con_inchiostro={t: q(di, Bv, t) for t in (0.3, 0.5)},
        bordi_con_inchiostro_o_salto_di_tono={t: q(np.minimum(di, dg), Bv, t) for t in (0.3, 0.5)},
    )
    return o, V, ink, dv


def foglio(z, F, tav, us, titolo, L=1800):
    r = z.riq
    g = 14
    vert = (r[2] - r[0]) > 1.25 * (r[3] - r[1])
    ppm = 16
    x0, y0 = [int(round((r[i] - z.ori[i]) * z.ppm)) for i in (0, 1)]
    mo = z.img[y0 : y0 + round((r[3] - r[1]) * z.ppm), x0 : x0 + round((r[2] - r[0]) * z.ppm)]
    ve = E.raster(F, r, ppm, tav, sfondo=tuple(int(v) for v in tav["carta"]))
    so = E.raster([q for q in F], r, ppm, None, pieni=False, sfondo=mo // 2 + 127, solo=((40, 40, 210), 0.14))
    P = [mo, ve, so]
    N = ["Mosaico delle foto", "Vettoriale per elementi", "Contorni sul mosaico"]
    c = [(L - 4 * g) // 3] * 3
    f = c[0] / mo.shape[1]
    W, H = c[0], round(mo.shape[0] * f)
    o = np.full((H + 2 * g + 30, L, 3), 255, np.uint8)
    for i, p in enumerate(P):
        o[g + 30 : g + 30 + H, g + i * (W + g) : g + i * (W + g) + W] = cv2.resize(
            p, (W, H), interpolation=cv2.INTER_AREA
        )
    im = Image.fromarray(o[..., ::-1])
    d = ImageDraw.Draw(im)
    ft = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    for i, n in enumerate(N):
        d.text((g + i * (W + g), 12), n, (30, 30, 30), font=ft)
    im.save(us, quality=90)
    return mo, ve, so


def tutte(nomi=("pilota_a", "pilota_b")):
    o = []
    for n in nomi:
        z = carica(n, R + "/vector/zones/%s.py" % n).costruisci(E)
        o.append((z, z.tutte()))
    return o


if __name__ == "__main__":
    n = sys.argv[1]
    nn = [q for q in ("pilota_a", "pilota_b") if os.path.exists(R + "/vector/zones/%s.py" % q)]
    Z = tutte(nn)
    tav = toni(Z)
    z, F = next(q for q in Z if q[0].nome == n)
    for q in z.binari:
        if q["fonte"] != "modello":
            print(
                "%-38s %s %8.2f occhio %7.2f mis %8.2f mod %s f %.3f %s"
                % (
                    q["nome"],
                    q["asse"],
                    q["valore"],
                    q["a_occhio"],
                    q["misurato"],
                    q["modello"],
                    q["forza"],
                    q["fonte"],
                )
            )
    m, V, ink, dv = misura(z, F)
    print(json.dumps(m))
    json.dump(m, open(R + "/work/pilota/%s_misure.json" % n, "w"), indent=1)
    mo, ve, so = foglio(z, F, tav, sys.argv[2], n)
    W = R + "/work/pilota/"
    cv2.imwrite(W + n + "_ve.png", ve)
    cv2.imwrite(W + n + "_so.png", so)
    cv2.imwrite(W + n + "_mo.png", mo)
    print({k: E.esa(v) for k, v in tav.items()})
    print(len(F), "forme")
    np.savez_compressed(W + n + "_mis.npz", V=V, ink=ink, dv=dv)
