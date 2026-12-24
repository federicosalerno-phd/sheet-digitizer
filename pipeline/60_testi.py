"""Lettering of the sheet. Library (font -> outlines in mm, pixel rendering, crops of the mosaic in the axes of
the drawing) and generator of out/testi.svg.

Usage: 60_testi.py [MODEL] [OUTPUT]    defaults: vector/model/testi.json -> out/testi.svg
A line of the model is a list of words; each word has x (mm, pen at the start) and, with "penne", the place
of each letter from x in mm; the line has base, corpo (em, mm), scala_x, spaziatura (mm between the
characters, before the scale).
"""

import sys, os, json, functools

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "3")
import numpy as np, cv2
from fontTools.ttLib import TTFont, TTCollection
from fontTools.pens.recordingPen import DecomposingRecordingPen
from html import escape

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from comune import progetto

cv2.setNumThreads(3)
RAD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTI = "C:/Windows/Fonts/"
A = np.array(json.load(open(os.path.join(RAD, "vector/assi.json")))["matrice_mosaico_mm_a_disegno_mm"])
AI = np.linalg.inv(A)


AST = progetto("lettering.asterisk_mm")  # six-armed asterisk: horizontal length, diagonals, thickness (mm)


def asterisco(x, y, m=AST):
    """three strokes at 0, 60 and 120 degrees with centre (x, y)"""
    o = []
    for g, l in ((0, m[0]), (60, m[1]), (120, m[1])):
        u = np.array([np.cos(np.radians(g)), -np.sin(np.radians(g))])
        n = np.array([-u[1], u[0]]) * m[2] / 2
        o.append(np.array([x, y]) + np.array([u * l / 2 + n, -u * l / 2 + n, -u * l / 2 - n, u * l / 2 - n]))
    return o


class Font:
    """quadratic or cubic outlines of a TrueType font, unit = em"""

    def __init__(s, f):
        p = FONTI + f
        s.t = TTCollection(p).fonts[0] if p.lower().endswith("ttc") else TTFont(p)
        s.gs = s.t.getGlyphSet()
        s.cm = s.t.getBestCmap()
        s.em = s.t["head"].unitsPerEm
        s.c = {}
        s.nome = s.t["name"].getDebugName(4)
        s.fam = s.t["name"].getDebugName(1)
        s.fs = s.t["OS/2"].fsType

    def glifo(s, ch):
        """(advance, commands [(op, points)]) in em, y upwards"""
        if ch not in s.c:
            g = s.gs[s.cm[ord(ch)]]
            p = DecomposingRecordingPen(s.gs)
            g.draw(p)
            o = []
            for op, a in p.value:
                if op == "qCurveTo":  # the implied points become explicit
                    a = list(a)
                    if a[-1] is None:
                        a = a[:-1]
                        m = ((a[-1][0] + a[0][0]) / 2, (a[-1][1] + a[0][1]) / 2)
                        o.append(("moveTo", (m,)))
                        a = a + [m]
                    for i in range(len(a) - 1):
                        e = (
                            a[i + 1]
                            if i == len(a) - 2
                            else ((a[i][0] + a[i + 1][0]) / 2, (a[i][1] + a[i + 1][1]) / 2)
                        )
                        o.append(("qCurveTo", (a[i], e)))
                else:
                    o.append((op, a))
            s.c[ch] = (g.width / s.em, [(op, [(x / s.em, y / s.em) for x, y in a]) for op, a in o])
        return s.c[ch]

    def poligoni(s, ch):
        k = ("p", ch)
        if k not in s.c:
            P, q = [], []
            for op, a in s.glifo(ch)[1]:
                if op == "moveTo":
                    q = [a[0]]
                elif op == "lineTo":
                    q.append(a[0])
                elif op in ("closePath", "endPath"):
                    P.append(np.array(q))
                    q = []
                else:
                    b = np.array([q[-1]] + list(a))
                    t = np.linspace(0, 1, 9)[1:, None]
                    c = (
                        (1 - t) ** 2 * b[0] + 2 * t * (1 - t) * b[1] + t**2 * b[2]
                        if len(b) == 3
                        else (1 - t) ** 3 * b[0]
                        + 3 * t * (1 - t) ** 2 * b[1]
                        + 3 * t**2 * (1 - t) * b[2]
                        + t**3 * b[3]
                    )
                    q += [tuple(z) for z in c]
            s.c[k] = P
        return s.c[k]

    def penne(s, testo, corpo, sx=1.0, sp=0.0):
        """x of the pen for each character (mm) and total width without the last spacing"""
        x, o = 0.0, []
        for ch in testo:
            o.append(x)
            x += (s.glifo(ch)[0] * corpo + sp) * sx
        return o, x - sp * sx


@functools.lru_cache(None)
def font(f):
    return Font(f)


def contorni(F, testo, x, base, corpo, sx=1.0, sp=0.0, penne=None):
    """list, per character, of polygons in mm of the drawing; penne: place of each letter relative to x, when
    it is not the one of the font
    """
    return [
        [np.column_stack([x + p + q[:, 0] * corpo * sx, base - q[:, 1] * corpo]) for q in F.poligoni(ch)]
        for p, ch in zip(penne or F.penne(testo, corpo, sx, sp)[0], testo)
        if ch != " "
    ]


def resa(polis, zona, ppm, sfoca=0.0):
    """polygons (per character) -> coverage 0..1 over the area (x0, y0, x1, y1) mm"""
    w, h = round((zona[2] - zona[0]) * ppm), round((zona[3] - zona[1]) * ppm)
    im = np.zeros((h, w), np.uint8)
    for P in polis:
        if P:
            cv2.fillPoly(
                im,
                [np.round(((q - np.array(zona[:2])) * ppm - 0.5) * 16).astype(np.int32) for q in P],
                255,
                cv2.LINE_AA,
                4,
            )
    im = im.astype(np.float32) / 255
    return cv2.GaussianBlur(im, (0, 0), sfoca * ppm) if sfoca else im


class Zona:
    """OUTPUT of 33_zona.py brought into the axes of the drawing"""

    def __init__(s, base):
        j = json.load(open(base + ".json"))
        s.im = cv2.imread(base + "_colore.png")
        s.o = j["zona_mm"][:2]
        s.p = j["px_per_mm"]

    def taglia(s, zona, ppm=20):
        w, h = round((zona[2] - zona[0]) * ppm), round((zona[3] - zona[1]) * ppm)
        u = np.array([[1 / ppm, 0, zona[0] + 0.5 / ppm], [0, 1 / ppm, zona[1] + 0.5 / ppm], [0, 0, 1]])
        m = np.array([[s.p, 0, -s.o[0] * s.p - 0.5], [0, s.p, -s.o[1] * s.p - 0.5], [0, 0, 1]])
        M = (m @ AI @ u)[:2]
        return cv2.warpAffine(
            s.im, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )


def inchiostro(bgr, ppm=20, fondo=3.0):
    """density of the ink (log), local paper = 0"""
    l = -np.log(np.maximum(bgr.astype(np.float32) @ np.float32([0.3, 0.5, 0.2]), 5))
    k = max(1, int(ppm / 4))
    a = cv2.resize(l, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    q = ppm / k
    b = cv2.GaussianBlur(a, (0, 0), fondo * q)
    r = a - b
    w = np.where(r > 0.5 * r.std(), 0.02, 1).astype(np.float32)
    b = cv2.GaussianBlur(a * w, (0, 0), fondo * q) / cv2.GaussianBlur(w, (0, 0), fondo * q)
    return l - cv2.resize(b, (l.shape[1], l.shape[0]), interpolation=cv2.INTER_LINEAR)


def d_glifo(F, ch, x, base, corpo, sx):
    f = lambda p: "%.3f %.3f" % (x + p[0] * corpo * sx, base - p[1] * corpo)
    o = []
    for op, a in F.glifo(ch)[1]:
        o.append(
            {"moveTo": "M", "lineTo": "L", "qCurveTo": "Q", "curveTo": "C"}.get(op, "Z")
            + " ".join(f(p) for p in a)
        )
    return "".join(o)


def svg(modello, usc):
    M = json.load(open(modello, encoding="utf-8"))
    X0, Y0, X1, Y1 = M["foglio"]
    T, P, G = [], [], []
    for r in M["righe"]:
        F = font(M["caratteri"][r["carattere"]]["file"])
        fam = M["caratteri"][r["carattere"]]["famiglia"]
        col = r["colore"]
        k, sp = r.get("scala_x", 1.0), r.get("spaziatura", 0.0)
        peso = ' font-weight="bold"' if M["caratteri"][r["carattere"]].get("grassetto") else ""
        t, d = [], []
        for w in r["parole"]:
            sw = w.get("spaziatura", sp)
            pe = w.get("penne") or F.penne(w["testo"], r["corpo"], k, sw)[0]
            if w.get("penne"):
                t.append(
                    '<text transform="translate(%.3f %.3f) scale(%.4f 1)" letter-spacing="0" x="%s">%s</text>'
                    % (w["x"], r["base"], k, " ".join("%.3f" % (q / k) for q in pe), escape(w["testo"]))
                )
            else:
                t.append(
                    '<text%s transform="translate(%.3f %.3f) scale(%.4f 1)">%s</text>'
                    % (
                        "" if sw == sp else ' letter-spacing="%.4f"' % sw,
                        w["x"],
                        r["base"],
                        k,
                        escape(w["testo"]),
                    )
                )
            for p, ch in zip(pe, w["testo"]):
                if ch != " ":
                    d.append(d_glifo(F, ch, w["x"] + p, r["base"], r["corpo"], k))
        attr = 'data-certezza="%s"' % r.get("certezza", "certa")
        T.append(
            '<g id="t-%s" fill="%s" font-family="%s"%s font-size="%.4f" letter-spacing="%.4f" %s>%s</g>'
            % (r["id"], col, escape(fam), peso, r["corpo"], sp, attr, "".join(t))
        )
        P.append(
            '<path id="c-%s" fill="%s" %s aria-label="%s" d="%s"/>'
            % (r["id"], col, attr, escape(" ".join(w["testo"] for w in r["parole"]), True), "".join(d))
        )
    a = M.get("asterischi")
    if a:
        T.append(
            '<g id="t-asterischi" fill="%s" font-family="Courier New" font-size="3.6" text-anchor="middle">%s</g>'
            % (
                a["colore"],
                "".join('<text x="%.3f" y="%.3f">*</text>' % (q["x"], q["y"] + 1.5) for q in a["posti"]),
            )
        )
        P.append(
            '<path id="c-asterischi" fill="%s" aria-label="asterischi" d="%s"/>'
            % (
                a["colore"],
                "".join(
                    "M" + "L".join("%.3f %.3f" % tuple(z) for z in t) + "Z"
                    for q in a["posti"]
                    for t in asterisco(q["x"], q["y"])
                ),
            )
        )
    for s in M.get("segni", []):
        G.append(
            '<path id="s-%s" fill="none" stroke="%s" stroke-width="%.2f" stroke-linejoin="miter" d="M%s"/>'
            % (
                s["id"],
                s["colore"],
                s["spessore"],
                "L".join("%.3f %.3f" % tuple(p) for p in s["punti"]) + ("Z" if s.get("chiuso") else ""),
            )
        )
    open(usc, "w", encoding="utf-8").write(
        '<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="%gmm" height="%gmm" viewBox="%g %g %g %g">\n<title>Testi della tavola</title>\n<g id="testo-vero" display="none">\n%s\n</g>\n<g id="testo-tracciati">\n%s\n</g>\n<g id="segni-di-quota">\n%s\n</g>\n</svg>\n'
        % (X1 - X0, Y1 - Y0, X0, Y0, X1 - X0, Y1 - Y0, "\n".join(T), "\n".join(P), "\n".join(G))
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    svg(
        a[0] if a else os.path.join(RAD, "vector/model/testi.json"),
        a[1] if len(a) > 1 else os.path.join(RAD, "out/testi.svg"),
    )
