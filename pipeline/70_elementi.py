"""Library for drawing by ELEMENTS: closed shapes, prototypes and instances, guide lines, fill classes, SVG
and raster.
Loaded with importlib (its name starts with a digit). Units: mm in the axes of the drawing, y down.
A path is a list of absolute commands: M x y | L x y | A r large direction x y | C x1 y1 x2 y2 x y. Always
closed.
"""

import os, sys, json, math, time, importlib.util

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

# comune changes the number of threads: here the importer's number is kept
sys.path.append(METODO)
_n = cv2.getNumThreads()
from comune import progetto

cv2.setNumThreads(_n)

_s = importlib.util.spec_from_file_location("fusione_forme", METODO + "/70b_fusione.py")
FU = importlib.util.module_from_spec(_s)
_s.loader.exec_module(FU)

# stacking order of the drawing
CARTA, AMBIENTE, OMBRA, LUCE, ARREDO, ORNATO, SEZIONE, SERRAMENTO = 0, 10, 15, 20, 30, 40, 50, 60
CLASSI = (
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
    "rosetta_rosa",
    "girale_ocra",
    "poltrona_arancio",
    "linea_rossa",
    # matita_scura: thick dark pencil strokes (shadows of the rails); legno_sezionato: cut timber,
    # red-brown; terreno: from the skeleton
    "matita_scura",
    "legno_sezionato",
    "terreno",
)
# classes of this sheet and unified colours of the twin sheet: already in the palette (78), used without
# declaring them
for _f, _k in ((progetto("classes.new_file"), "classi"), (progetto("classes.twin_file"), "unificate")):
    if _f:
        CLASSI += tuple(k for k in json.load(open(R + "/" + _f, encoding="utf8"))[_k] if k not in CLASSI)
# the only types that may stay open (Gruppo.aperta)
APERTI = ("linea di terra", "tratteggio dei vetri", "quota")
# pens: widths MEASURED on the sheet after removing the blur (85_penne.py); colours read at the centre of the
# line and slightly darkened to compensate. The lines in view are as wide as the cut ones but faded: here they
# get the thinner class
PENNE = {p["name"]: (p["width_mm"], p["colour"]) for p in progetto("pens")}
# the single source: colours read on the sheet. Whoever draws in a version puts the result of penne(V) in
# PENNE
PENNE_LETTE = dict(PENNE)


def classe(nome):
    """new fill class, declared in the zone file before it is used: the driver measures its tone and proposes
    it in the JSON of the zone
    """
    global CLASSI
    if nome not in CLASSI:
        CLASSI += (nome,)
    return nome


def leggi(f, prove=5):
    """JSON that another process may be rewriting: if it is incomplete the read is repeated; None if it does
    not exist
    """
    for i in range(prove):
        try:
            return json.load(open(f, encoding="utf8"))
        except FileNotFoundError:
            return None
        except ValueError:
            if i == prove - 1:
                raise
            time.sleep(0.6)


def modulo_zona(nome):
    """the file of another zone, to use its prototype functions: modulo_zona("pilota_b").prototipi_fregio(E,
    z)
    """
    s = importlib.util.spec_from_file_location("zona_" + nome, R + "/vector/zones/%s.py" % nome)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


class T:
    """builder of closed paths"""

    def __init__(s, x, y):
        s.c = [("M", x, y)]

    def ult(s):
        return s.c[-1][-2:]

    def l(s, *p):
        for q in p:
            s.c.append(("L", *q))
        return s

    def o(s, x):
        s.c.append(("L", x, s.ult()[1]))
        return s

    def v(s, y):
        s.c.append(("L", s.ult()[0], y))
        return s

    def a(s, r, verso, x, y, grande=0):
        s.c.append(("A", r, grande, verso, x, y))
        return s

    def b(s, *n):
        s.c.append(("C", *n))
        return s

    # ---- circular arcs joined in tangency: the normal way to draw any curve. Angles in degrees: 0 = right,
    # 90 = down, 180 = left, -90 = up; positive sweeps = clockwise on screen
    def verso(s, gradi):
        s.h, s.nh = gradi, len(s.c)
        return s

    def dir(s):
        """current direction in degrees: the one given with verso(), otherwise the tangent at the end of the
        path
        """
        if getattr(s, "nh", None) == len(s.c):
            return s.h
        d = FU.der(
            (
                FU.prim([*s.c, ("L", *s.c[0][-2:])])[len(s.c) - 2]
                if len(s.c) > 1
                else ("L", np.zeros(2), np.array([1.0, 0]))
            ),
            1.0,
        )
        return math.degrees(math.atan2(d[1], d[0]))

    def arco(s, r, gradi):
        """arc tangent to the current direction, with given radius and sweep"""
        h = math.radians(s.dir())
        g = 1 if gradi > 0 else -1
        x, y = s.ult()
        cx, cy = x - g * r * math.sin(h), y + g * r * math.cos(h)
        a = h - g * math.pi / 2 + math.radians(gradi)
        n = s.dir() + gradi
        s.c.append(
            ("A", r, int(abs(gradi) > 180), int(gradi > 0), cx + r * math.cos(a), cy + r * math.sin(a))
        )
        return s.verso(n)

    def dritto(s, l):
        h = math.radians(s.dir())
        x, y = s.ult()
        n = s.dir()
        s.c.append(("L", x + l * math.cos(h), y + l * math.sin(h)))
        return s.verso(n)

    def fino(s, x, y):
        """arc tangent to the current direction that ends at the given point"""
        n = s.dir()
        h = math.radians(n)
        u, v = x - s.ult()[0], y - s.ult()[1]
        a = u * math.cos(h) + v * math.sin(h)
        b = -u * math.sin(h) + v * math.cos(h)
        L = u * u + v * v
        if abs(b) < 1e-7 * math.sqrt(L) and a > 0:
            s.c.append(("L", x, y))
            return s.verso(n)
        g = 2 * math.atan2(b, a)
        s.c.append(("A", abs(L / (2 * b)), int(abs(g) > math.pi), int(g > 0), x, y))
        return s.verso(n + math.degrees(g))

    def biarco(s, x, y, gradi):
        """two arcs tangent to each other, from the current direction to the given point with the given final
        direction (C and S curves)
        """
        p, q = np.array(s.ult(), float), np.array([x, y], float)
        a, b = [np.array([math.cos(math.radians(g)), math.sin(math.radians(g))]) for g in (s.dir(), gradi)]
        v = q - p
        w = a + b
        k = 2 * (1 - a @ b)
        d = (-(v @ w) + math.sqrt((v @ w) ** 2 + k * (v @ v))) / k if k > 1e-9 else (v @ v) / (4 * (v @ b))
        m = (p + q + d * (a - b)) / 2
        s.fino(*map(float, m))
        s.fino(x, y)
        return s.verso(gradi)

    def spira(s, r, rapporto, quarti, orario=True):
        """polycentric volute that continues in tangency: quarter turns whose radius shrinks by a constant
        ratio
        """
        for i in range(quarti):
            s.arco(r * rapporto**i, 90 if orario else -90)
        return s

    def s(s, *p, t0=None, t1=None):
        """EXCEPTION, for profiles that arcs cannot follow: smooth curve (Catmull-Rom as Bezier) from the
        current point through the given ones; t0, t1 optional tangents at the ends
        """
        q = np.array([s.ult(), *p], float)
        n = len(q)
        t = np.zeros_like(q)
        for i in range(n):
            if 0 < i < n - 1:
                a, b = q[i] - q[i - 1], q[i + 1] - q[i]
                la, lb = np.hypot(*a) + 1e-9, np.hypot(*b) + 1e-9
                t[i] = (a / la * lb + b / lb * la) / (la + lb)
        t[0] = (
            t0
            if t0 is not None
            else (
                (q[1] - q[0]) / (np.hypot(*(q[1] - q[0])) + 1e-9) * 1.5 - t[1] * 0.5
                if n > 2
                else (q[1] - q[0]) / (np.hypot(*(q[1] - q[0])) + 1e-9)
            )
        )
        t[-1] = (
            t1
            if t1 is not None
            else (q[-1] - q[-2]) / (np.hypot(*(q[-1] - q[-2])) + 1e-9) * 1.5 - t[-2] * 0.5 if n > 2 else t[0]
        )
        for i in range(n - 1):
            d = np.hypot(*(q[i + 1] - q[i])) / 3
            s.c.append(("C", *(q[i] + t[i] * d), *(q[i + 1] - t[i + 1] * d), *q[i + 1]))
        return s


def rett(x0, y0, x1, y1):
    return T(min(x0, x1), min(y0, y1)).o(max(x0, x1)).v(max(y0, y1)).o(min(x0, x1))


def poli(*p):
    return T(*p[0]).l(*p[1:])


def rovescia(c):
    """the same open path, travelled backwards"""
    P = [q[-2:] for q in c]
    o = [("M", *P[-1])]
    for i in range(len(c) - 1, 0, -1):
        k = c[i]
        x, y = P[i - 1]
        o.append(
            ("L", x, y)
            if k[0] == "L"
            else ("A", k[1], k[2], 1 - k[3], x, y) if k[0] == "A" else ("C", k[3], k[4], k[1], k[2], x, y)
        )
    return o


def trasf(c, x=0, y=0, sx=1, sy=1):
    f = lambda a, b: (a * sx + x, b * sy + y)
    o = []
    for k in c:
        if k[0] == "A":
            o.append(("A", k[1], k[2], k[3] if sx * sy > 0 else 1 - k[3], *f(*k[4:])))
        else:
            o.append((k[0], *[v for i in range(1, len(k), 2) for v in f(k[i], k[i + 1])]))
    return o


def simm(t, asse=0, verso="o"):
    """half a path (open, from one point of the axis to the other) plus its mirror image: symmetric closed
    contour
    """
    m = trasf(rovescia(t.c), 2 * asse, 0, -1, 1) if verso == "o" else trasf(rovescia(t.c), 0, 2 * asse, 1, -1)
    o = T(0, 0)
    o.c = t.c + m[1:]
    return o


def simm4(t):
    """a quarter of a contour, from the top point (0, -a) to the right point (b, 0): the two axes do the rest"""
    o = T(0, 0)
    o.c = t.c + trasf(rovescia(t.c), 0, 0, 1, -1)[1:]
    return simm(o)


def cerchio(x, y, r):
    return T(x + r, y).a(r, 1, x - r, y).a(r, 1, x + r, y)


def spirale(cx, cy, r, rapporto, giri, angolo, orario=True):
    """centre line of a polycentric volute (open path to be given to nastro): starts from radius r at the
    given angle and closes by quarter turns around the eye at cx, cy
    """
    n = max(1, round(giri * 4))
    g = 1 if orario else -1
    h = angolo + 90 * g
    o = T(0.0, 0.0).verso(h).spira(r, rapporto, n, orario)
    a = math.radians(angolo)
    C = np.array([-r * math.cos(a), -r * math.sin(a)])
    # the centre moves along the shared radius
    for i in range(n - 1):
        b = math.radians(angolo + 90 * g * (i + 1))
        C = C + r * rapporto**i * (1 - rapporto) * np.array([math.cos(b), math.sin(b)])
    f = o.dir()
    o.c = trasf(o.c, cx - C[0], cy - C[1])
    o.inizio = h
    return o.verso(f)


def ovale(x, y, a, b):
    """ellipse made of arcs (semi-axes a horizontal, b vertical); below 1 mm four arcs are enough"""
    if abs(a - b) < 1e-6:
        return cerchio(x, y, a)
    if max(a, b) >= 1:  # true ellipse with tangent arcs: two biarcs per quadrant, exact tangencies halfway
        h = math.sqrt(0.5)
        q = T(0, -b).verso(0).biarco(a * h, -b * h, math.degrees(math.atan2(b, a))).biarco(a, 0, 90)
        t = simm4(q)
        t.c = trasf(t.c, x, y)
        return t
    if b > a:
        t = ovale(0, 0, b, a)
        t.c = [("M", x - t.c[0][2], y + t.c[0][1])] + [
            ("A", k[1], k[2], k[3], x - k[5], y + k[4]) for k in t.c[1:]
        ]
        return t
    best = None
    for ro in np.linspace(b * b / a * 0.8, b * 0.98, 120):
        R_ = ((a - ro) ** 2 + b * b - ro * ro) / (2 * (b - ro))
        L = R_ - ro
        u = np.array([a - ro, -(R_ - b)]) / L
        q = np.array([0, R_ - b]) + R_ * u
        th = np.linspace(0, math.atan2(u[0], -u[1]), 40)
        A = np.stack([R_ * np.sin(th), R_ - b - R_ * np.cos(th)], 1)
        ph = np.linspace(math.atan2(u[1], u[0]), 0, 40)
        S = np.stack([a - ro + ro * np.cos(ph), ro * np.sin(ph)], 1)
        X = np.vstack([A, S])
        e = np.abs(np.hypot(X[:, 0] / a, X[:, 1] / b) - 1).max()
        if best is None or e < best[0]:
            best = (e, ro, R_, q)
    _, ro, R_, q = best
    t = simm4(T(0, -b).a(R_, 1, float(q[0]), float(q[1])).a(ro, 1, a, 0))
    t.c = trasf(t.c, x, y)
    return t


def _occhio(dentro_, fuori, asse, r):
    """the ribbon ends in an eye of radius r tangent to its outer edge: shortens the inner edge up to the eye,
    returns the centre
    """
    e = np.array(fuori.ult())
    m = np.array(asse.ult()) - e
    m = e + m / np.hypot(*m) * r
    K = FU.prim([*dentro_.c])[: len(dentro_.c) - 1]
    for i in range(len(K) - 1, -1, -1):
        t = np.linspace(1, 0, 400)
        d = np.hypot(*(FU.ev(K[i], t) - m).T) - r
        k = np.nonzero(d > 0)[0]
        if not len(k):
            continue
        if k[0] == 0:
            break
        a, b = t[k[0] - 1], t[k[0]]
        for _ in range(50):
            q = (a + b) / 2
            if np.hypot(*(FU.ev(K[i], q) - m)) > r:
                b = q
            else:
                a = q
        v = tuple(map(float, FU.ev(K[i], b)))
        g = dentro_.c[i + 1]
        dentro_.c = dentro_.c[: i + 1] + [
            ("L", *v) if g[0] == "L" else ("A", g[1], int(abs(K[i][4] * b) > math.pi), g[3], *v)
        ]
        return
    raise ValueError(
        "l'occhio di raggio %.2f non incontra il bordo interno del nastro: prova un raggio fra 0,6 e 1,5 volte la larghezza finale"
        % r
    )


def nastro(p, w, punta=(0, 0), nodi=12, teste=("tonda", "tonda")):
    """closed strip around a centre line of lines and arcs (an open T path): the sides are true parallels,
    lines and arcs. w: width, or (start, end) to taper it. teste: "tonda" (semicircle) or "innesto"
    (straight cut, meant to end INSIDE the shape it meets); the second may also be ("occhio", r): a button
    of radius r at the end of a volute, tangent to the outer edge. With a list of points instead of the
    path: the older Bezier strip
    """
    if not isinstance(p, T):
        return _nastro_libero(p, w, punta, nodi)
    K = FU.prim([*p.c])
    K = K[: len(p.c) - 1]
    l = np.r_[0, np.cumsum([FU.lung(k) for k in K])]
    W = np.interp(l, (0, l[-1]), (w, w) if np.isscalar(w) else w)
    lati = []
    ang = lambda k, t: math.degrees(math.atan2(*FU.der(k, t)[::-1]))
    for s in (1, -1):
        f = lambda k, t, q: tuple(
            map(
                float,
                FU.ev(k, t)
                + s
                * q
                / 2
                * np.array([-math.sin(math.radians(ang(k, t))), math.cos(math.radians(ang(k, t)))]),
            )
        )
        q = T(*f(K[0], 0.0, W[0])).verso(ang(K[0], 0.0))
        for i, k in enumerate(K):
            e = f(k, 1.0, W[i + 1])
            q = q.fino(*e) if abs(W[i] - W[i + 1]) < 1e-9 else q.biarco(*e, ang(k, 1.0))
        lati.append(q)
    a, b = lati
    o = T(*a.c[0][1:])
    o.c = list(a.c)
    if isinstance(teste[1], tuple):
        s = 1 if K[-1][0] != "A" or K[-1][4] > 0 else -1
        _occhio(*((a, b) if s > 0 else (b, a)), T(*p.ult()), teste[1][1])
        o.c = list(a.c)
        o.a(teste[1][1], 0, *b.ult(), 1)
    elif teste[1] == "tonda":
        o.verso(a.dir()).arco(W[-1] / 2, -180)
        o.c[-1] = (*o.c[-1][:-2], *b.ult())
    else:
        o.l(b.ult())
    o.c += rovescia(b.c)[1:]
    if teste[0] == "tonda":
        o.c.append(("A", W[0] / 2, 0, 0, *o.c[0][1:]))
    return o


def _nastro_libero(p, w, punta=(0, 0), nodi=12):
    """closed strip of variable width w along a smooth line of few points; punta=(1,1) pointed ends"""
    q = T(*p[0]).s(*p[1:])
    X = appiana(q.c, 0.25, False)
    d = np.gradient(X, axis=0)
    d /= np.hypot(*d.T)[:, None] + 1e-9
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]
    N = max(3, min(len(p) + 2, nodi))
    si = np.linspace(0, s[-1], N)
    sp = np.array([s[np.argmin(np.hypot(*(X - np.array(a)).T))] for a in p])
    W = np.interp(si, sp, np.broadcast_to(w, len(p))) / 2
    if punta[0]:
        W[0] = 0.02
    if punta[1]:
        W[-1] = 0.02
    xi, yi, nx, ny = [np.interp(si, s, v) for v in (X[:, 0], X[:, 1], n[:, 0], n[:, 1])]
    A = np.stack([xi + nx * W, yi + ny * W], 1)
    B = np.stack([xi - nx * W, yi - ny * W], 1)[::-1]
    return T(*A[0]).s(*map(tuple, A[1:])).l(tuple(B[0])).s(*map(tuple, B[1:]))


def ellisse(x, y, a, b):
    k = 0.5523
    t = T(x + a, y)
    return (
        t.b(x + a, y + k * b, x + k * a, y + b, x, y + b)
        .b(x - k * a, y + b, x - a, y + k * b, x - a, y)
        .b(x - a, y - k * b, x - k * a, y - b, x, y - b)
        .b(x + k * a, y - b, x + a, y - k * b, x + a, y)
    )


def appiana(c, passo=0.08, chiudi=True):
    P = []
    for k in c:
        if k[0] in "ML":
            P.append(k[1:])
        elif k[0] == "C":
            a = np.array(P[-1])
            b, d, e = np.array(k[1:3]), np.array(k[3:5]), np.array(k[5:7])
            n = max(3, int((np.hypot(*(b - a)) + np.hypot(*(d - b)) + np.hypot(*(e - d))) / passo))
            t = np.linspace(0, 1, n + 1)[1:, None]
            P += map(tuple, a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * d * t**2 * (1 - t) + e * t**3)
        else:
            r, g, v, x, y = k[1:]
            a = np.array(P[-1])
            e = np.array([x, y])
            m = (a + e) / 2
            h = e - a
            L = np.hypot(*h)
            r = max(r, L / 2)
            q = math.sqrt(max(r * r - L * L / 4, 0))
            n = np.array([-h[1], h[0]]) / L
            o = m + n * q * (1 if bool(v) != bool(g) else -1)
            t0 = math.atan2(*(a - o)[::-1])
            t1 = math.atan2(*(e - o)[::-1])
            dt = (t1 - t0) % (2 * math.pi)
            if not v:
                dt -= 2 * math.pi
            for t in np.linspace(0, dt, max(3, int(abs(dt) * r / passo)) + 1)[1:]:
                P.append(tuple(o + r * np.array([math.cos(t0 + t), math.sin(t0 + t)])))
    if chiudi and len(P) > 3 and math.dist(P[0], P[-1]) < 1e-6:
        P.pop()  # the starting point only once
    return np.array(P, float)


def centro(p, k):
    """centre of an arc ("A", r, large, direction, x, y) that starts from p"""
    r, g, v, x, y = k[1:]
    a = np.array(p, float)
    e = np.array([x, y])
    h = e - a
    L = np.hypot(*h)
    r = max(r, L / 2)
    q = math.sqrt(max(r * r - L * L / 4, 0))
    return (a + e) / 2 + np.array([-h[1], h[0]]) / L * q * (1 if bool(v) != bool(g) else -1)


def comune(c):
    """commands in the common format (see forme.py): arcs with their centre, Z at the end. 0.01 mm; four
    decimals if there are curves, otherwise the tangencies are lost
    """
    o = []
    n = 4 if any(k[0] in "AC" for k in c) else 2
    f = lambda v: round(float(v), n) + 0.0
    for i, k in enumerate(c):
        if k[0] == "A":
            m = centro(c[i - 1][-2:], k)
            o.append(["A", f(m[0]), f(m[1]), f(k[1]), 1 if k[3] else -1, f(k[4]), f(k[5])])
        else:
            o.append([k[0], *[f(v) for v in k[1:]]])
    return o + [["Z"]]


def da_comune(c):
    """from the common format (arcs with their centre, Z) to the paths of the library"""
    o = []
    for k in c:
        if k[0] == "Z":
            continue
        if k[0] == "A":
            _, cx, cy, r, senso, x, y = k
            px, py = o[-1][-2:]
            d = (
                (math.atan2(y - cy, x - cx) - math.atan2(py - cy, px - cx))
                * (1 if senso > 0 else -1)
                % (2 * math.pi)
            )
            o.append(("A", r, int(d > math.pi + 0.02), int(senso > 0), x, y))
        else:
            o.append(tuple(k))
    return o


# ---- gradients. In the library: toni = dict(asse="x"|"y"|"linea", a=(pos, bgr), b=(pos, bgr)) or, radial,
# asse="radiale", a=((cx, cy, r0), bgr), b=((cx, cy, r1), bgr), mezzo=[(t, bgr)] extra stops (t between 0 = r0
# and 1 = r1)
# in the common format: {asse, da, a, versione} or {tipo: "radiale", cx, cy, r, fermi: [[t, "#rrggbb"], ...],
# versione} with t = distance from the centre / r. Inside r0 and beyond r the colour stays that of the stop
def _bgr(h):
    return [float(int(h[i : i + 2], 16)) for i in (5, 3, 1)]


def toni_da(g):
    """gradient of the common format -> toni"""
    if g.get("tipo") != "radiale":
        return dict(asse=g["asse"], a=(g["da"][0], _bgr(g["da"][1])), b=(g["a"][0], _bgr(g["a"][1])))
    F = g["fermi"]
    c, r = (g["cx"], g["cy"]), g["r"]
    t0, t1 = F[0][0], F[-1][0]
    return dict(
        asse="radiale",
        a=((*c, r * t0), _bgr(F[0][1])),
        b=((*c, r * t1), _bgr(F[-1][1])),
        mezzo=[((t - t0) / (t1 - t0), _bgr(h)) for t, h in F[1:-1]],
    )


def toni_comuni(t):
    """toni -> gradient of the common format (colours read on the sheet)"""
    if t["asse"] != "radiale":
        return dict(
            asse=t["asse"],
            da=[round(t["a"][0], 2), esa(t["a"][1])],
            a=[round(t["b"][0], 2), esa(t["b"][1])],
            versione="foglio",
        )
    (cx, cy, r0), r = t["a"][0], t["b"][0][2]
    u = r0 / r
    return dict(
        tipo="radiale",
        cx=round(cx, 3),
        cy=round(cy, 3),
        r=round(r, 3),
        fermi=[
            [round(u, 4), esa(t["a"][1])],
            *[[round(u + (1 - u) * v, 4), esa(c)] for v, c in t.get("mezzo", ())],
            [1, esa(t["b"][1])],
        ],
        versione="foglio",
    )


def toni_istanza(t, x, y, sx=1, sy=1):
    """toni of a prototype moved to the place of the instance"""
    if t["asse"] == "radiale":
        f = lambda e: ((e[0][0] * sx + x, e[0][1] * sy + y, e[0][2]), e[1])
        return dict(t, a=f(t["a"]), b=f(t["b"]))
    d, s_ = (x, sx) if t["asse"] == "x" else (y, sy)
    e = sorted([(p * s_ + d, c) for p, c in (t["a"], t["b"])], key=lambda v: v[0])
    return dict(asse=t["asse"], a=e[0], b=e[1])


def toni_colori(t, f):
    """toni with every stop passed through f (BGR colour -> BGR colour): version and accent are applied here"""
    return dict(
        t,
        a=(t["a"][0], f(t["a"][1])),
        b=(t["b"][0], f(t["b"][1])),
        **({"mezzo": [(v, f(c)) for v, c in t["mezzo"]]} if t.get("mezzo") else {}),
    )


def svg_radiale(g, i, f):
    """<radialGradient> element from a radial gradient in the common format; f turns the hexadecimal colour
    read on the sheet into that of the version, accent included
    """
    n = lambda v: ("%.4f" % v).rstrip("0").rstrip(".")
    return (
        '<radialGradient id="%s" gradientUnits="userSpaceOnUse" cx="%s" cy="%s" r="%s">%s</radialGradient>'
        % (
            i,
            n(g["cx"]),
            n(g["cy"]),
            n(g["r"]),
            "".join('<stop offset="%s" stop-color="%s"/>' % (n(t), f(c)) for t, c in g["fermi"]),
        )
    )


def forma_comune(q, liv=None):
    """a shape of the common format as a dictionary of the library"""
    pe = q.get("penna")
    cl = q.get("classe")
    if cl:
        classe(cl)
    g = q.get("gradiente")
    ex = dict(toni=toni_da(g)) if g else {}
    if q.get("aperta"):
        ex["aperta"] = True
    return dict(
        **ex,
        spigoli=[tuple(p) for p in q.get("spigoli", [])],
        tipo=q.get("tipo", ""),
        classe=cl,
        penna=pe if pe in PENNE else "sezione" if pe else None,
        liv=q.get("z", 0) if liv is None else liv,
        grad=None,
        nome=q.get("nome") or q.get("id", ""),
        c=da_comune(q["contorno"]),
        fori=[da_comune(h) for h in q.get("fori", [])],
        id=q.get("id"),
    )


def _dal_modello(file, riq, liv):
    J = leggi(R + "/vector/model/%s.json" % file) or {}
    J = J if isinstance(J, dict) else {"forme": J}
    o = []
    for k, v in J.items():
        for q in v if isinstance(v, list) else []:
            if not (isinstance(q, dict) and q.get("contorno")):
                continue
            try:
                f = forma_comune(q, liv)
                P = appiana(f["c"], 1.0)
            except Exception as e:
                print(file + ": salto %s (%s)" % (q.get("id"), e))
                continue
            if (
                P[:, 0].max() < riq[0]
                or P[:, 0].min() > riq[2]
                or P[:, 1].max() < riq[1]
                or P[:, 1].min() > riq[3]
            ):
                continue
            try:
                from shapely.geometry import Polygon, box

                if not Polygon(P).buffer(0).intersects(box(*riq)):
                    continue
            except ImportError:
                pass
            o.append((q.get("z", 0), len(o), f))
    return [f for _, _, f in sorted(o, key=lambda u: u[:2])]


def scheletro(riq, liv=SEZIONE):
    """shapes of vector/model/scheletro.json that touch the box: walls and floors, cut timber, ground (and any
    list of contours added later), in z order, all at level SEZIONE
    """
    return _dal_modello("scheletro", riq, liv)


def ambienti(riq, liv=AMBIENTE):
    """closed rooms of vector/model/ambienti.json that touch the box, as {id: shape}: the contour (key "c") is
    already the shape to be filled with graphite
    """
    return {f["id"]: f for f in _dal_modello("ambienti", riq, liv)}


def d_svg(c, n=3, chiudi=True):
    f = lambda v: (
        ("%.*f" % (n, v)).rstrip("0").rstrip(".").replace("-0", "0")
        if abs(v) < 0.5 * 10**-n
        else ("%.*f" % (n, v)).rstrip("0").rstrip(".")
    )
    return " ".join(
        (
            "A %s %s 0 %d %d %s %s" % (f(k[1]), f(k[1]), k[2], k[3], f(k[4]), f(k[5]))
            if k[0] == "A"
            else k[0] + " " + " ".join(f(v) for v in k[1:])
        )
        for k in c
    ) + (" Z" if chiudi else "")


class Gruppo:
    def __init__(s, nome, raccordo=None):
        s.nome, s.forme, s.raccordo = nome, [], raccordo

    def f(
        s, tipo, classe, penna, t, liv=0, grad=None, nome="", fori=(), fuso=None, staccata=False, spigoli=()
    ):
        """a closed shape: architectural type, fill class (or None), pen of the contour (or None), level.
        fuso="name": the shapes with the same name, class and pen become one (true union). In a prototype
        the shapes with the same class and pen that touch each other merge BY THEMSELVES; staccata=True
        keeps apart a part that a line separates on the sheet; a shape entirely inside another (panel)
        stays separate without saying so
        """
        assert classe is None or classe in CLASSI, classe
        assert penna is None or penna in PENNE, penna
        s.forme.append(
            dict(
                tipo=tipo,
                classe=classe,
                penna=penna,
                liv=liv,
                grad=grad,
                nome=nome or tipo,
                c=t.c,
                fori=[q.c for q in fori],
                fuso=fuso,
                staccata=staccata,
                spigoli=spigoli,
                n=len(s.forme),
            )
        )
        return t

    def aperta(s, tipo, penna, t, liv=SERRAMENTO, nome=""):
        """open line: only for the types declared in APERTI"""
        assert tipo in APERTI, tipo + ": non e' un tipo aperto ammesso " + str(APERTI)
        s.forme.append(
            dict(
                tipo=tipo,
                classe=None,
                penna=penna,
                liv=liv,
                grad=None,
                nome=nome or tipo,
                c=t.c,
                fori=[],
                aperta=True,
                n=len(s.forme),
            )
        )
        return t

    guasti = ()
    fessure = ()
    avvisi = ()

    def _fondi(s, L, gruppo, meno=(), raccordo=None):
        """merges the shapes L (same class and pen): first the clusters that touch, then the union of each
        one. Returns the new shapes; if it fails it leaves the shapes as they were and records it in guasti
        """
        from shapely.geometry import Polygon

        G = [Polygon(appiana(q["c"], 0.05)).buffer(0) for q in L]
        n = len(L)
        g = list(range(n))
        chiuse = [i for i in range(n) if any(i != j and G[j].buffer(-0.02).contains(G[i]) for j in range(n))]
        o = [L[i] for i in chiuse]
        M = [Polygon(appiana(c, 0.05)).buffer(0) for c, _ in meno]

        def rad(i):
            while g[i] != i:
                i = g[i]
            return i

        for i in range(n):
            for j in range(i):
                if (
                    i not in chiuse
                    and j not in chiuse
                    and G[i].buffer(0.002).intersection(G[j].buffer(0.002)).length > 0.05
                ):
                    g[rad(i)] = rad(j)
        for k in sorted({rad(i) for i in range(n) if i not in chiuse}):
            I = [i for i in range(n) if i not in chiuse and rad(i) == k]
            me = [m for m, p in zip(meno, M) if any(p.intersects(G[i]) for i in I)]
            ra = (0.2 if L[I[0]]["penna"] == "ornato" else 0) if raccordo is None else raccordo
            vivi = [p for i in I for p in (L[i].get("spigoli") or ())]
            if len(I) == 1 and not me:
                o.append(L[I[0]])
                continue
            q0 = L[I[0]]
            nn = list(dict.fromkeys(L[i]["nome"] for i in I))
            try:
                for c, h in FU.unisci(
                    [(L[i]["c"], L[i]["fori"]) for i in I], me, "%s (%s)" % (gruppo, ", ".join(nn[:4]))
                ):
                    if ra:
                        # where it stops against another shape the corner stays
                        if me:
                            vivi = vivi + [
                                k[-2:] for k in c if min(FU.distanza(m[0], k[-2:]) for m in me) < 0.01
                            ]
                        c, a1 = FU.raccorda(c, ra, vivi, gruppo)
                        H = [FU.raccorda(q, ra, vivi, gruppo + ", foro") for q in h]
                        h = [q for q, _ in H]
                        s.avvisi = [*s.avvisi, *a1, *[v for _, a in H for v in a]]
                    o.append(
                        dict(
                            q0,
                            c=c,
                            fori=h,
                            liv=max(L[i]["liv"] for i in I),
                            nome=gruppo if q0.get("fuso") else nn[0],
                            parti=nn,
                            pezzi=len(I),
                            fuso=gruppo,
                            spigoli=vivi,
                            n=min(L[i].get("n", 0) for i in I),
                        )
                    )
                    s.fessure = [*s.fessure, *("%s: %s" % (gruppo, v) for v in FU.fessure(c, h))]
            except Exception as e:
                s.guasti = [*s.guasti, "%s: %s" % (gruppo, e if isinstance(e, FU.ErroreFusione) else repr(e))]
                o += [L[i] for i in I]
        return o

    def chiudi(s):
        """merges of the group: everything that touches with the same class and pen, except the detached parts"""
        if getattr(s, "chiuso", False):
            return s
        s.chiuso = True
        K = {}
        o = []
        for q in s.forme:
            if q["classe"] and q["penna"] and not q.get("staccata") and not q.get("aperta"):
                K.setdefault((q["classe"], q["penna"], q.get("fuso")), []).append(q)
            else:
                o.append(q)
        for L in K.values():
            o += s._fondi(L, s.nome, raccordo=s.raccordo) if len(L) > 1 else L
        # the merged shape takes the place of the first of its parts
        s.forme = sorted(o, key=lambda q: q.get("n", 0))
        return s

    def ord(s):
        s.chiudi()
        return sorted(s.forme, key=lambda q: q["liv"])


def vetro(P, x0, y0, x1, y1, S=SERRAMENTO, filo="fine", ombra=True, riflesso="carta"):
    """glass pane, equal throughout the drawing: blue field, two oblique bands in proportion to the pane,
    pencil stroke at the top and on the left. P: zone or prototype; x0, y0, x1, y1: opening of the pane;
    filo: pen of the contour; ombra=False if the dark stroke is not on the sheet; riflesso: class of the
    bands (paper, or the tone of the leaf when it is all in shadow)
    """
    u, w, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    c = lambda a: u + a * (w - u)
    v = lambda a: y0 + a * (y1 - y0)
    P.f("vetro", "vetro", filo, rett(u, y0, w, y1), S)
    P.f(
        "riflesso del vetro",
        riflesso,
        None,
        poli((u, v(0.62)), (c(0.72), y0), (w, y0), (w, v(0.12)), (u, v(1))),
        S,
    )
    P.f("riflesso del vetro", riflesso, None, poli((c(0.42), y1), (w, v(0.5)), (w, y1)), S)
    if ombra:
        P.f(
            "ombra della traversa",
            "matita_scura",
            None,
            poli(
                (u - 0.15, y0 - 0.2),
                (w, y0 - 0.2),
                (w, y0 + 0.35),
                (u + 0.4, y0 + 0.35),
                (u + 0.4, y1),
                (u - 0.15, y1),
            ),
            S,
        )


class Zona(Gruppo):
    """working box: guide lines, unique shapes, instances of prototypes"""

    def __init__(s, nome, riquadro, vista=None, base=None, margine=0):
        """base: working folder (work/pilota for the pilot, work/zone/NAME for the other zones); vista: name
        of the view inside base; margine: mm shown beyond the box
        """
        super().__init__(nome)
        s.riq = riquadro
        s.margine = margine
        s.base = R + "/" + (base or ("work/pilota" if nome.startswith("pilota") else "work/zone/" + nome))
        v = s.base + "/" + (vista or nome)
        J = json.load(open(v + ".json"))
        s.ppm, s.ori = J["ppm"], J["origine"]
        s.img = cv2.imread(v + "_colore.png")
        L = -np.log(
            np.maximum(s.img.astype(np.float32), 3) / np.array(progetto("sheet.paper_bgr"), np.float32)
        )
        s.S = L[..., 1] - L[..., 2]
        s.D = L[..., 2]
        s.binari, s.proto, s.ist, s.sche, s.regole, s.ist_fuse = [], {}, [], [], {}, []
        H = s.modello("linee_hv")
        s.H = [q for q in H if q["x1"] == q["x2"] or q["y1"] == q["y2"]]

    def modello(s, nome):
        """construction lines (linee_hv, linee_oblique, serie, archi...): from the copy in base/modello,
        otherwise from vector/model
        """
        f = s.base + "/modello/%s.json" % nome
        return leggi(f if os.path.exists(f) else R + "/vector/model/%s.json" % nome)

    def usa_scheletro(s):
        """draws the cut skeleton under the shapes of the zone: visible in the sheets and in the SVG, not
        written in the JSON of the zone
        """
        r = s.riq
        m = s.margine
        s.sche = scheletro((r[0] - m, r[1] - m, r[2] + m, r[3] + m))
        return s.sche

    def ambienti(s):
        return ambienti(s.riq)

    def ambiente(s, id, classe=None, penna=None, grad=None, nome=""):
        """fills a room of vector/model/ambienti.json as it is"""
        a = ambienti(s.riq)
        assert id in a, "ambiente %s non trovato; nel riquadro ci sono: %s" % (id, ", ".join(a))
        t = T(0, 0)
        t.c = a[id]["c"]
        s.f("ambiente", classe or a[id]["classe"], penna, t, AMBIENTE, grad, nome or a[id]["nome"])
        s.forme[-1].update(fori=a[id]["fori"], ambiente=id)
        return t

    def vertice(s, x, y, r=1.0):
        """exact vertex of the skeleton nearest to the point read by eye, within r mm: used to share the
        corners
        """
        P = [k[-2:] for f in (s.sche or s.usa_scheletro()) for c in [f["c"], *f["fori"]] for k in c]
        d = [math.hypot(a - x, b - y) for a, b in P]
        assert d and min(d) <= r, "nessun vertice dello scheletro entro %.1f mm da %.1f, %.1f" % (r, x, y)
        return tuple(P[int(np.argmin(d))])

    def prendi(s, nome):
        """prototype already drawn, from vector/model/prototipi.json or from the prototypes of the other zones"""
        import glob

        for f in [
            R + "/vector/model/prototipi.json",
            *sorted(glob.glob(R + "/vector/model/zone/*_prototipi.json")),
        ]:
            P = (leggi(f) or {}).get("prototipi", {})
            if nome in P:
                g = s.prototipo(nome)
                g.forme = [forma_comune(q) for q in P[nome]["forme"]]
                g.preso = os.path.basename(f)
                g.chiuso = True
                return g
        raise KeyError("prototipo non trovato: " + nome)

    def _bin(s, vert, a, da, al, nome, canale, r=0.35):
        """guide line: position measured on the profile (ink peak close to a), then snapped to the line of the
        model if it is within 0.3 mm
        """
        p = s.ppm
        o = s.ori[0 if vert else 1]
        u = s.ori[1 if vert else 0]
        M = (s.S * 2 + s.D) if canale == "tutto" else s.S if canale == "seppia" else s.D
        M = M if vert else M.T
        i0, i1 = [int(np.clip((v - u) * p, 0, M.shape[0] - 1)) for v in (da, al)]
        f = cv2.GaussianBlur(
            np.median(M[min(i0, i1) : max(i0, i1) + 1], 0)[None].astype(np.float32), (0, 0), 0.08 * p
        )[0]
        g = f - cv2.GaussianBlur(f[None], (0, 0), 1.0 * p)[0]
        k0, k1 = int((a - r - o) * p), int((a + r - o) * p)
        k0, k1 = max(k0, 1), min(k1, len(g) - 2)
        L_ = [i for i in range(k0, k1 + 1) if g[i] >= g[i - 1] and g[i] >= g[i + 1]]
        k = max(L_, key=lambda i: g[i]) if L_ else int(round((a - o) * p - 0.5))
        e = g[k - 1] - 2 * g[k] + g[k + 1]
        m = o + (k + 0.5 + (0.5 * (g[k - 1] - g[k + 1]) / e if e < 0 else 0)) / p
        m = m if L_ else a
        forza = float(g[k]) if L_ else 0.0
        c = [
            q
            for q in s.H
            if (q["x1"] == q["x2"]) == vert
            and abs((q["x1"] if vert else q["y1"]) - a) < 0.5
            and max(min((q["y1"], q["y2"]) if vert else (q["x1"], q["x2"])), min(da, al))
            < min(max((q["y1"], q["y2"]) if vert else (q["x1"], q["x2"])), max(da, al))
        ]
        mo = min(((q["x1"] if vert else q["y1"]) for q in c), key=lambda v: abs(v - m), default=None)
        fonte = (
            "modello" if mo is not None and abs(mo - m) < 0.3 else "misurato" if forza > 0.012 else "a occhio"
        )
        val = mo if fonte == "modello" else round(m, 2) if fonte == "misurato" else a
        s.binari.append(
            dict(
                nome=nome,
                asse="x" if vert else "y",
                valore=val,
                a_occhio=a,
                misurato=round(m, 3),
                modello=mo,
                forza=round(forza, 3),
                fonte=fonte,
            )
        )
        return val

    def bx(s, a, y0, y1, nome="", canale="tutto", r=0.35):
        return s._bin(True, a, y0, y1, nome, canale, r)

    def by(s, a, x0, x1, nome="", canale="tutto", r=0.35):
        return s._bin(False, a, x0, x1, nome, canale, r)

    def prototipo(s, nome, raccordo=None):
        """raccordo: radius of the fillets after the merge (default 0.2 mm for the ornato pen, 0 for the
        others)
        """
        s.proto[nome] = Gruppo(nome, raccordo)
        return s.proto[nome]

    def usa(s, nome, x, y, sx=1, sy=1, tipo=None, liv=None, fuso=None):
        s.ist.append(
            dict(
                proto=nome, x=round(x, 3), y=round(y, 3), sx=sx, sy=sy, tipo=tipo or nome, liv=liv, fuso=fuso
            )
        )

    def fusione(s, gruppo, classe, meno=(), raccordo=None):
        """rule for a group fuso="..." that includes instances: only the given class is merged; meno:
        prototypes on whose contour the merged shape stops
        """
        s.regole[gruppo] = (classe, (meno,) if isinstance(meno, str) else tuple(meno), raccordo)

    def chiudi(s):
        """merges of the zone, only those declared with fuso=. The merged instances leave ist (they stay in
        ist_fuse); their other parts become the prototype "NAME, parti libere".
        """
        if getattr(s, "chiuso", False):
            return s
        s.chiuso = True
        K = {}
        resto = []
        o = []
        for q in s.forme:
            if q.get("fuso"):
                K.setdefault((q["fuso"], q["classe"], q["penna"]), []).append(q)
            else:
                o.append(q)
        for u in s.ist:
            if not u.get("fuso"):
                resto.append(u)
                continue
            cl = s.regole.get(u["fuso"], (None, ()))[0]
            L = s.proto[u["proto"]].ord()
            si = [
                q
                for q in L
                if q["classe"] and q["penna"] and not q.get("staccata") and cl in (None, q["classe"])
            ]
            no = [q for q in L if not any(q is k for k in si)]
            s.ist_fuse.append(u)
            for q in si:
                K.setdefault((u["fuso"], q["classe"], q["penna"]), []).append(
                    dict(
                        q,
                        tipo=u["tipo"],
                        fuso=u["fuso"],
                        n=10**6 + len(s.ist_fuse),
                        liv=q["liv"] if u["liv"] is None else u["liv"],
                        c=trasf(q["c"], u["x"], u["y"], u["sx"], u["sy"]),
                        fori=[trasf(h, u["x"], u["y"], u["sx"], u["sy"]) for h in q["fori"]],
                        spigoli=[
                            (a * u["sx"] + u["x"], b * u["sy"] + u["y"]) for a, b in q.get("spigoli") or ()
                        ],
                    )
                )
            if no:
                n = u["proto"] + ", parti libere"
                if n not in s.proto:
                    g = s.prototipo(n)
                    g.forme = no
                    g.chiuso = True
                resto.append(dict(u, proto=n, liv=None, fuso=None))
        for (g, c, p), L in K.items():
            me = [
                (trasf(q["c"], u["x"], u["y"], u["sx"], u["sy"]), [])
                for u in s.ist
                if u["proto"] in s.regole.get(g, (None, ()))[1]
                for q in s.proto[u["proto"]].ord()[:1]
            ]
            for q in s._fondi(L, g, me, s.regole.get(g, (None, (), None))[2]):
                o.append(dict(q, tipo=g, nome=g))
        s.forme, s.ist = sorted(o, key=lambda q: q["n"]), resto
        return s

    def tutte(s):
        """shapes in the frame of the drawing, in stacking order. An instance is a single piece: it takes the
        level of its lowest shape (like <use> in the SVG)
        """
        s.chiudi()
        o = [((q["liv"], -1, i, 0), dict(q, ist=None, sche=True)) for i, q in enumerate(s.sche)] + [
            ((q["liv"], 0, i, 0), dict(q, ist=None, ifo=i)) for i, q in enumerate(s.forme)
        ]
        for j, u in enumerate(s.ist):
            L = s.proto[u["proto"]].ord()
            lv = u["liv"] if u["liv"] is not None else L[0]["liv"]
            for i, q in enumerate(L):
                o.append(
                    (
                        (lv, 1, j, i),
                        dict(
                            q,
                            c=trasf(q["c"], u["x"], u["y"], u["sx"], u["sy"]),
                            fori=[trasf(h, u["x"], u["y"], u["sx"], u["sy"]) for h in q["fori"]],
                            ist=j,
                            ifo=i,
                        ),
                    )
                )
        return [q for _, q in sorted(o, key=lambda v: v[0])]


def _tratto(I, q, sp, co, riq, k):
    """contour of width sp mm, exact: the ribbon of width sp around the line, filled. cv2.polylines with
    LINE_AA grows in steps of 2 px (0.39 mm became 0.46)
    """
    from shapely.geometry import LinearRing, LineString, box

    o = np.array(riq[:2], float)
    m = sp / 2 + 2 / k
    r = (riq[0] - m, riq[1] - m, riq[2] + m, riq[3] + m)
    for c in [q["c"], *q["fori"]]:
        X = appiana(c)
        if len(X) < 2 or (X.max(0) < r[:2]).any() or (X.min(0) > r[2:]).any():
            continue
        # fillPoly includes the border: half a pixel per side
        g = LineString(X) if q.get("aperta") or len(X) < 3 else LinearRing(X)
        b = max(0.05, sp / 2 - 0.5 / k)
        for n in getattr(
            g.buffer(b, quad_segs=4, cap_style="flat"), "geoms", [g.buffer(b, quad_segs=4, cap_style="flat")]
        ):
            if not n.is_empty:
                cv2.fillPoly(
                    I,
                    [
                        np.round((np.array(a.coords)[:-1] - o) * k * 16 - 8).astype(np.int32)
                        for a in (n.exterior, *n.interiors)
                    ],
                    co,
                    8,
                    4,
                )


def raster(F, riq, ppm, tav=None, contorni=True, pieni=True, sfondo=(255, 255, 255), ss=3, solo=None):
    """draws the shapes (already ordered) cropped to the box. tav: class -> BGR colour"""
    k = ppm * ss
    w, h = [int(round(v * ppm)) * ss for v in (riq[2] - riq[0], riq[3] - riq[1])]
    I = (
        np.full((h, w, 3), sfondo, np.uint8)
        if not isinstance(sfondo, np.ndarray)
        else cv2.resize(sfondo, (w, h), interpolation=cv2.INTER_CUBIC)
    )
    for q in F:
        P = [
            np.round((appiana(c) - np.array(riq[:2])) * k * 16 - 8).astype(np.int32)
            for c in [q["c"], *q["fori"]]
        ]
        if pieni and q["classe"] and tav:
            if q.get("toni") and q["toni"]["asse"] == "radiale":
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, P, 255, 8, 4)
                t = q["toni"]
                (cx, cy, r0), r1 = t["a"][0], t["b"][0][2]
                Y, X = np.nonzero(m)
                u = (np.hypot((X + 0.5) / k + riq[0] - cx, (Y + 0.5) / k + riq[1] - cy) - r0) / (r1 - r0)
                S = [(0, t["a"][1]), *t.get("mezzo", ()), (1, t["b"][1])]
                I[Y, X] = np.stack(
                    [np.interp(u, [v for v, _ in S], [c[i] for _, c in S]) for i in range(3)], -1
                )
            elif q.get("toni"):
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, P, 255, 8, 4)
                (a, ca), (b, cb), ax = q["toni"]["a"], q["toni"]["b"], q["toni"]["asse"]
                u = (np.arange(w if ax == "x" else h) + 0.5) / k + riq[0 if ax == "x" else 1]
                t = np.clip((u - a) / (b - a), 0, 1)[:, None]
                g = np.array(ca) * (1 - t) + np.array(cb) * t
                G = np.broadcast_to(g[None] if ax == "x" else g[:, None], (h, w, 3))
                I[m > 0] = G[m > 0]
            else:
                cv2.fillPoly(I, P, [int(v) for v in tav[q["classe"]]], 8, 4)
        if contorni and (q["penna"] or solo):
            sp, co = PENNE[q["penna"]] if q["penna"] else (0.15, "#000000")
            co = tuple(int(co[i : i + 2], 16) for i in (5, 3, 1)) if not solo else solo[0]
            sp = sp if not solo else solo[1]
            _tratto(I, q, sp, co, riq, k)
    return cv2.resize(I, (w // ss, h // ss), interpolation=cv2.INTER_AREA)


def etichette(F, riq, ppm=10):
    """index of the visible shape in every pixel"""
    w, h = [int(round(v * ppm)) for v in (riq[2] - riq[0], riq[3] - riq[1])]
    I = np.full((h, w), -1, np.int32)
    for i, q in enumerate(F):
        if q["classe"]:
            cv2.fillPoly(
                I,
                [
                    np.round((appiana(c) - np.array(riq[:2])) * ppm - 0.5).astype(np.int32)
                    for c in [q["c"], *q["fori"]]
                ],
                i,
            )
    return I


def penne(V):
    """the ONLY source of the pens: {name: (width, colour)} in version V of tavolozza.json, from PENNE_LETTE
    (widths and colours at the top of this file) times the factor of the version. No accent
    """
    f = np.array(V["fattore"])[::-1]
    return {
        n: (s, esa(np.clip(np.array([int(c[i : i + 2], 16) for i in (5, 3, 1)], float) * f, 0, 255)))
        for n, (s, c) in PENNE_LETTE.items()
    }


# OKLCH chroma of the most vivid colour of the palette: from here up 'accento_scuro' acts in full
CROMA_PIENA = 0.06


def oklab(c):
    """BGR 0-255 -> OKLab"""
    v = np.asarray(c, float)[::-1] / 255
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    m = np.cbrt(
        np.array(
            [
                [0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005],
            ]
        )
        @ v
    )
    return (
        np.array(
            [
                [0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660],
            ]
        )
        @ m
    )


def da_oklab(q):
    """OKLab -> BGR 0-255, not clipped (outside 0-255 = outside the sRGB gamut)"""
    m = (
        np.array(
            [
                [1, 0.3963377774, 0.2158037573],
                [1, -0.1055613458, -0.0638541728],
                [1, -0.0894841775, -1.2914855480],
            ]
        )
        @ np.asarray(q, float)
    ) ** 3
    v = (
        np.array(
            [
                [4.0767416621, -3.3077115913, 0.2309699292],
                [-1.2684380046, 2.6097574011, -0.3413193965],
                [-0.0041960863, -0.7034186147, 1.7076147010],
            ]
        )
        @ m
    )
    return (np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055) * 255)[::-1]


def accenta(c, V):
    """the ONLY place where a fill takes the accent. c: BGR colour already in the version; V: the version,
    from tavolozza.json (keys 'accento' and 'accento_scuro', 1 and 0 if missing). In OKLCH: chroma times
    'accento', hue fixed, lightness fixed or lowered by up to 'accento_scuro' (share) in proportion to the
    chroma. Out of gamut the chroma is reduced. The colour of the paper does not change. Not used for pens
    or lettering
    """
    a, s = V.get("accento", 1.0), V.get("accento_scuro", 0.0)
    ca = V["classi"]["carta"]
    if (a == 1 and s == 0) or max(abs(x - int(ca[i : i + 2], 16)) for x, i in zip(c, (5, 3, 1))) < 1:
        return list(c)
    L, *ab = oklab(c)
    ab = np.array(ab)
    L *= 1 - s * min(1.0, float(np.hypot(*ab)) / CROMA_PIENA)
    f = lambda k: da_oklab([L, *(ab * k)])
    ok = lambda v: v.min() >= -0.01 and v.max() <= 255.01
    if not ok(f(a)):
        lo, hi = 0.0, a
        for _ in range(40):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if ok(f(m)) else (lo, m)
        a = lo
    return [float(v) for v in np.clip(f(a), 0, 255)]


def su_carta(c, carta, bianco):
    """finished colour of the main version (BGR, accent included) -> the same mark on another paper. In OKLCH:
    hue fixed, lightness in the ratio of the two papers, chroma fixed; close to the colour of the paper,
    where the paper is most of what one sees, the colour moves gradually to that of the new paper
    """
    q, a, b = oklab(c), oklab(carta), oklab(bianco)
    w = max(0.0, 1 - float(6 * np.hypot(*(q - a)[1:]) + abs(q[0] - a[0])) / 0.1)
    L = q[0] * b[0] / a[0]
    ab = q[1:] * (1 - w * (1 - np.hypot(*b[1:]) / np.hypot(*a[1:])))
    ab = ab + (b[1:] - a[1:] * np.hypot(*b[1:]) / np.hypot(*a[1:])) * w**8
    f = lambda k: da_oklab([L, *(ab * k)])
    lo, hi = 0.0, 1.0
    if f(1).max() > 255.01 or f(1).min() < -0.01:
        for _ in range(30):
            m = (lo + hi) / 2
            ok = f(m).max() <= 255.01 and f(m).min() >= -0.01
            lo, hi = (m, hi) if ok else (lo, m)
        return np.clip(f(lo), 0, 255).tolist()
    return np.clip(f(1), 0, 255).tolist()


def marca(c, V, chiave="segno"):
    """the ONLY place where a mark (pen: key 'segno'; lettering: key 'scritta') becomes stronger, for the
    vivid versions of tavolozza.json. c: BGR colour already in the version. In OKLCH: lightness x (1 -
    V[key + '_scuro']), chroma x V[key + '_croma'], hue fixed; out of gamut the chroma is reduced. Without
    the two keys (0 and 1) the colour does not change
    """
    s, k = V.get(chiave + "_scuro", 0.0), V.get(chiave + "_croma", 1.0)
    if s == 0 and k == 1:
        return list(c)
    L, *ab = oklab(c)
    ab = np.array(ab) * k
    L *= 1 - s
    f = lambda t: da_oklab([L, *(ab * t)])
    ok = lambda v: v.min() >= -0.01 and v.max() <= 255.01
    lo, hi = 0.0, 1.0
    if not ok(f(1)):
        for _ in range(30):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if ok(f(m)) else (lo, m)
        return [float(v) for v in np.clip(f(lo), 0, 255)]
    return [float(v) for v in np.clip(f(1), 0, 255)]


def esa(c):
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in c[::-1])
