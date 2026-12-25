"""Cut skeleton: closed polygons attached to the construction lines.

Usage: 81_scheletro.py [diario]
Writes: vector/model/scheletro.json and vector/model/costruzione_aggiunte.json.

The reading (PARTI) gives the round of the vertices by eye and the type of each side; the program finds the exact coordinates.
  H, V    exact horizontal or vertical. With a name after the colon (V:muro) all sides with the same name share the same coordinate.
  O       slanted segment;  G  moulding curve: circular arc between the two vertices, its rise is searched
  H=y     horizontal at a given height (tangent to a known arc)
  V=x     vertical at a given position;  F  segment between two vertices already fixed
  L:id    slanted line of linee_oblique.json, fixed
  denti   row of roof tiles: the toothed upper profile, constant step, is fitted by serie_denti
  K:id    arc already in archi.json, centre and radius fixed
For H and V: the sepia peak across the side is measured (within 0.8 mm), then the construction line passing there is taken (within 0.3 mm);
if there is none, the measure counts and the line goes among the additions. Vertices are the intersections of the sides.
The drawing puts the sepia line on the edge of the piece: the outline is the axis of that line.

"""

import sys, os, json, math

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np, cv2
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "pipeline",
    ),
)
from tavola import R, METODO

cv2.setNumThreads(4)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from letture_scheletro import PARTI
from forme import poligono

_n = cv2.getNumThreads()
from comune import progetto, SCARTO

cv2.setNumThreads(_n)
DI = "diario" in sys.argv
X0, Y0, X1, Y1 = progetto("drawing.skeleton_window_mm")
im = cv2.imread(R + "/work/disegno_colore.png")[
    (Y0 + SCARTO[1]) * 10 : (Y1 + SCARTO[1]) * 10, (X0 + SCARTO[0]) * 10 : (X1 + SCARTO[0]) * 10
]
lg = np.log(np.maximum(im.astype(np.float32), 3))
S = lg[..., 2] - lg[..., 1]
S = S - cv2.GaussianBlur(S, (0, 0), 12)
Dk = -lg.mean(2)
Dk = Dk - cv2.GaussianBlur(Dk, (0, 0), 12)
T = cv2.GaussianBlur(S + 0.25 * np.clip(Dk, 0, 0.3), (0, 0), 1.0)
RUM = float(np.median(np.abs(T))) * 1.48


def leggi(x, y):
    return map_coordinates(
        T, [(np.asarray(y) - Y0) * 10 - 0.5, (np.asarray(x) - X0) * 10 - 0.5], order=1, mode="nearest"
    )


HV = json.load(open(R + "/vector/model/linee_hv.json", encoding="utf8"))
AR = {a["id"]: a for a in json.load(open(R + "/vector/model/archi.json", encoding="utf8"))["archi"]}
LIN = {
    "H": [
        (l["y1"], *sorted((l["x1"], l["x2"])), l["id"])
        for l in HV
        if l["zona"] == "edificio" and l["verso"] == "orizzontale"
    ],
    "V": [
        (l["x1"], *sorted((l["y1"], l["y2"])), l["id"])
        for l in HV
        if l["zona"] == "edificio" and l["verso"] == "verticale"
    ],
}
DD = np.arange(-0.8, 0.801, 0.02)
OB = {l["id"]: l for l in json.load(open(R + "/vector/model/linee_oblique.json", encoding="utf8"))}
AGG = []


def filo(tipo, tratti, c0, nome):
    """shared coordinate of one or more stretches (a, b) of the same line"""
    prof = np.zeros(len(DD))
    tot = 0
    for a, b in tratti:
        a, b = sorted((a, b))
        m = min(0.3, (b - a) / 4)
        t = np.arange(a + m, b - m + 1e-6, 0.1)
        u, d = np.meshgrid(t, c0 + DD)
        prof += np.clip(leggi(u, d) if tipo == "H" else leggi(d, u), -0.05, 0.15).sum(1)
        tot += len(t)
    prof /= max(tot, 1)
    w = prof * np.exp(-(DD**2) / 2 / 0.45**2)
    i = int(np.argmax(w))
    p = c0 + DD[i]
    forza = (prof[i] - np.percentile(prof, 30)) / RUM
    cand = {}
    for c, a, b, idl in LIN[tipo]:
        if abs(c - c0) > 0.8:
            continue
        ov = sum(max(0, min(b, max(t)) - max(a, min(t))) for t in tratti)
        if ov > 0.3:
            k = round(c, 2)
            cand.setdefault(k, [0, []])
            cand[k][0] += ov
            cand[k][1].append(idl)
    vic = [(v[0] * math.exp(-(((k - p) / 0.2) ** 2)), k) for k, v in cand.items() if abs(k - p) <= 0.3]
    if forza > 2.5 and vic:
        k = max(vic)[1]
        r = (k, "costruzione", cand[k][1])
    elif forza > 2.5:
        r = (round(p, 2), "misurata", [])
    elif cand and min(abs(k - c0) for k in cand) <= 0.35:
        k = max((v[0], -abs(k - c0), k) for k, v in cand.items() if abs(k - c0) <= 0.35)[2]
        r = (k, "costruzione", cand[k][1])
    else:
        r = (round(c0, 2), "ricostruita", [])
    if r[1] != "costruzione":
        AGG.append(
            {
                "id": "s%03d" % (len(AGG) + 1),
                "verso": {"H": "orizzontale", "V": "verticale"}[tipo],
                "filo": r[0],
                "tratti": [[round(float(v), 2) for v in sorted(t)] for t in tratti],
                "origine": r[1],
                "contrasto": round(float(forza), 1),
                "per": nome,
            }
        )
    if DI:
        print("%-34s %s letto %.2f picco %.2f (%.1f) -> %.2f %s" % (nome, tipo, c0, p, forza, r[0], r[1]))
    return r


def arco(p, q, f):
    """circle through p and q with rise f (positive to the left of p->q on screen, y down); returns cx, cy, r,
    direction
    """
    p, q = np.array(p, float), np.array(q, float)
    c = np.linalg.norm(q - p)
    f = f if abs(f) > 0.02 else math.copysign(0.02, f or 1)
    r = c * c / 8 / abs(f) + abs(f) / 2
    n = np.array([(q - p)[1], -(q - p)[0]]) / c
    m = (p + q) / 2 + n * math.copysign(1, f) * (abs(f) - r)
    return m[0], m[1], r, 1 if f > 0 else -1


# the moulding stays concave or convex as read
def segno(f0, f):
    return math.copysign(max(f * math.copysign(1, f0), 0.1), f0)


def punti(p, q, f, n=None):
    n = n or max(6, int(np.hypot(q[0] - p[0], q[1] - p[1]) * 10))
    t = np.linspace(0, 1, n)
    if abs(f) < 0.02:
        return p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
    cx, cy, r, s = arco(p, q, f)
    a = math.atan2(p[1] - cy, p[0] - cx)
    d = ((math.atan2(q[1] - cy, q[0] - cx) - a) * s) % (2 * math.pi)
    a = a + s * d * t
    return cx + r * np.cos(a), cy + r * np.sin(a)


def serie_denti(d):
    """roof tiles in a row: n equal steps between x0 and x1; height above the base line from h0 (start of the
    tile) to h1 (end), with a shared drift along the row
    """
    if "y" in d:
        base = lambda x: np.full_like(np.asarray(x, float), d["y"])
    else:
        l = OB[d["linea"]]
        m = (l["y2"] - l["y1"]) / (l["x2"] - l["x1"])
        base = lambda x: l["y1"] + m * (np.asarray(x, float) - l["x1"])

    def der(u, w):
        return np.interp(w, np.linspace(0, 1, len(u) - 4), u[4:])

    def profilo(u, n):
        xs = np.linspace(
            d["x0"] + (0 if d.get("fisso0") else u[0]), d["x1"] + (0 if d.get("fisso1") else u[1]), n + 1
        )
        w = np.linspace(0, 1, n + 1)
        a = base(xs[:-1]) - u[2] - der(u, w[:-1])
        b = base(xs[1:]) - u[3] - der(u, w[1:])
        return xs, a, b

    def bonta(u, n):
        xs, a, b = profilo(u, n)
        t = np.linspace(0.06, 0.94, 24)
        X = xs[:-1, None] + np.diff(xs)[:, None] * t
        Y = a[:, None] + (b - a)[:, None] * t
        r = np.linspace(0.1, 0.9, 6)
        e = (
            leggi(np.repeat(xs[1:-1, None], 6, 1), b[:-1, None] + (a[1:] - b[:-1])[:, None] * r)
            .clip(-0.05, 0.15)
            .mean()
        )
        # the tile is a double line: the outer one counts
        fuori = leggi(X, Y - 0.55).clip(0, 0.15).mean() + leggi(X, Y - 0.9).clip(0, 0.15).mean()
        return leggi(X, Y).clip(-0.05, 0.15).mean() + 0.35 * e - 0.8 * fuori

    best = None
    nd = 6 if d["n"] > 30 else 3
    rng = np.random.default_rng(3)
    for n in range(d["n"] - 2, d["n"] + 3):
        for k in range(14):
            u = np.concatenate(
                [
                    rng.uniform(-0.6, 0.6, 2),
                    [d["h0"] + rng.uniform(-0.4, 0.4), d["h1"] + rng.uniform(-0.4, 0.4)],
                    rng.uniform(-0.3, 0.3, nd),
                ]
            )
            r = minimize(
                lambda v: -bonta(v, n) + 0.02 * max(0, abs(v[0]) - 0.8) + 0.02 * max(0, abs(v[1]) - 0.8),
                u,
                method="Powell",
                options={"maxiter": 12, "xtol": 0.01, "ftol": 1e-5},
            )
            if best is None or r.fun < best[0]:
                best = (r.fun, n, r.x)
    f, n, u = best
    xs, a, b = profilo(u, n)
    print(
        "denti: n %d passo %.3f da %.2f a %.2f, alti %.2f e %.2f, seppia media %.1f volte il rumore"
        % (n, (xs[-1] - xs[0]) / n, xs[0], xs[-1], u[2], u[3], -f / RUM)
    )
    return xs, a, b


# 1. H and V lines, the sides with the same name together (across different parts too)
GR = {}
for pa in PARTI:
    if "denti" in pa:  # the steps become fixed sides, before the rest of the contour
        xs, a, b = serie_denti(pa["denti"])
        D0, D1 = float(xs[0]), float(xs[-1])
        g = []
        for k in range(len(a)):
            g += [(float(xs[k]), float(a[k]), "F"), (float(xs[k + 1]), float(b[k]), "F")]
        # the first tile is partly covered by the slope
        if "testa" in pa["denti"]:
            h = pa["denti"]["testa"]
            g = [(h[0], h[1], "F"), (D0, h[2], "F")] + g
            D0 = h[0]
        r = pa["giro"][1:]
        pa["giro"] = (
            g[:-1]
            + [(D1, float(b[-1]), "V=%.2f" % D1)]
            + [
                (
                    (
                        D1
                        if abs(x - pa["denti"]["x1"]) < 0.01
                        else D0 if abs(x - pa["denti"]["x0"]) < 0.01 else x
                    ),
                    y,
                    ("V=%.2f" % D0) if t[0] == "V" and abs(x - pa["denti"]["x0"]) < 0.01 else t,
                    *z,
                )
                for x, y, t, *z in r
            ]
        )
        pa["dentati"] = len(g)
    v = pa["giro"]
    n = len(v)
    for i, (x, y, t, *z) in enumerate(v):
        x2, y2 = v[(i + 1) % n][:2]
        k = t.split(":")[0].split("=")[0]
        if k in "HV":
            g = t if ":" in t or "=" in t else "%s/%d" % (pa["id"], i)
            e = GR.setdefault(g, {"tipo": k, "tr": [], "c": [], "nome": pa["nome"] if ":" not in t else t})
            e["tr"].append((x, x2) if k == "H" else (y, y2))
            e["c"].append((y + y2) / 2 if k == "H" else (x + x2) / 2)
for g, e in GR.items():
    if "=" in g:
        e["ris"] = (float(g.split("=")[1]), "costruzione", [])
        continue
    l = np.array([abs(a - b) for a, b in e["tr"]])
    e["ris"] = filo(e["tipo"], e["tr"], float(np.average(e["c"], weights=l + 0.01)), e["nome"] + " " + g)

FORME = []
LATI = []
OBLIQUE = []
for pa in PARTI:
    v = pa["giro"]
    n = len(v)
    P = np.array([p[:2] for p in v], float)
    TI = [p[2].split(":")[0].split("=")[0] for p in v]
    FR = [p[3] if len(p) > 3 else 0.0 for p in v]
    fermo = np.zeros((n, 2), bool)
    org = [None] * n
    for i in range(n):
        j = (i + 1) % n
        if TI[i] in "HV":
            c, o, ids = GR[v[i][2] if ":" in v[i][2] or "=" in v[i][2] else "%s/%d" % (pa["id"], i)]["ris"]
            ax = 1 if TI[i] == "H" else 0
            P[i, ax] = P[j, ax] = c
            fermo[i, ax] = fermo[j, ax] = True
            org[i] = o
    # known obliques: the vertex slides in the free direction up to the line
    for i in range(n):
        if TI[i] == "F":
            fermo[i] = fermo[(i + 1) % n] = True
            org[i] = "misurata" if "denti" in pa else "letta"
    for i in range(n):
        if TI[i] == "L":
            l = OB[v[i][2].split(":")[1]]
            m = (l["y2"] - l["y1"]) / (l["x2"] - l["x1"])
            org[i] = "costruzione"
            for j in (i, (i + 1) % n):
                if fermo[j].all():
                    continue
                if fermo[j, 1]:
                    P[j, 0] = l["x1"] + (P[j, 1] - l["y1"]) / m
                else:
                    P[j, 1] = l["y1"] + m * (P[j, 0] - l["x1"])
                fermo[j] = True
    # known arcs: the vertices go on the circle, in the direction left free
    for i in range(n):
        if TI[i] == "K":
            a = AR[v[i][2].split(":")[1]]
            org[i] = "costruzione"
            for j in (i, (i + 1) % n):
                dx, dy = P[j] - (a["cx"], a["cy"])
                if fermo[j, 0] and not fermo[j, 1]:
                    P[j, 1] = a["cy"] + math.copysign(math.sqrt(max(a["raggio"] ** 2 - dx * dx, 0)), dy)
                elif fermo[j, 1] and not fermo[j, 0]:
                    P[j, 0] = a["cx"] + math.copysign(math.sqrt(max(a["raggio"] ** 2 - dy * dy, 0)), dx)
                elif not fermo[j].any():
                    P[j] = (
                        np.array([a["cx"], a["cy"]])
                        + (P[j] - (a["cx"], a["cy"])) / math.hypot(dx, dy) * a["raggio"]
                    )
                fermo[j] = True
    # obliques and mouldings: the free coordinates of the vertices and the rise slide
    P0 = P.copy()
    F0 = FR[:]
    for giro in range(3):
        for i in range(n):
            if TI[i] not in "OG":
                continue
            j = (i + 1) % n
            lib = [(k, ax) for k in (i, j) for ax in (0, 1) if not fermo[k, ax]]
            cur = TI[i] == "G"

            def costo(u):
                Q = P.copy()
                pen = 0
                for (k, ax), d in zip(lib, u):
                    Q[k, ax] = P0[k, ax] + d
                    pen += (d / 0.5) ** 2
                f = segno(F0[i], F0[i] + u[-1]) if cur else 0.0
                if cur:
                    pen += (u[-1] / 0.25) ** 2
                s = leggi(*punti(Q[i], Q[j], f)).clip(-0.05, 0.15).mean()
                for h in ((i - 1) % n, (j) % n):  # the adjacent side, if it is free too, must not get worse
                    if TI[h] in "OG" and h != i:
                        s += 0.5 * leggi(*punti(Q[h], Q[(h + 1) % n], FR[h])).clip(-0.05, 0.15).mean()
                return -s + 0.006 * pen

            m = len(lib) + cur
            if not m:
                continue
            u0 = np.array([P[k, ax] - P0[k, ax] for k, ax in lib] + ([FR[i] - F0[i]] if cur else []))
            best = None
            for sem in [u0] + [
                u0 + d for d in np.random.default_rng(i + 7 * giro).uniform(-0.35, 0.35, (6, m))
            ]:
                r = minimize(
                    costo,
                    sem,
                    method="Nelder-Mead",
                    options={
                        "xatol": 0.01,
                        "fatol": 1e-5,
                        "maxiter": 200,
                        "initial_simplex": np.vstack([sem, sem + np.eye(m) * 0.15]),
                    },
                )
                if best is None or r.fun < best.fun:
                    best = r
            u = np.clip(best.x, -0.8, 0.8)
            for (k, ax), d in zip(lib, u):
                P[k, ax] = P0[k, ax] + d
            if cur:
                FR[i] = segno(F0[i], F0[i] + u[-1])
    P = np.round(P, 2)
    cm = [["M", *P[0].tolist()]]
    for i in range(n):
        j = (i + 1) % n
        q = P[j].tolist()
        if TI[i] == "K":
            a = AR[v[i][2].split(":")[1]]
            s = v[i][3]
            c = ["A", a["cx"], a["cy"], a["raggio"], s, *q]
            # centre computed again so that the rounded vertices lie exactly on the circle
            h = math.hypot(*(P[j] - P[i])) / 2
            mx, my = (P[i] + P[j]) / 2
            w = np.array([a["cx"] - mx, a["cy"] - my])
            w = w / np.linalg.norm(w) * math.sqrt(max(a["raggio"] ** 2 - h * h, 0))
            c[1:4] = [round(mx + w[0], 4), round(my + w[1], 4), round(a["raggio"], 4)]
            cm.append(c)
            fr = None
            xx, yy = None, None
        elif TI[i] == "G" and abs(FR[i]) >= 0.02:
            cx, cy, r, s = arco(P[i], P[j], FR[i])
            cm.append(["A", round(cx, 4), round(cy, 4), round(r, 4), s, *q])
        elif j:
            cm.append(["L", *q])
        if TI[i] in "OG":
            val = float(leggi(*punti(P[i], P[j], FR[i] if TI[i] == "G" else 0)).mean()) / RUM
            org[i] = "misurata" if val > 1.5 else "ricostruita"
            AGG.append(
                {
                    "id": "s%03d" % (len(AGG) + 1),
                    "verso": "obliqua" if TI[i] == "O" else "arco",
                    "da": P[i].tolist(),
                    "a": q,
                    "freccia": round(float(FR[i]), 3) if TI[i] == "G" else 0,
                    "origine": org[i],
                    "contrasto": round(val, 1),
                    "per": pa["nome"],
                }
            )
    if cm[-1][0] == "A" and cm[-1][-2:] != cm[0][1:]:
        cm.append(["L", *cm[0][1:]])
    cm.append(["Z"])
    f = {
        "id": pa["id"],
        "tipo": pa["tipo"],
        "nome": pa["nome"],
        "classe": pa.get("classe", "sezione"),
        "z": 55 if pa["tipo"] == "legno" else 60,
        "penna": "sezione",
        "contorno": cm,
        "fori": [],
    }
    f["parti"] = pa.get("parti", [])
    f["lati_ricostruiti"] = [
        [P[i].tolist(), P[(i + 1) % n].tolist()]
        for i in range(n)
        if org[i] == "ricostruita" or (len(v[i]) > 4 and v[i][4] == "ric")
    ]
    f["origine_lati"] = {
        k: org.count(k) for k in ("costruzione", "misurata", "letta", "ricostruita") if org.count(k)
    }
    pol = poligono(f)
    f["area_mm2"] = round(pol.area, 1)
    print(
        "%-22s vertici %3d  lati %s  area %.0f  valido %s"
        % (f["id"], n, f["origine_lati"], pol.area, pol.is_valid)
    )
    if not pol.is_valid:
        from shapely.validation import explain_validity

        print("   ", explain_validity(pol))
    FORME.append(f)
from letture_scheletro import ESCLUSI

json.dump(
    {
        "unita": "mm, assi del disegno, y in giu'",
        "nota": "generato da pipeline/81_scheletro.py; il contorno e' l'asse della linea seppia; il terreno e' in 'terreno' perche' sotto sfuma e il bordo basso e' una scelta",
        "forme": [f for f in FORME if f["tipo"] not in ("terreno", "legno")],
        "sezionati_in_legno": [f for f in FORME if f["tipo"] == "legno"],
        "terreno": [f for f in FORME if f["tipo"] == "terreno"],
        "esclusi": ESCLUSI,
    },
    open(R + "/vector/model/scheletro.json", "w", encoding="utf8"),
    indent=1,
    ensure_ascii=False,
)
json.dump(
    {"unita": "mm", "linee": AGG},
    open(R + "/vector/model/costruzione_aggiunte.json", "w", encoding="utf8"),
    indent=1,
    ensure_ascii=False,
)
print(
    "aggiunte",
    {k: sum(a["verso"] == k for a in AGG) for k in ("orizzontale", "verticale", "obliqua", "arco")},
    "di cui ricostruite",
    sum(a["origine"] == "ricostruita" for a in AGG),
)
