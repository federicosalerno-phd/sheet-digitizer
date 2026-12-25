"""Cleaning around the arcs, junctions up to 0.8 mm and count of the free ends.

Usage: 56_estremi.py [MODEL_FOLDER]    (after 44 and 55, once on each output of 44)
Reads and rewrites: vector/model/linee_hv.json, linee_oblique.json (the copy before this step stays in
work/prima_56/). Writes: work/estremi_liberi.json
Lines get longer or shorter only along their own axis: the shared coordinate never changes.
"""

import sys, os, shutil

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "pipeline",
    ),
)
from ricalco import *
from collections import Counter

D = sys.argv[1] if len(sys.argv) > 1 else "vector/model/"
GAP = 0.8
EPS = 0.015
os.makedirs("work/prima_56", exist_ok=True)
for n in ("linee_hv.json", "linee_oblique.json"):
    shutil.copy(D + n, "work/prima_56/" + n)
hv, ob, AR = (
    json.load(open(D + "linee_hv.json")),
    json.load(open(D + "linee_oblique.json")),
    json.load(open(D + "archi.json"))["archi"],
)
sq = json.load(open(D + "squadratura.json"))
C = Counter()
P = lambda s, k: np.array([s["x" + k], s["y" + k]], float)
lung = lambda s: float(np.hypot(*(P(s, "2") - P(s, "1"))))
m2 = lambda s: (P(s, "1") + P(s, "2")) / 2


def d_arco(a, Q):
    """distance of the points from the arc (inside its angle; outside, from the end)"""
    Q = np.atleast_2d(Q)
    v = Q - (a["cx"], a["cy"])
    t = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    d = np.abs(np.hypot(*v.T) - a["raggio"])
    dentro = ((t - a["a1"]) % 360) <= a["a2"] - a["a1"] + 1e-6
    e = np.min([np.hypot(*(Q - q).T) for q in capi(a)], 0)
    return np.where(dentro, d, e)


def capi(a):
    return [
        np.array(
            [a["cx"] + a["raggio"] * np.cos(np.radians(t)), a["cy"] + a["raggio"] * np.sin(np.radians(t))]
        )
        for t in (a["a1"], a["a2"])
    ]


# 1. straight pieces that stood in place of an arc
def sopra_arco(s):
    if s.get("serie") or lung(s) > 32:
        return False
    Q = P(s, "1") + np.linspace(0, 1, 15)[:, None] * (P(s, "2") - P(s, "1"))
    d = np.min([d_arco(a, Q) for a in AR], 0)
    return d.mean() < 0.5 and (d.max() < 1.3 or np.quantile(d, 0.8) < 0.6)


for L in (hv, ob):
    n = len(L)
    L[:] = [s for s in L if not sopra_arco(s)]
    C["tolte sopra un arco"] += n - len(L)
# 2. boxes: in the fields and on the sills the obliques are shadow edges or grain, and so are the short
# horizontals
IN = (
    lambda s: (
        410 < min(s["x1"], s["x2"])
        and max(s["x1"], s["x2"]) < 621.8
        or 639.4 < min(s["x1"], s["x2"])
        and max(s["x1"], s["x2"]) < 669.2
    )
    and 460.8 < m2(s)[1] < 598
)
CAMPO = lambda y: 463 < y < 488.6 or 507.2 < y < 535.6 or 554.2 < y < 580.2
n = len(ob)
ob[:] = [s for s in ob if not IN(s)]
C["oblique tolte nei palchi"] = n - len(ob)
n = len(hv)
hv[:] = [s for s in hv if not (s["id"][0] == "o" and IN(s) and CAMPO(s["y1"]) and lung(s) < 25)]
C["orizzontali corte tolte nei campi dei palchi"] = n - len(hv)
# 3. short obliques inside the roof structure, nearly vertical or nearly horizontal: they are in fact
# verticals
for s in list(ob):
    d = np.abs(P(s, "2") - P(s, "1"))
    g = np.degrees(np.arctan2(min(d), max(d)))
    if g < 6 and lung(s) < 8 and s["zona"] == "edificio" and 330 < m2(s)[0] < 676 and 287 < m2(s)[1] < 304.8:
        i = 0 if d[0] < d[1] else 1
        v = round(float(m2(s)[i]), 2)
        s["xy"[i] + "1"] = s["xy"[i] + "2"] = v
        s["id"] = ("v" if i == 0 else "o") + s["id"][1:] + "b"
        s["verso"] = "verticale" if i == 0 else "orizzontale"
        s.pop("angolo", None)
        s.pop("famiglia", None)
        s["filo"] = None
        ob.remove(s)
        hv.append(s)
        C["oblique raddrizzate"] += 1
# 3b. duplicates: two parallels closer than 0.31 mm that overlap are the same line (the closest real double
# lines are 0.54 apart): the position of the series is kept, otherwise that of the longer one, over the union
# of the two strokes; whatever ended on the other one follows
for o in "ov":
    i = 0 if o == "o" else 1
    c, e = "yx"[i], "xy"[i]
    rifai = True
    while rifai:
        rifai = False
        L = sorted([s for s in hv if s["id"][0] == o and s["zona"] != "scala"], key=lambda s: s[c + "1"])
        for h, s in enumerate(L):
            for z in L[h + 1 :]:
                if z[c + "1"] - s[c + "1"] > 0.31:
                    break
                if z["zona"] != s["zona"] or min(s[e + "2"], z[e + "2"]) - max(s[e + "1"], z[e + "1"]) < 0.3:
                    continue
                a, b = sorted((s, z), key=lambda q: (bool(q.get("serie")), lung(q)), reverse=True)
                v0, v1 = b[c + "1"], a[c + "1"]
                lo, hi = b[e + "1"] - 0.03, b[e + "2"] + 0.03
                for q in hv + ob:
                    if q is a or q is b or q["id"][0] == o:
                        continue
                    for k in "12":
                        if abs(q[c + k] - v0) < 0.02 and lo < q[e + k] < hi:
                            q[c + k] = v1
                a[e + "1"], a[e + "2"] = min(a[e + "1"], b[e + "1"]), max(a[e + "2"], b[e + "2"])
                hv.remove(b)
                C["doppioni fusi"] += 1
                rifai = True
                break
            if rifai:
                break


# 3c. if the merge moved (by less than 0.35 mm) the vertical on which an arc ended, the angle of the end
# follows it: radius and centre do not change
def segui(AR, hv):
    n = 0
    for a in AR:
        for k, q in zip(("a1", "a2"), capi(a)):
            if any(b is not a and min(np.hypot(*(q - r)) for r in capi(b)) < 0.02 for b in AR):
                continue
            L = [
                (abs(s["x1"] - q[0]), s["x1"])
                for s in hv
                if s["id"][0] == "v" and s["zona"] == a["zona"] and s["y1"] - 0.1 < q[1] < s["y2"] + 0.1
            ]
            if (
                not L
                or not 0.01 < min(L)[0] < 0.35
                or any(
                    s["id"][0] == "o" and abs(s["y1"] - q[1]) < 0.02 and s["x1"] - 0.1 < q[0] < s["x2"] + 0.1
                    for s in hv
                )
            ):
                continue
            c = (min(L)[1] - a["cx"]) / a["raggio"]
            if abs(c) >= 1:
                continue
            t = np.degrees(np.arccos(c))
            t = min((t + 360 * j for j in (-1, 0, 1)), key=lambda v: abs(v - a[k]))
            u = np.degrees(-np.arccos(c))
            u = min((u + 360 * j for j in (-1, 0, 1, 2)), key=lambda v: abs(v - a[k]))
            a[k] = round(float(min((t, u), key=lambda v: abs(v - a[k]))), 4)
            n += 1
    return n


C["capi d'arco riportati sulla linea"] = segui(AR, hv)
if C["capi d'arco riportati sulla linea"]:
    M_ = json.load(open(D + "archi.json"))
    M_["archi"] = AR
    json.dump(M_, open(D + "archi.json", "w"), indent=1)
T = hv + ob
ax = lambda s: 0 if s["id"][0] == "o" else 1  # coordinate that runs along the line


def metti(s, k, p):
    """moves the end k along the axis of the line"""
    if s["id"][0] == "i":
        s["x" + k], s["y" + k] = round(float(p[0]), 3), round(float(p[1]), 3)
    else:
        s["xy"[ax(s)] + k] = round(float(p[ax(s)]), 3)


# 4. ends of the arcs: the line on which the arc starts reaches that point (and no further, if it meets
# nothing else within 1.5 mm); the lines that end against an arc end on the arc
CAPI = [
    (a, q)
    for a in AR
    for q in capi(a)
    if not any(b is not a and min(np.hypot(*(q - r)) for r in capi(b)) < 0.02 for b in AR)
]
for a, q in CAPI:
    for s in hv:
        i = ax(s)
        if s["zona"] != a["zona"] or abs(P(s, "1")[1 - i] - q[1 - i]) > 0.06:
            continue
        e = {k: abs(P(s, k)[i] - q[i]) for k in "12"}
        k = min(e, key=e.get)
        lo, hi = sorted((P(s, "1")[i], P(s, "2")[i]))
        if (
            0.01
            < e[k]
            < (
                4.5
                if not lo < q[i] < hi
                else (
                    3.6
                    if not any(
                        ax(z) != i
                        and abs(P(z, "1")[i] - P(s, k)[i]) < 0.02
                        and min(P(z, "1")[1 - i], P(z, "2")[1 - i]) - 0.02
                        < q[1 - i]
                        < max(P(z, "1")[1 - i], P(z, "2")[1 - i]) + 0.02
                        for z in hv
                        if z is not s
                    )
                    else 0.8
                )
            )
        ):
            metti(s, k, q)
            C["linee portate al capo di un arco"] += 1
for s in T:
    for k, o in ("12", "21"):
        p, r = P(s, k), P(s, o)
        u = (p - r) / max(np.hypot(*(p - r)), 1e-9)
        for a in AR:
            if d_arco(a, p)[0] < 0.01 or d_arco(a, p)[0] > 1.6:
                continue
            w = p - (a["cx"], a["cy"])
            b = w @ u
            q = b * b - (w @ w - a["raggio"] ** 2)
            if q < 0:
                continue
            t = min((-b - np.sqrt(q), -b + np.sqrt(q)), key=abs)
            if abs(t) < 1.3 and d_arco(a, p + t * u)[0] < 0.02 and np.hypot(*(p + t * u - r)) > 0.8:
                metti(s, k, p + t * u)
                C["capi portati su un arco"] += 1
# 5. junctions
RET = [
    dict(id="q", x1=a[i], y1=a[j], x2=a[k], y2=a[l], zona="*")
    for z in ("sottile", "spessa")
    for a in [sq[z]["asse"]]
    for i, j, k, l in ((0, 1, 2, 1), (0, 3, 2, 3), (0, 1, 0, 3), (2, 1, 2, 3))
]


def griglia(T):
    A = np.array([[s["x1"], s["y1"], s["x2"], s["y2"]] for s in T + RET])
    return A


def d_seg(A, p):
    d = A[:, 2:] - A[:, :2]
    L2 = np.maximum((d * d).sum(1), 1e-12)
    t = np.clip(((p - A[:, :2]) * d).sum(1) / L2, 0, 1)
    return np.hypot(*(A[:, :2] + t[:, None] * d - p).T)


def libero(A, i, p):
    d = d_seg(A, p)
    d[i] = 9
    return d.min() > EPS and (not AR or min(d_arco(a, p)[0] for a in AR) > EPS)


def liberi(T):
    A = griglia(T)
    return [(i, k) for i, s in enumerate(T) for k in "12" if libero(A, i, P(s, k))]


S20 = [np.load("work/" + n, mmap_mode="r") for n in ("sep20.npy", "scu20.npy")]


def traccia(p, q, larg=0.35):
    """share of the path p -> q that carries a line (centre darker than both sides at 0.35 mm), in the best
    channel, in steps of 0.5 mm
    """
    L = np.hypot(*(q - p))
    u = (q - p) / L
    n = np.array([-u[1], u[0]])
    t = np.arange(0.05, L, 0.05)
    e = np.arange(-0.6, 0.601, 0.05)
    X = p[0] + t[:, None] * u[0] + e * n[0]
    Y = p[1] + t[:, None] * u[1] + e * n[1]
    x, y = (X + SCARTO[0]) * 20 - 0.5, (Y + SCARTO[1]) * 20 - 0.5
    a, b, c, d = int(y.min()) - 2, int(y.max()) + 3, int(x.min()) - 2, int(x.max()) + 3
    if a < 0 or c < 0 or b > S20[0].shape[0] or d > S20[0].shape[1] or len(t) < 3:
        return 0.0
    m = 0.0
    for M in S20:
        Z = cv2.remap(
            np.minimum(np.asarray(M[a:b, c:d], np.float32) / 100, 12),
            (x - c).astype(np.float32),
            (y - a).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        g = 0
        for ix in np.array_split(np.arange(len(t)), max(1, int(round(L / 0.5)))):
            f = cv2.GaussianBlur(Z[ix].mean(0)[None], (0, 0), 1.3)[0]
            r = f - np.maximum(np.roll(f, 7), np.roll(f, -7))
            g += len(ix) * (r[8:17].max() > 1.0)
        m = max(m, g / len(t))
    return m


def forza(p, q):
    """median contrast in the sepia channel along p -> q, in steps of 0.5 mm (the graphite grain stays below
    1)
    """
    L = np.hypot(*(q - p))
    u = (q - p) / L
    n = np.array([-u[1], u[0]])
    t = np.arange(0.05, L, 0.05)
    e = np.arange(-0.6, 0.601, 0.05)
    X = p[0] + t[:, None] * u[0] + e * n[0]
    Y = p[1] + t[:, None] * u[1] + e * n[1]
    x, y = (X + SCARTO[0]) * 20 - 0.5, (Y + SCARTO[1]) * 20 - 0.5
    a, b, c, d = int(y.min()) - 2, int(y.max()) + 3, int(x.min()) - 2, int(x.max()) + 3
    if a < 0 or c < 0 or b > S20[0].shape[0] or d > S20[0].shape[1] or len(t) < 3:
        return 0.0, 0.0
    Z = cv2.remap(
        np.minimum(np.asarray(S20[0][a:b, c:d], np.float32) / 100, 12),
        (x - c).astype(np.float32),
        (y - a).astype(np.float32),
        cv2.INTER_LINEAR,
    )
    g = []
    for ix in np.array_split(np.arange(len(t)), max(1, int(round(L / 0.5)))):
        f = cv2.GaussianBlur(Z[ix].mean(0)[None], (0, 0), 1.3)[0]
        r = f - np.maximum(np.roll(f, 7), np.roll(f, -7))
        g.append(r[9:16].max())
    return float(np.median(g)), float((np.array(g) > 1.0).mean())


def incroci(A, i, p, u, lo, hi):
    """lines and arcs met by the half-line p + t u with lo < t < hi: ordered list of (t, index)"""
    o = []
    d = A[:, 2:] - A[:, :2]
    L = np.maximum(np.hypot(*d.T), 1e-9)
    d = d / L[:, None]
    den = u[0] * d[:, 1] - u[1] * d[:, 0]
    w = A[:, :2] - p
    with np.errstate(all="ignore"):
        t = (w[:, 0] * d[:, 1] - w[:, 1] * d[:, 0]) / den
        v = (w[:, 0] * u[1] - w[:, 1] * u[0]) / den
    ok = (np.abs(den) > 0.25) & (t > lo) & (t < hi) & (v > -0.05) & (v < L + 0.05)
    ok[i] = False
    o += [(float(t[j]), int(j)) for j in np.flatnonzero(ok)]
    for a in AR:
        k = p - (a["cx"], a["cy"])
        b = k @ u
        q = b * b - (k @ k - a["raggio"] ** 2)
        if q >= 0:
            o += [
                (float(z), -1)
                for z in (-b - np.sqrt(q), -b + np.sqrt(q))
                if lo < z < hi and d_arco(a, p + z * u)[0] < 0.02
            ]
    return sorted(o)


prima = len(liberi(T))
print("estremi", 2 * len(T), "liberi prima delle giunzioni", prima)
for giro in range(4):
    mossi = 0
    for i, k in liberi(T):
        s = T[i]
        A = griglia(T)
        p, r = P(s, k), P(s, "2" if k == "1" else "1")
        if not libero(A, i, p):
            continue
        u = (p - r) / np.hypot(*(p - r))
        best = None
        vic = np.flatnonzero(
            (np.minimum(A[:, 0], A[:, 2]) < p[0] + 2)
            & (np.maximum(A[:, 0], A[:, 2]) > p[0] - 2)
            & (np.minimum(A[:, 1], A[:, 3]) < p[1] + 2)
            & (np.maximum(A[:, 1], A[:, 3]) > p[1] - 2)
        )
        for j in vic:
            if j == i:
                continue
            a, b = A[j, :2], A[j, 2:]
            d = b - a
            L = np.hypot(*d)
            d = d / L
            den = u[0] * d[1] - u[1] * d[0]
            if abs(den) < 0.25:
                continue
            # p + t u = a + v d
            w = a - p
            t = (w[0] * d[1] - w[1] * d[0]) / den
            v = (w[0] * u[1] - w[1] * u[0]) / den
            fuori = max(0, -v, v - L)
            if abs(t) > GAP or fuori > GAP or t < 0 and np.hypot(*(p + t * u - r)) < 0.8:
                continue
            # the other one misses the crossing: it is extended only if its end was free too (L-shaped corner)
            if fuori > 0.01 and (j >= len(T) or not (libero(A, j, a if v < 0 else b))):
                continue
            c = abs(t) + 1.5 * fuori + (0.15 if t < 0 else 0)
            if best is None or c < best[0]:
                best = (c, j, t, v, fuori, L)
        if best is None:
            continue
        _, j, t, v, fuori, L = best
        q = p + t * u
        metti(s, k, q)
        mossi += 1
        if fuori > 0.01:
            metti(T[j], "1" if v < 0 else "2", q)
            C["angoli chiusi a L"] += 1
    C["capi agganciati"] += mossi
    if not mossi:
        break


# 5b. two aligned pieces (within 0.35 mm) of the same line with a gap up to 45 mm where the trace can still be
# read: a single line, at the position of the longer piece
def fondi(a, b, c, e):
    v0, v1 = b[c + "1"], a[c + "1"]
    lo, hi = b[e + "1"] - 0.03, b[e + "2"] + 0.03
    for q in T:
        if q is a or q is b or q["id"][0] == a["id"][0]:
            continue
        for k in "12":
            if abs(q[c + k] - v0) < 0.02 and lo < q[e + k] < hi:
                q[c + k] = v1
    a[e + "1"], a[e + "2"] = min(a[e + "1"], b[e + "1"]), max(a[e + "2"], b[e + "2"])
    T.remove(b)


rifai = True
while rifai:
    rifai = False
    FL = {(id(T[i]), k) for i, k in liberi(T)}
    for s in T:
        if (
            s["id"][0] == "i"
            or s["zona"] in ("scala", "tabella")
            or s.get("serie") not in (None, "cornici")
            or (id(s), "2") not in FL
        ):
            continue
        c, e = ("y", "x") if s["id"][0] == "o" else ("x", "y")
        for z in T:
            if (
                z is s
                or z["id"][0] != s["id"][0]
                or z["zona"] != s["zona"]
                or z.get("serie") not in (None, "cornici")
                or abs(z[c + "1"] - s[c + "1"]) > 0.35
                or not 0.05 < z[e + "1"] - s[e + "2"] < 45
            ):
                continue
            p, q = P(s, "2").copy(), P(z, "1").copy()
            i = 0 if e == "x" else 1
            p[1 - i] = q[1 - i] = (p[1 - i] + q[1 - i]) / 2
            if traccia(p, q) > 0.65 and forza(p, q)[1] > 0.55:
                a, b = sorted((s, z), key=lambda w: (bool(w.get("serie")), lung(w)), reverse=True)
                fondi(a, b, c, e)
                C["pezzi allineati uniti"] += 1
                rifai = True
                break
        if rifai:
            break
# 6. a free end goes on to the next line if there is a real trace underneath (up to 25 mm), or goes back to
# the last crossing if there is nothing beyond (up to 2.5 mm)
for giro in range(3):
    mossi = 0
    for i, k in liberi(T):
        s = T[i]
        A = griglia(T)
        p, r = P(s, k), P(s, "2" if k == "1" else "1")
        L0 = np.hypot(*(p - r))
        if s.get("serie") in ("palchi, stipiti", "travicelli sotto i coppi") or not libero(A, i, p):
            continue
        u = (p - r) / L0
        av = incroci(A, i, p, u, 0.02, 25)
        ind = [z for z in incroci(A, i, p, u, -min(2.5, L0 - 0.8), -0.02)] if L0 > 1.5 else []
        if av and traccia(p, p + av[0][0] * u) >= (0.6 if av[0][0] < 3 else 0.7):
            metti(s, k, p + av[0][0] * u)
            C["prolungati sulla traccia"] += 1
            mossi += 1
            continue
        if ind and traccia(p + ind[-1][0] * u, p) < 0.5:
            metti(s, k, p + ind[-1][0] * u)
            C["sporgenze tolte"] += 1
            mossi += 1
    if not mossi:
        break
# 6b. missing end pieces: from a free end a printed line that was never read leaves sideways, up to another
# free end or to the next line (20 mm at most); it is added if the sepia trace covers 85% of it with a median
# contrast above 1.6
nuove = []
for giro in range(2):
    FL = liberi(T)
    for i, k in FL:
        s = T[i]
        if (
            s["id"][0] == "i"
            or s["zona"] in ("tabella", "scala")
            or s.get("serie") in ("palchi, stipiti", "travicelli sotto i coppi", "corsi del muro")
        ):
            continue
        A = griglia(T)
        p, r = P(s, k), P(s, "2" if k == "1" else "1")
        if not libero(A, i, p):
            continue
        j = ax(s)
        u = np.zeros(2)
        u[j] = np.sign(p[j] - r[j])
        best = None
        for sg in (-1, 1):
            v = np.zeros(2)
            v[1 - j] = sg
            for t in np.arange(-0.6, 0.85, 0.1):
                q = p + t * u
                av = [z for z in incroci(A, i, q, v, 0.6, 20)]
                alt = [
                    (sg * (P(T[m], h)[1 - j] - q[1 - j]), m, h)
                    for m, h in FL
                    if m != i
                    and T[m]["id"][0] == s["id"][0]
                    and abs(P(T[m], h)[j] - q[j]) < 0.7
                    and 0.6 < sg * (P(T[m], h)[1 - j] - q[1 - j]) < 20
                ]
                c = ([(av[0][0], None, None)] if av else []) + (
                    [min(alt)] if alt and (not av or min(alt)[0] < av[0][0] + 0.1) else []
                )
                for L, m, h in c:
                    f, g = forza(q, q + L * v)
                    if g >= 0.85 and f > 1.6 and (best is None or f * (1 - 0.2 * abs(t)) > best[0]):
                        best = (f * (1 - 0.2 * abs(t)), q, q + L * v, m, h, g)
        if best is None:
            continue
        qa, qb = sorted((best[1][1 - j], best[2][1 - j]))
        gia = (
            (np.abs(A[:, j] - best[1][j]) < 0.45)
            & (np.abs(A[:, j + 2] - best[1][j]) < 0.45)
            & (
                np.minimum(A[:, [1 - j, 3 - j]].max(1), qb) - np.maximum(A[:, [1 - j, 3 - j]].min(1), qa)
                > 0.5 * (qb - qa)
            )
        )
        if gia.any():
            continue  # the line already exists
        f, q, e, m, h, g = best
        o = "o" if j == 1 else "v"
        a, b = (q, e) if q[1 - j] < e[1 - j] else (e, q)
        n_ = dict(
            id="%sn%04d" % (o, len(nuove)),
            zona=s["zona"],
            x1=round(float(a[0]), 3),
            y1=round(float(a[1]), 3),
            x2=round(float(b[0]), 3),
            y2=round(float(b[1]), 3),
            spessore=s["spessore"],
            larghezza_letta=None,
            colore="seppia",
            scarto_rms=None,
            scarto_medio=None,
            contrasto=round(f, 1),
            appoggio=round(g, 2),
            pezzi=1,
            verso="orizzontale" if o == "o" else "verticale",
            filo=None,
            aggiunta="testata",
        )
        metti(s, k, q)
        T.append(n_)
        nuove.append(n_)
        C["testate aggiunte"] += 1
        if m is not None:
            metti(T[m], h, e)
# short end pieces (< 1.8 mm) outside the key section: between two close fillets the contrast comes from the
# fillets themselves, so a vertical stays only if it continues another vertical; plus six removed by eye on
# the check sheet
OCCHIO = [
    (190.4, 575.95),
    (513.5, 606.95),
    (515.7, 606.95),
    (591.9, 618.65),
    (774.5, 401.15),
    (811.7, 625.15),
    (616.2, 451.0),
]


def cattiva(s):
    if not s.get("aggiunta") or s["zona"] == "chiave":
        return False
    x, y = (s["x1"] + s["x2"]) / 2, (s["y1"] + s["y2"]) / 2
    if any(np.hypot(x - a, y - b) < 0.5 for a, b in OCCHIO):
        return True
    if s["id"][0] != "v" or lung(s) > 1.8:
        return False
    return not any(
        z is not s
        and z["id"][0] == "v"
        and not z.get("aggiunta")
        and abs(z["x1"] - x) < 0.3
        and min(abs(z["y1"] - s["y2"]), abs(z["y2"] - s["y1"])) < 0.3
        for z in T
    )


n = len(T)
T = [s for s in T if not cattiva(s)]
C["testate scartate"] += n - len(T)
n = len(T)
T = [
    s
    for s in T
    if s["id"][0] != "i"
    or s.get("serie")
    or lung(s) > 6
    or abs(s["x1"] - s["x2"]) > 0.2 * abs(s["y1"] - s["y2"])
    or not any(
        z["id"][0] == "v"
        and abs(z["x1"] - (s["x1"] + s["x2"]) / 2) < 0.7
        and min(z["y1"], z["y2"]) < min(s["y1"], s["y2"]) + 0.8
        and max(z["y1"], z["y2"]) > max(s["y1"], s["y2"]) - 0.8
        for z in T
    )
]
C["oblique doppie di una verticale, tolte"] += n - len(T)
# 7. pieces detached from everything (two free ends) with no trace that supports them, and duplicates within
# 0.45 mm of a longer line that covers them
B = Counter(i for i, _ in liberi(T))
via = set()
A = griglia(T)
for i, s in enumerate(T):
    if s.get("serie") or s["zona"] in ("tabella", "scala"):
        continue
    if B[i] and not s.get("aggiunta") and lung(s) < 60:
        t = traccia(P(s, "1"), P(s, "2"))
        f, g = forza(P(s, "1"), P(s, "2"))
        if t < 0.5 and g < 0.5:
            via.add(i)
            C["con un capo libero e traccia sotto meta', tolti"] += 1
            continue
    if B[i] == 2 and lung(s) < 12:
        t = traccia(P(s, "1"), P(s, "2"))
        if t < 0.75:
            via.add(i)
            C["pezzi staccati senza traccia, tolti"] += 1
            continue
    if B[i] and s["id"][0] != "i":
        j = ax(s)
        lo, hi = sorted((P(s, "1")[j], P(s, "2")[j]))
        c = P(s, "1")[1 - j]
        q = A[:, [j, j + 2]]
        same = (np.abs(A[:, 1 - j] - c) < 0.45) & (np.abs(A[:, 3 - j] - c) < 0.45)
        same[i] = False
        for m in np.flatnonzero(same):
            if (
                m < len(T)
                and m not in via
                and min(hi, q[m].max()) - max(lo, q[m].min()) > 0.85 * (hi - lo)
                and q[m].max() - q[m].min() > hi - lo
            ):
                via.add(i)
                C["doppioni tolti"] += 1
                break
T = [s for i, s in enumerate(T) if i not in via]
n = len(T)
T = [s for s in T if lung(s) > 0.3]
C["ridotte a nulla"] = n - len(T)
hv, ob = [s for s in T if s["id"][0] != "i"], [s for s in T if s["id"][0] == "i"]
json.dump(hv, open(D + "linee_hv.json", "w"))
json.dump(ob, open(D + "linee_oblique.json", "w"))
# 8. list of the free ends, with what lies nearby
A = griglia(T)
LIB = []
Mt = cv2.imread("work/tratti.png", 0)
OMB = json.load(open("work/ombre_da_fare.json"))["bordi"]
Ob = np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in OMB])
dt = cv2.distanceTransform((Mt == 0).astype(np.uint8), cv2.DIST_L2, 5) / 10
from importlib import import_module

MANO = import_module("43_oblique").LIBERE
for i, k in liberi(T):
    s = T[i]
    p, r = P(s, k), P(s, "2" if k == "1" else "1")
    u = (p - r) / np.hypot(*(p - r))
    d = d_seg(A, p)
    d[i] = 9
    t = np.arange(0.3, 3, 0.1)
    q = np.round((p + t[:, None] * u + SCARTO) * 10 - 0.5).astype(int)
    q[:, 0] = q[:, 0].clip(0, Mt.shape[1] - 1)
    q[:, 1] = q[:, 1].clip(0, Mt.shape[0] - 1)
    cont = float((dt[q[:, 1], q[:, 0]] < 0.15).mean())
    k0 = (
        "curva a mano libera"
        if s.get("serie") == "travicelli sotto i coppi" and k == "1"
        else (
            "bordo d'ombra"
            if s.get("serie") == "palchi, stipiti" or len(Ob) and d_seg(Ob, p).min() < 0.8
            else (
                "zona a mano libera"
                if any(a <= p[0] <= c and b <= p[1] <= e for a, b, c, e in MANO)
                else (
                    "il tratto prosegue"
                    if cont > 0.6
                    else "vicino a un'altra linea" if d.min() < 2 else "nel vuoto"
                )
            )
        )
    )
    LIB.append(
        dict(
            id=s["id"],
            capo=int(k),
            x=round(float(p[0]), 2),
            y=round(float(p[1]), 2),
            zona=s["zona"],
            serie=s.get("serie"),
            lunghezza=round(lung(s), 2),
            piu_vicina_mm=round(float(min(d.min(), 9)), 2),
            tratto_oltre=round(cont, 2),
            motivo=k0,
        )
    )
json.dump(
    dict(
        estremi=2 * len(T),
        liberi_prima=prima,
        liberi=len(LIB),
        motivi=Counter(z["motivo"] for z in LIB),
        zone=Counter(z["zona"] for z in LIB),
        elenco=LIB,
    ),
    open("work/estremi_liberi.json", "w"),
    indent=1,
)
print(dict(C))
print(
    "segmenti",
    len(T),
    "estremi",
    2 * len(T),
    "liberi",
    len(LIB),
    dict(Counter(z["motivo"] for z in LIB)),
    dict(Counter(z["zona"] for z in LIB)),
)
