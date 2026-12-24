"""True union and difference of closed shapes, keeping the primitives (lines, arcs, cubics).
unisci([(contour, holes), ...], meno=[(contour, holes), ...]) -> [(contour, holes), ...] in the paths of
the library (70_elementi.py).
Every primitive is split at the intersection points (found on the dense polyline, refined with Newton on
the true curve); the pieces that have the interior on one side only are kept and sewn into rings.
If the area does not match (0.1%) or a ring does not close: ErroreFusione. There is no fallback.
"""

import math
import numpy as np
from scipy.spatial import cKDTree

# mm: points to be considered the same; distance of the test points on the two sides of a piece
TOL, SCARTO = 4e-3, 3e-3


class ErroreFusione(Exception):
    pass


def prim(c):
    """path -> primitives ("L", p, q) | ("C", p, a, b, q) | ("A", centre, r, angle, sweep)"""
    o = []
    p = np.array(c[0][1:], float)
    z = p
    for k in c[1:]:
        q = np.array(k[-2:], float)
        if np.hypot(*(q - p)) < 1e-6:
            continue
        if k[0] == "L":
            o.append(("L", p, q))
        elif k[0] == "C":
            o.append(("C", p, np.array(k[1:3], float), np.array(k[3:5], float), q))
        else:
            r, g, v = k[1:4]
            h = q - p
            L = np.hypot(*h)
            r = max(r, L / 2)
            m = (p + q) / 2 + np.array([-h[1], h[0]]) / L * math.sqrt(max(r * r - L * L / 4, 0)) * (
                1 if bool(v) != bool(g) else -1
            )
            a0 = math.atan2(*(p - m)[::-1])
            d = (math.atan2(*(q - m)[::-1]) - a0) % (2 * math.pi)
            o.append(("A", m, r, a0, d if v else d - 2 * math.pi))
        p = q
    if np.hypot(*(p - z)) > 1e-6:
        o.append(("L", p, z))
    return o


def ev(k, t):
    t = np.asarray(t, float)[..., None]
    if k[0] == "L":
        return k[1] + (k[2] - k[1]) * t
    if k[0] == "C":
        return k[1] * (1 - t) ** 3 + 3 * k[2] * t * (1 - t) ** 2 + 3 * k[3] * t * t * (1 - t) + k[4] * t**3
    a = k[3] + k[4] * t
    return k[1] + k[2] * np.concatenate([np.cos(a), np.sin(a)], -1)


def der(k, t):
    t = np.asarray(t, float)[..., None]
    if k[0] == "L":
        return np.broadcast_to(k[2] - k[1], (*t.shape[:-1], 2))
    if k[0] == "C":
        return 3 * ((k[2] - k[1]) * (1 - t) ** 2 + 2 * (k[3] - k[2]) * t * (1 - t) + (k[4] - k[3]) * t * t)
    a = k[3] + k[4] * t
    return k[2] * k[4] * np.concatenate([-np.sin(a), np.cos(a)], -1)


def giro(k):
    return (
        ("L", k[2], k[1])
        if k[0] == "L"
        else ("C", k[4], k[3], k[2], k[1]) if k[0] == "C" else ("A", k[1], k[2], k[3] + k[4], -k[4])
    )


def pezzo(k, a, b):
    if a <= 0 and b >= 1:
        return k
    if k[0] == "L":
        return ("L", ev(k, a), ev(k, b))
    if k[0] == "A":
        return ("A", k[1], k[2], k[3] + k[4] * a, k[4] * (b - a))
    P = [k[1], k[2], k[3], k[4]]

    def f(u, v, w):  # polar form: de Casteljau with three parameters
        Q = P
        for t in (u, v, w):
            Q = [Q[i] * (1 - t) + Q[i + 1] * t for i in range(len(Q) - 1)]
        return Q[0]

    return ("C", f(a, a, a), f(a, a, b), f(a, b, b), f(b, b, b))


def lung(k):
    q = ev(k, np.linspace(0, 1, 9))
    return float(np.hypot(*np.diff(q, axis=0).T).sum())


def piano(K, passo=0.02):
    o = []
    for k in K:
        n = 1 if k[0] == "L" else max(8, int(lung(k) / passo))
        o.append(ev(k, np.arange(n) / n))
    return np.concatenate(o)


def area(P):
    x, y = P.T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def dentro(Q, F):
    """for every point: is it inside at least one shape (non-zero winding rule)"""
    o = np.zeros(len(Q), bool)
    for A in F:
        lo, hi = np.min([a.min(0) for a in A], 0), np.max([a.max(0) for a in A], 0)
        I = np.nonzero(((Q >= lo) & (Q <= hi)).all(1) & ~o)[0]
        if not len(I):
            continue
        w = np.zeros(len(I), int)
        for P in A:
            a, b = P, np.roll(P, -1, 0)
            for s in range(0, len(I), 400):
                q = Q[I[s : s + 400]]
                x, y = q[:, :1], q[:, 1:]
                l = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])
                w[s : s + 400] += ((a[:, 1] <= y) & (b[:, 1] > y) & (l > 0)).sum(1) - (
                    (a[:, 1] > y) & (b[:, 1] <= y) & (l < 0)
                ).sum(1)
        o[I] |= w != 0
    return o


def _orienta(c, fori):
    o = []
    for i, k in enumerate([c, *fori]):
        K = prim(k)
        if (area(piano(K, 0.05)) > 0) != (i == 0):
            K = [giro(q) for q in K[::-1]]
        o.append(K)
    return o


def _tagli(K):
    """cut parameters of every primitive: crossings between pairs and vertices that fall on another primitive"""
    n = len(K)
    S = [ev(k, np.linspace(0, 1, 2 if k[0] == "L" else 41)) for k in K]
    lo = np.array([s.min(0) for s in S]) - 0.01
    hi = np.array([s.max(0) for s in S]) + 0.01
    T = [[] for _ in K]
    E = np.array([[ev(k, 0.0), ev(k, 1.0)] for k in K])
    for i in range(n):
        for j in np.nonzero((lo[i] <= hi).all(1) & (lo <= hi[i]).all(1))[0]:
            if j <= i:
                continue
            a, b = S[i], S[j]
            p, r = a[:-1, None], (a[1:] - a[:-1])[:, None]
            q, s = b[None, :-1], (b[1:] - b[:-1])[None]
            x = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
            d = x(r, s)
            d = np.where(np.abs(d) < 1e-14, np.nan, d)
            with np.errstate(invalid="ignore"):
                t, u = x(q - p, s) / d, x(q - p, r) / d
                I = np.argwhere((t >= -0.02) & (t <= 1.02) & (u >= -0.02) & (u <= 1.02))
            for m, l in I:
                v = np.array([(m + t[m, l]) / (len(a) - 1), (l + u[m, l]) / (len(b) - 1)])
                for _ in range(12):
                    e = ev(K[i], v[0]) - ev(K[j], v[1])
                    J = np.stack([der(K[i], v[0]), -der(K[j], v[1])], 1)
                    if abs(np.linalg.det(J)) < 1e-10:
                        break
                    v = v - np.linalg.solve(J, e)
                    if np.abs(v).max() > 3:
                        break
                if (
                    np.abs(v - 0.5).max() <= 0.5 + 1e-7
                    and np.hypot(*(ev(K[i], v[0]) - ev(K[j], v[1]))) < 1e-6
                ):
                    T[i].append(v[0])
                    T[j].append(v[1])
    for i in range(n):  # vertices of others on primitive i (shared sides, T contacts)
        for e in np.unique(
            E.reshape(-1, 2)[((E.reshape(-1, 2) >= lo[i]) & (E.reshape(-1, 2) <= hi[i])).all(1)].round(9),
            axis=0,
        ):
            g = np.linspace(0, 1, 201)
            t = float(g[np.argmin(np.hypot(*(ev(K[i], g) - e).T))])
            for _ in range(8):
                w = der(K[i], t)
                t = min(1.0, max(0.0, t - float((ev(K[i], t) - e) @ w / (w @ w + 1e-12))))
            if np.hypot(*(ev(K[i], t) - e)) < TOL / 2:
                T[i].append(t)
    o = []
    for i, k in enumerate(K):
        L = lung(k)
        t = sorted(T[i])
        u = [0.0]
        for v in t:
            if (v - u[-1]) * L > TOL and (1 - v) * L > TOL:
                u.append(v)
        o.append(u + [1.0])
    return o


def unisci(forme, meno=(), nome=""):
    A = [_orienta(*f) for f in forme]
    B = [_orienta(*f) for f in meno]
    FA, FB = [[piano(K) for K in f] for f in A], [[piano(K) for K in f] for f in B]
    K = [k for f in A + B for a in f for k in a]
    ins = lambda Q: dentro(Q, FA) & ~dentro(Q, FB) if B else dentro(Q, FA)
    pz = [(i, a, b, pezzo(k, a, b)) for i, (k, u) in enumerate(zip(K, _tagli(K))) for a, b in zip(u, u[1:])]
    m = np.array([ev(p[3], 0.5) for p in pz])
    d = np.array([der(p[3], 0.5) for p in pz])
    d /= np.hypot(*d.T)[:, None] + 1e-15
    N = np.stack([-d[:, 1], d[:, 0]], 1) * SCARTO
    sx, dx = ins(m + N), ins(m - N)
    # nodes: close ends = the same point
    pz = [(p if s else (p[0], p[2], p[1], giro(p[3]))) for p, s, r in zip(pz, sx, dx) if s != r]
    if not pz:
        raise ErroreFusione(nome + ": niente da unire")
    P = np.array([[ev(p[3], 0.0), ev(p[3], 1.0)] for p in pz]).reshape(-1, 2)
    g = list(range(len(P)))

    def rad(i):
        while g[i] != i:
            g[i] = g[g[i]]
            i = g[i]
        return i

    for a, b in cKDTree(P).query_pairs(TOL):
        g[rad(a)] = rad(b)
    nodo = [rad(i) for i in range(len(P))]
    usc = {}
    visti = []
    for i, p in enumerate(pz):
        a, b = nodo[2 * i], nodo[2 * i + 1]
        c = ev(p[3], 0.5)
        if a == b and lung(p[3]) < 3 * TOL:
            continue
        # shared side, read twice
        if any(q[0] == a and q[1] == b and np.hypot(*(q[2] - c)) < 2 * TOL for q in visti):
            continue
        visti.append((a, b, c))
        usc.setdefault(a, []).append((b, p))
    anelli = []
    while usc:
        s = next(iter(usc))
        n = s
        an = []
        while True:
            if n not in usc:
                raise ErroreFusione("%s: il contorno non si chiude vicino a %.2f, %.2f" % (nome, *P[n]))
            L = usc[n]
            i = 0
            if len(L) > 1 and an:
                w = der(an[-1][3], 0.999)
                f = lambda q: math.atan2(
                    *((lambda v: (w[0] * v[1] - w[1] * v[0], w @ v))(ev(q[1][3], 0.02) - ev(q[1][3], 0.0)))
                )
                i = max(range(len(L)), key=lambda j: f(L[j]))
            b, p = L.pop(i)
            an.append(p)
            if not L:
                del usc[n]
            n = b
            if n == s:
                break
        anelli.append(an)

    def ricuci(an):
        """adjacent pieces of the same primitive or of the same line become one again"""
        o = []

        def lega(p, q):
            if p[0] == q[0] and abs(p[2] - q[1]) < 1e-9 and (p[2] - p[1]) * (q[2] - q[1]) > 0:
                a, b = p[1], q[2]
                return (p[0], a, b, pezzo(K[p[0]], a, b) if b > a else giro(pezzo(K[p[0]], b, a)))
            if p[3][0] == q[3][0] == "L":
                u, v = p[3][2] - p[3][1], q[3][2] - q[3][1]
                if u @ v > 0 and abs(u[0] * v[1] - u[1] * v[0]) < 1e-3 * np.hypot(*u) * np.hypot(*v):
                    return (-1, 0, 1, ("L", p[3][1], q[3][2]))

        for p in an:
            q = lega(o[-1], p) if o else None
            if q:
                o[-1] = q
            else:
                o.append(p)
        while len(o) > 2:
            q = lega(o[-1], o[0])
            if not q:
                break
            o[0] = q
            o.pop()
        return [p[3] for p in o]

    R = [ricuci(a) for a in anelli]
    F = [piano(k) for k in R]
    S = [area(f) for f in F]
    est = [i for i, s in enumerate(S) if s > 2e-3]
    buchi = [i for i, s in enumerate(S) if s < -2e-3]
    o = []
    casa = {i: [] for i in est}
    for b in buchi:
        e = [i for i in est if S[i] > -S[b] and dentro(F[b][:1], [[F[i]]])[0]]
        if not e:
            raise ErroreFusione(nome + ": un foro resta senza contorno")
        casa[min(e, key=lambda i: S[i])].append(b)
    # check: area of the flattened polygons
    import shapely
    from shapely.geometry import Polygon, LineString
    from shapely.ops import unary_union, polygonize

    fc = list(polygonize(unary_union([LineString(np.vstack([p, p[:1]])) for f in FA + FB for p in f])))
    vera = sum(
        f.area for f, d_ in zip(fc, ins(np.array([f.representative_point().coords[0] for f in fc]))) if d_
    )
    mia = sum(S)
    if abs(vera - mia) > 1e-3 * vera:
        raise ErroreFusione("%s: area %.3f invece di %.3f mm2" % (nome, mia, vera))
    for i in est:
        o.append((traccia(R[i]), [traccia(R[b]) for b in casa[i]]))
    return o


def fessure(c, fori=(), largo=0.15, lungo=0.18):
    """notches and holes narrower than 'largo' mm (and at least 'lungo' long): list of messages with the
    coordinates. It corrects nothing
    """
    from shapely.geometry import Polygon

    P = lambda k: Polygon(piano(prim(k), 0.03))
    G = P(c)
    o = []
    for h in fori:
        f = P(h)
        if f.buffer(-largo / 2).is_empty:
            o.append(
                "foro piu' stretto di %.2f mm vicino a %.2f, %.2f"
                % (largo, *f.representative_point().coords[0])
            )
        else:
            G = G.difference(f)
    d = G.buffer(largo / 2).buffer(-largo / 2).difference(G.buffer(1e-3))
    for q in getattr(d, "geoms", [d]):
        if q.is_empty:
            continue
        b = q.minimum_rotated_rectangle.exterior.coords if q.area > 0 else []
        l = max((math.dist(u, v) for u, v in zip(b, b[1:])), default=0)
        if l >= lungo:
            o.append("fessura lunga %.2f mm vicino a %.2f, %.2f" % (l, *q.representative_point().coords[0]))
    return o


def _angolo(A, B):
    """turn in radians between the end of A and the start of B (positive = clockwise on screen)"""
    a, b = der(A, 1.0), der(B, 0.0)
    return math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))


def traccia(K):
    """primitives in a ring -> path of the library, a single vertex at every junction"""
    c = [("M", *map(float, ev(K[0], 0.0)))]
    for i, q in enumerate(K):
        e = tuple(map(float, ev(K[(i + 1) % len(K)], 0.0)))
        if q[0] == "L":
            if i < len(K) - 1:
                c.append(("L", *e))
        elif q[0] == "C":
            c.append(("C", *map(float, q[2]), *map(float, q[3]), *e))
        else:
            c.append(("A", float(q[2]), int(abs(q[4]) > math.pi), int(q[4] > 0), *e))
    return c


def _raccordo(A, B, s, r):
    """arc of radius r tangent to A and B, centre on side s: (t on A, u on B, arc) or None"""

    def par(k, t):
        d = der(k, t)
        d = d / (np.hypot(*d) + 1e-15)
        return ev(k, t) + s * r * np.array([-d[1], d[0]])

    la, lb = lung(A), lung(B)
    for t0 in (max(0.05, 1 - r / la), 0.5, 0.95):
        for u0 in (min(0.95, r / lb), 0.5, 0.05):
            v = np.array([t0, u0])
            for _ in range(30):
                e = par(A, v[0]) - par(B, v[1])
                h = 1e-6
                J = np.stack(
                    [
                        (par(A, v[0] + h) - par(A, v[0] - h)) / (2 * h),
                        -(par(B, v[1] + h) - par(B, v[1] - h)) / (2 * h),
                    ],
                    1,
                )
                if abs(np.linalg.det(J)) < 1e-12:
                    break
                p = np.linalg.solve(J, e)
                p *= min(1, 0.4 / (np.abs(p).max() + 1e-12))
                v = v - p
                if np.abs(v - 0.5).max() > 1.5:
                    break
                if np.abs(p).max() < 1e-12:
                    break
            if (
                not (1e-6 < v[0] <= 1 + 1e-9 and -1e-9 <= v[1] < 1 - 1e-6)
                or np.hypot(*(par(A, v[0]) - par(B, v[1]))) > 1e-7
            ):
                continue
            c = par(A, v[0])
            a = math.atan2(*(ev(A, v[0]) - c)[::-1])
            b = math.atan2(*(ev(B, v[1]) - c)[::-1])
            g = (b - a) * s % (2 * math.pi)
            if g < math.pi * 1.15:
                return float(min(v[0], 1)), float(max(v[1], 0)), ("A", c, r, a, s * g)


def raccorda(c, r, spigoli=(), nome=""):
    """rounds every corner of the contour with an arc tangent to the two sides. r: radius (if there is no room
    it goes down to r/4). spigoli: points (x, y) to be left sharp. Returns (contour, warnings)
    """
    K = prim(c)
    fermi = [np.array(p, float) for p in spigoli]
    avvisi = []
    for _ in range(4 * len(K) + 20):
        n = len(K)
        fatto = False
        for i in range(n):
            A, B = K[i], K[(i + 1) % n]
            g = _angolo(A, B)
            v = ev(A, 1.0)
            if abs(g) < math.radians(1) or any(np.hypot(*(v - p)) < 0.02 for p in fermi):
                continue
            s = 1 if g > 0 else -1
            ok = None
            # first the radii that leave no stubs below 0.1 mm
            for lib, q in [(0, q) for q in (1, 0.85, 0.7, 0.6, 0.5, 0.4, 0.3)] + [
                (1, q) for q in (1, 0.7, 0.5, 0.35, 0.25)
            ]:
                for k, m in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2)):
                    if k + m + 2 > n - 1:
                        continue
                    ok = _raccordo(K[(i - k) % n], K[(i + 1 + m) % n], s, r * q)
                    if (
                        ok
                        and not lib
                        and any(
                            0.01 < l < 0.1
                            for l in (lung(K[(i - k) % n]) * ok[0], lung(K[(i + 1 + m) % n]) * (1 - ok[1]))
                        )
                    ):
                        ok = None
                    if ok:
                        break
                if ok:
                    break
            if not ok:
                fermi.append(v)
                avvisi.append(
                    "%s: spigolo di %.0f gradi non raccordato a %.2f, %.2f" % (nome, math.degrees(g), *v)
                )
                fatto = True
                break
            # now A is the last and B the first
            t, u, a = ok
            K = K[i + 1 :] + K[: i + 1]
            K = [pezzo(K[m], u, 1.0), *K[m + 1 : n - k - 1], pezzo(K[n - k - 1], 0.0, t), a]
            K = [q for q in K if lung(q) > 0.01]
            fatto = True
            break
        if not fatto:
            break
    o = traccia(K)
    from shapely.geometry import Polygon

    if not Polygon(piano(prim(o))).is_valid:
        raise ErroreFusione(nome + ": il raccordo di raggio %.2f fa incrociare il contorno" % r)
    return o, avvisi


def controlla(c, chiuso=True, ornato=True, spigoli=(), corto=0.1):
    """junctions with an angle above 1 degree and pieces shorter than 'corto' mm. Outside the ornaments only
    the junctions with a curve and an angle below 25 degrees are checked (above that it is an architectural
    corner)
    """
    K = prim(c)
    o = []
    K = K if chiuso else K[: len(c) - 1]
    for i, k in enumerate(K):
        l = lung(k)
        if l < corto:
            o.append("tratto di %.3f mm a %.2f, %.2f" % (l, *ev(k, 0.5)))
        if not chiuso and i == len(K) - 1:
            break
        q = K[(i + 1) % len(K)]
        g = abs(math.degrees(_angolo(k, q)))
        v = ev(k, 1.0)
        if (
            g > 1
            and (ornato or (g < 25 and (k[0] + q[0]) != "LL"))
            and not any(np.hypot(*(v - np.array(p))) < 0.03 for p in spigoli)
        ):
            o.append("spigolo di %.0f gradi a %.2f, %.2f" % (g, *v))
    return o


def distanza(c, p):
    """distance of a point from the contour"""
    from shapely.geometry import LinearRing, Point

    return LinearRing(piano(prim(c), 0.005)).distance(Point(*p))
