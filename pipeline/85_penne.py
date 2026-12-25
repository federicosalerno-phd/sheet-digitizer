"""True width of the strokes of the sheet, pen by pen.

Usage: 85_penne.py ZONE [ZONE ...]    (zones of vector/zones already drawn)
Writes: work/penne/tratti_ZONE.json, work/penne/sfocatura.json
For every edge drawn with a pen: profiles across the line on the view of the zone (16 px/mm), means every
millimetre, model step + Gaussian line; width at half height, median along the stroke.
Blur: scale of the flanks of the thick border (work/penne/c?_colore.png, made with 71_vista).
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, importlib.util, collections
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.special import erf
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

s = importlib.util.spec_from_file_location("el", METODO + "/70_elementi.py")
E = importlib.util.module_from_spec(s)
s.loader.exec_module(E)
FU = E.FU
from comune import progetto

U = np.arange(-1.3, 1.301, 0.04)
GR = np.float32([0.4, 0.45, 0.15])
FW = 2.3548


def luce(im):
    return (im.astype(np.float32) @ GR) / 255


def campiona(L, ppm, ori, P):
    return map_coordinates(
        L,
        [(P[..., 1] - ori[1]) * ppm - 0.5, (P[..., 0] - ori[0]) * ppm - 0.5],
        order=3,
        mode="nearest",
        prefilter=False,
    )


def riga(y, u=U):
    """step + line: (centre, width at half height, amplitude, step, residual) or None"""
    b = np.median(y)
    i = np.argmin(np.where(np.abs(u) < 0.6, y, 9))
    best = None

    def f(p):
        return (
            p[0]
            + p[1] * u
            + p[2] * erf((u - p[4]) / (1.414 * 0.12)) / 2
            - p[3] * np.exp(-((u - p[4]) ** 2) / (2 * p[5] ** 2))
        )

    try:
        q = least_squares(
            lambda p: f(p) - y,
            (b, 0, y[-6:].mean() - y[:6].mean(), b - y[i], u[i], 0.17),
            bounds=((-1, -0.5, -1, 0, -0.7, 0.04), (2, 0.5, 1, 1, 0.7, 0.7)),
            loss="soft_l1",
            f_scale=0.02,
            max_nfev=25,
        )
    except ValueError:
        return None
    p = q.x
    return p[4], FW * p[5], p[3], p[2], float(np.sqrt(np.mean((f(p) - y) ** 2)))


def bordo(y, u):
    """step edge: scale sigma"""
    lo, hi = y[:5].mean(), y[-5:].mean()
    m = u[np.argmin(np.abs(y - (lo + hi) / 2))]
    q = least_squares(
        lambda p: p[0] + p[1] * erf((u - p[2]) / (1.414 * p[3])) - y,
        ((lo + hi) / 2, (hi - lo) / 2, m, 0.12),
        bounds=((-1, -1, -3, 0.02), (2, 1, 3, 0.8)),
        loss="soft_l1",
        f_scale=0.02,
    )
    return q.x[3], abs(q.x[1] * 2)


def bordi(F):
    """pieces of edge drawn with a pen: (pen, primitive), each listed once"""
    visti = set()
    for q in F:
        if q["penna"] is None:
            continue
        for c in [q["c"], *q["fori"]]:
            for k in FU.prim(c):
                l = FU.lung(k)
                if l < (1.5 if q["penna"] == "ornato" else 3):
                    continue
                m = tuple(np.round(FU.ev(k, 0.5) * 2).astype(int))
                h = (q["penna"], m)
                if h in visti:
                    continue
                visti.add(h)
                yield q["penna"], k, l, q["tipo"]


def misura(k, l, L, ppm, ori, passo=0.1, gruppo=1.0):
    n = max(2, int(l / passo))
    t = (np.arange(n) + 0.5) / n
    P = FU.ev(k, t)
    d = FU.der(k, t)
    d = d / np.hypot(*d.T)[:, None]
    N = np.stack([-d[:, 1], d[:, 0]], 1)
    Y = campiona(L, ppm, ori, P[:, None] + N[:, None] * U[None, :, None])
    g = max(1, int(n / max(1, round(l / gruppo))))
    o = []
    I = list(range(0, n - g + 1, g))
    I = I[:: max(1, len(I) // 7)]
    for a in I:
        v = riga(Y[a : a + g].mean(0))
        if (
            v
            and v[2] > 0.035
            and v[2] > 3 * v[4]
            and v[2] > 0.5 * abs(v[3])
            and abs(v[0]) < 0.5
            and 0.12 < v[1] < 1.4
        ):
            o.append(v)
    return o, len(I)


if __name__ == "__main__":
    W = R + "/work/penne/"
    T = []
    rng = np.random.default_rng(1)
    B = []
    for n, ax, bb in progetto("border.thick_line_edges_mm"):
        J = json.load(open(W + n + ".json"))
        L = luce(cv2.imread(W + n + "_colore.png"))
        u = np.arange(-1.2, 1.2, 0.04)
        for x in bb:
            for a in np.arange(3, 37, 2.0):
                v = np.arange(0, 1, 0.1)
                P = np.zeros((10, len(u), 2))
                P[..., ax] = x + u
                P[..., 1 - ax] = J["origine"][1 - ax] + a + v[:, None]
                y = campiona(L, J["ppm"], J["origine"], P).mean(0)
                s_, h = bordo(y, u)
                if h > 0.12:
                    B.append((n, float(s_), float(h)))
    S = np.array([b[1] for b in B])
    json.dump(dict(bordi=B), open(W + "sfocatura.json", "w"))
    print(
        "fianchi della squadratura: %d, sigma mm q10 %.3f q25 %.3f mediana %.3f q75 %.3f"
        % (len(S), *np.percentile(S, (10, 25, 50, 75))),
        {n: round(float(np.median([b[1] for b in B if b[0] == n])), 3) for n in ("cs", "ca", "cd", "cb")},
        flush=True,
    )
    for zn in sys.argv[1:]:
        try:
            z = E.modulo_zona(zn).costruisci(E)
            F = [q for q in z.tutte()]
        except Exception as e:
            print(zn, "saltata:", repr(e)[:150])
            continue
        L = luce(z.img)
        K = list(bordi(F))
        per = collections.defaultdict(list)
        for b in K:
            per[b[0]].append(b)
        for pe, V in per.items():
            V = [V[i] for i in rng.permutation(len(V))[:90]]
            for _, k, l, tipo in V:
                m = FU.ev(k, 0.5)
                if not (z.riq[0] < m[0] < z.riq[2] and z.riq[1] < m[1] < z.riq[3]):
                    continue
                o, tot = misura(k, l, L, z.ppm, z.ori)
                if len(o) >= 0.5 * tot:
                    T.append(
                        dict(
                            zona=zn,
                            penna=pe,
                            tipo=tipo,
                            x=float(m[0]),
                            y=float(m[1]),
                            lung=l,
                            larg=float(np.median([v[1] for v in o])),
                            amp=float(np.median([v[2] for v in o])),
                            n=len(o),
                            a=[float(v) for v in FU.ev(k, 0.0)],
                            b=[float(v) for v in FU.ev(k, 1.0)],
                            retta=k[0] == "L",
                        )
                    )
        print(zn, {p: sum(t["penna"] == p and t["zona"] == zn for t in T) for p in per}, flush=True)
    json.dump(T, open(W + "tratti_%s.json" % "_".join(sys.argv[1:]), "w"))
    for p in E.PENNE:
        v = np.array([t["larg"] for t in T if t["penna"] == p])
        if len(v):
            print(
                "%-12s n %3d  letta: q10 %.3f q25 %.3f mediana %.3f q75 %.3f   adesso %.2f"
                % (p, len(v), *np.percentile(v, (10, 25, 50, 75)), E.PENNE[p][0])
            )
