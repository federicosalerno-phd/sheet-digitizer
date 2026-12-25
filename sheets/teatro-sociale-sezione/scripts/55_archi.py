"""Arcs and curves drawn with a compass.

Usage: 55_archi.py [solo_misura]
Writes: vector/model/archi.json, work/archi_misura.json
Each curve starts from a few guide points placed by hand: the real line is followed in the 20 px/mm sepia
channel along the normals (best path, +-0.9 mm), then a chain of tangent arcs is fitted, with the smallest
number of centres that keeps the rms deviation below 0.12 mm.
Structure: the ends lie exactly on the line they meet, equal arcs have the same radius, the centre goes on
the axis or on the springing line if it is less than 0.3 mm away.
An arc: cx, cy, raggio, a1 < a2 in degrees (y axis down, from +x towards +y).
"""

import sys, os

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "pipeline",
    ),
)
from ricalco import *
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import least_squares

O = np.array(ORIGINE)
S = np.load("work/sep20.npy", mmap_mode="r")


def campiona(M, X, Y):
    x, y = (X + SCARTO[0]) * 20 - 0.5, (Y + SCARTO[1]) * 20 - 0.5
    a, b, c, d = int(y.min()) - 3, int(y.max()) + 4, int(x.min()) - 3, int(x.max()) + 4
    return cv2.remap(
        np.minimum(np.asarray(M[a:b, c:d], np.float32) / 100, 12),
        (x - c).astype(np.float32),
        (y - a).astype(np.float32),
        cv2.INTER_LINEAR,
    )


def insegui(G, semi=0.9, giri=3, lung=0.8):
    """guide [(x, y)] -> points of the line every 0.1 mm and strength of the stroke"""
    G = np.asarray(G, float)
    for g in range(giri):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(G, axis=0).T))]
        f = (
            CubicSpline(s, G)
            if g == 0
            else (lambda t, s=s, G=G: np.stack([np.interp(t, s, G[:, i]) for i in (0, 1)], 1))
        )
        t = np.arange(0, s[-1], 0.1)
        P = f(t)
        if g:
            P = np.stack(
                [
                    cv2.GaussianBlur(
                        np.pad(P[:, i], 40, mode="reflect", reflect_type="odd")[None], (0, 0), 6
                    )[0][40:-40]
                    for i in (0, 1)
                ],
                1,
            )
        u = np.gradient(P, axis=0)
        u /= np.hypot(*u.T)[:, None]
        n = np.stack([-u[:, 1], u[:, 0]], 1)
        w = semi if g == 0 else 0.5
        e = np.arange(-w - 0.5, w + 0.501, 0.05)
        Z = campiona(S, P[:, :1] + e * n[:, :1], P[:, 1:] + e * n[:, 1:])
        Z = cv2.GaussianBlur(Z, (0, 0), sigmaX=1.6, sigmaY=lung * 10 / 2)
        C = Z - np.maximum(np.roll(Z, 7, 1), np.roll(Z, -7, 1))
        k = np.abs(e) <= w
        C, e2 = C[:, k], e[k]
        N, m = C.shape
        V = np.zeros((N, m))
        B = np.zeros((N, m), int)
        V[0] = C[0]
        for i in range(1, N):
            o = np.stack(
                [
                    np.r_[
                        np.full(max(0, j), -1e9),
                        V[i - 1][max(0, -j) : m - max(0, j)],
                        np.full(max(0, -j), -1e9),
                    ]
                    - 0.6 * abs(j)
                    for j in (-1, 0, 1)
                ]
            )
            q = o.argmax(0)
            V[i] = np.minimum(C[i], 5) + o.max(0)
            B[i] = np.arange(m) - (q - 1)
        j = int(V[-1].argmax())
        J = [j]
        for i in range(N - 1, 0, -1):
            j = B[i][j]
            J.append(j)
        J = np.array(J[::-1])
        off = e2[J]
        fo = C[np.arange(N), J]
        G = P + off[:, None] * n
    return G, fo


def curva(p, L):
    """chain of tangent arcs: p = x0, y0, theta0, then curvatures; L = lengths -> elements"""
    x, y, t = p[:3]
    o = []
    for k, l in zip(p[3:], L):
        o.append((x, y, t, k, l))
        x, y, t = avanti(x, y, t, k, l)
    return o, (x, y, t)


def avanti(x, y, t, k, l):
    return (
        (x + l * np.cos(t), y + l * np.sin(t), t)
        if abs(k) < 1e-7
        else (x + (np.sin(t + k * l) - np.sin(t)) / k, y - (np.cos(t + k * l) - np.cos(t)) / k, t + k * l)
    )


def dist(E, Q):
    """signed deviation of the points Q from the chain (nearest element)"""
    D = np.full(len(Q), 1e3)
    for i, (x, y, t, k, l) in enumerate(E):
        if abs(k) < 1e-7:
            u = (Q[:, 0] - x) * np.cos(t) + (Q[:, 1] - y) * np.sin(t)
            d = -(Q[:, 0] - x) * np.sin(t) + (Q[:, 1] - y) * np.cos(t)
        else:
            cx, cy = x - np.sin(t) / k, y + np.cos(t) / k
            r = np.hypot(Q[:, 0] - cx, Q[:, 1] - cy)
            d = np.sign(k) * (1 / abs(k) - r)
            a = np.arctan2(Q[:, 1] - cy, Q[:, 0] - cx) - np.arctan2(y - cy, x - cx)
            u = ((a * np.sign(k) + np.pi) % (2 * np.pi) - np.pi) / abs(k)
        ok = (u >= (-1e9 if i == 0 else -0.05)) & (u <= (1e9 if i == len(E) - 1 else l + 0.05))
        D = np.where(ok & (np.abs(d) < np.abs(D)), d, D)
    return np.where(np.abs(D) > 5, 5, D)


def adatta(Q, w, n, ini, fin, k0=None, t_ini=None, t_fin=None):
    """ini, fin: ("x", v) or ("y", v), line on which the end lies; k0: imposed curvature; t_ini, t_fin:
    direction imposed at the end (degrees)
    """
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    T = s[-1]
    u = Q[min(20, len(Q) - 1)] - Q[0]
    v = Q[-1] - Q[-min(20, len(Q))]
    t0 = np.arctan2(u[1], u[0])
    t1 = np.arctan2(v[1], v[0])
    dt = (t1 - t0 + np.pi) % (2 * np.pi) - np.pi

    def monta(z):
        z = list(z)
        x, y = (ini[1], z.pop(0)) if ini[0] == "x" else (z.pop(0), ini[1])
        t = np.radians(t_ini) if t_ini is not None else z.pop(0)
        K = [k0] * n if k0 is not None else [z.pop(0) for _ in range(n)]
        return [x, y, t, *K], [abs(a) for a in z]

    z0 = (
        [Q[0][1] if ini[0] == "x" else Q[0][0]]
        + ([] if t_ini is not None else [t0])
        + ([] if k0 is not None else [dt / T] * n)
        + [T / n] * n
    )
    sc = [1] + ([] if t_ini is not None else [0.05]) + ([] if k0 is not None else [0.003] * n) + [2.0] * n

    def f(z):
        p, L = monta(z)
        E, (x, y, t) = curva(p, L)
        d = dist(E, Q)
        r = w * d / 0.1
        r = np.sign(r) * np.sqrt(2 * (np.sqrt(1 + (r / 2.0) ** 2) - 1)) * 1.4
        c = [((x if fin[0] == "x" else y) - fin[1]) * 1e3]
        if t_fin is not None:
            c.append(((t - np.radians(t_fin) + np.pi) % (2 * np.pi) - np.pi) * 1e4)
        return np.r_[r / np.sqrt(len(Q)) * 10, c]

    m = None
    for g in (
        (1.0,) if n == 1 else (1.0, 0.5, 1.8)
    ):  # different starting points for the split between the arcs
        q = list(z0)
        if n > 1:
            l = np.array([g**i for i in range(n)])
            q[-n:] = list(T * l / l.sum())
        r = least_squares(f, q, x_scale=sc, max_nfev=200)
        if m is None or r.cost < m.cost:
            m = r
    p, L = monta(m.x)
    E, f1 = curva(p, L)
    d = dist(E, Q)
    k = np.abs(d) < 0.6
    return dict(p=p, L=L, E=E, fine=f1, rms=float(np.sqrt(np.average(d[k] ** 2, weights=w[k]))), d=d)


# guide read by eye; ini and fin: structural line on which the end lies; asse: symmetric arc; tan_ini,
# tan_fin: direction of the end when the curve starts tangent to a line; gruppo: same radius
CURVE = [
    dict(
        nome="volta del foyer",
        tipo="volta",
        guida=[
            (192.6, 473.6),
            (206, 468.7),
            (221, 465.2),
            (236, 463.4),
            (256, 462.8),
            (276, 463.8),
            (296, 466.9),
            (307, 470.2),
            (317.6, 474),
        ],
        ini=("x", 192.19),
        fin=("x", 318.6),
    ),
    dict(
        nome="volta del corridoio, primo ordine",
        tipo="volta",
        guida=[
            (332.1, 464.2),
            (337, 462.5),
            (342, 461.5),
            (347, 461.3),
            (352, 462),
            (357, 463.6),
            (360.8, 464.9),
        ],
        ini=("x", 332.19),
        fin=("x", 361.99),
        gruppo="corridoio",
    ),
    dict(
        nome="volta del corridoio, secondo ordine",
        tipo="volta",
        guida=[
            (332.6, 509.1),
            (337, 507.2),
            (342, 506.1),
            (347, 505.8),
            (352, 506.4),
            (357, 508),
            (361, 509.3),
        ],
        ini=("y", 509.29),
        fin=("x", 361.99),
        gruppo="corridoio",
    ),
    dict(
        nome="guscia del soffitto della sala, assito",
        tipo="soffitto curvo",
        guida=[
            (329.8, 407.3),
            (331.7, 402.7),
            (334.4, 398.9),
            (338, 395.1),
            (342, 392.4),
            (346, 390.8),
            (351, 390.1),
        ],
        ini=("x", 329.67),
        fin=("y", 389.88),
        tan_fin=0,
    ),
    dict(
        nome="guscia del soffitto della sala, centina",
        tipo="soffitto curvo",
        guida=[(329.7, 399.8), (333, 396), (336.3, 393.3), (340, 390.8), (343.8, 388.8)],
        ini=("x", 329.67),
        fin=("x", 344.3),
    ),
    dict(
        nome="guscia del soffitto della sala, intonaco",
        tipo="soffitto curvo",
        guida=[
            (329.8, 410.2),
            (332, 404.9),
            (335, 400.3),
            (339, 396.2),
            (343, 393.2),
            (347, 391.4),
            (351.5, 390.7),
        ],
        ini=("x", 329.67),
        fin=("y", 390.71),
        tan_fin=0,
    ),
    dict(
        nome="arco della torre scenica",
        tipo="arco della torre",
        guida=[
            (783.2, 464),
            (784.3, 459.7),
            (786.3, 456.5),
            (789.3, 452.7),
            (794, 449.2),
            (799.4, 446.1),
            (805, 443.4),
            (810, 441.7),
            (815, 440.9),
        ],
        ini=("x", 783.38),
        fin=("x", 815.26),
        tan_ini=-90,
    ),
    dict(
        nome="chiave, volta del foyer",
        zona="chiave",
        tipo="volta",
        guida=[
            (914, 702.2),
            (917, 701.1),
            (920.5, 700.4),
            (924, 700.3),
            (928, 700.8),
            (931, 701.5),
            (933.2, 702.3),
        ],
        ini=("x", 913.19),
        fin=("x", 933.74),
    ),
    dict(
        nome="chiave, guscia del soffitto",
        zona="chiave",
        tipo="soffitto curvo",
        guida=[(935.7, 690.5), (936.4, 689.6), (937.4, 688.8), (938.5, 688.4), (939.6, 688.2)],
        ini=("x", 935.73),
        fin=("y", 688.31),
        tan_fin=0,
    ),
    dict(
        nome="chiave, corridoio primo ordine",
        zona="chiave",
        tipo="volta",
        guida=[(936, 700.6), (937, 700.1), (938.2, 699.9), (939.5, 700.1), (940.6, 700.6)],
        ini=("x", 936.25),
        fin=("x", 941.0),
        gruppo="chiave corridoio",
    ),
    dict(
        nome="chiave, corridoio secondo ordine",
        zona="chiave",
        tipo="volta",
        guida=[(936, 708), (937, 707.6), (938.2, 707.4), (939.5, 707.6), (940.6, 708.1)],
        ini=("x", 936.25),
        fin=("x", 941.0),
        gruppo="chiave corridoio",
    ),
    dict(
        nome="chiave, corridoio terzo ordine",
        zona="chiave",
        tipo="volta",
        guida=[(936.4, 715.5), (937.4, 715), (938.8, 714.8), (940.1, 715.1), (941.2, 715.8)],
        ini=("x", 936.25),
        fin=("x", 941.41),
        gruppo="chiave corridoio",
    ),
    dict(
        nome="chiave, atrio a sinistra",
        zona="chiave",
        tipo="volta",
        guida=[(933.4, 722.7), (935, 722.1), (937, 721.9), (939.5, 721.9), (941.6, 722.4)],
        ini=("x", 933.74),
        fin=("x", 941.41),
    ),
    dict(
        nome="chiave, atrio a destra",
        zona="chiave",
        tipo="volta",
        guida=[(941.6, 722.4), (943.5, 722), (945.6, 722), (947.3, 722.5), (948, 723)],
        ini=("x", 941.41),
        fin=("x", 948.85),
    ),
]
SOGLIA = 0.12


def misura(c):
    ch = c.get("zona") == "chiave"
    Q, w = insegui(c["guida"], 0.45 if ch else 0.9, lung=0.4 if ch else 0.8)
    return Q, np.clip(w, 0.02, 4)


def scegli(Q, w, c, **k):
    """as few centres as possible: one more only if the rms deviation exceeds the threshold"""
    o = []
    ini = k.pop("ini", None) or c["ini"]
    for n in [1] if "k0" in k else [1, 2, 3]:
        r = adatta(
            Q,
            w,
            n,
            ini,
            c["fin"],
            t_ini=k.get("t_ini", c.get("tan_ini")),
            t_fin=c.get("tan_fin"),
            **({"k0": k["k0"]} if "k0" in k else {}),
        )
        o.append(r)
        if r["rms"] <= SOGLIA:
            break
    return min(o, key=lambda r: (r["rms"] > SOGLIA, r["rms"] if r["rms"] > SOGLIA else len(r["L"])))


def archi_di(E, asse=None):
    """elements of the chain -> arcs; if an axis is given, the right half is mirrored and the central arc
    becomes a single one
    """
    o = []
    for i, (x, y, t, k, l) in enumerate(E):
        r = 1 / abs(k)
        cx, cy = x - np.sin(t) / k, y + np.cos(t) / k
        a = np.degrees(np.arctan2(y - cy, x - cx))
        b = a + np.degrees(k * l)
        a, b = min(a, b), max(a, b)
        q = np.floor(a / 360) * 360
        a, b = a - q, b - q
        if asse is not None and i == 0:
            b = 270 + abs(b - a)
            a = 540 - b
            o.append((cx, cy, r, a, b))
        else:
            o.append((cx, cy, r, a, b))
            if asse is not None:
                o.insert(0, (2 * asse - cx, cy, r, *sorted(((180 - b) % 360, (180 - b) % 360 + b - a))))
    return o


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "solo_misura":
    for c in CURVE:
        Q, w = misura(c)
        print(
            c["nome"],
            "| capi",
            Q[0].round(2),
            Q[-1].round(2),
            "forza med %.1f, >1: %.0f%%" % (np.median(w), 100 * (w > 1).mean()),
        )
        for n in (1, 2, 3):
            r = adatta(Q, w, n, ("x", Q[0][0]), ("x", Q[-1][0]))
            print(
                "     %d: rms %.3f R %s" % (n, r["rms"], [round(1 / k, 1) for k in r["p"][3:]])
                + " L %s" % np.round(r["L"], 1).tolist()
            )
elif __name__ == "__main__":
    M = [misura(c) for c in CURVE]
    G = {}
    for i, c in enumerate(CURVE):
        if "gruppo" in c:
            G.setdefault(c["gruppo"], []).append(i)
    K = {}
    for g, I in G.items():  # one radius for the equal arcs: minimum sum of the costs
        R0 = [1 / adatta(*M[i], 1, CURVE[i]["ini"], CURVE[i]["fin"])["p"][3] for i in I]
        T = np.linspace(min(R0) * 0.97, max(R0) * 1.03, 21)
        C = [
            sum(adatta(*M[i], 1, CURVE[i]["ini"], CURVE[i]["fin"], k0=1 / r)["rms"] ** 2 for i in I)
            for r in T
        ]
        K[g] = 1 / T[int(np.argmin(C))]
        print("gruppo", g, "raggi propri", np.round(R0, 2), "comune %.2f" % (1 / K[g]))
    # cove of the hall: boarding and plaster are parallel and start tangent to their lines, the rib is behind:
    # same centre for all three if the deviation does not grow beyond the threshold
    I = [
        next(i for i, c in enumerate(CURVE) if c["nome"].endswith(z))
        for z in ("assito", "intonaco", "centina")
    ]
    y1, y2 = CURVE[I[0]]["fin"][1], CURVE[I[1]]["fin"][1]

    def scarti(z, tutti=False):
        cx, cy, r3 = z
        o = [np.hypot(*(M[i][0] - (cx, cy)).T) - r for i, r in zip(I, (cy - y1, cy - y2, r3))]
        return (
            o
            if tutti
            else np.concatenate(
                [np.clip(d, -0.5, 0.5) * np.sqrt(np.minimum(M[i][1], 3) / len(d)) for i, d in zip(I, o)]
            )
        )

    z = least_squares(scarti, [353.5, 414.8, 27.0], loss="soft_l1", f_scale=0.02).x
    rm = [float(np.sqrt(np.mean(np.clip(d, -0.6, 0.6) ** 2))) for d in scarti(z, True)]
    print(
        "guscia concentrica: centro (%.2f, %.2f), raggi %.2f %.2f %.2f, rms %s"
        % (*z[:2], z[1] - y1, z[1] - y2, z[2], np.round(rm, 3))
    )
    CON = {}
    if max(rm[:2]) <= SOGLIA * 1.25:
        for i, r in zip(I[: 2 + (rm[2] <= SOGLIA * 1.25)], (z[1] - y1, z[1] - y2, z[2])):
            xi, xf = 329.67, (z[0] if i != I[2] else 344.3)
            a = np.degrees(np.arctan2(-np.sqrt(r * r - (xi - z[0]) ** 2), xi - z[0])) % 360
            b = np.degrees(np.arctan2(-np.sqrt(max(0, r * r - (xf - z[0]) ** 2)), xf - z[0])) % 360
            CON[i] = [(z[0], z[1], r, a, b)]
    A, MIS = [], []
    T10 = cv2.imread("work/tratti.png", 0)
    dt = cv2.distanceTransform((T10 == 0).astype(np.uint8), cv2.DIST_L2, 5) / 10
    for n, (c, (Q, w)) in enumerate(zip(CURVE, M)):
        ax = c.get("asse")
        # symmetric: the two halves are overlaid and half a curve is fitted from the axis, with a horizontal
        # tangent at the crown
        if ax is not None:
            H = Q.copy()
            H[:, 0] = ax + np.abs(H[:, 0] - ax)
            o = np.argsort(H[:, 0])
            r = scegli(H[o], w[o], c, ini=("x", ax), t_ini=0.0)
        elif "gruppo" in c:
            r = scegli(Q, w, c, k0=K[c["gruppo"]])
        else:
            r = scegli(Q, w, c)
        B = archi_di(r["E"], ax)
        if n in CON:
            B = CON[n]
            d = np.hypot(*(Q - B[0][:2]).T) - B[0][2]
            r = dict(r, d=d, rms=float(np.sqrt(np.average(np.clip(d, -0.6, 0.6) ** 2, weights=w))))
        P = np.concatenate(
            [
                np.stack([cx + R * np.cos(t), cy + R * np.sin(t)], 1)
                for cx, cy, R, a, b in B
                for t in [np.radians(np.arange(a, b, np.degrees(0.1 / R)))]
            ]
        )
        from scipy.spatial import cKDTree

        d, j = cKDTree(Q).query(P)
        inch = (d <= 0.2) & (w[j] > 0.5)
        q = np.round((P + SCARTO) * 10 - 0.5).astype(int)
        dm = dt[q[:, 1], q[:, 0]]
        fuo = d > 1.0
        ap = float(inch.mean())
        S20 = np.array([z[2] for z in B])
        m = dict(
            nome=c["nome"],
            centri=len(B),
            raggi=[round(z, 2) for z in S20],
            rms=round(r["rms"], 3),
            max=round(float(np.abs(r["d"][np.abs(r["d"]) < 5]).max()), 2),
            appoggio=round(ap, 3),
            appoggio_mappa=round(float((dm <= 0.2).mean()), 3),
            appoggio_mappa_05=round(float((dm <= 0.5).mean()), 3),
            lunghezza=round(len(P) / 10, 1),
            capi=[P[np.argmin(P[:, 0])].round(2).tolist(), P[np.argmax(P[:, 0])].round(2).tolist()],
        )
        MIS.append(m)
        print(m)
        for i, (cx, cy, R, a, b) in enumerate(B):
            A.append(
                dict(
                    id="a%03d%s" % (n + 1, "abcde"[i] if len(B) > 1 else ""),
                    nome=c["nome"],
                    tipo=c["tipo"],
                    zona=c.get("zona", "edificio"),
                    cx=round(float(cx), 4),
                    cy=round(float(cy), 4),
                    raggio=round(float(R), 4),
                    a1=round(float(a), 4),
                    a2=round(float(b), 4),
                    spessore=0.33 if c.get("zona") == "chiave" else 0.42,
                    colore="seppia",
                    concentrico="guscia" if n in CON else None,
                    scarto_rms=m["rms"],
                    appoggio=m["appoggio"],
                    gruppo=c.get("gruppo"),
                )
            )
    json.dump(dict(unita="mm, gradi con y in giu'", archi=A), open("vector/model/archi.json", "w"), indent=1)
    json.dump(MIS, open("work/archi_misura.json", "w"), indent=1)
    print(len(A), "archi per", len(CURVE), "curve")
