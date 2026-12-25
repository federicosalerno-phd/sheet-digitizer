"""Construction lines of an elevation: reads on the mosaic, in the axes of the drawing, the lines and edges declared in project.json (construction.read).

Usage: 53_costruzione.py      writes work/costruzione_letture.json
Entry: [id, "o" | "v", position by eye, from, to, "linea" | "bordo", optional search radius]. Channels: dark, reddish, yellow, blue (log densities, local paper removed).
First the mean profile of the whole stretch in the channel with the strongest contrast, then one position for each 5 mm piece and the robust line: position at the centre, slope, uncertainty = scatter of the pieces / square root of their number.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *

P = 10
col = cv2.imread("work/disegno_colore.png")
O = ORIGINE
ST = 0.05


def canali4(z):
    l = -np.log(np.maximum(z.astype(np.float32), 5) / CARTA)
    b, g, r = l[..., 0], l[..., 1], l[..., 2]
    return dict(scuro=(b + g + r) / 3, rosso=g - r, giallo=b - g, azzurro=r - b)


def profili(v, c0, a, b, lar):
    x0, x1, y0, y1 = (a, b, c0 - lar, c0 + lar) if v == "o" else (c0 - lar, c0 + lar, a, b)
    t = np.arange(a + 0.05, b, 0.1)
    e = np.arange(-lar, lar + 1e-6, ST)
    T, S = np.meshgrid(t, c0 + e)
    X, Y = (T, S) if v == "o" else (S, T)
    m = 6
    i0, j0, i1, j1 = [
        int(round(q))
        for q in ((x0 - O[0]) * P - m, (y0 - O[1]) * P - m, (x1 - O[0]) * P + m, (y1 - O[1]) * P + m)
    ]
    Z = col[j0:j1, i0:i1]
    return (
        t,
        e,
        {
            k: cv2.remap(
                cv2.GaussianBlur(q, (0, 0), 0.7),
                ((X - O[0]) * P - 0.5 - i0).astype(np.float32),
                ((Y - O[1]) * P - 0.5 - j0).astype(np.float32),
                cv2.INTER_LINEAR,
            )
            for k, q in canali4(Z).items()
        },
    )


def profili_su(X, Y):
    i0, j0, i1, j1 = [
        int(q)
        for q in (
            (X.min() - O[0]) * P - 6,
            (Y.min() - O[1]) * P - 6,
            (X.max() - O[0]) * P + 6,
            (Y.max() - O[1]) * P + 6,
        )
    ]
    Z = col[j0:j1, i0:i1]
    return {
        k: cv2.remap(
            cv2.GaussianBlur(q, (0, 0), 0.7),
            ((X - O[0]) * P - 0.5 - i0).astype(np.float32),
            ((Y - O[1]) * P - 0.5 - j0).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        for k, q in canali4(Z).items()
    }


def retta(p, q, tipo, ra=2.0):
    """Slanted line from p to q: offset across it (positive downwards) and slope correction."""
    p, q = np.array(p, float), np.array(q, float)
    L = np.hypot(*(q - p))
    u = (q - p) / L
    n = np.array([-u[1], u[0]])
    n = n if n[1] > 0 else -n
    t = np.arange(0.05, L, 0.1)
    e = np.arange(-ra - 1.8, ra + 1.8 + 1e-6, ST)
    T, S = np.meshgrid(t, e)
    return t, e, profili_su(p[0] + T * u[0] + S * n[0], p[1] + T * u[1] + S * n[1]), n


def risposta(p, tipo):
    """p: profiles (rows = across). linea: centre minus the darker flank; bordo: step between the 0.7 mm means
    on the two sides.
    """
    n = int(0.7 / ST)
    if tipo == "linea":
        g = cv2.GaussianBlur(p, (1, 0), sigmaX=0.01, sigmaY=0.18 / ST)
        up, dn = np.roll(g, n, 0), np.roll(g, -n, 0)
        r = g - np.maximum(up, dn)
    else:
        g = cv2.blur(p, (1, n))
        h = n // 2 + 1
        r = np.abs(np.roll(g, -h, 0) - np.roll(g, h, 0))
    r[: n + 2] = -9
    r[-n - 2 :] = -9
    return r


def massimo(r, e, c, ra):
    k = np.where(np.abs(e - c) <= ra)[0]
    i = k[np.argmax(r[k])]
    if i in (k[0], k[-1]) and r[i] <= max(r[max(i - 1, 0)], r[min(i + 1, len(r) - 1)]):
        pass
    a, b, d = r[max(i - 1, 0)], r[i], r[min(i + 1, len(r) - 1)]
    q = a - 2 * b + d
    return e[i] + (ST * 0.5 * (a - d) / q if q < 0 else 0), float(b)


def leggi(v, c0, a, b, tipo, ra=1.2):
    return stima(*profili(v, c0, a, b, ra + 1.8), c0, a, b, tipo, ra)


def stima(t, e, C, c0, a, b, tipo, ra):
    best = None
    for k, z in C.items():
        m = np.median(z, 1).astype(np.float32)[:, None]
        r = risposta(m, tipo)[:, 0]
        c, h = massimo(r, e, 0, ra)
        s = float(np.std(np.diff(z[:, ::10], axis=1))) / np.sqrt(z.shape[1] / 10) + 0.0012
        if best is None or h / s > best[3]:
            best = (k, c, h, h / s)
    k, c, h, sn = best
    z = C[k]
    n = max(2, int(round((b - a) / 5)))
    T, Y, W = [], [], []
    for ix in np.array_split(np.arange(len(t)), n):
        r = risposta(np.median(z[:, ix], 1).astype(np.float32)[:, None], tipo)[:, 0]
        ci, hi = massimo(r, e, c, 0.9)
        if hi > 0.3 * h and abs(ci - c) < 0.88:
            T.append(t[ix].mean())
            Y.append(ci)
            W.append(min(hi / h, 1.5))
    if len(T) < 2:
        return dict(
            posto=c0 + c,
            contrasto=h,
            canale=k,
            pezzi="%d su %d" % (len(T), n),
            incertezza=None,
            gradi=None,
            rms=None,
            segnale=sn,
        )
    T, Y, W = map(np.array, (T, Y, W))
    if len(T) >= 5:
        q0, q1, sb, rms, us = retta_robusta(T - (a + b) / 2, Y, W)
        inc = max(rms, 0.03) / np.sqrt(len(T) * max(us, 0.3))
    else:
        q0, q1, rms = (
            float(np.average(Y, weights=W)),
            float(np.polyfit(T, Y, 1)[0]) if len(T) > 2 else 0.0,
            float(Y.std()),
        )
        inc = max(rms, 0.05) / np.sqrt(len(T))
    return dict(
        posto=float(c0 + q0),
        incertezza=float(inc),
        gradi=float(np.degrees(q1)),
        rms=float(rms),
        contrasto=float(h),
        canale=k,
        pezzi="%d su %d" % (len(T), n),
        segnale=float(sn),
    )


if __name__ == "__main__":
    R = {}
    for v in progetto("construction.read"):
        n, w, c, a, b, tp = v[:6]
        r = leggi(w, c, a, b, tp, *(v[6:7]))
        R[n] = dict(verso=w, a_occhio=c, da=a, a=b, tipo=tp, **r)
        print(
            "%-34s %s %8.2f  %+.2f  +-%s  %s gr  rms %s  %-8s c %.3f s/n %.0f %s"
            % (
                n,
                w,
                r["posto"],
                r["posto"] - c,
                *("%.2f" % r[k] if r[k] is not None else "-" for k in ("incertezza", "gradi", "rms")),
                r["canale"],
                r["contrasto"],
                r["segnale"],
                r["pezzi"],
            )
        )
    # ca: forced channel, where two close lines get mixed up
    for n, p, q, tp, ra, *ca in progetto("construction.read_oblique"):
        t, e, C, no = retta(p, q, tp, ra)
        C = {k: z for k, z in C.items() if not ca or k in ca}
        L = t[-1]
        r = stima(t, e, C, 0.0, 0.0, L, tp, ra)
        g = np.tan(np.radians(r["gradi"] or 0))
        m = [
            (np.array(z) + no * (r["posto"] + g * s * L / 2)).round(2).tolist() for z, s in ((p, -1), (q, 1))
        ]
        R[n] = dict(
            verso="obliqua",
            tipo=tp,
            p=m[0],
            q=m[1],
            angolo=float(np.degrees(np.arctan2(m[1][1] - m[0][1], m[1][0] - m[0][0]))),
            **{k: v for k, v in r.items() if k != "gradi"},
        )
        print(
            "%-34s / %s -> %s  angolo %.2f  scarto %+.2f +-%.2f rms %.2f %s %s"
            % (
                n,
                *m,
                R[n]["angolo"],
                r["posto"],
                r["incertezza"] or 9,
                r["rms"] or 9,
                r["canale"],
                r["pezzi"],
            )
        )
    for n, cx, cy, ra, g0, g1, tp, se in progetto("construction.read_arcs"):
        for giro in range(3):  # radius read every 4 degrees, then circle by robust least squares
            A, Q = np.arange(g0, g1, 4.0), []
            for g in A:
                th = np.radians(np.arange(g, g + 4, 0.3))
                e = np.arange(-se - 1.8, se + 1.8 + 1e-6, ST)
                T, S = np.meshgrid(th, e)
                C = profili_su(cx + (ra + S) * np.cos(T), cy - (ra + S) * np.sin(T))
                b = max(
                    (
                        (lambda c, h: (h / (np.std(np.diff(z, axis=1)) / 3 + 0.002), c, h))(
                            *massimo(
                                risposta(np.median(z, 1).astype(np.float32)[:, None], tp)[:, 0], e, 0, se
                            )
                        )
                        for z in C.values()
                    ),
                    key=lambda v: v[0],
                )
                Q.append((np.radians(g + 2), ra + b[1], b[2]))
            Q = np.array(Q)
            x, y = cx + Q[:, 1] * np.cos(Q[:, 0]), cy - Q[:, 1] * np.sin(Q[:, 0])
            w = np.ones(len(x))
            for _ in range(8):
                M = np.c_[2 * x, 2 * y, np.ones(len(x))] * w[:, None]
                s_ = np.linalg.lstsq(M, (x**2 + y**2) * w, rcond=None)[0]
                rr = np.sqrt(s_[2] + s_[0] ** 2 + s_[1] ** 2)
                d = np.hypot(x - s_[0], y - s_[1]) - rr
                sc = max(1.48 * np.median(np.abs(d)), 0.05)
                w = np.clip(1 - (d / (4.7 * sc)) ** 2, 0, None)
            cx, cy, ra = float(s_[0]), float(s_[1]), float(rr)
        R[n] = dict(
            verso="arco",
            cx=cx,
            cy=cy,
            raggio=ra,
            da=g0,
            a=g1,
            rms=float(d[w > 0.1].std()),
            pezzi="%d su %d" % ((w > 0.1).sum(), len(w)),
        )
        print(
            "%-34s ( centro %.2f %.2f raggio %.2f rms %.2f, %s" % (n, cx, cy, ra, R[n]["rms"], R[n]["pezzi"])
        )
    json.dump(R, open("work/costruzione_letture.json", "w"), indent=1)
