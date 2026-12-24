"""Common format of the shapes: commands M, L, A (cx, cy, r, direction, x, y), C, Z.
Here: the dense polyline of every contour.
"""

import numpy as np


def anello(cm, passo=0.25):
    P = []
    x = y = None
    for k in cm:
        if k[0] in "ML":
            P.append((k[1], k[2]))
            x, y = k[1], k[2]
        elif k[0] == "A":
            _, cx, cy, r, s, x2, y2 = k
            a = np.arctan2(y - cy, x - cx)
            b = np.arctan2(y2 - cy, x2 - cx)
            d = (b - a) * s % (2 * np.pi)
            n = max(2, int(np.ceil(d * r / passo)))
            t = a + s * d * np.arange(1, n) / n
            P += list(zip(cx + r * np.cos(t), cy + r * np.sin(t))) + [(x2, y2)]
            x, y = x2, y2
        elif k[0] == "C":
            t = np.linspace(0, 1, 17)[1:, None]
            p = [np.array(v, float) for v in ((x, y), k[1:3], k[3:5], k[5:7])]
            q = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t**3 * p[3]
            P += [tuple(v) for v in q]
            x, y = k[5], k[6]
    if len(P) > 1 and abs(P[0][0] - P[-1][0]) < 1e-9 and abs(P[0][1] - P[-1][1]) < 1e-9:
        P.pop()
    return P


def anelli(f):
    return [anello(f["contorno"])] + [anello(b) for b in f.get("fori", [])]


def poligono(f):
    from shapely.geometry import Polygon

    a = anelli(f)
    return Polygon(a[0], a[1:])


def percorso(f, k=1.0, ox=0.0, oy=0.0):
    """value of the d attribute of an SVG path"""
    o = []
    for cm in [f["contorno"]] + f.get("fori", []):
        x = y = 0
        for c in cm:
            if c[0] in "ML":
                o.append("%s%.2f %.2f" % (c[0], (c[1] - ox) * k, (c[2] - oy) * k))
                x, y = c[1:]
            elif c[0] == "A":
                a = np.arctan2(y - c[2], x - c[1])
                b = np.arctan2(c[6] - c[2], c[5] - c[1])
                d = (b - a) * c[4] % (2 * np.pi)
                o.append(
                    "A%.3f %.3f 0 %d %d %.2f %.2f"
                    % (c[3] * k, c[3] * k, d > np.pi, c[4] > 0, (c[5] - ox) * k, (c[6] - oy) * k)
                )
                x, y = c[5:]
            elif c[0] == "C":
                o.append("C" + " ".join("%.2f" % ((v - (ox, oy)[i % 2]) * k) for i, v in enumerate(c[1:])))
                x, y = c[5:]
            else:
                o.append("Z")
    return " ".join(o)
