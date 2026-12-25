"""Lens in the close-ups: the lower edge of the frame (straight) in the photos of the strip.

Usage: 05d_lente_striscia.py PHOTOS WORK
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json
from scipy.optimize import least_squares

fl = foto(sys.argv[1])
P = {}
r4 = W / 2048
W2 = W / 2
for n in progetto("frame_edge.photos"):
    g = cv2.resize(cv2.imread(fl[n]), (2048, 1536), interpolation=cv2.INTER_AREA).astype(np.float32).mean(2)
    g = cv2.GaussianBlur(g, (0, 0), 8, sigmaY=2)
    # from light wood to shadow the gradient is negative
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5)
    xs = np.arange(40, 2010, 16)
    z = dy[slice(*progetto("frame_edge.rows_px")), xs]
    # smooth minimum cost path (dynamic programming)
    c = z.copy()
    B = np.zeros(c.shape, int)
    r = np.arange(len(c))
    for j in range(1, len(xs)):
        cand = np.stack(
            [
                np.where((r + o >= 0) & (r + o < len(r)), c[np.clip(r + o, 0, len(r) - 1), j - 1], 1e9)
                + abs(o) * 40
                for o in range(-4, 5)
            ]
        )
        b = cand.argmin(0)
        c[:, j] += cand[b, r]
        B[:, j] = np.clip(r + b - 4, 0, len(r) - 1)
    y = np.zeros(len(xs), int)
    y[-1] = c[:, -1].argmin()
    for j in range(len(xs) - 1, 0, -1):
        y[j - 1] = B[y[j], j]
    p = np.c_[xs, y + float(progetto("frame_edge.rows_px")[0])] * r4 + (r4 - 1) / 2
    u = np.polynomial.Polynomial.fit(p[:, 0], p[:, 1], 4)
    e = p[:, 1] - u(p[:, 0])
    ok = np.abs(e) < 3 * r4
    P[n] = p[ok]
    q = np.polyfit((p[ok, 0] - W2) / W2, p[ok, 1], 2)
    print(n, "freccia %.0f px a y = %.0f, punti %d, rumore %.1f px" % (-q[0], q[2], ok.sum(), e[ok].std()))


def res(k, ns):
    o = []
    for n in ns:
        q = undist(P[n], np.r_[k, 0][:2])
        d = q - q.mean(0)
        o.append(d @ np.linalg.svd(d, full_matrices=False)[2][1])
    return np.concatenate(o)


for m in (1, 2):
    r = least_squares(res, np.zeros(m), args=(list(P),), loss="soft_l1", f_scale=0.75 * r4, x_scale=0.01)
    print("insieme: k", r.x.round(4), "rms %.1f px" % np.sqrt((res(r.x, list(P)) ** 2).mean()))
print(
    "una per una (k1):",
    {
        n: round(
            float(
                least_squares(res, [0.0], args=([n],), loss="soft_l1", f_scale=0.75 * r4, x_scale=0.01).x[0]
            ),
            4,
        )
        for n in P
    },
)
for k in ((0.015, 0), (-0.0273, 0.0568)):
    print(k, "rms %.1f px" % np.sqrt((res(k, list(P)) ** 2).mean()))
json.dump({n: v.tolist() for n, v in P.items()}, open(os.path.join(sys.argv[2], "rette_striscia.json"), "w"))
