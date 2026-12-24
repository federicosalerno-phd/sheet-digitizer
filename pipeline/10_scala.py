"""Measures the 0-5 m scale bar (7 marks: 0 .5 1 2 3 4 5 m) in one or more photos.

Usage: 10_scala.py PHOTOS WORK N1,N2,...
Reads: WORK/globale.json (plane of the frame, s = 1)
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json

NOM = np.array(list(progetto("scale_bar.ticks_mm")))


def misura(im, H, k, vis=None):
    pp = 20
    x0, y0, x1, y1 = progetto("scale_bar.window_mm")
    gx, gy = np.meshgrid(np.arange(x0, x1, 1 / pp), np.arange(y0, y1, 1 / pp))
    p = redist(app(np.linalg.inv(H), np.stack([gx, gy], -1)), k)
    g = cv2.remap(im, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    if vis:
        cv2.imwrite(vis, g)
    g = g.astype(np.float32)[..., 1]
    g = g - cv2.GaussianBlur(g, (0, 0), 60)
    # middle line between the two rows: maximises the contrast of the expected pattern, with free slope and
    # step
    xs = (gx[0] - x0) * pp
    best = None
    gb = cv2.GaussianBlur(cv2.blur(g, (1, int(0.9 * pp))), (0, 0), 2)

    def riga(y):
        return cv2.remap(
            gb, xs.astype(np.float32)[None], ((y - y0) * pp).astype(np.float32)[None], cv2.INTER_LINEAR
        )[0]

    for ym in np.arange(*progetto("scale_bar.middle_y_mm"), 0.1):
        for m in np.arange(-0.012, 0.0121, 0.002):
            for h in (0.8, 0.95):
                # >0: dark above
                yy = ym + m * (gx[0] - progetto("scale_bar.centre_x_mm"))
                d = riga(yy + h) - riga(yy - h)
                for a in np.arange(*progetto("scale_bar.start_x_mm"), 0.5):
                    t = gx[0] - a
                    q = np.zeros_like(t)
                    for i in range(len(NOM) - 1):
                        q[(t >= NOM[i]) & (t < NOM[i + 1])] = 1 if i % 2 == 0 else -1
                    c = d @ q
                    if best is None or c > best[0]:
                        best = (c, yy, h, a, ym, m)
    _, yy, h, a, ym, m = best
    up, lo = -riga(yy - h), -riga(yy + h)
    d = up - lo
    X = gx[0]
    o = []
    A = np.median(np.abs(d[(X > a + 3) & (X < a + NOM[-1] - 3)]))
    for i, n in enumerate(NOM):
        # rises at 0, then alternates
        z = (X > a + n - 3) & (X < a + n + 3)
        f = d[z] * (1 if i % 2 == 0 else -1)
        x = X[z]
        l0, l1 = (np.median(f[x < a + n - 1.5]), np.median(f[x > a + n + 1.5]))
        lv = (l0 + l1) / 2
        j = np.flatnonzero((f[:-1] < lv) & (f[1:] >= lv))
        if not len(j):
            o.append(np.nan)
            continue
        j = j[np.abs(x[j] - a - n).argmin()]
        o.append(x[j] + (lv - f[j]) / (f[j + 1] - f[j]) / pp)
    o = np.array(o)
    ok = np.isfinite(o)
    pf = np.polyfit(NOM[ok], o[ok], 1)
    r = o[ok] - np.polyval(pf, NOM[ok])
    n = ok.sum()
    se = np.sqrt((r @ r) / (n - 2) / ((NOM[ok] - NOM[ok].mean()) ** 2).sum()) * NOM[-1]
    return dict(
        stacchi=o.round(2).tolist(),
        estremi=float(o[-1] - o[0]),
        regressione=float(pf[0] * NOM[-1]),
        se=float(se),
        residui=r.round(2).tolist(),
        y=float(ym),
        pend=float(np.degrees(m)),
    )


if __name__ == "__main__":
    fl = foto(sys.argv[1])
    G = json.load(open(os.path.join(sys.argv[2], "globale.json")))
    for n in sys.argv[3].split(","):
        r = misura(
            cv2.imread(fl[n]),
            np.array(G["H"][n]),
            G["k_foto"][n],
            sys.argv[4] + "/scala_%s.png" % n if len(sys.argv) > 4 else None,
        )
        print(n, json.dumps(r), flush=True)
