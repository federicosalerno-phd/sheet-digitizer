"""Shared functions of the line reading (scripts 40-56): channels, directional response, fine estimate of
a segment.

Channels, as logarithms relative to the paper (graphite absorbs the three colours equally, sepia does not):
  S = lg - lr   sepia: the grain of the graphite cancels out, the red-brown lines remain
  D = lr        dark: graphite and black strokes
Each one has its wide mean removed (sigma 2 mm) and is divided by the local noise (the noise of a mean
over 1.5 mm, see _rumore). M1 = S for the sepia lines, M2 = D for the graphite. Unit: local noise.
Coordinates in raster px: centre of pixel (i, j) = (i, j); mm = origin + (px + 0.5) / ppm.
"""

import os, sys, json, time

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "3")
import numpy as np, cv2
from scipy.ndimage import percentile_filter
from comune import progetto, ORIGINE, SCARTO

cv2.setNumThreads(3)
CARTA = np.array(progetto("sheet.paper_bgr"), np.float32)
PPM = 10


def canali(col):
    L = -np.log(np.maximum(col.astype(np.float32), 3) / CARTA)
    return L[..., 1] - L[..., 2], L[..., 2]


def nucleo(t, lung, sig):
    """mean over lung px in direction t (radians), Gaussian sig across; returns kernel and normal"""
    r = lung // 2 + 5
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    a = x * np.cos(t) + y * np.sin(t)
    b = -x * np.sin(t) + y * np.cos(t)
    g = np.exp(-(b**2) / 2 / sig**2) * np.clip(lung / 2 + 0.5 - np.abs(a), 0, 1)
    return g / g.sum(), (-np.sin(t), np.cos(t))


OBL = [nucleo(np.radians(g), 15, 0.8) for g in (23, 67, 113, 157)]


def _rumore(M, minimo, b=10):
    """noise of a response averaged over 1.5 mm, measured in four directions where the drawing has almost no
    lines: median on 1 mm cells, then on 5 x 5 cells. Dense lines do not count as noise, the grain does.
    """
    h, w = M.shape
    H, W = -(-h // b) * b, -(-w // b) * b
    Q = []
    for g, n in OBL:
        A = cv2.filter2D(M, -1, g)
        dx, dy = int(round(3 * n[0])), int(round(3 * n[1]))
        r = np.abs(A - (np.roll(A, (dy, dx), (0, 1)) + np.roll(A, (-dy, -dx), (0, 1))) / 2)
        Q.append(cv2.resize(r, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST))
    b2 = b // 2
    hh, ww = Q[0].shape
    H2, W2 = -(-hh // b2) * b2, -(-ww // b2) * b2
    q = np.concatenate(
        [
            np.pad(r, ((0, H2 - hh), (0, W2 - ww)), mode="reflect")
            .reshape(H2 // b2, b2, W2 // b2, b2)
            .transpose(0, 2, 1, 3)
            .reshape(H2 // b2, W2 // b2, -1)
            for r in Q
        ],
        2,
    )
    m = np.median(q, 2).astype(np.float32) * 1.48
    m = cv2.GaussianBlur(np.maximum(cv2.medianBlur(m, 5), minimo), (0, 0), 1)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


FS, FD = 0.004, 0.006  # minimum noise of the two channels (clean paper)


def mappe(col):
    S, D = canali(col)
    S = S - cv2.GaussianBlur(S, (0, 0), 20)
    D = D - cv2.GaussianBlur(D, (0, 0), 20)
    return np.clip(S / _rumore(S, FS), -150, 150), np.clip(D / _rumore(D, FD), -150, 150)


def a_piastrelle(col, f, passo=1500, bordo=80):
    """applies f(tile) -> list of float maps; keeps the centre. Outputs int16 x 100"""
    h, w = col.shape[:2]
    out = None
    for j in range(0, h, passo):
        for i in range(0, w, passo):
            a, b, c, d = (
                max(0, j - bordo),
                min(h, j + passo + bordo),
                max(0, i - bordo),
                min(w, i + passo + bordo),
            )
            r = f(col[a:b, c:d])
            if out is None:
                out = [np.zeros((h, w), np.int16) for _ in r]
            for o, q in zip(out, r):
                o[j : j + passo, i : i + passo] = np.round(
                    q[j - a : j - a + passo, i - c : i - c + passo] * 100
                ).astype(np.int16)
    return out


SCALE = ((0.8, 3), (1.3, 5), (2.4, 8))  # (sigma of the centre, distance of the sides) in px


def risposta_o(M, lung):
    """contrast of a horizontal line: centre minus the DARKER of its two sides, after the mean over lung px. A
    step (edge of a tone) gives zero, a line on a step does not.
    """
    A = cv2.blur(M, (lung, 1))
    R = None
    for s, d in SCALE:
        g = cv2.GaussianBlur(A, (1, 2 * int(3 * s + 1) + 1), sigmaX=0.01, sigmaY=s)
        up = np.roll(g, d, 0)
        dn = np.roll(g, -d, 0)
        r = g - np.maximum(up, dn)
        r[:d] = 0
        r[-d:] = 0
        R = r if R is None else np.maximum(R, r)
    return R


def striscia(M, p, q, prima=0, dopo=0, semi=14, sub=0.5):
    """samples the map along p->q (px): rows = 1 px steps along the line, columns = offset across, from -semi
    to semi (step sub). Normal n = (-dy, dx): positive offset on the side of n
    """
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = np.hypot(*(q - p))
    u = (q - p) / L
    n = np.array([-u[1], u[0]])
    t = np.arange(-prima, L + dopo + 1e-6, 1.0)
    e = np.arange(-semi, semi + 1e-6, sub)
    X = (p[0] + t[:, None] * u[0] + e[None] * n[0]).astype(np.float32)
    Y = (p[1] + t[:, None] * u[1] + e[None] * n[1]).astype(np.float32)
    x0, y0 = int(np.floor(X.min())) - 2, int(np.floor(Y.min())) - 2
    x1, y1 = int(np.ceil(X.max())) + 3, int(np.ceil(Y.max())) + 3
    h, w = M.shape
    a, b, c, d = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
    if b - a < 3 or d - c < 3:
        return t, e, np.zeros(X.shape, np.float32)
    z = M[a:b, c:d].astype(np.float32) / (100 if M.dtype == np.int16 else 1)
    out = np.empty(X.shape, np.float32)
    for k in range(0, len(t), 30000):
        out[k : k + 30000] = cv2.remap(
            z, X[k : k + 30000] - c, Y[k : k + 30000] - a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    return t, e, out


def viterbi(u, P):
    """two states, off 0 and on with gain u: maximises the sum minus P for every change. Returns the mask"""
    n = len(u)
    a0, a1 = 0.0, -P
    b0 = np.zeros(n, bool)
    b1 = np.zeros(n, bool)
    for i, v in enumerate(u.tolist()):
        k0 = a1 - P > a0
        k1 = a0 - P > a1
        n0 = a1 - P if k0 else a0
        n1 = (a0 - P if k1 else a1) + v
        b0[i], b1[i] = k0, k1
        a0, a1 = n0, n1
    m = np.zeros(n, bool)
    s = a1 - P > a0
    for i in range(n - 1, -1, -1):
        m[i] = s
        if s:
            s = not b1[i]
        else:
            s = b0[i]
    return m


def picco(prof, e, c0=0.0, raggio=3.0):
    """subpixel centre of the profile maximum close to c0: centroid above half height. Returns centre, height,
    width at half height, base
    """
    k = np.abs(e - c0) <= raggio
    if not k.any():
        return None
    i = np.where(k)[0][np.argmax(prof[k])]
    st = e[1] - e[0]
    m = int(round(7 / st))
    sx, dx = prof[max(0, i - m) : i + 1], prof[i : i + m + 1]
    base = max(sx.min(), dx.min())
    h = prof[i] - base
    if h <= 0:
        return None
    f = base + h / 2
    a = i
    while a > 0 and prof[a - 1] > f:
        a -= 1
    b = i
    while b < len(prof) - 1 and prof[b + 1] > f:
        b += 1
    xa = e[a] - (0 if a == 0 else st * (prof[a] - f) / max(prof[a] - prof[a - 1], 1e-6))
    xb = e[b] + (0 if b == len(prof) - 1 else st * (prof[b] - f) / max(prof[b] - prof[b + 1], 1e-6))
    w = np.maximum(prof[a : b + 1] - f, 0)
    c = (w * e[a : b + 1]).sum() / w.sum() if w.sum() > 0 else e[i]
    return c, h, xb - xa, base


def retta_robusta(t, y, w, giri=6):
    """y = a + b t by least squares with Tukey weights; returns a, b, error of b, rms, share used"""
    k = np.ones(len(t))
    A = np.stack([np.ones(len(t)), t], 1)
    for _ in range(giri):
        W = w * k
        N = A.T @ (A * W[:, None]) + np.eye(2) * 1e-9
        c = np.linalg.solve(N, A.T @ (W * y))
        r = y - A @ c
        s = max(1.48 * np.median(np.abs(r)), 0.15)
        k = np.clip(1 - (r / (4.7 * s)) ** 2, 0, None) ** 2
    us = k > 0.1
    n = max(us.sum(), 1)
    rms = np.sqrt((r[us] ** 2).mean()) if us.any() else 9
    sb = np.sqrt(np.linalg.inv(N)[1, 1] * np.mean(w)) * max(rms, 0.15) * np.sqrt(n / max(n - 2, 1))
    return c[0], c[1], sb, rms, us.mean()


def centri(t, e, Z, pezzo=20, semi=3.0):
    """centre of the stroke, piecewise along the line"""
    n = max(1, int(round(len(t) / pezzo)))
    ta, ya, wa, la = [], [], [], []
    for ix in np.array_split(np.arange(len(t)), n):
        r = picco(cv2.GaussianBlur(Z[ix].mean(0)[None], (0, 0), 1.2)[0], e, 0, semi)
        if r and r[1] > 1.5:
            ta.append(t[ix].mean())
            ya.append(r[0])
            wa.append(min(r[1], 6.0))
            la.append(r[2])
    return np.array(ta), np.array(ya), np.array(wa), np.array(la)


def guadagno(Z, e, larg, A=None):
    """for each step along the line: +0.5 where the stroke exists, -0.5 where it is missing, 0 where a
    crossing line covers everything
    """
    d = max(3.0, larg / 2 + 1.7)
    c = Z[:, np.abs(e) <= max(0.8, larg * 0.3)].mean(1)
    s1 = Z[:, np.abs(e + d) <= 0.8].mean(1)
    s2 = Z[:, np.abs(e - d) <= 0.8].mean(1)
    f = lambda a, k: cv2.blur(a[:, None].astype(np.float32), (1, k))[:, 0]
    c, s1, s2 = f(c, 3), f(s1, 5), f(s2, 5)
    r = c - np.maximum(s1, s2)
    if A is None:
        A = np.median(r[r > np.median(r)]) if len(r) > 3 else r.max()
    A = max(A, 1.0)
    # the noise changes along the line (it may enter a tone): expected local contrast over 9 mm
    if len(r) > 120:
        A0 = A
        A = np.maximum(percentile_filter(r, 65, size=91, mode="nearest"), min(1.6, A0))
    base = max(np.median(s1), np.median(s2))
    u = np.clip(r / A - 0.5, -0.6, 0.6)
    inc = (np.minimum(s1, s2) > base + 0.5 * A) & (c > base + 0.5 * A)
    u[inc & (u < 0)] = 0
    return u, r, float(np.median(A))


T12, T40 = 3.6, 2.2  # thresholds of the response over 1.2 mm and over 4 mm, in units of noise


def rapporto_o(M1, M2, lunghe=None):
    """how many times the best horizontal line exceeds the threshold at every px"""
    R = None
    for M in (M1, M2):
        for L, T in lunghe or ((12, T12), (40, T40)):
            r = risposta_o(M, L) / T
            R = r if R is None else np.maximum(R, r)
    return R


def candidati_o(M1, M2, passo=1500, bordo=80, minimo=8, alta=1.0, bassa=0.7, lunghe=None):
    """horizontal ridge components: list of (x0, y0, x1, y1, strength) in px. M1, M2 int16 x 100"""
    h, w = M1.shape
    K = np.zeros((h, w), np.uint8)
    for j in range(0, h, passo):
        for i in range(0, w, passo):
            a, b, c, d = (
                max(0, j - bordo),
                min(h, j + passo + bordo),
                max(0, i - bordo),
                min(w, i + passo + bordo),
            )
            m1, m2 = M1[a:b, c:d], M2[a:b, c:d]
            if max(m1.max(), m2.max()) < 300:
                continue
            R = rapporto_o(m1.astype(np.float32) / 100, m2.astype(np.float32) / 100, lunghe)
            G = cv2.GaussianBlur(R, (1, 3), sigmaX=0.01, sigmaY=0.6)
            n = (R > bassa) & (G >= np.roll(G, 1, 0)) & (G > np.roll(G, -1, 0))
            K[j : j + passo, i : i + passo] = (n * np.clip(R * 60, 0, 255))[
                j - a : j - a + passo, i - c : i - c + passo
            ].astype(np.uint8)
    B = cv2.morphologyEx((K > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(B, connectivity=8)
    v = np.zeros(n)
    ys, xs = np.nonzero(K)
    l = lab[ys, xs]
    np.maximum.at(v, l, K[ys, xs])
    buone = np.where((v >= alta * 60) & (st[:, 2] >= minimo))[0]
    buone = buone[buone > 0]
    k = np.isin(l, buone)
    l, xs, ys, kk = l[k], xs[k], ys[k], K[ys[k], xs[k]]
    o = np.lexsort((xs, l))
    l, xs, ys, kk = l[o], xs[o], ys[o], kk[o]
    out = []
    for g in np.split(np.arange(len(l)), np.where(np.diff(l))[0] + 1):
        if len(g) < 3:
            continue
        x, y = xs[g].astype(float), ys[g].astype(float)
        X = np.stack([np.ones(len(x)), x - x.mean()], 1)
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        x0, x1 = x[0], x[-1]
        if len(x) < 25:
            c[1] = np.clip(c[1], -0.15, 0.15)
        out.append(
            (x0, c[0] + c[1] * (x0 - x.mean()), x1, c[0] + c[1] * (x1 - x.mean()), float(np.mean(kk)) / 60)
        )
    return out


def affina(Ms, p, q, estendi=40, minimo=10, semi=14, larga=3.0):
    """fine estimate of a straight stroke p->q (px). Ms = maps to choose from. Returns a list of strokes: p, q
    (free line), channel, A mean contrast in units of noise, larg (px), sb error of the slope, rms, usati,
    residual slope pend
    """
    p, q = np.asarray(p, float), np.asarray(q, float)
    best = None
    for ic, M in enumerate(Ms):
        P, Q = p, q
        for giro in range(2):
            t, e, Z = striscia(M, P, Q, semi=semi)
            tt, yy, ww, ll = centri(
                t, e, Z, pezzo=20 if len(t) >= 60 else 12, semi=larga if giro == 0 else 2.0
            )
            if len(tt) < 1:
                break
            if len(tt) < 3 or len(t) < 30:
                a, b = np.average(yy, weights=ww), 0.0
            else:
                a, b, *_ = retta_robusta(tt, yy, ww)
            u = (Q - P) / np.hypot(*(Q - P))
            n = np.array([-u[1], u[0]])
            P, Q = P + n * a, Q + n * (a + b * t[-1])
        else:
            pr = np.median(Z, 0) if len(t) > 60 else Z.mean(0)
            r = picco(cv2.GaussianBlur(pr[None], (0, 0), 1)[0], e, 0, 2)
            f = r[1] if r else 0
            if best is None or f > best[0]:
                best = (f, ic, P, Q)
    if best is None:
        return []
    _, ic, P, Q = best
    M = Ms[ic]
    t, e, Z = striscia(M, P, Q, estendi, estendi, semi)
    tt, yy, ww, ll = centri(t, e, Z, 20, 2.5)
    if len(tt) == 0:
        return []
    larg = float(np.median(ll))
    if len(tt) >= 6:  # follows the slow waves of the paper
        ys = np.array([np.median(yy[max(0, i - 2) : i + 3]) for i in range(len(yy))])
        off = np.clip(np.interp(t, tt, ys), -4, 4)
        X = ((e[None] + off[:, None] - e[0]) / (e[1] - e[0])).astype(np.float32)
        Z = cv2.remap(
            Z,
            X,
            np.repeat(np.arange(len(t), dtype=np.float32)[:, None], len(e), 1),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    u, r, A = guadagno(Z, e, larg)
    m = viterbi(u, float(np.clip(0.8 + 5 / A, 1, 2.8)))
    if not m.any():
        return []
    L = np.hypot(*(Q - P))
    uu = (Q - P) / L
    n = np.array([-uu[1], uu[0]])
    out = []
    d = np.diff(np.r_[0, m.astype(int), 0])
    ini, fin = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    for i, j in zip(ini, fin):
        if j - i < minimo:
            continue
        ta, tb = t[i], t[j]
        k = (tt >= ta) & (tt <= tb)
        am = float(r[i : j + 1].mean())
        if k.sum() >= 3:
            a, b, sb, rms, us = retta_robusta(tt[k], yy[k], ww[k])
        else:
            tz, yz, wz, _ = centri(
                t[i : j + 1], e, striscia(M, P + uu * ta, P + uu * tb, semi=semi)[2][: j - i + 1], 10, 2.5
            )
            if len(tz) == 0:
                continue
            a, b, sb, rms, us = float(np.average(yz, weights=wz)), 0.0, 0.05, float(np.std(yz)), 1.0
        lw = float(np.median(ll[k])) if k.any() else larg
        out.append(
            dict(
                p=P + uu * ta + n * (a + b * ta),
                q=P + uu * tb + n * (a + b * tb),
                canale=ic,
                A=am,
                larg=lw,
                sb=float(sb),
                rms=float(rms),
                usati=float(us),
                lung=float(tb - ta),
            )
        )
    return out


# only the ones the sheet has   # mm of the drawing
ZONE = {
    n: progetto("drawing.line_areas_mm")[k]
    for n, k in (("edificio", "building"), ("chiave", "key"), ("tabella", "table"), ("scala", "scale_bar"))
    if k in progetto("drawing.line_areas_mm")
}


def zona_di(x, y):
    for n, (a, b, c, d) in ZONE.items():
        if a <= x <= c and b <= y <= d:
            return n
    return None


def senza_doppi(T, forma, tieni=12, base=None):
    """T: strokes with p, q, larg, A, lung. From the strongest to the weakest; whatever already lies under a
    kept stroke is removed
    """
    oc = np.zeros(forma, np.uint8) if base is None else base
    out = []
    for s in sorted(T, key=lambda s: -s["A"] * np.sqrt(s["lung"])):
        p, q = np.asarray(s["p"], float), np.asarray(s["q"], float)
        L = np.hypot(*(q - p))
        n = int(L) + 1
        t = np.linspace(0, 1, n)[:, None]
        c = p + (q - p) * t
        i = np.clip(np.round(c).astype(int), 0, [forma[1] - 1, forma[0] - 1])
        lib = oc[i[:, 1], i[:, 0]] == 0
        if lib.mean() > 0.85:
            pezzi = [(0, n - 1)]
        else:
            d = np.diff(np.r_[0, lib.astype(int), 0])
            pezzi = [
                (a, b - 1)
                for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])
                if b - a >= max(tieni, 0.25 * L)
            ]
        for a, b in pezzi:
            z = dict(s)
            z["p"], z["q"] = c[a], c[b]
            z["lung"] = float(np.hypot(*(c[b] - c[a])))
            out.append(z)
            cv2.line(
                oc,
                tuple(int(v) for v in np.round(c[a])),
                tuple(int(v) for v in np.round(c[b])),
                1,
                max(3, int(round(s["larg"] * 0.9)) | 1),
            )
    return out, oc


def misura(Ms, s, semi=14):
    """reads again a stroke already found, between its ends: free line, contrast, width, rms"""
    M = Ms[s["canale"]]
    p, q = np.asarray(s["p"], float), np.asarray(s["q"], float)
    t, e, Z = striscia(M, p, q, semi=semi)
    tt, yy, ww, ll = centri(t, e, Z, 20 if len(t) >= 60 else 12, 3.2)
    if len(tt) == 0:
        return s
    L = np.hypot(*(q - p))
    u = (q - p) / L
    n = np.array([-u[1], u[0]])
    if len(tt) >= 3:
        a, b, sb, rms, us = retta_robusta(tt, yy, ww)
    else:
        a, b, sb, rms, us = float(np.average(yy, weights=ww)), 0.0, 0.05, float(np.std(yy)), 1.0
    z = dict(s)
    z.update(
        p=p + n * a,
        q=q + n * (a + b * L),
        sb=float(sb),
        rms=float(rms),
        usati=float(us),
        lung=float(L),
        larg=float(np.median(ll)),
    )
    return z


def ponte(Ms, a, b):
    """is there enough stroke between the end of a and the start of b for them to be the same line?"""
    p, q = np.asarray(a["q"], float), np.asarray(b["p"], float)
    g = np.hypot(*(q - p))
    if g < 4:
        return True
    best = -9
    for M in Ms:
        t, e, Z = striscia(M, p, q, semi=10)
        n = max(1, int(round(len(t) / 12)))
        v = []
        d = 3.0
        for ix in np.array_split(np.arange(len(t)), n):
            f = Z[ix].mean(0)
            k = np.abs(e) <= 1.6
            i = np.where(k)[0][np.argmax(f[k])]
            c = e[i]
            l, r = f[np.abs(e - c + d) <= 0.8].mean(), f[np.abs(e - c - d) <= 0.8].mean()
            inc = min(l, r) > f[i] * 0.7 and f[i] > 2.5 and len(ix) < 14 and n <= 2  # crossing
            v.append(9.0 if inc else f[i] - max(l, r))
        v = np.array(v)
        best = max(best, min(np.mean(np.minimum(v, 3.0)), 3 * np.mean(v > 0.6) - 0.9))
    # between two strong strokes the bridge cannot be a shadow: at least 15% of their contrast
    A = min(a.get("A", 0), b.get("A", 99))
    return best > max(0.8 if g < 40 else 1.15, min(0.15 * A, 2.0))


def unisci(Ms, T, vuoto=150, scarto=1.8):
    """chains of nearly horizontal strokes on the same line, joined where the bridge holds"""
    T = sorted(T, key=lambda s: s["p"][0])
    X = np.array([s["p"][0] for s in T])
    usati = np.zeros(len(T), bool)
    out = []
    for i, s in enumerate(T):
        if usati[i]:
            continue
        usati[i] = True
        c = dict(s)
        pesi = [s["lung"] * s["A"]]
        n = 1
        while True:
            k = np.where((X > c["q"][0] - 8) & (X < c["q"][0] + vuoto) & ~usati)[0]
            ok = None
            # really inclined: the line is extended, otherwise the mean level
            d = c["q"] - c["p"]
            b = d[1] / d[0]
            ob = abs(b) > 0.0175 and c["lung"] > 60
            for j in k[np.argsort(X[k])]:
                w = T[j]["q"] - T[j]["p"]
                bj = w[1] / w[0]
                if ob:
                    buono = abs(T[j]["p"][1] - c["q"][1] - b * (X[j] - c["q"][0])) < 2 and abs(bj - b) < 0.02
                else:
                    buono = abs(
                        (T[j]["p"][1] + T[j]["q"][1]) / 2 - (c["p"][1] + c["q"][1]) / 2
                    ) < scarto + 0.004 * min(c["lung"], 400) and not (abs(bj) > 0.0175 and T[j]["lung"] > 60)
                if (
                    buono
                    and abs(T[j]["p"][1] - c["q"][1]) < (scarto if not ob else 9)
                    and T[j]["q"][0] > c["q"][0] + 3
                ):
                    if ponte(Ms, c, T[j]):
                        ok = j
                    break
            if ok is None:
                break
            z = T[ok]
            usati[ok] = True
            n += 1
            L = c["lung"] + z["lung"]
            can = c["canale"] if c["lung"] * c["A"] > z["lung"] * z["A"] else z["canale"]
            c.update(q=z["q"], A=(c["A"] * c["lung"] + z["A"] * z["lung"]) / L, lung=L, canale=can)
        if n > 1:
            c = misura(Ms, c)
            c["pezzi"] = n
        out.append(c)
    return out


def pastello(col):
    """dense coloured pencil (red of the parapets, friezes, seats): there the texture of the pastel imitates
    strokes
    """
    S, D = canali(col)
    return cv2.GaussianBlur(np.maximum(np.abs(S), 0), (0, 0), 5) > 0.15


def grana(col):
    """graphite tone with the grain of the pencil: high noise in the dark channel"""
    D = canali(col)[1]
    out = np.zeros(D.shape, bool)
    for j in range(0, D.shape[0], 1500):
        a, b = max(0, j - 80), min(D.shape[0], j + 1580)
        out[j : j + 1500] = (_rumore(D[a:b], 0.001) > GRANA)[j - a : j - a + 1500]
    return out


GRANA = 0.016
