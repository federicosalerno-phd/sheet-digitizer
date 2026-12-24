"""Map of the thin strokes in the axes of the drawing.

Usage: 41_tratti.py [prova X0 Y0 X1 Y1]    (mm of the drawing)
Writes: work/m1.npy, work/m2.npy (sepia and dark channels in units of noise, x 100), work/tratti.png
(0 nothing, 1 sepia, 2 graphite, only the axis of the stroke dilated to its width), checks/06b_tratti.jpg
A px is a stroke if in one of the 16 directions the mean over 1.5 mm exceeds BOTH sides: the edge of a
tone does not pass.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *

ND, LU = 16, 15


def nuclei(sig):
    out = []
    r = LU // 2 + 5
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    for k in range(ND):
        t = np.pi * k / ND
        a = x * np.cos(t) + y * np.sin(t)
        b = -x * np.sin(t) + y * np.cos(t)
        g = np.exp(-(b**2) / 2 / sig**2) * np.clip(LU / 2 + 0.5 - np.abs(a), 0, 1)
        out.append((g / g.sum(), (-np.sin(t), np.cos(t))))
    return out


NU = [(nuclei(s), d) for s, d in ((0.8, 3), (1.6, 6))]


def risposta_dir(M):
    R = np.zeros(M.shape, np.float32)
    K = np.zeros(M.shape, np.uint8)
    for nn, d in NU:
        for k, (g, n) in enumerate(nn):
            A = cv2.filter2D(M, -1, g)
            dx, dy = int(round(d * n[0])), int(round(d * n[1]))
            r = A - np.maximum(np.roll(A, (dy, dx), (0, 1)), np.roll(A, (-dy, -dx), (0, 1)))
            m = r > R
            R[m] = r[m]
            K[m] = k
    return R, K


def pezzo(col):
    if np.ptp(cv2.blur(col, (9, 9))[..., 1][40:-40, 40:-40]) < 14:
        return [np.zeros(col.shape[:2], np.float32)] * 6
    M1, M2 = mappe(col)
    S, D = canali(col)
    r1, k1 = risposta_dir(M1)
    r2, k2 = risposta_dir(M2)
    f = lambda a: cv2.GaussianBlur(a, (0, 0), 1.2) - cv2.GaussianBlur(a, (0, 0), 7)
    return M1, M2, r1, r2, np.where(r1 > r2, k1, k2).astype(np.float32), f(S) / (np.abs(f(D)) + 0.03)


def isteresi(R, alta, bassa, lung):
    n, lab, st, _ = cv2.connectedComponentsWithStats((R > bassa * 100).astype(np.uint8), connectivity=8)
    v = np.zeros(n, np.int16)
    m = R > alta * 100
    np.maximum.at(v, lab[m], R[m])
    ok = (v > 0) & (np.maximum(st[:, 2], st[:, 3]) >= lung)
    ok[0] = False
    return ok[lab]


if __name__ == "__main__":
    t0 = time.time()
    col = cv2.imread("work/disegno_colore.png")
    inf = json.load(open("vector/assi.json"))["raster"]
    o = inf["origine_mm"]
    prova = len(sys.argv) > 2
    if prova:
        a = [int((float(v) - o[i % 2]) * 10) for i, v in enumerate(sys.argv[2:6])]
        col = col[a[1] : a[3], a[0] : a[2]]
    M1, M2, R1, R2, K, Q = a_piastrelle(col, pezzo, 1000)
    print("risposte %.0f s" % (time.time() - t0), flush=True)
    grana = (
        cv2.blur(
            (np.abs(canali(col)[1] - cv2.GaussianBlur(canali(col)[1], (0, 0), 3)) > 0.05).astype(np.float32),
            (41, 41),
        )
        > 0.3
    )
    T = isteresi(R1, 5.0, 2.4, 12) | isteresi(np.where(grana, R2 / 1.5, R2).astype(np.int16), 5.0, 2.4, 12)
    T = cv2.morphologyEx(T.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    E = np.where(T, np.where(Q > 22, 1, 2), 0).astype(np.uint8)
    p = "work/prova_" if prova else "work/"
    np.save(p + "m1.npy", M1)
    np.save(p + "m2.npy", M2)
    cv2.imwrite(p + "tratti.png", E)
    np.save(p + "dir.npy", K.astype(np.uint8) if K.max() < 256 else (K // 100).astype(np.uint8))
    im = np.full(E.shape + (3,), 255, np.uint8)
    im[E == 1] = (60, 70, 160)
    im[E == 2] = (70, 70, 70)
    f = 1800 / im.shape[1]
    cv2.imwrite(
        "checks/06b_tratti.jpg" if not prova else p + "tratti.jpg",
        cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA),
        [1, 88],
    )
    print(
        "tratti %.2f%% del foglio, seppia %.0f%%, %.0f s"
        % (100 * T.mean(), 100 * (E == 1).sum() / T.sum(), time.time() - t0)
    )
