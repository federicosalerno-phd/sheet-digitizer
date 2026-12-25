"""Independent check of the close-ups, and new registration of a photo that fell into a wrong minimum.
The features are matched again WITHOUT the current pose (no search radius), first with a RANSAC
similarity and then with a homography; the distance between the two positions of those points tells
whether the photo is in its place (rows and asterisks of the table repeat every 4 mm).

Usage: 05f_riaggancio.py verifica WORK            table of the deviations
       05f_riaggancio.py riaggancia WORK N REF    rewrites H of N in globale.json and its pairs in inlier.npz
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json
from scipy.spatial import cKDTree

modo, wk = sys.argv[1:3]
fg = os.path.join(wk, "globale.json")
G = json.load(open(fg))
K = G["k_foto"]
ns = list(G["H"])
CA = progetto("sheet.opening_mm")
_c = {}


def F(n):
    if n not in _c:
        z = np.load(os.path.join(wk, "feat", n + ".npz"))
        o = (z["rk"] < 38) | (z["rk"] == 200)
        p = z["p"][o].astype(float)
        m = app(np.array(G["H"][n]), undist(p, K[n]))
        i = (m[:, 0] > CA[0]) & (m[:, 0] < CA[2]) & (m[:, 1] > CA[1]) & (m[:, 1] < CA[3])
        _c[n] = dict(p=p, d=z["d"][o], rk=z["rk"][o], m=m, i=i)
    return _c[n]


def libera(u, r):
    a, b = F(u), F(r)
    sr = scala_px_mm(np.array(G["H"][r]), C0)[0]
    A = np.flatnonzero(a["i"] & (a["rk"] == 200))
    lo, hi = a["m"][a["i"]].min(0) - 15, a["m"][a["i"]].max(0) + 15
    B = np.flatnonzero(
        b["i"] & ((b["rk"] == 200) | (sr * NORM < 30)) & (b["m"] > lo).all(1) & (b["m"] < hi).all(1)
    )
    if len(B) < 50:
        return None
    D = a["d"][A] @ b["d"][B].T
    j = D.argmax(1)
    q = np.arange(len(j))
    v = D[q, j].copy()
    D[q, j] = -1
    ok = (2 - 2 * v) < 0.64 * (2 - 2 * D.max(1))
    if ok.sum() < 12:
        return None
    P, Q = undist(a["p"][A[ok]], K[u]), b["m"][B[j[ok]]]
    M, i = cv2.estimateAffinePartial2D(
        P, Q, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=50000, confidence=0.9999
    )
    if (
        M is None
        or i.sum() < 15
        or not 0.7 < 1 / np.hypot(M[0, 0], M[1, 0]) / scala_px_mm(np.array(G["H"][u]), C0)[0] < 1.4
    ):
        return None
    i = i.ravel() > 0
    return P[i], Q[i]


if modo == "verifica":
    for u in ns:
        if scala_px_mm(np.array(G["H"][u]), C0)[0] * NORM < 30:
            continue
        o = []
        for r in ns:
            if r == u:
                continue
            t = libera(u, r)
            if t:
                e = np.linalg.norm(app(np.array(G["H"][u]), t[0]) - t[1], axis=1)
                o.append((len(e), r, round(float(np.median(e)), 2), round(float(np.percentile(e, 90)), 2)))
        o.sort(reverse=True)
        print(
            u,
            "mediana delle mediane %.2f mm" % np.median([x[2] for x in o]) if o else "nessun riscontro",
            [x[1:] + (x[0],) for x in o[:5]],
            flush=True,
        )
else:
    u, r = sys.argv[3:5]
    P, Q = libera(u, r)
    X, m = cv2.findHomography((P - C0) / F0, Q, cv2.USAC_MAGSAC, 1.0)
    X = X @ np.array([[1 / F0, 0, -C0[0] / F0], [0, 1 / F0, -C0[1] / F0], [0, 0, 1]])
    if progetto("growth.rigid_pose"):
        X = posa_rigida(P, Q)
        i = np.linalg.norm(app(X, P) - Q, axis=1) < 1.5
        X = posa_rigida(P[i], Q[i])
        i = np.linalg.norm(app(X, P) - Q, axis=1) < 0.8
        X = posa_rigida(P[i], Q[i])
        print("posa rigida, inlier %d/%d" % (i.sum(), len(P)))
    G["H"][u] = (X / X[2, 2]).tolist()
    _c.pop(u, None)
    Z = dict(np.load(os.path.join(wk, "inlier.npz")))
    Z = {q: v for q, v in Z.items() if u not in q.split("_")}
    a = F(u)
    n = 0
    for s in ns:  # guided matching repeated from the corrected pose, radius 2 mm
        if s == u:
            continue
        b = F(s)
        A, B = np.flatnonzero(a["i"]), np.flatnonzero(b["i"])
        d, j = cKDTree(b["m"][B]).query(a["m"][A], k=16, distance_upper_bound=2.0, workers=3)
        bad = j == len(B)
        jj = np.where(bad, 0, j)
        w = 2 - 2 * np.einsum("nd,nkd->nk", a["d"][A], b["d"][B[jj]])
        w[bad] = 9
        t = w.argmin(1)
        q = np.arange(len(A))
        v = w[q, t]
        ps = b["m"][B[jj[q, t]]]
        v2 = np.where(((b["m"][B[jj]] - ps[:, None]) ** 2).sum(-1) < 0.0225, 9, w).min(1)
        ok = np.flatnonzero((v < 0.72 * v2) & (v < 0.5))
        if len(ok) < 12:
            continue
        ia, ib = A[ok], B[jj[ok, t[ok]]]
        _, m = cv2.findHomography(a["m"][ia], b["m"][ib], cv2.USAC_MAGSAC, 0.9)
        if m is None or m.sum() < 12 or m.mean() < 0.3:
            continue
        m = m.ravel() > 0
        k_, e = sorted((u, s)), np.c_[a["p"][ia[m]], b["p"][ib[m]]]
        Z["_".join(k_)] = e if k_[0] == u else e[:, [2, 3, 0, 1]]
        n += 1
        print("  ", s, m.sum(), "/", len(ok))
    G["coppie"] = {q: v for q, v in G["coppie"].items() if u not in q.split("_") or q in Z}
    [G["coppie"].__setitem__(q, [len(v), len(v)]) for q, v in Z.items() if u in q.split("_")]
    json.dump(G, open(fg, "w"))
    np.savez(os.path.join(wk, "inlier.npz"), **Z)
    print("riagganciata", u, "a", r, "con", n, "coppie")
