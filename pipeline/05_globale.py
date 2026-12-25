"""Guided matching on all overlapping pairs and global adjustment.

Usage: 05_globale.py PHOTOS WORK K1 | 05_globale.py PHOTOS WORK ripassa [RADIUS_mm THRESHOLD_mm]     (defaults 2.5 and .9)
Two solutions: 'pura' (one homography per photo, k = 0) and 'lente' (plus k1 shared by all photos, fixed by the straight lines).
Writes: work/globale.json and work/inlier.npz
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibra import *
from scipy.spatial import cKDTree
import time

wk = sys.argv[2]
I = json.load(open(os.path.join(wk, "iniziali.json")))
k0 = I["k"]
CARTA = I["carta"]
bordi = json.load(open(os.path.join(wk, "bordi.json")))
ns = [n for n in foto(sys.argv[1]) if n in I["foto"]]
ix = {n: i for i, n in enumerate(ns)}
D = {}
P = {}
for n in ns:
    z = np.load(os.path.join(wk, "feat", n + ".npz"))
    o = (z["rk"] < 38) | (z["rk"] == 200)
    P[n] = z["p"][o].astype(float)
    D[n] = z["d"][o]


def guidati(Hs, k, raggio, thr):
    """for every point of A the best descriptor of B within `raggio` mm, ratio test on the neighbours, mutual"""
    mm = {}
    T = {}
    sel = {}
    for n in ns:
        m = app(Hs[n], undist(P[n], k[n] if isinstance(k, dict) else k))
        o = np.flatnonzero(
            (m[:, 0] > CARTA[0]) & (m[:, 0] < CARTA[2]) & (m[:, 1] > CARTA[1]) & (m[:, 1] < CARTA[3])
        )
        sel[n] = o
        mm[n] = m[o]
        T[n] = cKDTree(m[o])
    out = {}
    for i, a in enumerate(ns):
        for b in ns[i + 1 :]:
            lo = np.maximum(mm[a].min(0), mm[b].min(0))
            hi = np.minimum(mm[a].max(0), mm[b].max(0))
            if (hi - lo < 15).any():
                continue

            def verso(x, y):
                q = np.flatnonzero((mm[x] >= lo).all(1) & (mm[x] <= hi).all(1))
                K = 24
                d, j = T[y].query(mm[x][q], k=K, distance_upper_bound=raggio, workers=3)
                bad = j == len(mm[y])
                jj = np.where(bad, 0, j)
                s = np.empty(j.shape, np.float32)
                for u in range(0, len(q), 4000):
                    s[u : u + 4000] = np.einsum(
                        "nd,nkd->nk", D[x][sel[x][q[u : u + 4000]]], D[y][sel[y][jj[u : u + 4000]]]
                    )
                s = 2 - 2 * s
                s[bad] = 9
                r = np.arange(len(q))
                bj = s.argmin(1)
                v = s[r, bj].copy()
                pos = mm[y][jj[r, bj]]
                # second best: only if it lies on another point (same position = another SIFT orientation)
                vic = ((mm[y][jj] - pos[:, None]) ** 2).sum(-1) < 0.15**2
                s2 = np.where(vic, 9, s).min(1)
                ok = (v < 0.72 * s2) & (v < 0.5)
                return dict(zip(q[ok].tolist(), jj[r, bj][ok].tolist()))

            ab, ba = verso(a, b), verso(b, a)
            m = np.array([(u, v) for u, v in ab.items() if ba.get(v) == u])
            if len(m) < 12:
                continue
            pa, pb = mm[a][m[:, 0]], mm[b][m[:, 1]]
            X, ms = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, thr, maxIters=5000, confidence=0.999)
            if X is None:
                continue
            o = ms.ravel() > 0
            if o.sum() < 12 or o.mean() < 0.3:
                continue
            out[a, b] = (sel[a][m[o, 0]], sel[b][m[o, 1]], len(m))
    return out


def dirada(p, nmax=250):
    """Sparse subset: round robin over cells of CELLA px."""
    if len(p) <= nmax:
        return np.arange(len(p))
    c = (p // CELLA).astype(int)
    c = c[:, 0] * 100 + c[:, 1]
    rng = np.random.default_rng(0)
    o = rng.permutation(len(p))
    o = o[np.argsort(c[o], kind="stable")]
    cc = c[o]
    st = np.r_[0, np.flatnonzero(np.diff(cc)) + 1]
    rk = np.arange(len(o)) - np.repeat(st, np.diff(np.r_[st, len(o)]))
    return o[np.argsort(rk, kind="stable")[:nmax]]


N1 = np.array([[1 / F0, 0, -C0[0] / F0], [0, 1 / F0, -C0[1] / F0], [0, 0, 1]])
Hbase = lambda k: np.array(calib(bordi, k)["H"])


def aggiusta(coppie, Hs, k, con_k, giri=25, hub=0.6):
    A = {n: (Hs[n] @ np.linalg.inv(N1)) for n in ns}
    A = {n: a / a[2, 2] for n, a in A.items()}
    lib = [n for n in ns if n != BASE]
    col = {n: 8 * i for i, n in enumerate(lib)}
    nk = 8 * len(lib)
    NP = nk + 2
    oss = []
    for (a, b), (ia, ib, _) in coppie.items():
        s = dirada(P[a][ia])
        oss.append((a, b, (P[a][ia[s]] - C0) / F0, (P[b][ib[s]] - C0) / F0))
    k = np.array(k, float)
    lam = 1e-6
    prev = None
    PF = progetto("global.shape_weight")

    def forma(M, n):
        """Deviation from square pixels and orthogonal plane, in mm at a quarter of the photo (as in 05e):
        holds photos that hang on few points.
        """
        g = np.linalg.inv(M)
        a, b = g[:, 0], g[:, 1]
        m = np.linalg.norm(a)
        a, b = a / m, b / m
        c = a @ b
        return np.array([np.sqrt(b @ b - c * c) - 1, c]) * W / 4 * SMM[n]

    SMM = {n: 1 / float(scala_px_mm(Hs[n], C0)[0]) for n in ns}

    def valuta(A, k, jac):
        A = dict(A)
        A[BASE] = Hbase(k) @ np.linalg.inv(N1)
        A[BASE] /= A[BASE][2, 2]
        if jac and con_k:
            dB = []
            for q in range(2):
                e = np.zeros(2)
                e[q] = 1e-4
                X = Hbase(k + e) @ np.linalg.inv(N1)
                dB.append((X / X[2, 2] - A[BASE]) / 1e-4)
        JJ = np.zeros((NP, NP))
        g = np.zeros(NP)
        cost = 0
        tot = []
        for a, b, xa, xb in oss:
            R = []
            Js = []
            for n, x in ((a, xa), (b, xb)):
                r2 = (x**2).sum(1)
                f = 1 + k[0] * r2 + k[1] * r2 * r2
                u = x * f[:, None]
                M = A[n]
                w = u @ M[2, :2] + M[2, 2]
                X = (u @ M[0, :2] + M[0, 2]) / w
                Y = (u @ M[1, :2] + M[1, 2]) / w
                R.append(np.c_[X, Y])
                if jac:
                    z = np.zeros_like(X)
                    o = 1 / w
                    J = np.stack(
                        [
                            np.stack(
                                [u[:, 0] * o, u[:, 1] * o, o, z, z, z, -X * u[:, 0] * o, -X * u[:, 1] * o], 1
                            ),
                            np.stack(
                                [z, z, z, u[:, 0] * o, u[:, 1] * o, o, -Y * u[:, 0] * o, -Y * u[:, 1] * o], 1
                            ),
                        ],
                        1,
                    )
                    du = np.stack([x * r2[:, None], x * (r2 * r2)[:, None]], 2)  # n,2,2
                    dX = np.stack(
                        [
                            (M[0, :2] - X[:, None] * M[2, :2]) * o[:, None],
                            (M[1, :2] - Y[:, None] * M[2, :2]) * o[:, None],
                        ],
                        1,
                    )
                    Jk = np.einsum("nij,njk->nik", dX, du)
                    if n == BASE and con_k:
                        for q in range(2):
                            Jk[:, :, q] += np.einsum("nij,j->ni", J, dB[q].ravel()[:8])
                    Js.append((n, J, Jk))
            r = R[0] - R[1]
            e = np.linalg.norm(r, axis=1)
            w = np.where(e < hub, 1, hub / np.maximum(e, 1e-9))
            wp = 1 / np.sqrt(len(e) / 50 + 1)  # no pair dominates
            cost += wp * np.where(e < hub, e * e, 2 * hub * e - hub * hub).sum()
            tot.append(e)
            if jac:
                idx = []
                Jt = []
                for (n, J, Jk), sg in zip(Js, (1, -1)):
                    if n in col:
                        idx += list(range(col[n], col[n] + 8))
                        Jt.append(sg * J)
                if con_k:
                    idx += [nk, nk + 1]
                    Jt.append(Js[0][2] - Js[1][2])
                Jt = np.concatenate(Jt, 2).reshape(2 * len(e), -1)
                ww = np.repeat(w * wp, 2)
                idx = np.array(idx)
                JJ[np.ix_(idx, idx)] += Jt.T @ (Jt * ww[:, None])
                g[idx] += Jt.T @ (ww * r.ravel())
        if PF:
            for n in lib:
                r0 = forma(A[n], n)
                cost += PF * r0 @ r0
                if jac:
                    J = np.zeros((2, 8))
                    for j in range(8):
                        v = A[n].ravel().copy()
                        h = 1e-6 * max(1, abs(v[j]))
                        v[j] += h
                        J[:, j] = (forma(v.reshape(3, 3), n) - r0) / h
                    i = col[n]
                    JJ[i : i + 8, i : i + 8] += PF * J.T @ J
                    g[i : i + 8] += PF * J.T @ r0
        return cost, JJ, g, np.concatenate(tot), A

    cost, JJ, g, e, _ = valuta(A, k, True)
    for it in range(giri):
        d = np.diag(JJ).copy()
        d[d == 0] = 1
        dx = -np.linalg.solve(JJ + np.diag(lam * d + (0 if con_k else (np.arange(NP) >= nk) * 1.0)), g)
        A2 = dict(A)
        for n in lib:
            q = A[n].ravel().copy()
            q[:8] += dx[col[n] : col[n] + 8]
            A2[n] = q.reshape(3, 3)
        k2 = k + dx[nk:] if con_k else k
        c2, JJ2, g2, e2, _ = valuta(A2, k2, True)
        if c2 < cost:
            fine = (cost - c2) < 1e-7 * cost
            A, k, cost, JJ, g, e = A2, k2, c2, JJ2, g2, e2
            lam = max(lam / 5, 1e-9)
            if fine:
                break
        else:
            lam *= 10
        if lam > 1e4:
            break
    A = valuta(A, k, False)[4]
    print(
        "   giri %d  k %s  residuo mediano %.3f mm  rms %.3f  p95 %.3f  (n %d)"
        % (it + 1, np.round(k, 5), np.median(e), np.sqrt((e**2).mean()), np.percentile(e, 95), len(e)),
        flush=True,
    )
    return {n: a @ N1 / (a @ N1)[2, 2] for n, a in A.items()}, k


t = time.time()
if sys.argv[3] == "ripassa":
    # second pass: matches repeated with the lens of 05e (k per photo), tight radius; then 05e is run again
    G = json.load(open(os.path.join(wk, "globale.json")))
    ns = [n for n in ns if n in G["H"]]
    ra, th = map(float, sys.argv[4:6]) if len(sys.argv) > 5 else (2.5, 0.9)
    cp = guidati({n: np.array(v) for n, v in G["H"].items()}, G["k_foto"], ra, th)
    print(
        "ripassa: %d coppie, %d inlier %.0fs"
        % (len(cp), sum(len(v[0]) for v in cp.values()), time.time() - t)
    )
    G["coppie"] = {a + "_" + b: [len(v[0]), v[2]] for (a, b), v in cp.items()}
    json.dump(G, open(os.path.join(wk, "globale.json"), "w"))
    np.savez(
        os.path.join(wk, "inlier.npz"),
        **{a + "_" + b: np.c_[P[a][v[0]], P[b][v[1]]] for (a, b), v in cp.items()},
    )
    sys.exit()
# lens: from the straight lines of the base photo (05c_lente_rette.py), not from the matches: the waves of the
# paper mix with the distortion, and the homographies alone would give a lens that bends the straight lines
KL = np.array([float(sys.argv[3]), 0.0])
Hs = {n: np.array(v["H"]) for n, v in I["foto"].items()}
k = KL
for raggio, thr in ((6, 1.6), (3, 1.0)):
    cp = guidati(Hs, k, raggio, thr)
    print(
        "raggio %.0f mm: %d coppie, %d inlier  %.0fs"
        % (raggio, len(cp), sum(len(v[0]) for v in cp.values()), time.time() - t),
        flush=True,
    )
    Hs, _ = aggiusta(cp, Hs, k, False)
print("stesse coppie, lente libera:")
Hl, kl = aggiusta(cp, Hs, k, True)
print("stesse coppie, omografia pura (k = 0):")
z = np.zeros(2)
H0 = {}
for n in ns:
    gx, gy = np.meshgrid(np.linspace(0, W, 12), np.linspace(0, H, 9))
    q = np.c_[gx.ravel(), gy.ravel()]
    H0[n] = cv2.findHomography((q - C0) / F0, app(Hs[n], undist(q, k)), 0)[0] @ N1
Hp, _ = aggiusta(cp, H0, z, False)
json.dump(
    dict(
        k=k.tolist(),
        k_libera=kl.tolist(),
        H={n: v.tolist() for n, v in Hs.items()},
        H_pura={n: v.tolist() for n, v in Hp.items()},
        coppie={a + "_" + b: [len(v[0]), v[2]] for (a, b), v in cp.items()},
    ),
    open(os.path.join(wk, "globale.json"), "w"),
)
np.savez(
    os.path.join(wk, "inlier.npz"), **{a + "_" + b: np.c_[P[a][v[0]], P[b][v[1]]] for (a, b), v in cp.items()}
)
print("fatto %.0fs" % (time.time() - t))
