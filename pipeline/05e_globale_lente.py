"""Global adjustment with a lens that depends on the focusing distance.

k1(photo) = a + b * (px_mm / RIF), k2 = c, k3 = d shared. Observations: all the inliers of inlier.npz and, as constraints,
the real straight lines (frame and border in the base, lower edge of the frame in the close-ups of the strip).
Usage: 05e_globale_lente.py WORK MODE      MODE: vincolata (writes globale.json) | pura (updates only H_pura, for comparison) | prova (comparison between models)
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibra import *

wk, modo = sys.argv[1:3]
G = json.load(open(os.path.join(wk, "globale.json")))
Z = np.load(os.path.join(wk, "inlier.npz"))
bordi = json.load(open(os.path.join(wk, "bordi.json")))
ns = list(G["H"])
Hs = {n: np.array(v) for n, v in G["H"].items()}
sig = {n: float(scala_px_mm(Hs[n], C0)[0]) / RIF for n in ns}
N1 = np.array([[1 / F0, 0, -C0[0] / F0], [0, 1 / F0, -C0[1] / F0], [0, 0, 1]])
N1i = np.linalg.inv(N1)
rng = np.random.default_rng(0)
NK = 4
kn = lambda q, n: np.array([q[0] + q[1] * sig[n], q[2], q[3]])
RT = [
    (BASE, np.array(v), 1 / progetto("photos.base_px_per_mm"))
    for n, v in json.load(open(os.path.join(wk, "rette_base.json"))).items()
    if n != "cornice " + progetto("frame.warped_side")
] + [
    (n, np.array(v), 1 / RIF)
    for n, v in json.load(open(os.path.join(wk, "rette_striscia.json"))).items()
    if n in Hs
]


def dirada(p, m=250):
    if len(p) <= m:
        return np.arange(len(p))
    c = (p // CELLA).astype(int)
    c = c[:, 0] * 100 + c[:, 1]
    o = rng.permutation(len(p))
    o = o[np.argsort(c[o], kind="stable")]
    cc = c[o]
    st = np.r_[0, np.flatnonzero(np.diff(cc)) + 1]
    rk = np.arange(len(o)) - np.repeat(st, np.diff(np.r_[st, len(o)]))
    return o[np.argsort(rk, kind="stable")[:m]]


oss = []
for q in Z.files:
    m = Z[q]
    m = m[dirada(m[:, :2])]
    oss.append((*q.split("_"), (m[:, :2] - C0) / F0, (m[:, 2:] - C0) / F0))
lib = [n for n in ns if n != BASE]
col = {n: 8 * i for i, n in enumerate(lib)}
nk = 8 * len(lib)
NP = nk + NK
hub = 0.6


def Hb(q):
    X = np.array(calib(bordi, kn(q, BASE))["H"]) @ N1i
    return X / X[2, 2]


def rette(q, pesi):
    o = []
    for n, p, mm in RT:
        x = undist(p, kn(q, n))
        d = x - x.mean(0)
        r = d @ np.linalg.svd(d, full_matrices=False)[2][1] * mm
        w = np.minimum(1, 0.3 / np.maximum(np.abs(r), 1e-9))
        o.append(r * np.sqrt(w * pesi / len(r)))
    return np.concatenate(o)


def forma(M, n):
    """weak physical constraint: square pixels and orthogonal plane (needed by close-ups with few points); in
    mm at a quarter of the photo
    """
    g = np.linalg.inv(M)
    a, b = g[:, 0], g[:, 1]
    m = np.linalg.norm(a)
    a, b = a / m, b / m
    c = a @ b
    return np.array([np.sqrt(b @ b - c * c) - 1, c]) * W / 4 / (RIF * sig[n])


PF = 30


def valuta(A, q, lb, pesi):
    A = dict(A)
    A[BASE] = Hb(q)
    dB = []
    for j in range(NK):
        e = np.zeros(NK)
        e[j] = 1e-4
        dB.append((Hb(q + e) - A[BASE]).ravel()[:8] / 1e-4)
    JJ = np.zeros((NP, NP))
    g = np.zeros(NP)
    cost = 0
    tot = []
    for a, b, xa, xb in oss:
        R = []
        Js = []
        for n, x in ((a, xa), (b, xb)):
            k = kn(q, n)
            r2 = (x**2).sum(1)
            u = x * (1 + r2 * (k[0] + r2 * (k[1] + r2 * k[2])))[:, None]
            M = A[n]
            o = 1 / (u @ M[2, :2] + M[2, 2])
            X = (u @ M[0, :2] + M[0, 2]) * o
            Y = (u @ M[1, :2] + M[1, 2]) * o
            R.append(np.c_[X, Y])
            z = np.zeros_like(X)
            J = np.stack(
                [
                    np.stack([u[:, 0] * o, u[:, 1] * o, o, z, z, z, -X * u[:, 0] * o, -X * u[:, 1] * o], 1),
                    np.stack([z, z, z, u[:, 0] * o, u[:, 1] * o, o, -Y * u[:, 0] * o, -Y * u[:, 1] * o], 1),
                ],
                1,
            )
            du = np.stack(
                [x * r2[:, None], x * (sig[n] * r2)[:, None], x * (r2 * r2)[:, None], x * (r2**3)[:, None]], 2
            )
            dX = np.stack(
                [
                    (M[0, :2] - X[:, None] * M[2, :2]) * o[:, None],
                    (M[1, :2] - Y[:, None] * M[2, :2]) * o[:, None],
                ],
                1,
            )
            Jk = dX @ du
            if n == BASE:
                Jk = Jk + np.stack([J @ dB[j] for j in range(NK)], 2)
            Js.append((n, J, Jk))
        r = R[0] - R[1]
        e = np.linalg.norm(r, axis=1)
        w = np.where(e < hub, 1, hub / np.maximum(e, 1e-9))
        wp = 1 / np.sqrt(len(e) / 50 + 1)
        # a close-up (camera at 8-10 cm) sees the waves of the paper with a strong parallax: it is anchored to
        # the distant photos
        if max(sig[a], sig[b]) > 0.5 > min(sig[a], sig[b]):
            wp *= 8
        cost += wp * np.where(e < hub, e * e, 2 * hub * e - hub * hub).sum()
        tot.append(e)
        idx = []
        Jt = []
        for (n, J, _), sg in zip(Js, (1, -1)):
            if n in col:
                idx += range(col[n], col[n] + 8)
                Jt.append(sg * J)
        idx = np.array(idx + [nk + j for j in range(NK)])
        Jt = np.concatenate(Jt + [Js[0][2] - Js[1][2]], 2).reshape(2 * len(e), -1)
        ww = np.repeat(w * wp, 2)
        JJ[np.ix_(idx, idx)] += Jt.T @ (Jt * ww[:, None])
        g[idx] += Jt.T @ (ww * r.ravel())
    for n in lib:
        r0 = forma(A[n], n)
        J = np.zeros((2, 8))
        for j in range(8):
            v = A[n].ravel().copy()
            h = 1e-6 * max(1, abs(v[j]))
            v[j] += h
            J[:, j] = (forma(v.reshape(3, 3), n) - r0) / h
        i = col[n]
        cost += PF * r0 @ r0
        JJ[i : i + 8, i : i + 8] += PF * J.T @ J
        g[i : i + 8] += PF * J.T @ r0
    if pesi:
        r0 = rette(q, pesi)
        J = np.stack([(rette(q + np.eye(NK)[j] * 1e-4, pesi) - r0) / 1e-4 for j in range(NK)], 1)
        cost += r0 @ r0
        JJ[nk:, nk:] += J.T @ J
        g[nk:] += J.T @ r0
    for j in range(NK):
        if not lb[j]:
            JJ[nk + j] = 0
            JJ[:, nk + j] = 0
            JJ[nk + j, nk + j] = 1
            g[nk + j] = 0
    return cost, JJ, g, np.concatenate(tot), A


def risolvi(q, lb, pesi, nome):
    q = np.array(q, float)
    A = {}
    gx, gy = np.meshgrid(np.linspace(100, W - 100, 12), np.linspace(100, H - 100, 9))
    p = np.c_[gx.ravel(), gy.ravel()]
    for n in ns:
        X = cv2.findHomography(
            (undist(p, kn(q, n)) - C0) / F0,
            app(Hs[n], undist(p, G["k_foto"][n] if "k_foto" in G else G["k"])),
            0,
        )[0]
        A[n] = X / X[2, 2]
    if modo == "vincolata":
        # robust restart: every photo solved again against the mm positions of all its neighbours together
        # (avoids local minima)
        A[BASE] = Hb(q)
        U = (
            lambda n, x: x
            * (
                1
                + (x**2).sum(1) * (kn(q, n)[0] + (x**2).sum(1) * (kn(q, n)[1] + (x**2).sum(1) * kn(q, n)[2]))
            )[:, None]
        )
        for giro in range(3):
            for n in sorted(lib, key=lambda n: sig[n]):
                xs, ys = [], []
                for a, b, xa, xb in oss:
                    if n == a:
                        xs.append(U(a, xa))
                        ys.append(app(A[b], U(b, xb)))
                    elif n == b:
                        xs.append(U(b, xb))
                        ys.append(app(A[a], U(a, xa)))
                xs, ys = np.concatenate(xs), np.concatenate(ys)
                X, m = cv2.findHomography(xs, ys, cv2.USAC_MAGSAC, 1.0, maxIters=20000, confidence=0.9999)
                f = lambda M: np.minimum(np.linalg.norm(app(M, xs) - ys, axis=1), 1.5).mean()
                if X is not None and f(X) < f(A[n]) * 0.97:
                    print("   ripartenza", giro, n, "%.3f -> %.3f mm" % (f(A[n]), f(X)))
                    A[n] = X / X[2, 2]
    lam = 1e-7
    cost, JJ, g, e, A = valuta(A, q, lb, pesi)
    for it in range(80):
        dx = -np.linalg.solve(JJ + np.diag(lam * np.diag(JJ)), g)
        A2 = dict(A)
        for n in lib:
            v = A[n].ravel().copy()
            v[:8] += dx[col[n] : col[n] + 8]
            A2[n] = v.reshape(3, 3)
        c2, J2, g2, e2, A2 = valuta(A2, q + dx[nk:], lb, pesi)
        if c2 < cost:
            fine = cost - c2 < 1e-8 * cost
            A, q, cost, JJ, g, e = A2, q + dx[nk:], c2, J2, g2, e2
            lam /= 5
        else:
            lam *= 10
            fine = lam > 1e3
        if fine:
            break
    r = [
        np.sqrt(
            (
                (
                    (lambda d: d @ np.linalg.svd(d, full_matrices=False)[2][1])(
                        (lambda x: x - x.mean(0))(undist(p, kn(q, n)))
                    )
                )
                ** 2
            ).mean()
        )
        for n, p, _ in RT
    ]
    sd = np.sqrt(np.diag(np.linalg.inv(JJ))[nk:] * 0.3**2) * np.array(lb)
    (
        print(
            "   rette base",
            {k: round(float(v), 1) for k, v in zip(("dx", "giu", "sx", "SQ alto", "basso", "sin", "des"), r)},
        )
        if modo != "prova" or lb[2]
        else None
    )
    print(
        "%-34s a %+.4f b %+.4f c %+.4f d %+.4f  mediana %.3f rms %.3f p95 %.3f mm | rette: base %.2f px, striscia %.2f px"
        % (
            nome,
            *q,
            np.median(e),
            np.sqrt((e**2).mean()),
            np.percentile(e, 95),
            np.mean(r[:7]),
            np.mean(r[7:]),
        ),
        flush=True,
    )
    return A, q


if modo == "prova":
    for q, lb, ps, nome in (
        ((0, 0, 0, 0), (0, 0, 0, 0), 0, "pura"),
        ((0.010, 0.057, 0, 0), (0, 0, 0, 0), 0, "a, b dalle rette"),
        ((0.01, 0.057, 0, 0), (1, 1, 0, 0), 0, "a b liberi"),
        ((0.01, 0.057, 0, 0), (1, 1, 1, 0), 0, "a b c liberi"),
        ((0.01, 0.057, 0, 0), (1, 1, 1, 1), 0, "a b c d liberi"),
        ((0.01, 0.057, 0, 0), (1, 1, 1, 0), 2000, "a b c + rette"),
        ((0.01, 0.057, 0, 0), (1, 1, 1, 1), 2000, "a b c d + rette"),
        ((0.01, 0.057, 0, 0), (1, 1, 1, 1), 40000, "a b c d + rette x20"),
    ):
        A, q = risolvi(q, lb, ps, nome)
elif modo == "pura":
    A, q = risolvi((0, 0, 0, 0), (0, 0, 0, 0), 0, "pura")
    G["H_pura"] = {n: (A[n] @ N1 / (A[n] @ N1)[2, 2]).tolist() for n in ns}
    json.dump(G, open(os.path.join(wk, "globale.json"), "w"))
else:
    A, q = risolvi((0.01, 0.057, 0, 0), (1, 1, 1, 1), 2000, "a b c d + rette")
if modo == "vincolata":
    G["lente_abcd"] = q.tolist()
    G["k_foto"] = {n: kn(q, n).tolist() for n in ns}
    G["H"] = {n: (A[n] @ N1 / (A[n] @ N1)[2, 2]).tolist() for n in ns}
    G["k"] = G["k_foto"][BASE]
    json.dump(G, open(os.path.join(wk, "globale.json"), "w"))
