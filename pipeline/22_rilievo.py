"""Relief h(x, y) of the sheet and corrected poses, robust least squares.

Usage: 22_rilievo.py WORK DENSE.npz OUT_RELIEF.npz OUT_CAMERAS.json [passo=12] [lam=..] [pendenza=0|1] [lente=0|1] [focale=0|1] [partenza=CAMERAS.json,RELIEF.npz] [taglio=6,4,2.5,1.5: mm beyond which a point has zero weight, round by round; by default always 1.5] [rette=WEIGHT] [rette_foto=WORK/squadratura_foto.json]
Unknowns: B-spline coefficients of h, pose (6) of every photo but the base, shared law of the focal length f = f0 + f1 (px/mm)/RIF, optionally the lens (a, b, c, d).
Observation: the rays of the two photos, cut at height h of the point where they land, must give the same (x, y). Weights: information of the window (dense), Huber reapplied.
Freedom of scale and tilt: base photo fixed, h with zero mean and (pendenza=0) without mean slope over the area of the sheet.
Held out and never used: 10% of the points of all pairs and 10% of whole pairs.
"""

import sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometria import *
import scipy.sparse as sp, scipy.linalg as sl

NORM_ = NORM  # below, NORM becomes the normal of the straight lines
# SH: weak membrane, ties the areas without drawing and keeps them from bulging
wk, fden, oril, ocam = sys.argv[1:5]
op = dict(a.split("=", 1) for a in sys.argv[5:])
PS = float(op.get("passo", 12))
LAM = float(op.get("lam", 0.03))
SH = float(op.get("mem", 0.01))
PEND = op.get("pendenza", "0") == "1"
LENTE = op.get("lente", "0") == "1"
FOC = op.get("focale", "1") == "1"
HUB = 0.12
T0 = time.time()
reg = json.load(open(os.path.join(wk, "registration.json")))
J = registrate(reg["foto"])
ns = list(J)
A = reg["area_utile_mm"]
rng = np.random.default_rng(7)
P0 = json.load(open(os.path.join(wk, "cameras.json")))["foto"]
sig = np.array([(1 / 1.0) * J[n]["px_mm"] / RIF for n in ns])
ib0 = ns.index(BASE)
ff_ = [fden] if os.path.exists(fden) else [fden.replace(".npz", "_%d.npz" % i) for i in (0, 1)]
D = np.concatenate([np.load(f)["oss"] for f in ff_])
assert list(np.load(ff_[0])["foto"]) == ns
SEL = np.sort(np.random.default_rng(3).permutation(len(D))[: int(op.get("max", 200000))])
D = D[SEL]
IA, IB = D[:, 0].astype(int), D[:, 1].astype(int)
PA, PB = D[:, 2:4], D[:, 4:6]
II = D[:, 6:9]
TIPO = np.zeros(len(D), int)
Q = np.load(os.path.join(wk, "inlier.npz"))
s = []
for q in Q.files:
    a, b = q.split("_")
    if a not in ns or b not in ns:
        continue
    m = Q[q]
    m = m[rng.permutation(len(m))[:150]]
    s.append(np.c_[np.full(len(m), ns.index(a)), np.full(len(m), ns.index(b)), m])
s = np.concatenate(s)
IA, IB = np.r_[IA, s[:, 0].astype(int)], np.r_[IB, s[:, 1].astype(int)]
PA, PB = np.r_[PA, s[:, 2:4]], np.r_[PB, s[:, 4:6]]
II = np.r_[II, np.tile([1.0, 0, 1], (len(s), 1))]
TIPO = np.r_[TIPO, np.ones(len(s), int)]
key = IA * 100 + IB
uk = np.unique(key)
cfuori = rng.random(uk.max() + 1) < 0.10
FC = cfuori[key]
FP = (rng.random(len(IA)) < 0.10) & ~FC
USO = ~FC & ~FP
# square root of the information matrix
S = np.zeros((len(II), 2, 2))
S[:, 0, 0] = II[:, 0]
S[:, 0, 1] = S[:, 1, 0] = II[:, 1]
S[:, 1, 1] = II[:, 2]
lam_, V_ = np.linalg.eigh(S)
RS = np.einsum("nij,nj,nkj->nik", V_, np.sqrt(np.maximum(lam_, 0)), V_)
BENE = lam_[:, 0] > 0.5

x0, y0 = A[0] - 6, A[1] - 6
nx, ny = int(np.ceil((A[2] + 6 - x0) / PS)) + 3, int(np.ceil((A[3] + 6 - y0) / PS)) + 3
NH = nx * ny
ril = Rilievo(np.zeros((ny, nx)), x0, y0, PS)
cams = P0
if "partenza" in op:
    fc, fr = op["partenza"].split(",")
    cams = json.load(open(fc))["foto"]
    r0 = Rilievo.leggi(fr)
    gx, gy = np.meshgrid(x0 + (np.arange(nx) - 1) * PS, y0 + (np.arange(ny) - 1) * PS)
    ril.c = r0(np.clip(gx, x0, A[2] + 6), np.clip(gy, y0, A[3] + 6))
R = np.array([cams[n]["R"] for n in ns])
C = np.array([[c[0], c[1], -c[2]] for c in (cams[n]["C"] for n in ns)])
C00 = C.copy()
q = [cams[n]["focale_px"] for n in ns]
f1, f0 = np.polyfit(sig, q, 1) if np.ptp(q) > 1 else (0.0, q[0])
abcd = np.array(op["abcd"].split(","), float) if "abcd" in op else None
if abcd is None:
    K = np.array([cams[n]["k"] for n in ns])
    b_, a_ = np.polyfit(sig, K[:, 0], 1)
    abcd = np.array([a_, b_, K[0, 1], K[0, 2]])
abcd0 = abcd.copy()
# base photo fixed: its pixels must fall on the mm of the register whatever the focal length and the lens, so
# its pose (6 numbers) follows f and k
gxb, gyb = np.meshgrid(np.linspace(300, W - 300, 13), np.linspace(200, H - 200, 10))
PXB = np.c_[gxb.ravel(), gyb.ravel()]
MMB = app(np.array(J[BASE]["H"]), undist(PXB, J[BASE]["k"]))
rvb = cv2.Rodrigues(R[ib0])[0].ravel()


def posa_base(f, k):
    K_ = np.array([[f, 0, C0[0]], [0, f, C0[1]], [0, 0, 1.0]])
    t = -R00 @ C00[ib0]
    _, rv, t = cv2.solvePnP(
        np.c_[MMB, np.zeros(len(MMB))],
        undist(PXB, k),
        K_,
        None,
        rvb.copy(),
        t.copy(),
        True,
        cv2.SOLVEPNP_ITERATIVE,
    )
    R_ = cv2.Rodrigues(rv)[0]
    return R_, (-R_.T @ t).ravel()


def con_base(st):
    """state with the pose of the base photo consistent with focal length and lens"""
    R, C = st[1].copy(), st[2].copy()
    R[ib0], C[ib0] = posa_base(ff(st[3], st[4])[ib0], kk(st[5])[ib0])
    return st[0], R, C, *st[3:]


R00 = R[ib0].copy()
lib = [i for i in range(len(ns)) if i != ib0]
pc = {i: NH + 6 * t for t, i in enumerate(lib)}
NG = NH + 6 * len(lib)
NT = NG + 6
pcol = np.array([pc.get(i, -1) for i in range(len(ns))])


fermi = np.zeros(NT, bool)
if not FOC:
    fermi[NG : NG + 2] = True
if not LENTE:
    fermi[NG + 2 :] = True


def rag(i, p, R, C, f, k, w):
    """point at height w (= -h) on the ray of pixel p of photo i"""
    x = (p - C0) / F0
    r2 = (x**2).sum(1)
    u = x * (1 + r2 * (k[i, 0] + r2 * (k[i, 1] + r2 * k[i, 2])))[:, None] * (F0 / f[i])[:, None]
    d = np.einsum("nj,njk->nk", np.c_[u, np.ones(len(u))], R[i])
    c = C[i]
    return c[:, :2] + d[:, :2] * ((w - c[:, 2]) / d[:, 2])[:, None], d[:, :2] / d[:, 2:]


kk = lambda q: np.c_[q[0] + q[1] * sig, np.full(len(sig), q[2]), np.full(len(sig), q[3])]
ff = lambda a, b: a + b * sig


def esp(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]


def lato(i, p, st, der=False):
    ril, R, C, f0, f1, q = st
    f = ff(f0, f1)
    k = kk(q)
    w = np.zeros(len(p))
    for _ in range(8):
        X, g = rag(i, p, R, C, f, k, w)
        w = -ril(X[:, 0], X[:, 1])
    X, g = rag(i, p, R, C, f, k, w)
    if not der:
        return X
    # dX = dX|w + g dw, dw = -(B dc + dh dX)
    I, B, Bx, By = ril.base(X[:, 0], X[:, 1])
    c = ril.c.ravel()[I]
    dh = np.stack([(c * Bx).sum(1), (c * By).sum(1)], 1)
    M = np.linalg.inv(np.eye(2)[None] + g[:, :, None] * dh[:, None, :])
    Jh = -np.einsum("nij,nj->ni", M, g)[:, :, None] * B[:, None, :]
    Jp = np.zeros((len(p), 2, 12))
    for j in range(3):
        e = np.zeros(3)
        e[j] = 1e-6
        Jp[:, :, j] = (rag(i, p, np.einsum("ij,njk->nik", esp(e), R), C, f, k, w)[0] - X) / 1e-6
        C2 = C.copy()
        C2[:, j] += 1e-3
        Jp[:, :, 3 + j] = (rag(i, p, R, C2, f, k, w)[0] - X) / 1e-3

    def var(e, d):
        s2 = con_base((ril, R, C, f0 + e[0], f1 + e[1], q + e[2:]))
        return (rag(i, p, s2[1], s2[2], ff(s2[3], s2[4]), kk(s2[5]), w)[0] - X) / d

    for j, d in enumerate((5.0, 5.0, 1e-4, 1e-4, 1e-4, 1e-4)):
        if not fermi[NG + j]:
            e = np.zeros(6)
            e[j] = d
            Jp[:, :, 6 + j] = var(e, d)
    return X, I, Jh, np.einsum("nij,njk->nik", M, Jp)


# regularisation: thin plate on the coefficients, plus a mean (and slope) held at zero over the area of the
# sheet
def d2(n):
    return sp.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))


def d1(n):
    return sp.diags([-1, 1], [0, 1], shape=(n - 1, n))


MEM = sp.vstack([sp.kron(sp.eye(ny), d1(nx)), sp.kron(d1(ny), sp.eye(nx))]).tocsr()
# second derivatives in 1/mm, area of the node, convenient units
REG = (
    sp.vstack(
        [sp.kron(sp.eye(ny), d2(nx)), sp.kron(d2(ny), sp.eye(nx)), np.sqrt(2) * sp.kron(d1(ny), d1(nx))]
    ).tocsr()
    / PS**2
    * PS
    * 12
)
gx, gy = np.meshgrid(np.arange(A[0] + 5, A[2], 10), np.arange(A[1] + 5, A[3], 10))
GX, GY = gx.ravel(), gy.ravel()
gi, gb, _, _ = ril.base(GX, GY)
BG = sp.csr_matrix((gb.ravel(), (np.repeat(np.arange(len(gi)), 16), gi.ravel())), (len(gi), NH))
T = np.c_[np.ones(len(GX)), (GX - GX.mean()) / 500, (GY - GY.mean()) / 500]
pr = J_ = np.concatenate([app(np.array(J[n]["H"]), undist(PA[IA == i], J[n]["k"])) for i, n in enumerate(ns)])
cnt = np.zeros(gx.shape, np.float32)
np.add.at(
    cnt,
    (
        np.clip((pr[:, 1] - A[1]) // 10, 0, gx.shape[0] - 1).astype(int),
        np.clip((pr[:, 0] - A[0]) // 10, 0, gx.shape[1] - 1).astype(int),
    ),
    1,
)
DATI = cv2.dilate((cnt >= 2).astype(np.uint8), np.ones((3, 3), np.uint8)).ravel() > 0
TT = np.zeros((3, len(GX)))
TT[:, DATI] = np.linalg.pinv(T[DATI])
TT = TT @ BG
VIN = TT[:1] if PEND else TT


# confidence: for each 10 mm cell, how many different pairs have a real parallax (|g_a - g_b| > 0.12); where
# they are few the membrane grows up to 'poche' times
SGL = float(op.get("soglia", 4))
if "poche" in op:
    gd = lambda i, X: (X - C[i][:, :2]) / -C[i][:, 2:]
    m_ = (np.linalg.norm(gd(IA, pr) - gd(IB, pr), axis=1) > 0.12) & USO
    ce = np.clip((pr[:, 1] - A[1]) // 10, 0, gx.shape[0] - 1).astype(int) * gx.shape[1] + np.clip(
        (pr[:, 0] - A[0]) // 10, 0, gx.shape[1] - 1
    ).astype(int)
    q_ = np.unique(np.c_[ce[m_], key[m_]], axis=0)
    NC = np.bincount(q_[:, 0], minlength=gx.size).reshape(gx.shape).astype(np.float32)
    NC = cv2.blur(NC, (3, 3))
    FM = 1 + (float(op["poche"]) - 1) * np.clip(1 - NC / SGL, 0, 1) ** 2
    FM = cv2.GaussianBlur(FM, (0, 0), 1)
    cx, cy = np.meshgrid(x0 + (np.arange(nx) - 1) * PS, y0 + (np.arange(ny) - 1) * PS)
    fm = cv2.remap(
        FM,
        np.float32((cx - gx[0, 0]) / 10),
        np.float32((cy - gy[0, 0]) / 10),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    MEM = (
        sp.diags(
            np.sqrt(np.r_[np.minimum(fm[:, 1:], fm[:, :-1]).ravel(), np.minimum(fm[1:], fm[:-1]).ravel()])
        )
        @ MEM
    )
    print("celle con meno di 4 coppie utili: %.0f%%" % (100 * (NC < 4).mean()))


# 2. lines known to be straight (rette=WEIGHT): outer edge of the border in the base photo; the four sides are
# straight, parallel two by two and at right angles. Extra unknowns: one angle and four positions
WR = float(op.get("rette", 0))
SQ = json.load(open(os.path.join(wk, "squadratura.json")))["lati"]
LP, LL = [], []
for l, n in enumerate(("alto", "basso", "sinistra", "destra")):
    v = np.array(SQ[n]["esterno"]["punti"])
    v = v if l < 2 else v[:, ::-1]
    LP.append(redist(app(np.linalg.inv(np.array(J[BASE]["H"])), v), J[BASE]["k"]))
    LL.append(np.full(len(v), l))
LP, LL = np.concatenate(LP), np.concatenate(LL)
LI = np.full(len(LP), ib0)
# axis of the thick line followed in every wide photo (07b): the same four straight lines for all, instead of
# the outer edge in the base only
if "rette_foto" in op:
    LP, LL, LI = [], [], []
    for l, n in enumerate(("top", "bottom", "left", "right")):
        for f_, v in json.load(open(op["rette_foto"]))[n].items():
            v = np.array(v)
            LP.append(v[:, :2])
            LL.append(np.full(len(v), l))
            LI.append(np.full(len(v), ns.index(f_)))
    LP, LL, LI = [np.concatenate(v) for v in (LP, LL, LI)]
NORM = lambda a: np.array([[-np.sin(a), np.cos(a)], [np.cos(a), np.sin(a)]])[LL // 2]


def rette(st, der=False):
    """deviations from the four lines; angle and positions are eliminated here (projection), so the large
    system stays as it is
    """
    o = lato(LI, LP, st, der)
    X = o[0] if der else o
    a = 0.0
    for _ in range(4):
        n = NORM(a)
        d = (X * n).sum(1)
        t = (X * np.c_[n[:, 1], -n[:, 0]]).sum(1) * np.where(LL < 2, 1, -1)
        E = np.c_[t * 1e-3, np.eye(4)[LL]]
        z = np.linalg.lstsq(E, d, rcond=None)[0]
        r = d - E @ z
        a += z[0] * 1e-3
    if not der:
        return r
    w = np.sqrt(np.minimum(1, 0.3 / np.maximum(np.abs(r), 1e-9)) * WR)
    Q_, _ = np.linalg.qr(E * w[:, None])
    Jg = np.zeros((len(X), NT))
    H_ = np.einsum("nj,njk->nk", n, o[2])
    np.put_along_axis(Jg, o[1], H_, 1)
    Jt = np.einsum("nj,njk->nk", n, o[3])
    Jg[:, NG:] = Jt[:, 6:]
    m_ = pcol[LI] >= 0
    if m_.any():
        Jg[np.flatnonzero(m_)[:, None], pcol[LI[m_]][:, None] + np.arange(6)] = Jt[m_, :6]
    Jg *= w[:, None]
    r = r * w
    return r - Q_ @ (Q_.T @ r), Jg - Q_ @ (Q_.T @ Jg)


TAGLI = [float(v) for v in op.get("taglio", "1.5").split(",")]
TG = [TAGLI[0]]


def residui(st, u):
    return np.einsum("nij,nj->ni", RS[u], lato(IA[u], PA[u], st) - lato(IB[u], PB[u], st))


def pesi(r):
    e = np.linalg.norm(r, axis=1)
    return np.minimum(1, HUB / np.maximum(e, 1e-9)) * (e < TG[0]), np.where(
        e < HUB, e * e, 2 * HUB * e - HUB**2
    )


u = np.flatnonzero(USO)
st = con_base((ril, R, C, f0, f1, abcd))
PR = (
    np.r_[
        np.tile(np.r_[np.full(3, 1 / 0.03), np.full(3, 1 / 15.0)], len(lib)),
        NORM_ / 300.0,
        NORM_ / 600.0,
        np.array([1 / 0.02, 1 / 0.02, 1 / 0.1, 1 / 0.1]),
    ]
    * 0.5
)
p00 = np.r_[abcd]


def costo(st, r):
    return (
        pesi(r)[1].sum()
        + LAM * ((REG @ st[0].c.ravel()) ** 2).sum()
        + SH * ((MEM @ st[0].c.ravel()) ** 2).sum()
        + (WR * (lambda e: np.where(e < 0.3, e * e, 0.6 * e - 0.09))(np.abs(rette(st))).sum() if WR else 0)
    )


def stampa(nome, st):
    out = {}
    for q, m in (("usate", USO), ("punti tenuti da parte", FP), ("coppie tenute da parte", FC)):
        for t, tn in ((0, "dense"), (1, "SIFT")):
            v = np.flatnonzero(m & (TIPO == t) & BENE)
            e = np.linalg.norm(lato(IA[v], PA[v], st) - lato(IB[v], PB[v], st), axis=1)
            out[tn + ", " + q] = [len(v), float(np.median(e)), float(np.percentile(e, 95))]
    print("  %s | " % nome + " | ".join("%s: %.3f / %.3f" % (k, *v[1:]) for k, v in out.items()), flush=True)
    return out


prima = stampa("partenza (pose rigide)", st)
r = residui(st, u)
c0 = costo(st, r)
mu = 1e-6
for it in range(int(op.get("giri", 9))):
    TG[0] = TAGLI[min(it, len(TAGLI) - 1)]
    Xa, Ia, Ha, Ga = lato(IA[u], PA[u], st, True)
    Xb, Ib, Hb, Gb = lato(IB[u], PB[u], st, True)
    w = np.sqrt(pesi(r)[0])
    L = RS[u] * w[:, None, None]
    n = len(u)
    V, Ro, Co = [], [], []
    rr = np.arange(2 * n).reshape(n, 2)
    for Id, Hd, Gd, sg, ii in ((Ia, Ha, Ga, 1, IA[u]), (Ib, Hb, Gb, -1, IB[u])):
        v = sg * np.einsum("nij,njk->nik", L, Hd)
        V.append(v.ravel())
        Ro.append(np.repeat(rr.ravel(), 16))
        Co.append(np.repeat(Id[:, None], 2, 1).ravel())
        g = sg * np.einsum("nij,njk->nik", L, Gd)
        ok = pcol[ii] >= 0
        V.append(g[ok][:, :, :6].ravel())
        Ro.append(np.repeat(rr[ok].ravel(), 6))
        Co.append(np.repeat((pcol[ii[ok]][:, None] + np.arange(6))[:, None], 2, 1).ravel())
        V.append(g[:, :, 6:].ravel())
        Ro.append(np.repeat(rr.ravel(), 6))
        Co.append(np.tile(np.arange(NG, NG + 6), 2 * n))
    JJ = sp.csr_matrix((np.concatenate(V), (np.concatenate(Ro), np.concatenate(Co))), (2 * n, NT))
    del V, Ro, Co
    N = (JJ.T @ JJ).toarray()
    b = -(JJ.T @ (r * w[:, None]).ravel())
    del JJ
    if WR:
        rl, Jl = rette(st, True)
        N += Jl.T @ Jl
        b -= Jl.T @ rl
    ch = st[0].c.ravel()
    N[:NH, :NH] += LAM * (REG.T @ REG).toarray() + SH * (MEM.T @ MEM).toarray() + 1e7 * VIN.T @ VIN
    b[:NH] -= LAM * (REG.T @ (REG @ ch)) + SH * (MEM.T @ (MEM @ ch)) + 1e7 * VIN.T @ (VIN @ ch)
    i_ = np.arange(NT)
    N[i_, i_] += mu * N[i_, i_] + 1e-9
    N[i_[NH:], i_[NH:]] += PR**2
    b[NG + 2 :] -= PR[-4:] ** 2 * (st[5] - abcd0)
    for j in np.flatnonzero(fermi):
        N[j] = 0
        N[:, j] = 0
        N[j, j] = 1
        b[j] = 0
    Lc = sl.cho_factor(N, lower=True, overwrite_a=True, check_finite=False)
    dx = sl.cho_solve(Lc, b, check_finite=False)
    for passo in (1, 0.5, 0.25, 0.1):
        d = dx * passo
        R2, C2 = st[1].copy(), st[2].copy()
        for i in lib:
            R2[i] = esp(d[pc[i] : pc[i] + 3]) @ R2[i]
            C2[i] += d[pc[i] + 3 : pc[i] + 6]
        s2 = (
            Rilievo(st[0].c + d[:NH].reshape(ny, nx), x0, y0, PS),
            R2,
            C2,
            st[3] + d[NG],
            st[4] + d[NG + 1],
            st[5] + d[NG + 2 :],
        )
        s2 = con_base(s2)
        r2 = residui(s2, u)
        c2 = costo(s2, r2)
        if c2 < c0:
            break
    fine = c0 - c2 < 3e-4 * c0 and it >= len(TAGLI) - 1
    st, r, c0 = (s2, r2, c2) if c2 < c0 else (st, r, c0)
    print(
        "giro %d passo %.2f costo %.1f  f = %.0f %+.0f px/mm/rif  lente %s  max|dh| %.3f  %.0f s"
        % (it, passo, c0, st[3], st[4], np.round(st[5], 4), np.abs(d[:NH]).max(), time.time() - T0),
        flush=True,
    )
    if fine:
        break
dopo = stampa("dopo", st)
if WR:
    e_ = rette(st)
    print(
        "squadratura, scarto dalle quattro rette di un solo rettangolo: "
        + "; ".join(
            "%s rms %.2f p95 %.2f (%d punti)"
            % (n, e_[LL == l].std(), np.percentile(np.abs(e_[LL == l]), 95), (LL == l).sum())
            for l, n in enumerate(("alto", "basso", "sinistra", "destra"))
        )
    )
ril, R, C, f0, f1, abcd = st
h = ril(GX, GY)
s0 = np.sqrt((r[TIPO[u] == 0] ** 2 * pesi(r)[0][TIPO[u] == 0][:, None]).sum() / (TIPO[u] == 0).sum() / 2)
# uncertainty of h: diagonal of B N^-1 B^T on the 10 mm grid
Bz = np.zeros((NT, len(GX)))
Bz[:NH] = BG.T.toarray()
sh = s0 * np.sqrt(
    (sl.solve_triangular(Lc[0], Bz, lower=True, check_finite=False, overwrite_b=True) ** 2).sum(0)
)
del Bz, Lc, N
pt = np.linalg.lstsq(T[DATI], h[DATI], rcond=None)[0]
X = lato(IA[u], PA[u], st)
m = TIPO[u] == 0
ix, iy = ((X[m, 0] - A[0]) // 10).astype(int), ((X[m, 1] - A[1]) // 10).astype(int)
viste = np.zeros(gx.shape, int)
inn = (ix >= 0) & (iy >= 0) & (ix < gx.shape[1]) & (iy < gx.shape[0])
for n in range(len(ns)):
    q = np.zeros(gx.shape, bool)
    e = inn & ((IA[u][m] == n) | (IB[u][m] == n))
    q[iy[e], ix[e]] = True
    viste += q
o = DATI
print(
    "h: picco-valle %.2f mm (p1-p99 %.2f), rms %.2f; dove ci sono dati (%.0f%% del foglio): rms %.2f; sigma mediana %.2f; media %.3f, pendenza %.2f, %.2f mm su 500; s0 %.3f; viste per cella di 10 mm: mediana %.0f, celle con >= 3: %.0f%%"
    % (
        np.ptp(h),
        np.ptp(np.percentile(h, (1, 99))),
        h.std(),
        100 * o.mean(),
        h[o].std(),
        np.median(sh),
        *pt,
        s0,
        np.median(viste),
        100 * (viste >= 3).mean(),
    )
)
np.savez(
    oril,
    coef=ril.c,
    origine=[x0, y0],
    passo=PS,
    x=gx[0],
    y=gy[:, 0],
    h=h.reshape(gx.shape),
    sigma=sh.reshape(gx.shape),
    viste=viste,
    dati=DATI.reshape(gx.shape),
    nota="h in mm, positiva verso la camera; B-spline cubica uniforme, vedi geometria.Rilievo",
)
F = {}
k = kk(abcd)
f = ff(f0, f1)
for i, n in enumerate(ns):
    c = C[i]
    a = R[i][2]
    v = {
        t: P0[n][t]
        for t in ("classe", "px_mm", "scarto_angoli_mm", "focale_libera_px", "scarto_angoli_focale_libera_mm")
        if t in P0[n]
    }
    F[n] = dict(
        C=[c[0], c[1], -c[2]],
        R=R[i].tolist(),
        t=(-R[i] @ c).tolist(),
        rvec=cv2.Rodrigues(R[i])[0].ravel().tolist(),
        focale_px=float(f[i]),
        k=k[i].tolist(),
        distanza_mm=float(-c[2]),
        inclinazione_gradi=float(np.degrees(np.arccos(a[2]))),
        centro_inquadrato_mm=(c[:2] - a[:2] * c[2] / a[2]).round(2).tolist(),
        spostamento_da_tappa1_mm=float(np.linalg.norm(c - np.array([*P0[n]["C"][:2], -P0[n]["C"][2]]))),
        **v,
    )
json.dump(
    dict(
        nota="Camera con posa: p_cam = R (X, Y, -z) + t, z positiva verso la camera; px senza lente = c + f p/p_z, poi redist con k. Vedi geometria.Cam.",
        stadio="corrette con il rilievo",
        focale=[f0, f1],
        lente_abcd=abcd.tolist(),
        residui=dict(prima=prima, dopo=dopo),
        opzioni=op,
        foto=F,
    ),
    open(ocam, "w"),
    indent=1,
)
np.savez(
    oril.replace(".npz", "_residui.npz"),
    ia=IA,
    ib=IB,
    X=lato(IA, PA, st),
    r=lato(IA, PA, st) - lato(IB, PB, st),
    tipo=TIPO,
    uso=USO,
    fp=FP,
    fc=FC,
    bene=BENE,
    sel=SEL,
)
print("%.0f s" % (time.time() - T0))
