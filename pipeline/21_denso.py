"""Dense correspondences between photos on the plane of the paper.

Usage: 21_denso.py PHOTOS WORK OUTPUT.npz [RELIEF.npz CAMERAS.json]
Without the relief the photos are brought onto the plane with the homographies of the register; with
relief and corrected cameras the pass is repeated (small residual shifts, fewer wrong matches).
For each pair: high-pass, DIS flow both ways, Lucas-Kanade refinement on a Gaussian window
(sigma 2.2 mm) and, for every 5 mm node: shift, 2 x 2 information matrix (a single line constrains
only its normal direction), correlation.
Output: full pixels in the two photos, information, correlation, forward-backward error.
Two processes can share the work: PARTE=0/2 and PARTE=1/2 in the environment.
"""

import sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometria import *

fd, wk, out = sys.argv[1:4]
R = json.load(open(os.path.join(wk, "registration.json")))
J = registrate(R["foto"])
ns = list(J)
fl = foto(fd)
A = R["area_utile_mm"]
X0, Y0 = np.floor(A[0]) - 1, np.floor(A[1]) - 1
X1, Y1 = np.ceil(A[2]) + 1, np.ceil(A[3]) + 1
ril = Rilievo.leggi(sys.argv[4]) if len(sys.argv) > 4 else None
P = json.load(open(sys.argv[5] if ril else os.path.join(wk, "cameras.json")))["foto"]
cam = {n: Cam(P[n]) if ril else CamH(J[n]) for n in ns}
PASSO = 5
SIG = 2.2
COPERTURA = 5
MAXCOPPIE = progetto("relief.max_pairs")
fine = {n: J[n]["px_mm"] * NORM >= 30 for n in ns}
T0 = time.time()


def passa_alto(g, m, ppm):
    """local normalisation: (I - mean)/deviation over 2.5 mm, without false edges outside the photo"""
    g = cv2.log(np.maximum(g.astype(np.float32), 4))
    s = 2.5 * ppm
    G = lambda x: cv2.resize(
        cv2.GaussianBlur(cv2.resize(x, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), s / 4),
        (g.shape[1], g.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    m = m.astype(np.float32)
    w = G(m) + 1e-4
    d = (g - G(g * m) / w) * m
    v = np.sqrt(G(d * d) / w)
    return np.clip(128 + 40 * d / (v + 0.012), 0, 255).astype(np.uint8) * (m > 0).astype(np.uint8) + 128 * (
        m == 0
    ).astype(np.uint8)


# photo -> {ppm: (image, mask, i0, j0)}
cf = os.path.join(wk, "cache_piano%d.npz" % (2 if ril else 1))
L = {}
if "CACHE" in os.environ and os.path.exists(cf):
    z = np.load(cf)
    L = {
        n: {
            p: (
                z["%s_%d_i" % (n, p)],
                z["%s_%d_m" % (n, p)],
                int(z["%s_%d_x" % (n, p)]),
                int(z["%s_%d_y" % (n, p)]),
            )
            for p in ((8, 4) if fine[n] else (4,))
        }
        for n in ns
    }
for n in ns if not L else []:
    g = np.array(J[n]["impronta_mm"])
    a = [
        max(X0, np.floor(g[:, 0].min()) - 3),
        max(Y0, np.floor(g[:, 1].min()) - 3),
        min(X1, np.ceil(g[:, 0].max()) + 3),
        min(Y1, np.ceil(g[:, 1].max()) + 3),
    ]
    L[n] = {}
    r1 = riduzione(J[n]["px_mm"], 8 if fine[n] else 4)
    red0 = 1 if r1 == 1 else 2
    im = cv2.imread(fl[n], cv2.IMREAD_REDUCED_COLOR_2 if red0 == 2 else cv2.IMREAD_COLOR)
    for ppm in (8, 4) if fine[n] else (4,):
        red = riduzione(J[n]["px_mm"], ppm)
        if red > red0:
            im = cv2.resize(im, (W // red, H // red), interpolation=cv2.INTER_AREA)
            red0 = red
        p = mappa(cam[n], a, ppm, ril)
        q, w = campiona(im, red0, p, 60)
        m = w >= 1
        q = cv2.transform(q, np.float32([[0.35, 0.5, 0.15]]))
        L[n][ppm] = (passa_alto(q, m, ppm), m, int((a[0] - X0) * ppm), int((a[1] - Y0) * ppm))
if "CACHE" not in os.environ:
    np.savez(
        cf, **{"%s_%d_%s" % (n, p, q): v for n in ns for p, t in L[n].items() for q, v in zip("imxy", t)}
    )
print(
    "foto portate sul piano: %.0f s, %.2f GB"
    % (time.time() - T0, sum(v[0].nbytes + v[1].nbytes for d in L.values() for v in d.values()) / 1e9),
    flush=True,
)

# choice of the pairs: every 20 mm cell must have COPERTURA links with different parallax vectors; pairs that
# add most come first
c = 20
gx, gy = np.meshgrid(np.arange(X0 + c / 2, X1, c), np.arange(Y0 + c / 2, Y1, c))
vis = {}
dirz = {}
dis = {}
for n in ns:
    m, i0, j0 = L[n][4][1:]
    i, j = ((gx - X0) * 4).astype(int) - i0, ((gy - Y0) * 4).astype(int) - j0
    ok = (i >= 0) & (j >= 0) & (i < m.shape[1]) & (j < m.shape[0])
    v = np.zeros_like(ok)
    v[ok] = m[j[ok], i[ok]]
    vis[n] = v
    e = L[n][4][0].astype(np.float32)
    C = np.array(P[n]["C"])
    dirz[n] = np.stack([gx - C[0], gy - C[1]], -1) / C[2]
cand = []
for ia, a in enumerate(ns):
    for b in ns[ia + 1 :]:
        o = vis[a] & vis[b]
        d = np.linalg.norm(dirz[a] - dirz[b], axis=-1)
        u = o & (d > 0.12) & (d < 1.1)
        if u.sum() >= 6:
            cand.append((a, b, u, np.minimum(d, 0.6)))
cop = np.zeros_like(gx)
nf = {n: 0 for n in ns}
scelte = []
while cand and len(scelte) < MAXCOPPIE:
    val = [
        (u * d * np.maximum(0, 1 - cop / COPERTURA) ** 1).sum() / (1 + 0.15 * (nf[a] + nf[b]))
        + (3 if min(nf[a], nf[b]) < 5 else 0)
        for a, b, u, d in cand
    ]
    i = int(np.argmax(val))
    if val[i] < 0.4:
        break
    a, b, u, d = cand.pop(i)
    scelte.append((a, b))
    cop += u * d
    nf[a] += 1
    nf[b] += 1
print(
    "coppie scelte %d, foto con meno coppie: %s" % (len(scelte), sorted(nf.items(), key=lambda t: t[1])[:5]),
    flush=True,
)


def lk(Ia, Ib, ppm, D, giri):
    """flow a -> b: DIS and three Lucas-Kanade iterations with a Gaussian window. Returns flow, information
    (gxx, gxy, gyy), correlation
    """
    t0 = time.time()
    F = D.calc(Ia, Ib, None)
    TM[0] += time.time() - t0
    q = 4 if ppm == 8 else 2
    s = SIG * ppm / q
    h, w_ = Ia.shape
    h, w_ = h // q * q, w_ // q * q
    ds = lambda x: cv2.resize(x[:h, :w_], (w_ // q, h // q), interpolation=cv2.INTER_AREA)
    G = lambda x: cv2.GaussianBlur(ds(x), (0, 0), s)
    fa, fb = Ia.astype(np.float32) - 128, Ib.astype(np.float32) - 128
    fa, fb = cv2.GaussianBlur(fa, (0, 0), 0.35 * q), cv2.GaussianBlur(fb, (0, 0), 0.35 * q)
    F = cv2.GaussianBlur(ds(np.dstack([cv2.medianBlur(F[..., i], 5) for i in (0, 1)])), (0, 0), s * 0.5)
    xs, ys = np.float32((np.arange(w_) + 0.5) / q - 0.5), np.float32((np.arange(h) + 0.5) / q - 0.5)
    X, Y = np.meshgrid(xs, ys)
    xx, yy = np.meshgrid(np.arange(w_, dtype=np.float32), np.arange(h, dtype=np.float32))
    fa = fa[:h, :w_]

    def porta(F):
        g = cv2.remap(F.astype(np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.remap(
            fb, xx + g[..., 0], yy + g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    for it in range(giri):
        wb = porta(F)
        m = (fa + wb) * 0.5
        ix = cv2.Sobel(m, cv2.CV_32F, 1, 0, scale=1 / 8)
        iy = cv2.Sobel(m, cv2.CV_32F, 0, 1, scale=1 / 8)
        e = wb - fa
        w = 1 / (1 + (e / 25) ** 2)
        wx, wy = w * ix, w * iy
        xx_, xy_, yy_, bx, by = G(wx * ix), G(wx * iy), G(wy * iy), G(wx * e), G(wy * e)
        l = 1.0
        dt = (xx_ + l) * (yy_ + l) - xy_**2
        dx = -((yy_ + l) * bx - xy_ * by) / dt
        dy = -((xx_ + l) * by - xy_ * bx) / dt
        F = F + np.clip(np.dstack([dx, dy]), -1.5, 1.5)
    wb = porta(F)
    ma, mb = G(fa), G(wb)
    c = (G(fa * wb) - ma * mb) / np.sqrt(np.maximum((G(fa * fa) - ma**2) * (G(wb * wb) - mb**2), 1))
    return F, (xx_, xy_, yy_), c, q


# two processes, half each: PARTE=0/2 and PARTE=1/2 write OUTPUT_0.npz and OUTPUT_1.npz, which 22 joins
PT, NPT = map(int, os.environ.get("PARTE", "0/1").split("/"))
scelte = scelte[PT::NPT]
cv2.setNumThreads(min(3, 4 // NPT))
if NPT > 1:
    out = out.replace(".npz", "_%d.npz" % PT)
TM = [0.0]
O = []
info = []
for t, (a, b) in enumerate(scelte):
    ppm = 8 if fine[a] and fine[b] else 4
    D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    D.setFinestScale(2 if ppm == 8 else 1)
    D.setVariationalRefinementIterations(0)
    D.setPatchSize(12)
    D.setPatchStride(4)
    (Ia, Ma, ia, ja), (Ib, Mb, ib, jb) = L[a][ppm], L[b][ppm]
    i0, j0 = max(ia, ib), max(ja, jb)
    i1, j1 = min(ia + Ia.shape[1], ib + Ib.shape[1]), min(ja + Ia.shape[0], jb + Ib.shape[0])
    if min(i1 - i0, j1 - j0) < 24 * ppm:
        continue
    sa, sb = np.s_[j0 - ja : j1 - ja, i0 - ia : i1 - ia], np.s_[j0 - jb : j1 - jb, i0 - ib : i1 - ib]
    M = (Ma[sa] & Mb[sb]).astype(np.uint8)
    Pa, Pb = np.where(M, Ia[sa], 128).astype(np.uint8), np.where(M, Ib[sb], 128).astype(np.uint8)
    Me = cv2.erode(M, np.ones((8 * ppm + 1,) * 2, np.uint8), borderValue=0)
    F, g, cc, q = lk(Pa, Pb, ppm, D, 2 + (ppm == 8))
    B = lk(Pb, Pa, ppm, D, 1)[0]
    x = np.arange(np.ceil((X0 + i0 / ppm) / PASSO) * PASSO, X0 + i1 / ppm, PASSO)
    y = np.arange(np.ceil((Y0 + j0 / ppm) / PASSO) * PASSO, Y0 + j1 / ppm, PASSO)
    x, y = [v.ravel() for v in np.meshgrid(x, y)]
    u, v = (x - X0) * ppm - i0 - 0.5, (y - Y0) * ppm - j0 - 0.5
    iu, iv = ((u + 0.5) // q).astype(int), ((v + 0.5) // q).astype(int)
    ok = (iu >= 0) & (iv >= 0) & (iu < F.shape[1]) & (iv < F.shape[0])
    x, y, u, v, iu, iv = [z[ok] for z in (x, y, u, v, iu, iv)]
    # in pieces: cv2.remap does not accept more than 32767 rows
    f = F[iv, iu]
    S = np.stack([z[iv, iu] for z in g], -1)
    c = cc[iv, iu]
    bk = np.concatenate(
        [
            cv2.remap(
                B.astype(np.float32),
                (iu + f[:, 0] / q)[None, z : z + 30000].astype(np.float32),
                (iv + f[:, 1] / q)[None, z : z + 30000].astype(np.float32),
                cv2.INTER_LINEAR,
                borderValue=(99, 99),
            )[0]
            for z in range(0, len(f), 30000)
        ]
    )
    # 25: mean gradient of 5 levels over 40
    pu, pv = iu * q + q // 2, iv * q + q // 2
    x, y = X0 + (iu * q + q / 2 + i0) / ppm, Y0 + (iv * q + q / 2 + j0) / ppm
    f = f / ppm
    fb = f + bk / ppm
    lam, V = np.linalg.eigh(np.stack([S[:, 0], S[:, 1], S[:, 1], S[:, 2]], -1).reshape(-1, 2, 2))
    lam = np.maximum(lam, 0)
    wd = lam / (lam + 25)
    r = np.abs(np.einsum("ni,nij->nj", fb, V))
    fbok = (r * np.sqrt(wd)).max(1)
    ok = (Me[pv, pu] > 0) & (c > 0.6) & (fbok < 0.15) & (np.linalg.norm(f, axis=1) < 7) & (wd[:, 1] > 0.5)
    x, y, f, wd, V, c, fbok = [z[ok] for z in (x, y, f, wd, V, c, fbok)]
    h = lambda s: ril(*s) if ril else np.zeros_like(s[0])
    q = (x + f[:, 0], y + f[:, 1])
    pa, pb = [redist(cam[n].ideali(*s, h(s)), cam[n].k) for n, s in ((a, (x, y)), (b, q))]
    I = np.einsum("nij,nj,nkj->nik", V, wd, V)
    O.append(
        np.c_[
            np.full(len(x), ns.index(a)),
            np.full(len(x), ns.index(b)),
            pa,
            pb,
            I[:, 0, 0],
            I[:, 0, 1],
            I[:, 1, 1],
            c,
            fbok,
            wd[:, 0],
            x,
            y,
            f,
        ].astype(np.float64)
    )
    info.append((a, b, ppm, len(ok), len(x)))
    if t % 10 == 0:
        print(
            "%3d/%d %s_%s %d px/mm: %d nodi, tenuti %d, |d| mediana %.2f mm, p95 %.2f, corr %.2f   %.0f s (DIS %.0f)"
            % (
                t,
                len(scelte),
                a,
                b,
                ppm,
                len(ok),
                len(x),
                *(np.percentile(np.linalg.norm(f, axis=1), (50, 95)) if len(x) else (0, 0)),
                np.median(c) if len(x) else 0,
                time.time() - T0,
                TM[0],
            ),
            flush=True,
        )
O = np.concatenate(O)
np.savez_compressed(
    out,
    oss=O,
    foto=np.array(ns),
    coppie=np.array([(a, b) for a, b, *_ in info]),
    colonne=np.array("ia ib pax pay pbx pby Ixx Ixy Iyy corr andata_ritorno w_min x y dx dy".split()),
)
print(
    "TOTALE coppie %d, nodi %d, tenuti %d (%d ben vincolati in due direzioni); viste per nodo (5 mm) toccate %d   %.0f s"
    % (
        len(info),
        sum(i[3] for i in info),
        len(O),
        (O[:, 11] > 0.5).sum(),
        len(np.unique(O[:, 12:14].round() @ [1, 1e5])),
        time.time() - T0,
    )
)
