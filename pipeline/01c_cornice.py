"""The frame seen by every photo that shows one of its sides: independent check of the corners, and the side missing from the base photo.

The outer edge of the frame stands d mm in front of the paper. A photo registered on the paper (H of globale.json, plane of the frame
as seen from the base) sees it shifted by (F - C_i) d / D_i, with C_i and D_i the foot and the distance of its camera: sides seen by different
cameras give the four sides and d together, without the graphic scale. s of the base = 1 + d / D_base.
Near the margins the homography of a photo attached to the building is off by a few mm: the edge is therefore measured from the thick line of the
border, which lies on the paper next to the frame and shows in the same photo (reference position: the median of the photos).
With 'd=libera' d is estimated too, otherwise frame.paper_depth_mm is used: all photos see the edges at similar angles and d is poorly determined.
Usage: 01c_cornice.py PHOTOS WORK [OUT.jpg] [scrivi]     reads globale.json; writes cornice.json; 'scrivi' rebuilds the frame.virtual_side side in bordi.json
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibra import *
import importlib.util
from scipy.optimize import least_squares

sp = importlib.util.spec_from_file_location(
    "ps", os.path.join(os.path.dirname(os.path.abspath(__file__)), "20_pose.py")
)
ps = importlib.util.module_from_spec(sp)
sp.loader.exec_module(ps)
sp = importlib.util.spec_from_file_location(
    "sq", os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_squadratura.py")
)
sq = importlib.util.module_from_spec(sp)
sp.loader.exec_module(sq)
IT = dict(top="alto", right="destra", bottom="basso", left="sinistra")
LIB = "d=libera" in sys.argv
wk = sys.argv[2]
fl = foto(sys.argv[1])
G = json.load(open(os.path.join(wk, "globale.json")))
CT = progetto("frame.control_photos")
LX, LY = CORNICE
D0 = progetto("frame.paper_depth_mm")
# measured coordinate, nominal value, outward direction, length
LATI = dict(top=(1, 0.0, -1, LX), right=(0, LX, 1, LY), bottom=(1, LY, 1, LX), left=(0, 0.0, -1, LY))
P = {}
for n in CT:
    M = np.array(G["H"][n])
    rv, t, e = ps.posa(M, G["k_foto"][n], F0)
    R = cv2.Rodrigues(rv)[0]
    c = -R.T @ t
    P[n] = (c[:2], abs(c[2]), e)
obs = []
strisce = []
U = np.arange(-9, 9.01, 0.1)
LN = {}
for n, lati in CT.items():
    im_ = cv2.imread(fl[n])
    LN[n] = sq.misura(im_, np.array(G["H"][n]), G["k_foto"][n], [0, 0], 1.0)
    g = im_.astype(np.float32).mean(2)
    H1 = np.linalg.inv(np.array(G["H"][n]))
    k = G["k_foto"][n]
    C, D, _ = P[n]
    for l in lati:
        i, v0, sg, L = LATI[l]
        T = np.arange(2, L - 2, 1.0)
        X = np.zeros((len(T), len(U), 2))
        X[..., 1 - i] = T[:, None]
        X[..., i] = v0 + sg * U
        Q = C + (X - C) * (1 + D0 / D)
        p = redist(app(H1, Q), k)
        ok = ((p > 3) & (p < [W - 4, H - 4])).all(-1) & (np.abs(undist(p, k) - app(H1, Q)).max(-1) < 0.5)
        s = cv2.remap(g, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        val = ok.all(1)
        m = 12
        N = len(T) // m
        s = s[: N * m].reshape(N, m, -1)
        z = val[: N * m].reshape(N, m).all(1)
        s = np.median(s, 1)
        tt = T[: N * m].reshape(N, m).mean(1)
        # outwards: wood -> light rises; on the shadow side wood -> dark falls
        dv = cv2.GaussianBlur(np.gradient(s, axis=1), (0, 0), 3, sigmaY=0.01) * (
            1 if l == progetto("frame.dark_side") else 1
        )
        dv = -dv if l == progetto("frame.dark_side") else dv
        # smooth path of maximum gradient
        jj = np.flatnonzero(z)
        if len(jj) < 6:
            continue
        E = -np.clip(dv[jj], 0, 6)
        c_ = E.copy()
        B = np.zeros(c_.shape, int)
        r = np.arange(len(U))
        for a in range(1, len(jj)):
            cand = np.stack(
                [
                    np.where((r + o >= 0) & (r + o < len(r)), c_[a - 1][np.clip(r + o, 0, len(r) - 1)], 1e9)
                    + abs(o) * 0.25
                    for o in range(-4, 5)
                ]
            )
            b = cand.argmin(0)
            c_[a] += cand[b, r]
            B[a] = np.clip(r + b - 4, 0, len(r) - 1)
        y = np.zeros(len(jj), int)
        y[-1] = c_[-1].argmin()
        for a in range(len(jj) - 1, 0, -1):
            y[a - 1] = B[a][y[a]]
        u = np.array(
            [
                np.clip(
                    y[a]
                    + (
                        lambda q: (
                            0
                            if q[0] - 2 * q[1] + q[2] > -1e-3
                            else np.clip(0.5 * (q[0] - q[2]) / (q[0] - 2 * q[1] + q[2]), -1, 1)
                        )
                    )(dv[j][np.clip([y[a] - 1, y[a], y[a] + 1], 0, len(U) - 1)]),
                    0,
                    len(U) - 1,
                )
                * 0.1
                - 9
                for a, j in enumerate(jj)
            ]
        )
        f = dv[jj, y] > 0.6
        # v: position in the plane of the frame with d = D0
        obs.append(dict(foto=n, lato=l, t=tt[jj][f], v=v0 + sg * u[f], C=C, D=D))
        im = np.clip(s, 0, 255).astype(np.uint8)
        im = cv2.cvtColor(im.T, cv2.COLOR_GRAY2BGR)
        im = cv2.resize(im, (N * 14, len(U)), interpolation=cv2.INTER_NEAREST)
        for a, j in enumerate(jj):
            if f[a]:
                cv2.circle(im, (j * 14 + 7, int((u[a] + 9) * 10)), 2, (0, 0, 255), -1)
        cv2.putText(im, "%s %s" % (n, l), (4, 14), 0, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
        strisce.append(cv2.copyMakeBorder(im, 0, 4, 0, 1400 - im.shape[1], cv2.BORDER_CONSTANT))
NL = list(LATI)
for l in NL:
    # thick line: one straight line per photo (position at mid-side and at the ends of the common stretch),
    # then deviation from the median, linear along the side
    c_ = {n: np.array(LN[n][IT[l]]["asse"]["punti"]) for n in CT if l in CT[n] and LN[n][IT[l]]["asse"]}
    if not c_:
        continue
    T_ = np.linspace(0, LATI[l][3], 60)
    Y_ = np.full((len(c_), 60), np.nan)
    for a, (n, p) in enumerate(c_.items()):
        z = (T_ > p[:, 0].min()) & (T_ < p[:, 0].max())
        Y_[a, z] = np.interp(T_[z], p[:, 0], p[:, 1])
    rif = np.array([np.median(y[np.isfinite(y)]) if np.isfinite(y).any() else np.nan for y in Y_.T])
    for o in obs:
        if o["lato"] != l or o["foto"] not in c_:
            continue
        p = c_[o["foto"]]
        z = np.isfinite(rif)
        e = p[:, 1] - np.interp(p[:, 0], T_[z], rif[z])
        z = (p[:, 0] > T_[z].min()) & (p[:, 0] < T_[z].max())
        if z.sum() < 8:
            continue
        w = np.polyfit(p[z, 0], e[z], 1, w=1 / np.maximum(0.3, np.abs(e[z] - np.median(e[z]))))
        o["corr"] = np.polyval(w, np.clip(o["t"], p[z, 0].min() - 60, p[z, 0].max() + 60))
        o["linea"] = (float(o["corr"].min()), float(o["corr"].max()), int(z.sum()))
        i = LATI[l][0]
        Ci = o["C"][i]
        O = Ci + (o["v"] - Ci) * (1 + D0 / o["D"]) - o["corr"]
        o["v"] = Ci + (O - Ci) / (1 + D0 / o["D"])
obs = [o for o in obs if "linea" in o]


def modello(q, o, d):
    # c: bow, zero at the ends
    a, b, c = q[1 + 3 * NL.index(o["lato"]) :][:3]
    i, v0, sg, L = LATI[o["lato"]]
    x = 2 * o["t"] / L - 1
    return v0 + a + b * x + c * (x * x - 1)


def res(q, per=False):
    r = []
    q = np.array(q)
    if not LIB:
        q[0] = D0
    for o in obs:
        i = LATI[o["lato"]][0]
        Ci = o["C"][i]
        F = modello(q, o, q[0])
        oss = Ci + (o["v"] - Ci) * (1 + D0 / o["D"])
        e = oss - Ci - (F - Ci) * (1 + q[0] / o["D"])
        r.append(e if per else e / np.sqrt(len(e)) * 3)
    return r if per else np.concatenate(r)


r = least_squares(res, np.r_[D0, np.zeros(12)], loss="soft_l1", f_scale=0.3, x_scale=1.0)
q = r.x
q[0] = q[0] if LIB else D0
cov = np.linalg.pinv(r.jac.T @ r.jac) * max(1e-9, 2 * r.cost / max(1, len(r.fun) - 13))
Db = P[BASE][1]
print(
    "profondita' della carta d = %.2f mm (errore formale %.2f)   s base = 1 + d / %.0f = %.5f"
    % (q[0], np.sqrt(cov[0, 0]), Db, 1 + q[0] / Db)
)
for l in NL:
    i, v0, sg, L = LATI[l]
    ci = P[BASE][0][i]
    a, b, c = q[1 + 3 * NL.index(l) :][:3]
    z = [ci + (1 + q[0] / Db) * (v0 + e - ci) - v0 for e in (a - b, a - c, a + b)]
    print(
        "  lato %-6s scarto dal nominale agli estremi %+.2f %+.2f, a meta' %+.2f, freccia %+.2f (foto %d)"
        % (l, z[0], z[2], z[1], -c, sum(o["lato"] == l for o in obs))
    )
E = res(q, True)
for o, e in zip(obs, E):
    print(
        "   %s %-6s D %5.0f  tan %+.2f  punti %3d  scarto %+.2f  sparso %.2f mm   spostamento della linea spessa %+.2f...%+.2f (%d)"
        % (
            o["foto"],
            o["lato"],
            o["D"],
            (LATI[o["lato"]][1] - o["C"][LATI[o["lato"]][0]]) / o["D"],
            len(e),
            np.median(e),
            np.median(np.abs(e - np.median(e))) * 1.48,
            *o["linea"],
        )
    )


def retta(l):
    a, b, c = q[1 + 3 * NL.index(l) :][:3]
    i, v0, sg, L = LATI[l]
    A, B = np.zeros(2), np.zeros(2)
    A[1 - i], B[1 - i] = 0, L
    A[i], B[i] = v0 + a - b, v0 + a + b
    return np.cross(np.r_[A, 1], np.r_[B, 1])


X = lambda a, b: (lambda v: v[:2] / v[2])(np.cross(retta(a), retta(b)))
# from the plane of the paper seen from the base to the plane of the frame
sb = 1 + q[0] / Db
VERO = lambda p: P[BASE][0] + sb * (np.asarray(p) - P[BASE][0])
V = np.array([X("top", "left"), X("top", "right"), X("bottom", "right"), X("bottom", "left")])
V = VERO(V)
n = lambda a, b: float(np.linalg.norm(V[a] - V[b]))
print(
    "angoli\n",
    V.round(2),
    "\nlarghezza alto %.2f basso %.2f  altezza sinistra %.2f destra %.2f  diagonali %.2f %.2f"
    % (n(0, 1), n(3, 2), n(0, 3), n(1, 2), n(0, 2), n(1, 3)),
)
json.dump(
    dict(
        d_mm=q[0],
        s_base=1 + q[0] / Db,
        D_base=Db,
        angoli=V.tolist(),
        parametri=q.tolist(),
        foto={o["foto"] + "_" + o["lato"]: float(np.median(e)) for o, e in zip(obs, E)},
    ),
    open(os.path.join(wk, "cornice.json"), "w"),
    indent=1,
)
if len(sys.argv) > 3 and sys.argv[3].endswith(".jpg"):
    cv2.imwrite(sys.argv[3], np.vstack(strisce), [cv2.IMWRITE_JPEG_QUALITY, 85])
if "scrivi" in sys.argv:
    l = progetto("frame.virtual_side")
    i, v0, sg, L = LATI[l]
    t = np.linspace(0.03, 0.97, 80) * L
    a, b, c = q[1 + 3 * NL.index(l) :][:3]
    x = 2 * t / L - 1
    Y = np.zeros((80, 2))
    Y[:, 1 - i] = t
    Y[:, i] = v0 + a + b * x + c * (x * x - 1)
    b_ = json.load(open(os.path.join(wk, "bordi.json")))
    b_[l] = redist(app(np.linalg.inv(np.array(G["H"][BASE])), VERO(Y)), G["k_foto"][BASE]).tolist()
    json.dump(b_, open(os.path.join(wk, "bordi.json"), "w"))
    print("riscritto il lato", l)
