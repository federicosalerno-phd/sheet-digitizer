"""Axis of the thick border line followed in every wide photo, not only in the base: 22 needs it (rette_foto=) so that the four sides stay straight and square as seen by all photos.

Usage: 07b_squadratura_foto.py PHOTOS WORK [CHECK.jpg]
Writes: WORK/squadratura_foto.json: {side: {photo: [[px_x, px_y, x_mm, y_mm, depth], ...]}}, one point every PASSO mm; full px of the photo, mm of stage 1.
The line is a dark band border.thick_width_mm wide: it is searched within border.photo_search_mm of the axis of border.sides with a minimum path (the band does not jump), then the centre between the two flanks at half depth.
A point counts if the band is darker than the paper by at least SOGLIA (log) and by 2.5 times the local grain.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometria import *

fd, wk = sys.argv[1:3]
J = registrate(json.load(open(os.path.join(wk, "registration.json")))["foto"])
fl = foto(fd)
LA = progetto("border.sides")
LG = progetto("border.thick_width_mm")
RI = progetto("border.photo_search_mm")
PASSO, DU, SOGLIA = 5.0, 0.1, 0.035
O = {l: {} for l in LA}
T_ = []
EXT = progetto("border.photo_range_mm")
for n in [n for n in J if J[n]["px_mm"] * NORM < 15]:
    im = cv2.GaussianBlur(cv2.imread(fl[n]), (0, 0), 0.6)
    c = CamH(J[n])
    Hi = c.Hi
    for l, v in LA.items():
        a, b = EXT["horizontal" if l in ("top", "bottom") else "vertical"]
        r0, r1 = v["range_mm"]
        s0, s1 = v["axis_mm"]
        t = np.arange(a, b, 0.5)
        u = np.arange(-RI - 8, RI + 8 + DU, DU)
        ax = s0 + (s1 - s0) * (t - r0) / (r1 - r0)
        T, U = np.repeat(t[:, None], len(u), 1), ax[:, None] + u
        P = np.stack([T, U] if l in ("top", "bottom") else [U, T], -1)
        q = app(Hi, P)
        w = P[..., 0] * Hi[2, 0] + P[..., 1] * Hi[2, 1] + Hi[2, 2]
        p = redist(q, J[n]["k"])
        ok = (
            (p[..., 0] > 20)
            & (p[..., 1] > 20)
            & (p[..., 0] < W - 20)
            & (p[..., 1] < H - 20)
            & (w * Hi[2, 2] > 0)
        ).all(1)
        if ok.sum() < 60:
            continue
        g = np.log(
            cv2.remap(
                im, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR
            ).astype(np.float32)
            @ np.float32([0.45, 0.45, 0.1])
            + 1
        )
        g[~ok] = np.nan
        k = int(PASSO / 0.5)
        m = len(t) // k
        g = np.nanmean(g[: m * k].reshape(m, k, -1), 1)
        okm = ok[: m * k].reshape(m, k).all(1)
        tt = t[: m * k].reshape(m, k).mean(1)
        aa = np.interp(tt, t, ax)
        # band against its two flanks, the less favourable flank counts
        g[~okm] = 0
        h = int(round(LG / DU))
        f = int(round(2.5 / DU))
        cs = np.pad(np.cumsum(g, 1), ((0, 0), (1, 0)))
        me = lambda i, j: (cs[:, j] - cs[:, i]) / (j - i)[None]
        i0 = np.arange(f, len(u) - h - f)
        dep = (
            np.minimum(me(i0 - f, i0), me(i0 + h, i0 + h + f)) * 0.7
            + 0.3 * (me(i0 - f, i0) + me(i0 + h, i0 + h + f)) / 2
            - me(i0, i0 + h)
        )
        uc = u[i0] + LG / 2
        sel = np.abs(uc) <= RI
        dep, uc = dep[:, sel], uc[sel]
        N_ = len(uc)
        D = np.abs(np.arange(N_)[:, None] - np.arange(N_)) * DU
        pen = np.where(D <= 0.8, 0.06 * D**2, 9e9)
        C = -dep[0]
        bk = []
        for j in range(1, m):
            z = C[None] + pen
            e = z.argmin(1)
            bk.append(e)
            C = z[np.arange(N_), e] - np.where(okm[j], dep[j], 0)
        e = [int(C.argmin())]
        for z in bk[::-1]:
            e.append(int(z[e[-1]]))
        e = np.array(e[::-1])
        R = np.arange(m)
        d0 = dep[R, e]
        gr = np.array(
            [np.std(np.delete(dep[j], np.arange(max(0, e[j] - 30), min(N_, e[j] + 30)))) for j in R]
        )
        buono = okm & (d0 > SOGLIA) & (d0 > 2.5 * gr)
        out = []
        for j in np.flatnonzero(buono):
            i = int(round((uc[e[j]] - u[0]) / DU))
            s = g[j]
            lo, hi = max(0, i - 30), min(len(u), i + 31)
            fo = (np.median(s[max(0, i - 45) : i - 22]) + np.median(s[i + 22 : i + 45])) / 2
            fi = np.median(s[i - 6 : i + 7])
            me_ = (fo + fi) / 2
            z = s[lo:hi] < me_
            x1 = i - lo
            x0 = x1
            if not z[x1]:
                continue
            while x0 > 0 and z[x0 - 1]:
                x0 -= 1
            while x1 < len(z) - 1 and z[x1 + 1]:
                x1 += 1
            la = (x1 - x0 + 1) * DU
            if not 0.5 * LG < la < 1.6 * LG:
                continue
            uu = u[lo] + (x0 + x1) / 2 * DU
            xy = [tt[j], aa[j] + uu] if l in ("top", "bottom") else [aa[j] + uu, tt[j]]
            px = redist(app(Hi, np.array(xy)), J[n]["k"])
            out.append([*px, *xy, float(d0[j])])
        # removes isolated points and those off the moving straight line
        o = np.array(out)
        if len(o) < 8:
            continue
        co, cv = (2, 3) if l in ("top", "bottom") else (3, 2)
        med = np.array([np.median(o[np.abs(o[:, co] - x) < 40, cv]) for x in o[:, co]])
        vic = np.array([(np.abs(o[:, co] - x) < 30).sum() for x in o[:, co]])
        o = o[(np.abs(o[:, cv] - med) < 1) & (vic >= 5)]
        if len(o) >= 8:
            O[l][n] = o.tolist()
            T_.append(
                (
                    l,
                    n,
                    len(o),
                    o[:, co].min(),
                    o[:, co].max(),
                    np.median(o[:, 4]),
                    np.polyval(np.polyfit(o[:, co], o[:, cv], 1), o[:, co].mean()),
                )
            )
for r in sorted(T_):
    print("%-7s %-8s %4d punti, da %.0f a %.0f mm, profondita' %.3f, posizione al centro %.2f" % r)
json.dump(O, open(os.path.join(wk, "squadratura_foto.json"), "w"))
if len(sys.argv) > 3:
    F = np.full((4 * 260, 1500, 3), 255, np.uint8)
    rn = np.random.default_rng(1)
    for i, l in enumerate(O):
        a, b = EXT["horizontal" if l in ("top", "bottom") else "vertical"]
        co, cv = (2, 3) if l in ("top", "bottom") else (3, 2)
        v = LA[l]
        cv2.putText(
            F,
            l + ": scarto dall'asse di project.json, 20 px = 1 mm",
            (8, 260 * i + 18),
            0,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        for n, o in O[l].items():
            o = np.array(o)
            d = o[:, cv] - (
                v["axis_mm"][0]
                + (v["axis_mm"][1] - v["axis_mm"][0])
                * (o[:, co] - v["range_mm"][0])
                / (v["range_mm"][1] - v["range_mm"][0])
            )
            c = tuple(int(x) for x in rn.integers(0, 200, 3))
            [
                cv2.circle(
                    F,
                    (int((x - a) / (b - a) * 1480) + 10, int(260 * i + 135 - y * 20)),
                    2,
                    c,
                    -1,
                    cv2.LINE_AA,
                )
                for x, y in zip(o[:, co], d)
            ]
    cv2.imwrite(sys.argv[3], F)
