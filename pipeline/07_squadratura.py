"""Drawn border measured on the base photo: thick line (outer edge, axis, inner edge) and thin line.

Usage: 07_squadratura.py PHOTOS WORK [JPG]
Reads: k and s from WORK/calib.json. Writes: WORK/squadratura.json
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibra import *

# side: (axis read by eye at the ends, ends along the side, outward direction) in the plane of the frame, s =
# 1
LATI = dict(
    alto=(progetto("border.sides.top.axis_mm"), progetto("border.sides.top.range_mm"), -1),
    basso=(progetto("border.sides.bottom.axis_mm"), progetto("border.sides.bottom.range_mm"), 1),
    sinistra=(progetto("border.sides.left.axis_mm"), progetto("border.sides.left.range_mm"), -1),
    destra=(progetto("border.sides.right.axis_mm"), progetto("border.sides.right.range_mm"), 1),
)


def misura(im, H, k, C, s):
    Hi = np.linalg.inv(H)
    S = lambda v, i: C[i] + s * (np.asarray(v, float) - C[i])
    out = {}
    for n, (ax, (a, b), sg) in LATI.items():
        i = 1 if n in ("alto", "basso") else 0  # measured coordinate: y for top and bottom, x for the sides
        t = np.arange(a + 4, b - 4, 0.25)
        u = np.arange(-9, 9.01, 0.05)
        base = np.interp(t, (a, b), ax)
        m = base[:, None] + sg * u
        tt = np.repeat(t[:, None], len(u), 1)
        m = S(m, i)
        tt = S(tt, 1 - i)
        X = np.stack([tt, m] if i else [m, tt], -1)
        p = redist(app(Hi, X), k)
        g = cv2.remap(
            im, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR
        ).astype(np.float32)
        g = g[..., 1]
        L = 24
        q = len(t) // L * L
        g = np.median(g[:q].reshape(-1, L, len(u)), 1)
        T = S(t[:q].reshape(-1, L).mean(1), 1 - i)
        g = cv2.GaussianBlur(g, (0, 0), 3, sigmaY=0.01)
        r = {"esterno": [], "asse": [], "interno": [], "sottile": []}
        for j in range(len(g)):
            v = g[j]
            z = np.abs(u) < 3.5
            c = np.flatnonzero(z)[v[z].argmin()]
            fe, fi = np.median(v[(u > u[c] + 2.5) & (u < u[c] + 5)]), np.median(
                v[(u < u[c] - 2.3) & (u > u[c] - 3.8)]
            )

            def incr(d, f):
                h = (f + v[c]) / 2
                e = c
                while 0 < e < len(u) - 1 and v[e] < h:
                    e += d
                return u[e] - d * 0.05 * (v[e] - h) / (v[e] - v[e - d] + 1e-9)

            if min(fe, fi) - v[c] < 12:
                continue
            e, i_ = incr(1, fe), incr(-1, fi)
            if not 1.5 < e - i_ < 5:
                continue
            y = np.interp(T[j], S([a, b], 1 - i), ax)
            for nome, w in (("esterno", e), ("interno", i_), ("asse", (e + i_) / 2)):
                r[nome].append((T[j], S(y + sg * w, i)))
            # thin line: local minimum between 2.5 and 7 mm inside the inner edge
            zz = (u < i_ - 1.6) & (u > i_ - 6)
            vz = v[zz] - cv2.GaussianBlur(v[zz][None], (0, 0), 16)[0]
            if vz.min() < -1.5:
                r["sottile"].append((T[j], S(y + sg * u[zz][vz.argmin()], i)))
        o = {}
        for nome, w in r.items():
            w = np.array(w)
            if len(w) < 12:
                o[nome] = None
                continue
            ok = np.ones(len(w), bool)
            for _ in range(6):
                pf = np.polyfit(w[ok, 0], w[ok, 1], 1)
                e = w[:, 1] - np.polyval(pf, w[:, 0])
                ok = np.abs(e) < max(0.4, 2.5 * np.std(e[ok]))
            x = np.linspace(-1, 1, 2)
            o[nome] = dict(
                m=float(pf[0]),
                q=float(pf[1]),
                n=int(ok.sum()),
                tot=len(w),
                rms=float(np.std(e[ok])),
                gradi=float(np.degrees(np.arctan(pf[0]))),
                ondulazione=[float(np.percentile(e[ok], 2)), float(np.percentile(e[ok], 98))],
                punti=w[ok].round(3).tolist(),
            )
        out[n] = o
    return out


def vertici(L, nome):
    r = {}
    X = lambda h, v: (lambda y: (L[v][nome]["m"] * y + L[v][nome]["q"], y))(
        (L[h][nome]["q"] + L[h][nome]["m"] * L[v][nome]["q"]) / (1 - L[h][nome]["m"] * L[v][nome]["m"])
    )
    return dict(
        AS=X("alto", "sinistra"), AD=X("alto", "destra"), BD=X("basso", "destra"), BS=X("basso", "sinistra")
    )


def riassunto(L, nome):
    V = {a: np.array(b) for a, b in vertici(L, nome).items()}
    d = lambda a, b: float(np.linalg.norm(V[a] - V[b]))
    a = {n: L[n][nome]["gradi"] for n in L}
    return dict(
        vertici={a: b.round(2).tolist() for a, b in V.items()},
        largh_alto=d("AS", "AD"),
        largh_basso=d("BS", "BD"),
        alt_sinistra=d("AS", "BS"),
        alt_destra=d("AD", "BD"),
        diagonali=[d("AS", "BD"), d("AD", "BS")],
        angoli_retti_scarto_gradi=dict(
            AS=a["alto"] + a["sinistra"],
            AD=-(a["alto"] + a["destra"]),
            BD=a["basso"] + a["destra"],
            BS=-(a["basso"] + a["sinistra"]),
        ),
    )


if __name__ == "__main__":
    wk = sys.argv[2]
    q = json.load(open(os.path.join(wk, "calib.json")))
    k, s = q["k"], q["s"]
    b = json.load(open(os.path.join(wk, "bordi.json")))
    im = cv2.imread(foto(sys.argv[1])[BASE])
    for modo in ("estremi", "rette"):
        c = calib(b, k, F0, modo)
        H = H_carta(c, s)
        L = misura(im, H, k, c["C"], s)
        print("==", modo)
        for n in L:
            for q, v in L[n].items():
                print(
                    "  %-8s %-8s" % (n, q),
                    v
                    and "q %.2f  gradi %+.3f  rms %.2f  n %d/%d  onda %s"
                    % (
                        v["m"] * 550 + v["q"],
                        v["gradi"],
                        v["rms"],
                        v["n"],
                        v["tot"],
                        np.round(v["ondulazione"], 2),
                    ),
                )
        if modo == "estremi":
            json.dump(
                dict(
                    lati=L,
                    **{
                        q: riassunto(L, q)
                        for q in ("esterno", "asse", "interno", "sottile")
                        if all(L[n][q] for n in L)
                    },
                ),
                open(os.path.join(wk, "squadratura.json"), "w"),
            )
        for q in ("esterno", "sottile"):
            if all(L[n][q] for n in L):
                print("  ", q, json.dumps(riassunto(L, q)))
        if modo == "estremi" and len(sys.argv) > 3:
            pp = 1.5
            gx, gy = np.meshgrid(np.arange(-3, 1197, 1 / pp), np.arange(-3, 1036, 1 / pp))
            p = redist(app(np.linalg.inv(H), np.stack([gx, gy], -1)), k)
            rr = max(1, W // 2048)
            sm = cv2.resize(im, (W // rr, im.shape[0] // rr), interpolation=cv2.INTER_AREA)
            q = (p - (rr - 1) / 2) / rr
            r = cv2.remap(sm, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
            P = lambda x, y: (int((x + 3) * pp), int((y + 3) * pp))
            cv2.rectangle(r, P(0, 0), P(*CORNICE), (255, 160, 0), 1)
            for n, e in b.items():
                for z in app(H, undist(np.array(e), k))[::3]:
                    cv2.circle(r, P(*z), 2, (0, 0, 255), -1)
            for q, col in (("esterno", (0, 200, 0)), ("sottile", (255, 0, 255))):
                if all(L[n][q] for n in L):
                    V = vertici(L, q)
                    V = [P(*V[a]) for a in ("AS", "AD", "BD", "BS")]
                    for a, d in zip(V, V[1:] + V[:1]):
                        cv2.line(r, a, d, col, 1, cv2.LINE_AA)
            cv2.imwrite(sys.argv[3], r, [cv2.IMWRITE_JPEG_QUALITY, 82])
