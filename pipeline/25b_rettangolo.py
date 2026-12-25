"""The border seen by all the wide photos (07b), brought onto the plane before (homography) and after (pose and relief): four free straight lines and, separately, a single rectangle.

A side seen for a short stretch is extended to the corners: the error of the extension is estimated by resampling blocks of 100 mm (200 times), to tell whether a trapezoid is a measurement or an extrapolation.
Usage: 25b_rettangolo.py WORK RELIEF.npz CAMERAS.json OUT.json [CHECK.jpg]   measures in mm on the AXIS of the thick line; the outer edge is larger by border.thick_width_mm
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometria import *

wk, fr, fc, out = sys.argv[1:5]
J = registrate(json.load(open(os.path.join(wk, "registration.json")))["foto"])
P = json.load(open(fc))["foto"]
ril = Rilievo.leggi(fr)
Q = json.load(open(os.path.join(wk, "squadratura_foto.json")))
LG = progetto("border.thick_width_mm")
LN = ("top", "bottom", "left", "right")
IT = dict(top="alto", bottom="basso", left="sinistra", right="destra")


def dopo(n, px):
    c = Cam(P[n])
    h = np.zeros(len(px))
    for _ in range(12):
        q = c.su_piano(px, h)
        h = ril(q[:, 0], q[:, 1])
    return q


D = {}
for l in LN:
    D[l] = [(n, np.array(v)[:, 2:4], dopo(n, np.array(v)[:, :2])) for n, v in Q[l].items()]


def retta(p, vv):
    a, b = (p[:, 0], p[:, 1]) if vv else (p[:, 1], p[:, 0])
    ok = np.ones(len(a), bool)
    for _ in range(4):
        m, q = np.polyfit(a[ok], b[ok], 1)
        r = b - m * a - q
        ok = np.abs(r) < max(4 * 1.4826 * np.median(np.abs(r[ok])), 0.3)
    return m, q, r[ok].std(), ok


def angoli(R):
    """Intersections of the four lines: top left, top right, bottom right, bottom left."""

    def x(o, v):
        (m, q), (n, p) = R[o][:2], R[v][:2]
        y = (m * p + q) / (1 - m * n)
        return np.array([n * y + p, y])

    return [x("top", "left"), x("top", "right"), x("bottom", "right"), x("bottom", "left")]


def misure(V):
    d = lambda a, b: float(np.linalg.norm(V[a] - V[b]))
    return dict(alto=d(0, 1), basso=d(3, 2), sinistra=d(0, 3), destra=d(1, 2), diagonali=[d(0, 2), d(1, 3)])


def rettangolo(pt):
    """One angle and four positions by robust least squares."""
    a = 0.0
    for _ in range(12):
        A, b, w = [], [], []
        for i, l in enumerate(LN):
            p = pt[l]
            n = np.array([-np.sin(a), np.cos(a)]) if i < 2 else np.array([np.cos(a), np.sin(a)])
            t = np.array([np.cos(a), np.sin(a)]) if i < 2 else np.array([-np.sin(a), np.cos(a)])
            d = p @ n
            e = np.zeros((len(p), 5))
            e[:, i] = 1
            e[:, 4] = (p @ t) * (1 if i < 2 else -1)
            A.append(e)
            b.append(d)
        A, b = np.vstack(A), np.concatenate(b)
        w = np.ones(len(b))
        for _ in range(5):
            z = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
            r = b - A @ z
            w = np.sqrt(np.minimum(1, 0.3 / np.maximum(np.abs(r), 1e-9)))
        a += z[4]
    k = np.concatenate([np.full(len(pt[l]), i) for i, l in enumerate(LN)])
    return dict(
        larghezza=float(z[3] - z[2]),
        altezza=float(z[1] - z[0]),
        rotazione_gradi=float(np.degrees(a)),
        rms={IT[l]: float(np.sqrt((r[k == i] ** 2).mean())) for i, l in enumerate(LN)},
        scarto_medio={IT[l]: float(r[k == i].mean()) for i, l in enumerate(LN)},
    )


ris = {}
for w, nome in ((1, "prima"), (2, "dopo")):
    pt = {l: np.vstack([v[w] for v in D[l]]) for l in LN}
    R = {l: retta(pt[l], l in LN[:2]) for l in LN}
    M = misure(angoli(R))
    rg = np.random.default_rng(0)
    B = []
    for _ in range(200):
        R2 = {}
        for l in LN:
            c = pt[l][:, 0 if l in LN[:2] else 1] // 100
            u = np.unique(c)
            s = np.concatenate([pt[l][c == x] for x in rg.choice(u, len(u))])
            R2[l] = retta(s, l in LN[:2]) if np.ptp(s[:, 0 if l in LN[:2] else 1]) > 60 else R[l]
        m = misure(angoli(R2))
        B.append([m["alto"], m["basso"], m["sinistra"], m["destra"], *m["diagonali"]])
    er = np.std(B, 0)
    V = angoli(R)
    an = []
    for i in range(4):
        e, f = V[i - 1] - V[i], V[(i + 1) % 4] - V[i]
        an.append(float(np.degrees(np.arccos(e @ f / np.linalg.norm(e) / np.linalg.norm(f))) - 90))
    tra = {}
    for l in LN:
        co, cv = (0, 1) if l in LN[:2] else (1, 0)
        c = (pt[l][:, co] // 10).astype(int)
        tra[IT[l]] = float(np.median([np.ptp(pt[l][c == x, cv]) for x in np.unique(c)]))
    ris[nome] = dict(
        **M,
        errore=dict(zip(("alto", "basso", "sinistra", "destra", "diagonale_1", "diagonale_2"), er.tolist())),
        angoli_meno_90=an,
        tratto_visto={
            IT[l]: [
                float(pt[l][:, 0 if l in LN[:2] else 1].min()),
                float(pt[l][:, 0 if l in LN[:2] else 1].max()),
            ]
            for l in LN
        },
        rms={IT[l]: float(R[l][2]) for l in LN},
        disaccordo_fra_foto=tra,
        rettangolo=rettangolo(pt),
    )
    r = ris[nome]
    q = r["rettangolo"]
    print(
        "%s: quattro rette libere, asse: alto %.2f +- %.2f, basso %.2f +- %.2f, sinistra %.2f +- %.2f, destra %.2f +- %.2f; diagonali %.2f +- %.2f, %.2f +- %.2f; angoli meno 90 %s"
        % (
            nome,
            M["alto"],
            er[0],
            M["basso"],
            er[1],
            M["sinistra"],
            er[2],
            M["destra"],
            er[3],
            M["diagonali"][0],
            er[4],
            M["diagonali"][1],
            er[5],
            np.round(an, 2),
        )
    )
    print(
        "   un solo rettangolo: asse %.2f x %.2f, filo esterno %.2f x %.2f, rotazione %+.3f gradi; scarto rms per lato %s; medio %s"
        % (
            q["larghezza"],
            q["altezza"],
            q["larghezza"] + LG,
            q["altezza"] + LG,
            q["rotazione_gradi"],
            {k: round(v, 2) for k, v in q["rms"].items()},
            {k: round(v, 2) for k, v in q["scarto_medio"].items()},
        )
    )
    print(
        "   disaccordo fra le foto (massimo meno minimo nello stesso punto, mediana): %s; tratto visto %s"
        % (
            {k: round(v, 2) for k, v in tra.items()},
            {k: [round(x) for x in v] for k, v in r["tratto_visto"].items()},
        )
    )
json.dump(ris, open(out, "w"), indent=1)
if len(sys.argv) > 5:
    F = np.full((4 * 200, 1700, 3), 255, np.uint8)
    for i, l in enumerate(LN):
        cv2.putText(
            F,
            IT[l] + ": scarto dalla retta, 20 px = 1 mm. Rosso prima, blu dopo",
            (8, 200 * i + 16),
            0,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        for w, c, xo in ((1, (40, 40, 210), 10), (2, (150, 90, 0), 860)):
            pt = np.vstack([v[w] for v in D[l]])
            m, q, _, _ = retta(pt, l in LN[:2])
            a, b = (pt[:, 0], pt[:, 1]) if l in LN[:2] else (pt[:, 1], pt[:, 0])
            d = b - m * a - q
            for x, y in zip(a, d):
                cv2.circle(
                    F, (int(xo + (x - 60) / 1080 * 820), int(200 * i + 105 - y * 20)), 1, c, -1, cv2.LINE_AA
                )
    cv2.imwrite(sys.argv[5], F)
