"""Oblique segments, on what remains after the horizontals and the verticals.

Usage: 43_oblique.py [prova X0 Y0 X1 Y1 | riusa] [nuovo]    (mm of the drawing; riusa = candidates already searched)
The maps are rotated in steps of 6 degrees, the candidates are searched as horizontals and refined on the
maps that are NOT rotated (total least squares: the deviation is measured across the stroke). The chords of
an arc are discarded (55 handles the arcs). Freehand areas are excluded: LIBERE. Then come the families of
parallels: a shared angle only if every member accepts it within 3 times its uncertainty (with 0.1 degrees
for the paper) and moves its ends by less than 0.2 mm.
Writes: work/oblique.json. With "nuovo" it reads the 20 px/mm sepia channel and the lines of 50_serie.py
and writes work/oblique20.json
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *
import ricalco, pickle

PASSO, (PX, PY) = progetto("drawing.freehand.mm_per_px"), progetto("drawing.freehand.offset_mm")
# read on the 2072 px preview
cv = lambda a, b, c, d: (a * PASSO - PX, b * PASSO - PY, c * PASSO - PX, d * PASSO - PY)
LIBERE = [cv(*z) for z in progetto("drawing.freehand.boxes_px")]


def libera(m):
    return any(a <= m[0] <= c and b <= m[1] <= d for a, b, c, d in LIBERE)


def arco(Ms, s):
    """do the continuations at the two ends bend to the same side?"""
    p, q = s["p"], s["q"]
    L = s["lung"]
    if L > 250:
        return s["rms"] > 1.4
    x = max(15, min(60, 0.5 * L))
    t, e, Z = striscia(Ms[s["canale"]], p, q, x, x, 14)
    tt, yy, ww, _ = centri(t, e, Z, max(6, L / 8), 6)
    if len(tt) < 5:
        return False
    a, b = (tt < 0.08 * L), (tt > 0.92 * L)
    m = (tt > 0.3 * L) & (tt < 0.7 * L)
    if not (a.any() and b.any() and m.any()):
        return False
    u, v = np.median(yy[a]) - np.median(yy[m]), np.median(yy[b]) - np.median(yy[m])
    k = (tt > 0) & (tt < L)
    sag = np.polyfit(tt[k] - L / 2, yy[k], 2, w=ww[k])[0] * L * L / 4 if k.sum() > 4 else 0
    return (u * v > 0 and min(abs(u), abs(v)) > 1.0) or abs(sag) > max(0.9, 0.006 * L)


def cerca(M1, M2, orig, gra):
    h, w = M1.shape
    T = []
    ricalco.SCALE = ((0.9, 3), (1.6, 5))
    for g in range(6, 180, 6):
        if g == 90:
            continue
        # u = c x + s y, v = -s x + c y
        t = np.radians(g)
        c, s = np.cos(t), np.sin(t)
        P = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) @ np.array([[c, -s], [s, c]])
        mi = P.min(0)
        W, H = np.ceil(P.max(0) - mi).astype(int)
        A = np.array([[c, s, -mi[0]], [-s, c, -mi[1]]])
        R = [cv2.warpAffine(M, A, (int(W), int(H)), flags=cv2.INTER_LINEAR) for M in (M1, M2)]
        n0 = len(T)
        for k in candidati_o(*R, minimo=18, lunghe=((26, 4.2),)):
            q = [np.array([k[i] + mi[0], k[i + 1] + mi[1]]) @ np.array([[c, s], [-s, c]]) for i in (0, 2)]
            m = (q[0] + q[1]) / 2
            mm = [orig[i] + m[i] / 10 for i in (0, 1)]
            if libera(mm):
                continue
            for z in affina((M1, M2), q[0], q[1]):
                if (
                    z["A"] < 2.8
                    or z["A"] * np.sqrt(z["lung"] / 15) < 11
                    or z["lung"] < 22
                    or z["larg"] > 11
                    or z["rms"] > 1.1
                ):
                    continue
                d = z["q"] - z["p"]
                an = np.degrees(np.arctan2(d[1], d[0])) % 180
                if min(an, 180 - an, abs(an - 90)) < 1.5:
                    continue
                e = np.clip(np.linspace(z["p"], z["q"], 9).round().astype(int), 0, [w - 1, h - 1])
                if (
                    z["canale"] == 1
                    and gra[e[:, 1], e[:, 0]].mean() > 0.5
                    and z["A"] * np.sqrt(z["lung"] / 15) < 17
                ):
                    continue
                T.append(z)
        print(g, len(T) - n0, end="; ", flush=True)
    return T


def famiglie(L):
    G = np.degrees
    for s in L:
        d = np.asarray(s["q"]) - np.asarray(s["p"])
        s["ang"] = float(G(np.arctan2(d[1], d[0])) % 180)
        s["sang"] = float(np.hypot(G(max(s["sb"], 0.15 / s["lung"])), 0.1))
        s["fam"] = None
    F = []
    lib = [s for s in L if s["lung"] > 100]
    while lib:
        best = None
        for s in lib:
            m = [
                z
                for z in lib
                if abs((z["ang"] - s["ang"] + 90) % 180 - 90) < 3 * z["sang"] + 0.1
                and abs((z["ang"] - s["ang"] + 90) % 180 - 90) < 0.45
            ]
            v = sum(z["lung"] for z in m)
            if len(m) >= 3 and (best is None or v > best[0]):
                best = (v, m)
        if best is None:
            break
        m = best[1]
        for _ in range(3):
            w = np.array([min(z["lung"], 800) / z["sang"] ** 2 for z in m])
            a0 = m[0]["ang"]
            a = a0 + (w * np.array([(z["ang"] - a0 + 90) % 180 - 90 for z in m])).sum() / w.sum()
            m = [
                z
                for z in m
                if abs((z["ang"] - a + 90) % 180 - 90) < min(3 * z["sang"], 0.45)
                and np.radians(abs((z["ang"] - a + 90) % 180 - 90)) * z["lung"] / 2 < 2.0
            ]
            if len(m) < 3:
                break
        if len(m) < 3:
            for z in best[1][:1]:
                lib = [k for k in lib if k is not z]
            continue
        F.append(
            dict(
                angolo=round(a % 180, 3),
                n=len(m),
                lunghezza_mm=round(sum(z["lung"] for z in m) / 10, 1),
                dispersione=round(float(np.std([(z["ang"] - a + 90) % 180 - 90 for z in m])), 3),
            )
        )
        for z in m:
            z["fam"] = len(F) - 1
        lib = [k for k in lib if k["fam"] is None]
    # the short ones join a family if they accept it
    for s in L:
        if s["fam"] is None:
            for i, f in enumerate(F):
                da = (s["ang"] - f["angolo"] + 90) % 180 - 90
                if abs(da) < min(2 * s["sang"], 1.0) and np.radians(abs(da)) * s["lung"] / 2 < 1.0:
                    s["fam"] = i
                    f["n"] += 1
                    break
        if s["fam"] is not None:
            c = (np.asarray(s["p"]) + np.asarray(s["q"])) / 2
            a = np.radians(F[s["fam"]]["angolo"])
            u = np.array([np.cos(a), np.sin(a)])
            if u @ (np.asarray(s["q"]) - np.asarray(s["p"])) < 0:
                u = -u
            s["p"], s["q"] = c - u * s["lung"] / 2, c + u * s["lung"] / 2
            s["ang"] = F[s["fam"]]["angolo"]
    return F


if __name__ == "__main__":
    from importlib import import_module

    t0 = time.time()
    prova = "prova" in sys.argv
    pre = "work/prova_" if prova else "work/"
    nv = "nuovo" in sys.argv
    M1, M2 = np.load("work/m1n.npy" if nv else "work/m1.npy", mmap_mode="r"), np.load(
        "work/m2.npy", mmap_mode="r"
    )
    o = json.load(open("vector/assi.json"))["raster"]["origine_mm"]
    col = cv2.imread("work/disegno_colore.png")
    hv, inc = [
        json.load(open(pre + f))
        for f in (("hv_serie.json", "inclinate20.json") if nv else ("hv.json", "inclinate.json"))
    ]
    tutti = []
    for n, z in (
        dict(prova=[float(v) for v in sys.argv[2:6]])
        if prova
        else {k: ZONE[k] for k in ("edificio", "chiave")}
    ).items():
        a = [int((v - o[i % 2]) * 10) for i, v in enumerate(z)]
        m1, m2 = np.array(M1[a[1] : a[3], a[0] : a[2]]), np.array(M2[a[1] : a[3], a[0] : a[2]])
        of = np.array([a[0], a[1]], float)
        base = np.zeros(m1.shape, np.uint8)
        for s in hv:
            cv2.line(base, *[tuple(int(round(v)) for v in np.array(s[k]) - of) for k in "pq"], 1, 5)
        cc = pre + "obl_candidati%s_%s.pkl" % ("20" if nv else "", n)
        if "riusa" in sys.argv and os.path.exists(cc):
            T = pickle.load(open(cc, "rb"))
        else:
            T = cerca(m1, m2, [o[i] + a[i] / 10 for i in (0, 1)], grana(col[a[1] : a[3], a[0] : a[2]]))
            pickle.dump(T, open(cc, "wb"))
        print("\n", n, len(T), "%.0f s" % (time.time() - t0), flush=True)
        for s in inc:
            if (
                s.get("zona") == n
                and not libera([o[i] + (s["p"][i] + s["q"][i]) / 20 for i in (0, 1)])
                and s["A"] * np.sqrt(s["lung"] / 15) > 11
            ):
                s = dict(s)
                s["p"], s["q"] = np.array(s["p"]) - of, np.array(s["q"]) - of
                T.append(s)
        T, _ = senza_doppi(T, m1.shape, tieni=20, base=base.copy())
        # a long line found in several pieces: joins the collinear ones if the bridge holds
        T = [z for z in T if z["lung"] >= 22]
        T.sort(key=lambda s: -s["lung"])
        vivi = np.ones(len(T), bool)
        for i in range(len(T)):
            while vivi[i]:
                A = T[i]
                u = (A["q"] - A["p"]) / A["lung"]
                nn = np.array([-u[1], u[0]])
                P = np.array([z["p"] for z in T]) - A["p"]
                Q = np.array([z["q"] for z in T]) - A["p"]
                lu = np.array([z["lung"] for z in T])
                m = (
                    vivi
                    & (np.abs(P @ nn) < 2 + 0.012 * lu + 1)
                    & (np.abs(Q @ nn) < 2 + 0.012 * lu + 1)
                    & (np.abs((Q - P) @ nn) < 0.035 * lu + 1)
                )
                m[i] = False
                nu = None
                a0, a1 = np.minimum(P @ u, Q @ u), np.maximum(P @ u, Q @ u)
                m &= (a0 < A["lung"] + 120) & (a1 > -120)
                for j in np.where(m)[0]:
                    b0, b1 = sorted((T[j]["p"], T[j]["q"]), key=lambda x: u @ x)
                    if -6 < a0[j] - A["lung"] and ponte((m1, m2), A, dict(p=b0)):
                        nu = (A["p"], b1)
                    elif a1[j] < 6 and ponte((m1, m2), dict(q=b1), A):
                        nu = (b0, A["q"])
                    if nu:
                        break
                if nu is None:
                    break
                A = dict(A)
                A.update(p=nu[0], q=nu[1])
                T[i] = misura((m1, m2), A)
                vivi[j] = False
        T = [z for z, k in zip(T, vivi) if k]
        k0 = len(T)
        T = [s for s in T if not arco((m1, m2), s)]
        print(" senza archi", len(T), "su", k0)
        # chains of chords: two short obliques that follow each other at slightly different angles are pieces
        # of the same curve
        an = [np.degrees(np.arctan2(*(s["q"] - s["p"])[::-1])) % 180 for s in T]
        via = set()
        for i in range(len(T)):
            for j in range(i + 1, len(T)):
                if max(T[i]["lung"], T[j]["lung"]) > 260:
                    continue
                da = abs((an[i] - an[j] + 90) % 180 - 90)
                if 1.5 < da < 14 and min(np.hypot(*(T[i][a] - T[j][b])) for a in "pq" for b in "pq") < 12:
                    if min(np.hypot(*(T[i][a] - T[j][b])) for a in "pq" for b in "pq") + 0.8 * max(
                        T[i]["lung"], T[j]["lung"]
                    ) < max(np.hypot(*(T[i][a] - T[j][b])) for a in "pq" for b in "pq"):
                        via |= {i, j}
        T = [s for i, s in enumerate(T) if i not in via]
        print(" catene d'arco tolte", len(via))
        for s in T:
            s["p"], s["q"], s["zona"], s["verso"] = s["p"] + of, s["q"] + of, n, "i"
            tutti.append(s)
    F = famiglie(tutti)
    json.dump(F, open(pre + "famiglie.json", "w"), indent=1)
    for f in F:
        print(f)
    import_module("42_hv").scrivi(pre + ("oblique20.json" if nv else "oblique.json"), tutti)
    print(len(tutti), "oblique, %.0f s" % (time.time() - t0))
