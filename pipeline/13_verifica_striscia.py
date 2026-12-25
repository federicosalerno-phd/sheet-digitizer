"""Check by areas: windows of each close-up searched (NCC) in the wide photos; the shift found is the registration error at that point.

The areas are in checks.windows of project.json: x and y of the crop, rows [y0, y1] of the windows, width, search +-mm, photos and references
("photos" missing = all the photos that cover the area and are not among the references).
Usage: 13_verifica_striscia.py PHOTOS WORK [AREA_NAME]      -> WORK/verifica_zone.json
       13_verifica_striscia.py PHOTOS WORK aggancia         the windows found in the areas with "hook" become points of inlier.npz (after 05 ripassa and 11, before 05e):
                                                            needed where SIFT does not tie the close-ups to the wide photos and to the corners of the border
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json, importlib.util

sp = importlib.util.spec_from_file_location(
    "mo", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_mosaico.py")
)
mo = importlib.util.module_from_spec(sp)
sp.loader.exec_module(mo)
R = json.load(open(os.path.join(sys.argv[2], "registration.json")))
fl = foto(sys.argv[1])
pp = 8
esiti = {}
AGG = len(sys.argv) > 3 and sys.argv[3] == "aggancia"
NN = {}
NN_L = {}
ordine = list(fl)
PX = lambda n, p: redist(app(np.linalg.inv(np.array(R["foto"][n]["H"])), p), R["foto"][n]["k"])
for z in progetto("checks.windows"):
    if (not z.get("hook")) if AGG else (len(sys.argv) > 3 and sys.argv[3] != z["name"]):
        continue
    A, Y, L_, m_ = z["x_mm"], z["y_mm"], z["window_mm"], z["search_mm"]
    m = round(m_ * pp)
    lw = round(L_ * pp)

    def f(n):
        if R["foto"][n]["H"] is None:
            return None
        g = np.array(R["foto"][n]["impronta_mm"])
        x0, x1 = max(A[0], g[:, 0].min()), min(A[1], g[:, 0].max())
        x0 = A[0] + int((x0 - A[0]) * pp) / pp
        if x1 - x0 < L_ or g[:, 1].max() < Y[0] or g[:, 1].min() > Y[1]:
            return None
        r, w = mo.ritaglio(R, fl, n, (x0, Y[0], x1, Y[1]), pp)
        g = r[..., 1].astype(np.float32)
        g -= cv2.GaussianBlur(g, (0, 0), 14)
        return cv2.GaussianBlur(g, (0, 0), 1), w > 0, x0

    L = {n: f(n) for n in z["references"]}
    L = {n: v for n, v in L.items() if v}
    tutti = []
    print("== %s, riferimenti %s" % (z["name"], " ".join(L)))
    E = esiti[z["name"]] = {}
    for n in z.get("photos") or [n for n in fl if n not in L or z.get("all_pairs")]:
        F = f(n)
        if F is None:
            continue
        g, w, x0 = F
        o = []
        per = {}
        for q, (G, V, X0) in L.items():
            if q == n or (z.get("all_pairs") and q in L and n in L and ordine.index(q) < ordine.index(n)):
                continue
            for r0, r1 in z["rows_mm"]:
                y0, y1 = round((r0 - Y[0]) * pp), round((r1 - Y[0]) * pp)
                for i in range(max(0, round((z.get("x_start_mm", x0) - x0) * pp)), g.shape[1] - lw, lw):
                    T = g[y0:y1, i : i + lw]
                    c = round((x0 - X0) * pp) + i
                    if (
                        c - m < 0
                        or c + lw + m > G.shape[1]
                        or w[y0:y1, i : i + lw].mean() < 0.98
                        or V[y0 - m : y1 + m, c - m : c + lw + m].mean() < 0.98
                    ):
                        continue
                    r = cv2.matchTemplate(G[y0 - m : y1 + m, c - m : c + lw + m], T, cv2.TM_CCOEFF_NORMED)
                    _, v, _, (a, b) = cv2.minMaxLoc(r)
                    if v > 0.5:
                        o.append(((a - m) / pp, (b - m) / pp))
                        per.setdefault(q, []).append(o[-1])
                        NN_L[n, q] = L_
                        NN.setdefault((n, q), []).append((x0 + i / pp, r0, r1, *o[-1]))
        o = np.array(o)
        d = np.linalg.norm(o, axis=1) if len(o) else np.array([])
        tutti += d.tolist()
        E[n] = dict(
            finestre=len(o),
            mediana=float(np.median(d)) if len(o) else None,
            max=float(d.max()) if len(o) else None,
            dx_dy=np.median(o, axis=0).tolist() if len(o) else None,
        )
        print(
            n,
            len(o),
            "finestre",
            (
                ""
                if not len(o)
                else "scarto mediano dx %+.2f dy %+.2f  modulo mediano %.2f max %.2f mm   %s"
                % (
                    *np.median(o, axis=0),
                    np.median(d),
                    d.max(),
                    "  ".join("%s %+.2f %+.2f" % (q, *np.median(v, axis=0)) for q, v in per.items()),
                )
            ),
            flush=True,
        )
    if tutti:
        print(
            "%s, tutte: %d finestre, mediana %.2f p95 %.2f mm"
            % (z["name"], len(tutti), np.median(tutti), np.percentile(tutti, 95))
        )
        E["tutte"] = dict(
            finestre=len(tutti), mediana=float(np.median(tutti)), p95=float(np.percentile(tutti, 95))
        )
if AGG:
    fi, fw = (os.path.join(sys.argv[2], v) for v in ("inlier.npz", "inlier_finestre.npz"))
    Z = dict(np.load(fi))
    out = {}
    if os.path.exists(fw):  # run again: removes the points added the time before, if they are still there
        for q, v in np.load(fw).items():
            if q in Z and len(Z[q]) >= len(v) and np.array_equal(Z[q][-len(v) :], v):
                Z[q] = Z[q][: -len(v)]
        Z = {q: v for q, v in Z.items() if len(v)}
    for (n, q), v in NN.items():
        v = np.array(v)
        d = v[:, 3:]
        ok = np.linalg.norm(d - np.median(d, axis=0), axis=1) < 1.2
        if len(v) > 5:
            pf = [np.polyfit(v[ok, 0], d[ok, a], 1) for a in (0, 1)]
            ok = np.linalg.norm(d - np.stack([np.polyval(p, v[:, 0]) for p in pf], 1), axis=1) < 0.8
        if not ok.any():
            continue
        P = (
            np.array(
                [
                    [x + L_ * a, y0 + (y1 - y0) * b]
                    for x, y0, y1, *_ in v[ok]
                    for a in (0.2, 0.8)
                    for b in (0.2, 0.8)
                ]
            )
            if (L_ := NN_L.get((n, q), 25))
            else None
        )
        T = np.repeat(d[ok], 4, axis=0)
        e = np.c_[PX(n, P), PX(q, P + T)]
        a, b = sorted((n, q), key=ordine.index)
        e = e if a == n else e[:, [2, 3, 0, 1]]
        out[a + "_" + b] = np.r_[out[a + "_" + b], e] if a + "_" + b in out else e
    for q, v in out.items():
        Z[q] = np.r_[Z[q], v] if q in Z else v
    np.savez(fi, **Z)
    np.savez(fw, **out)
    print("agganci per finestre: %d coppie, %d punti" % (len(out), sum(map(len, out.values()))))
    sys.exit()
json.dump(esiti, open(os.path.join(sys.argv[2], "verifica_zone.json"), "w"), indent=1)
