"""Axes of the drawing: affine transformation from the mosaic (mm) to the axes in which the long
horizontals of the building are horizontal on average and the verticals vertical.

Usage: 40_assi.py stima | applica    (from the project root)
Writes: vector/assi.json (stima), work/disegno_*.png (applica)
Signs: x to the right, y down. Slope of a horizontal a = dy/dx, positive when it goes down to the right
(clockwise rotation). Slope of a vertical b = dx/dy, positive when the foot is further right than the head
(counter-clockwise rotation). Correction, about the centre of the building: Y' = Y - a (X - Xc),
X' = X - b (Y - Yc), then a shift that puts the origin at the top left corner of the OUTER edge of the
thick line. Mean rotation = (a - b) / 2, non-orthogonality = a + b (x-y angle different from 90).
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *

# canvas, building (mm of the mosaic)
O = progetto("sheet.mosaic_area_mm")[:2]
ED = progetto("drawing.building_in_mosaic_mm")
G = 57.29577951
if sys.argv[1] == "stima":
    t0 = time.time()
    col = cv2.imread("out/mosaico_colore_10ppmm.png")
    M1, M2 = a_piastrelle(col, mappe)
    np.save("work/m1_mosaico.npy", M1)
    np.save("work/m2_mosaico.npy", M2)
    print("mappe %.0f s" % (time.time() - t0), flush=True)
    ris = {}
    x0, y0, x1, y1 = [int((v - O[i % 2]) * 10) for i, v in enumerate(ED)]
    for v in "ov":
        A = [M[y0:y1, x0:x1] if v == "o" else M[y0:y1, x0:x1].T.copy() for M in (M1, M2)]
        c = [k for k in candidati_o(*A) if k[2] - k[0] > (200 if v == "o" else 150)]
        L = []
        for k in c:
            for s in affina(A, k[:2], k[2:4]):
                pe = (s["q"][1] - s["p"][1]) / (s["q"][0] - s["p"][0])
                c0 = (s["p"] + s["q"]) / 2
                if (
                    s["lung"] > (260 if v == "o" else 220)
                    and abs(pe) < progetto("axes.max_slope")
                    and s["A"] > 2.2
                    and s["usati"] > 0.8
                    and s["rms"] < 1.6
                ):
                    m = np.array([c0[0] + x0, c0[1] + y0]) if v == "o" else np.array([c0[1] + x0, c0[0] + y0])
                    L.append(
                        dict(
                            pend=pe,
                            sb=s["sb"],
                            rms=s["rms"] / 10,
                            lung=s["lung"] / 10,
                            A=s["A"],
                            centro=[round(O[i] + (m[i] + 0.5) / 10, 2) for i in (0, 1)],
                        )
                    )
        L.sort(key=lambda s: -s["lung"])
        T = []
        for s in L:  # duplicates out
            i = 0 if v == "o" else 1
            if not any(
                abs(s["centro"][1 - i] - z["centro"][1 - i]) < 0.15
                and abs(s["centro"][i] - z["centro"][i]) < (s["lung"] + z["lung"]) / 2
                for z in T
            ):
                T.append(s)
        ris[v] = T
        print(v, len(c), "candidati,", len(T), "linee, %.0f s" % (time.time() - t0), flush=True)
    json.dump(ris, open("work/assi_linee.json", "w"), indent=1)
    for v in "ov":
        for s in ris[v][:40]:
            print(
                v,
                "%6.1f mm  %+.3f gradi +-%.3f rms %.3f A %.1f"
                % (s["lung"], s["pend"] * G, s["sb"] * G, s["rms"], s["A"]),
                s["centro"],
            )
else:
    ris = json.load(open("work/assi_linee.json"))
    usate = {}
    stima = {}
    for v in "ov":  # joins the pieces of the same line, then robust weighted mean of the slopes
        i = 0 if v == "o" else 1
        L = sorted(ris[v], key=lambda s: s["centro"][i])
        C = []
        for s in L:
            a = (s["centro"][i] - s["lung"] / 2, s["centro"][i] + s["lung"] / 2)
            for c in C:
                g = a[0] - c["b"][1]
                y = c["y1"] + c["pe"] * (g + s["lung"] / 2)
                if -5 < g < 60 and abs(y - s["centro"][1 - i]) < 0.3:
                    P = c["punti"] + [
                        (a[k], s["centro"][1 - i] + s["pend"] * (a[k] - s["centro"][i])) for k in (0, 1)
                    ]
                    x, z = np.array(P).T
                    pe, q0 = np.polyfit(x, z, 1)
                    if np.abs(z - pe * x - q0).max() < 0.3:
                        c.update(
                            punti=P,
                            b=(c["b"][0], a[1]),
                            pe=pe,
                            y1=pe * a[1] + q0,
                            n=c["n"] + 1,
                            l=c["l"] + s["lung"],
                        )
                        break
            else:
                C.append(
                    dict(
                        punti=[
                            (a[k], s["centro"][1 - i] + s["pend"] * (a[k] - s["centro"][i])) for k in (0, 1)
                        ],
                        b=a,
                        pe=s["pend"],
                        y1=s["centro"][1 - i] + s["pend"] * s["lung"] / 2,
                        n=1,
                        l=s["lung"],
                    )
                )
        p = np.array([c["pe"] for c in C])
        lu = np.array([c["b"][1] - c["b"][0] for c in C])
        w0 = np.minimum(lu, 200)
        w = w0.copy()
        for _ in range(20):
            m = (w * p).sum() / w.sum()
            sc = max(1.48 * np.median(abs(p - m)), 0.03 / G)
            w = w0 * np.clip(1 - ((p - m) / (4.7 * sc)) ** 2, 0, None) ** 2
        er = np.sqrt((w**2 * (p - m) ** 2).sum()) / w.sum()
        stima[v] = (m, er)
        usate[v] = [
            dict(
                filo=round(float(np.mean([z for _, z in c["punti"]])), 2),
                da=round(c["b"][0], 1),
                a=round(c["b"][1], 1),
                pezzi=c["n"],
                gradi=round(c["pe"] * G, 3),
                scarto_gradi=round((c["pe"] - m) * G, 3),
                scarto_mm_estremi=round((c["pe"] - m) * (c["b"][1] - c["b"][0]) / 2, 3),
                peso=round(float(x), 1),
            )
            for c, x in zip(C, w)
        ]
    (a, ea), (b, eb) = stima["o"], stima["v"]
    xc, yc = (ED[0] + ED[2]) / 2, (ED[1] + ED[3]) / 2
    # mosaic mm -> axes, still without the origin
    A = np.array([[1, -b, b * yc], [-a, 1, a * xc], [0, 0, 1.0]])
    # border: outer edge of the thick line and centre of the thin one, read on the mosaic along the four sides
    ink = 255 - cv2.imread("out/mosaico_inchiostro_10ppmm.png", 0).astype(np.float32)
    Ai = np.linalg.inv(A)
    q = {}
    lati = dict(
        sin=("x", progetto("border.start_in_mosaic_mm.left"), 1),
        des=("x", progetto("border.start_in_mosaic_mm.right"), -1),
        alto=("y", progetto("border.start_in_mosaic_mm.top"), 1),
        basso=("y", progetto("border.start_in_mosaic_mm.bottom"), -1),
    )
    for nome, (asse, c0, ver) in lati.items():
        ff = np.arange(
            *progetto(
                "border.span_in_mosaic_mm." + dict(sin="left", des="right", alto="top", basso="bottom")[nome]
            ),
            4.0,
        )
        o = np.arange(-6, 12, 0.05) * ver
        R = []
        for f in ff:
            fs = f + np.arange(-1.5, 1.5, 0.15)
            F, O2 = np.meshgrid(fs, c0 + o)
            X, Y = (O2, F) if asse == "x" else (F, O2)
            Xm = Ai[0, 0] * X + Ai[0, 1] * Y + Ai[0, 2]
            Ym = Ai[1, 0] * X + Ai[1, 1] * Y + Ai[1, 2]
            p = cv2.remap(
                ink,
                ((Xm - O[0]) * 10 - 0.5).astype(np.float32),
                ((Ym - O[1]) * 10 - 0.5).astype(np.float32),
                cv2.INTER_LINEAR,
            ).mean(1)
            k = np.where(p > progetto("border.ink_threshold"))[0]  # thick line: first stroke wider than 1 mm
            d = np.split(k, np.where(np.diff(k) > 1)[0] + 1)
            d = [z for z in d if len(z) > 18]
            if not d:
                continue
            z = d[0]
            h = np.median(p[z]) / 2
            i0, i1 = z[0], z[-1]
            while i0 > 0 and p[i0] > h:
                i0 -= 1
            while i1 < len(p) - 1 and p[i1] > h:
                i1 += 1
            s = np.arange(i1 + 30, min(i1 + 130, len(p)))
            r = cv2.GaussianBlur(p[None], (0, 0), 2)[0]
            j = s[np.argmax(r[s])] if len(s) else 0
            R.append(
                (
                    f,
                    c0 + o[i0],
                    c0 + o[i1],
                    c0 + o[j] if len(s) and r[j] - np.median(r[s]) > 5 else np.nan,
                    r[j] - np.median(r[s]) if len(s) else 0,
                )
            )
        R = np.array(R)
        g = lambda v: float(np.nanmedian(v))
        m = np.abs(R[:, 1] - g(R[:, 1])) < 2.5
        pe = np.polyfit(R[m, 0], R[m, 1], 1)
        y = R[m, 1] - np.polyval(pe, R[m, 0])
        q[nome] = dict(
            esterno=float(np.mean(R[m, 1])),
            interno=g(R[m, 2]),
            sottile=g(R[m, 3]),
            letture_sottile=int(np.isfinite(R[m, 3]).sum()),
            letture=int(m.sum()),
            pendenza_residua_gradi=round(float(pe[0]) * G, 3),
            arco_rms=round(float(y.std()), 3),
            scarto_max_dal_rettangolo=round(float(np.abs(R[m, 1] - R[m, 1].mean()).max()), 2),
        )
        print(nome, q[nome])
    org = np.array([q["sin"]["esterno"], q["alto"]["esterno"]]) + progetto("axes.origin_shift_mm")
    M = np.array([[1, 0, -org[0]], [0, 1, -org[1]], [0, 0, 1.0]]) @ A
    # the raster has the size of the page
    mar = tuple(float(v) for v in ORIGINE)
    dim = tuple(int(v * 10) for v in progetto("drawing.size_mm"))
    info = dict(
        matrice_mosaico_mm_a_disegno_mm=M.tolist(),
        pendenza_orizzontali_gradi=[a * G, ea * G],
        pendenza_verticali_gradi=[b * G, eb * G],
        rotazione_media_gradi=(a - b) / 2 * G,
        non_ortogonalita_gradi=(a + b) * G,
        segni="Y' = Y - a (X-Xc), X' = X - b (Y-Yc); a positiva se l'orizzontale scende a destra, b positiva se il piede della verticale sta piu' a destra; rotazione = (a-b)/2 oraria",
        centro_edificio_mosaico_mm=[xc, yc],
        raster=dict(
            origine_mm=mar,
            px_per_mm=10,
            dimensioni_px=dim,
            formula="x = ox + (colonna + 0,5) / 10, y = oy + (riga + 0,5) / 10",
        ),
        linee=usate,
        squadratura_letta=q,
        origine_assi=org.tolist(),
    )
    os.makedirs("vector/model", exist_ok=True)
    json.dump(info, open("vector/assi.json", "w"), indent=1)
    print(
        "orizzontali %.4f +- %.4f, verticali %.4f +- %.4f gradi, rotazione %.4f, non ortog. %.4f"
        % (a * G, ea * G, b * G, eb * G, info["rotazione_media_gradi"], info["non_ortogonalita_gradi"]),
        len(usate["o"]),
        len(usate["v"]),
    )
    for v in "ov":
        s = np.array([[c["scarto_gradi"], c["scarto_mm_estremi"]] for c in usate[v]])
        print(
            v,
            "scarto residuo |gradi| mediana %.3f max %.3f; |mm| agli estremi mediana %.3f max %.3f"
            % (np.median(abs(s[:, 0])), abs(s[:, 0]).max(), np.median(abs(s[:, 1])), abs(s[:, 1]).max()),
        )
    if sys.argv[1] == "applica":
        # destination px -> mosaic px
        Mi = np.linalg.inv(M)
        T = np.array([[Mi[0, 0], Mi[0, 1], 0], [Mi[1, 0], Mi[1, 1], 0]])
        for k in (0, 1):
            T[k, 2] = (Mi[k, 0] * (mar[0] + 0.05) + Mi[k, 1] * (mar[1] + 0.05) + Mi[k, 2] - O[k]) * 10 - 0.5
        for n, s, bo in (("colore", 1, tuple(CARTA.tolist())), ("inchiostro", 0, 255)):
            cv2.imwrite(
                "work/disegno_%s.png" % n,
                cv2.warpAffine(
                    cv2.imread("out/mosaico_%s_10ppmm.png" % n, s),
                    T,
                    dim,
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                    borderValue=bo,
                ),
            )
        print("raster", dim, "origine", mar)
