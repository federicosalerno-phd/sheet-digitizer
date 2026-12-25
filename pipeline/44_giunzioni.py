"""Junctions, shared lines, widths, colours.

Usage: 44_giunzioni.py [prova X0 Y0 X1 Y1]
Reads: work/hv.json, work/oblique.json (raster px). Writes: linee_hv.json, linee_oblique.json,
squadratura.json, penne.json in vector/model (mm of the drawing)
If work/hv_serie.json exists the lines come from 49 and 50, and those marked "fisso" (series, cornices)
keep their coordinate and skip the filters.
Order: 1 cleaning, 2 shared line (same coordinate), 3 joining of the collinear pieces, line by line
(function collinea: a gap remains only if it is intended), 4 extension to the crossing if there is a real
stroke underneath (8 mm at most) or less than 0.3 mm is missing, 5 widths in classes, 6 colour,
7 deviation from the observed stroke.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *
from importlib import import_module

# the two rows of tiles have ruled lines: they stay here
_L = import_module("43_oblique").LIBERE
_L = _L[: progetto("drawing.freehand.ruled_boxes")[0]] + _L[progetto("drawing.freehand.ruled_boxes")[1] :]
LIB = lambda m: any(a <= m[0] <= c and b <= m[1] <= d for a, b, c, d in _L)
SOTTILE = progetto("border.thin_line_mm")
# how much an end may fall short of the crossing or pass it (the reading of the ends passes it by up to half a
# line)
GI, SPORGE, VUOTO, LUNGO = 0.5, 0.7, 0.4, 8.0
inf = json.load(open("vector/assi.json"))
O = np.array(inf["raster"]["origine_mm"])
NV = os.path.exists("work/hv_serie.json")
VETI = json.load(open("work/veti.json")) if os.path.exists("work/veti.json") else dict(verticali=[], fasce=[])
mm = lambda p: O + (np.asarray(p, float) + 0.5) / 10
px = lambda m: (np.asarray(m, float) - O) * 10 - 0.5


def carica(prova):
    pre = "work/"
    hv, ob = json.load(open(pre + ("hv_serie.json" if NV else "hv.json"))), json.load(
        open(
            (pre + "prova_" if prova else pre)
            + ("oblique20.json" if NV and os.path.exists("work/oblique20.json") else "oblique.json")
        )
    )
    if NV:  # obliques of the first pass that the second search did not find again

        def gia(z):
            p, q = np.array(z["p"]), np.array(z["q"])
            u = (q - p) / np.hypot(*(q - p))
            n = np.array([-u[1], u[0]])
            m = (p + q) / 2
            return any(
                abs((np.array(w["p"]) - m) @ n) < 6
                and abs((np.array(w["q"]) - m) @ n) < 6
                and min((np.array(w["p"]) - m) @ u, (np.array(w["q"]) - m) @ u)
                < 0
                < max((np.array(w["p"]) - m) @ u, (np.array(w["q"]) - m) @ u)
                for w in ob
            )

        vec = [z for z in json.load(open("work/oblique.json")) if not gia(z)]
        ob = ob + vec
        print("oblique rientrate dalla 3A", len(vec))
    out = []
    for s in hv + ob:
        p, q = mm(s["p"]), mm(s["q"])
        c = (p + q) / 2
        L = s["lung"] / 10
        v = s["verso"]
        z = zona_di(*c)
        if v == "o" and p[0] > q[0] or v == "v" and p[1] > q[1]:
            p, q = q, p
        if s.get("fisso"):
            out.append(
                dict(
                    v=v,
                    p=p,
                    q=q,
                    c=float(c[1] if v == "o" else c[0]) if v != "i" else None,
                    zona=z,
                    A=s["A"],
                    larg=s["larg"] / 10,
                    canale=0,
                    fam=None,
                    ang=None,
                    L=float(L),
                    fisso=1,
                    serie=s.get("serie"),
                    ricostruito=s.get("ricostruito", 0),
                    vuoti=[],
                )
            )
            continue
        if s.get("zona") == "edificio" and zona_di(*c) == "chiave" or z is None:
            continue
        if s.get("zona") == "edificio" and any(
            a <= c[0] <= g and b <= c[1] <= h for a, b, g, h in progetto("drawing.skip_lines_mm")
        ):
            continue
        d = abs((q - p)[1 if v == "o" else 0])
        # inclination not credible either as straight or as oblique
        if v != "i" and d > 0.3 and L < 60 and (d / L > 0.035 or s["rms"] > 1.0):
            continue
        if z == "tabella" and L < (14 if v == "o" else 9):
            continue  # typewritten letters and asterisks
        if z == "scala" and v == "v" and L > 4:
            continue
        if z == "chiave" and v == "i" and L < 5:
            continue
        if s["A"] * np.sqrt(L / 1.5) < 8 and L < 5:
            continue
        if v != "i" and LIB(c) and L < 10:
            continue  # friezes, seats, roof tiles: freehand, not read here
        out.append(
            dict(
                v=v,
                p=p,
                q=q,
                c=(c[1] if v == "o" else c[0]) if v != "i" else None,
                zona=z,
                A=s["A"],
                larg=s["larg"] / 10,
                canale=s["canale"],
                fam=s.get("fam"),
                ang=s.get("ang"),
                L=L,
            )
        )
    out = [
        s
        for s in out
        if s.get("fisso")
        or s["v"] != "v"
        or not any(
            x0 < s["c"] < x1 and y0 - 1 < min(s["p"][1], s["q"][1]) and max(s["p"][1], s["q"][1]) < y1 + 1
            for x0, x1, y0, y1 in VETI["verticali"]
        )
    ]
    # in the key section, which is pasted on, the near verticals and near horizontals (within 1.2 degrees) are
    # vertical and horizontal
    for s in out:
        if s["v"] == "i" and s["zona"] == "chiave" and not s.get("fisso"):
            d = np.abs(s["q"] - s["p"])
            if min(d) < 0.021 * max(d):
                i = int(np.argmax(d))
                s["v"] = "ov"[i]
                s["c"] = float((s["p"][1 - i] + s["q"][1 - i]) / 2)
                s["ang"] = s["fam"] = None
                s["p"], s["q"] = (s["p"], s["q"]) if s["p"][i] < s["q"][i] else (s["q"], s["p"])
    # the same oblique also read by the general search: the one of the series is kept
    fi = [s for s in out if s["v"] == "i" and s.get("fisso")]

    def copia(s):
        for z in fi:
            u = (z["q"] - z["p"]) / z["L"]
            n = np.array([-u[1], u[0]])
            a, b = s["p"] - z["p"], s["q"] - z["p"]
            if (
                max(abs(a @ n), abs(b @ n)) < 0.8
                and min(a @ u, b @ u) > -3
                and max(a @ u, b @ u) < z["L"] + 3
            ):
                return True
        return False

    out = [s for s in out if s.get("fisso") or not copia(s)]
    # short strokes that are the staircase of an oblique
    ob = [s for s in out if s["v"] == "i" and s["L"] > 6]
    tieni = []
    for s in out:
        if s["v"] != "i" and s["L"] < 5 and not s.get("fisso"):
            k = False
            for z in ob:
                u = (z["q"] - z["p"]) / z["L"]
                n = np.array([-u[1], u[0]])
                a, b = s["p"] - z["p"], s["q"] - z["p"]
                if (
                    max(abs(a @ n), abs(b @ n)) < 0.8
                    and min(a @ u, b @ u) > -0.5
                    and max(a @ u, b @ u) < z["L"] + 0.5
                    and (abs((a + b) @ n) / 2 < 0.3)
                ):
                    k = True
                    break
            if k:
                continue
        tieni.append(s)
    return tieni


def vietata(v, c, a, b):
    return v == "v" and any(x0 < c < x1 and y0 - 1 < a and b < y1 + 1 for x0, x1, y0, y1 in VETI["verticali"])


def deboli(T):
    """short weak strokes (roof battens in the grain, window mullions): kept only if they go from one found
    line to another, within 0.4 mm at both ends
    """
    if not os.path.exists(("work/hv_deboli20.json" if NV else "work/hv_deboli.json")):
        return []
    out = []
    B = np.array([np.r_[np.minimum(s["p"], s["q"]), np.maximum(s["p"], s["q"])] for s in T])
    V = np.array([s["v"] for s in T])
    for s in json.load(open(("work/hv_deboli20.json" if NV else "work/hv_deboli.json"))):
        p, q = mm(s["p"]), mm(s["q"])
        v = s["verso"]
        c = (p + q) / 2
        z = zona_di(*c)
        if v == "o" and p[0] > q[0] or v == "v" and p[1] > q[1]:
            p, q = q, p
        if z not in ("edificio", "chiave") or s.get("zona") != z or LIB(c):
            continue
        i = 0 if v == "o" else 1
        L = q[i] - p[i]
        if abs((q - p)[1 - i]) > max(0.25, 0.03 * L) or vietata(v, c[0], p[1], q[1]):
            continue
        ok = []
        for e in (p[i], q[i]):  # a perpendicular (or oblique) that passes over the end
            m = (
                (V != v)
                & (B[:, 1 - i] < c[1 - i] + 0.3)
                & (B[:, 3 - i] > c[1 - i] - 0.3)
                & (B[:, i] < e + 0.4)
                & (B[:, 2 + i] > e - 0.4)
            )
            for k in np.where(m)[0]:
                if V[k] == "i":
                    z2 = T[k]
                    d = z2["q"] - z2["p"]
                    if (
                        abs(d[1 - i]) < 1e-6
                        or abs(z2["p"][i] + d[i] * (c[1 - i] - z2["p"][1 - i]) / d[1 - i] - e) > 0.4
                    ):
                        continue
                ok.append(e)
                break
        if len(ok) == 2:
            out.append(
                dict(
                    v=v,
                    p=p,
                    q=q,
                    c=c[1 - i],
                    zona=z,
                    A=s["A"],
                    larg=s["larg"] / 10,
                    canale=s["canale"],
                    fam=None,
                    ang=None,
                    L=float(L),
                    debole=1,
                )
            )
    return out


def intervallo(s):
    i = 0 if s["v"] == "o" else 1
    return s["p"][i], s["q"][i]


def distanze(T):
    """distance between each line and the parallel neighbour that runs next to it for at least half of the
    shorter one
    """
    D = []
    for v in "ov":
        L = sorted([s for s in T if s["v"] == v and s["L"] > 4], key=lambda s: s["c"])
        for i, s in enumerate(L):
            a = intervallo(s)
            for z in L[i + 1 :]:
                if z["c"] - s["c"] > 3:
                    break
                b = intervallo(z)
                if min(a[1], b[1]) - max(a[0], b[0]) > 0.5 * min(s["L"], z["L"]):
                    D.append(z["c"] - s["c"])
                    break
    return np.array(D)


def fili(T, soglia):
    n = 0
    for v in "ov":
        for zo in ZONE:
            L = sorted(
                [s for s in T if s["v"] == v and s["zona"] == zo], key=lambda s: (-s.get("fisso", 0), -s["L"])
            )
            F = []
            for s in L:
                a = intervallo(s)
                best = None
                for f in F:
                    d = abs(f["c"] - s["c"])
                    if s.get("fisso") and d > 0.006 or not s.get("fisso") and modulo(f["m"][0]):
                        continue
                    if (
                        d < (0.6 if zo == "scala" else soglia)
                        and all(min(a[1], b[1]) - max(a[0], b[0]) < 0.3 for b in f["iv"])
                        and (best is None or d < best[0])
                    ):
                        best = (d, f)
                if best:
                    f = best[1]
                    f["m"].append(s)
                    f["iv"].append(a)
                    f["c"] = (
                        f["c"]
                        if f["m"][0].get("fisso")
                        else np.average([z["c"] for z in f["m"]], weights=[z["L"] for z in f["m"]])
                    )
                else:
                    F.append(dict(c=s["c"], m=[s], iv=[a]))
            for f in F:
                f["m"] = [s for s in f["m"]]
                c = round(float(f["c"]), 2)
                n += 1
                for s in f["m"]:
                    s["mosso"] = c - s["c"]
                    s["c0"] = s["c"]
                    s["c"] = c
                    s["filo"] = n
                    i = 1 if v == "o" else 0
                    s["p"] = s["p"].copy()
                    s["q"] = s["q"].copy()
                    s["p"][i] = s["q"][i] = c
    return n


LISTA = []
CONTI = dict(rette_a_pezzi=0, vuoti=0, uniti=0, uniti_perche={}, lasciati=0, lasciati_perche={})


def modulo(s):
    """elements of a series: their ends are set by the module, they do not join those of the next row"""
    return any(
        k in (s.get("serie") or "")
        for k in (
            "orditura",
            "travicelli",
            "travetti",
            "listelli",
            "graticcio",
            "corsi",
            "cornici",
            "riquadri",
            "ballatoi",
        )
    )


TONO = None


def vivi(T):
    """removes the strokes that the attachments reduced to a point"""
    for s in T:
        s["L"] = float(np.hypot(*(s["q"] - s["p"])))
    return [s for s in T if s["L"] > 0.3]


def appoggio(T, Ms, tr):
    """share of the length with ink within 0.2 mm of the axis: in the sepia channel, in the dark one or in the
    stroke map, in blocks of 1 mm
    """
    vici = cv2.dilate((tr > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    for s in T:
        p, q = px(s["p"]), px(s["q"])
        n = max(1, int(round(np.hypot(*(q - p)) / 10)))
        on = np.zeros(n, bool)
        for M in Ms:
            t, e, Z = striscia(M, p, q, semi=9)
            for k, ix in enumerate(np.array_split(np.arange(len(t)), n)):
                f = cv2.GaussianBlur(Z[ix].mean(0)[None], (0, 0), 1.2)[0]
                j = np.where(np.abs(e) <= 2)[0]
                j = j[np.argmax(f[j])]
                on[k] |= (
                    f[j] - max(f[np.abs(e - e[j] + 4) <= 0.8].mean(), f[np.abs(e - e[j] - 4) <= 0.8].mean())
                    > 1.0
                )
        P = np.linspace(p, q, n * 10).round().astype(int)
        P = np.clip(P, 0, [vici.shape[1] - 1, vici.shape[0] - 1])
        m = vici[P[:, 1], P[:, 0]].reshape(n, 10).mean(1) > 0.5
        s["appoggio"] = float((on | m).mean())


def respezza(T):
    """a joined segment with support below 60% goes back to its pieces, except over the gaps covered by the
    pencil
    """
    out = []
    n = 0
    for s in T:
        g = [
            (a, b)
            for a, b, per in s.get("perche", [])
            if per not in ("coperta dalla matita", "le parallele compagne continuano")
        ]
        if s["v"] == "i" or s.get("fisso") or s["appoggio"] >= 0.6 or not g:
            out.append(s)
            continue
        i = 0 if s["v"] == "o" else 1
        x, fine = intervallo(s)
        n += 1
        for a, b in sorted(g) + [(fine, None)]:
            if a - x > 1:
                z = dict(
                    s,
                    p=s["p"].copy(),
                    q=s["q"].copy(),
                    pezzi=1,
                    vuoti=[v for v in s["vuoti"] if x <= v[0] and v[1] <= a],
                    perche=[],
                )
                z["p"][i], z["q"][i], z["L"] = x, a, float(a - x)
                out.append(z)
            x = b
    print("rispezzati", n)
    return out


def vuoto(Ms, gr, T, B, a, b, L):
    """decides a gap between two pieces a, b of the same line: (join?, reason). gr: noise of the dark channel
    (grain, pencil)
    """
    i = 0 if a["v"] == "o" else 1
    x0, x1 = intervallo(a)[1], intervallo(b)[0]
    g = x1 - x0
    c = a["c"]
    if g < VUOTO:
        return True, "contigui"
    if i == 1 and any(u < c < w and x0 < y1 - 0.5 and x1 > y0 + 0.5 for u, w, y0, y1 in VETI["fasce"]):
        return False, "in mezzo c'e' un altro elemento"
    # how much of the gap still carries a trace (sepia or dark), in blocks of 1 mm
    if i == 0 and any(u < c < w and x0 < m1 and x1 > m0 for u, w, m0, m1 in VETI.get("muri", [])):
        return False, "in mezzo c'e' un altro elemento"
    # the trace must lie on the line (within 1 px) and beat what the grain leaves by chance on the parallels
    # at 0.8-3 mm
    p, q = [px((x, c) if i == 0 else (c, x)) for x in (x0, x1)]
    tr = 0.0
    acc = None
    lung = 0.0
    for M in Ms:
        t, e, Z = striscia(M, p, q, semi=36)
        n = max(1, len(t) // 10)
        on = np.zeros((n, len(e)))
        for k, ix in enumerate(np.array_split(np.arange(len(t)), n)):
            f = cv2.GaussianBlur(Z[ix].mean(0)[None], (0, 0), 2.0)[0]
            h = f - np.maximum(np.roll(f, 7), np.roll(f, -7))
            on[k] = cv2.dilate(h[None], np.ones((1, 5)))[0] > 0.7
        # long gap: by quarters or sixths, the mean profile on the line must stand out from that of random
        # parallels
        if g >= 8:
            z = []
            for ix in np.array_split(np.arange(len(t)), max(2, min(6, int(g / 6)))):
                f = cv2.GaussianBlur(Z[ix].mean(0)[None], (0, 0), 1.6)[0]
                h = cv2.dilate((f - np.maximum(np.roll(f, 7), np.roll(f, -7)))[None], np.ones((1, 9)))[0]
                w = h[(np.abs(e) > 6) & (np.abs(e) < 31)]
                z.append(
                    (h[len(e) // 2] - np.median(w)) / (1.4826 * np.median(np.abs(w - np.median(w))) + 0.08)
                    > 2.2
                    and h[len(e) // 2] > 0.3
                )
            lung = max(lung, float(np.mean(z)))
        on0 = on
        on = on.mean(0)
        caso = np.median(on[(np.abs(e) > 8) & (np.abs(e) < 31)])
        v = on[len(e) // 2]
        r = on0[:, len(e) // 2]
        acc = r if acc is None else np.maximum(acc, r)
        tr = max(tr, float((v - caso) / max(1 - caso, 0.3)))
    # two objects in a row (panels, doors): the gap holds a stretch of clean paper closed between two crossing
    # lines
    tv = np.array([(s["c"], *intervallo(s)) for s in T if s["v"] in "ov" and s["v"] != a["v"]])
    tv = np.sort(
        tv[(tv[:, 1] < c + 0.6) & (tv[:, 2] > c - 0.6) & (tv[:, 0] > x0 - 0.6) & (tv[:, 0] < x1 + 0.6), 0]
    )
    bl = x0 + g * (np.arange(len(acc)) + 0.5) / len(acc)
    for u, w in zip(tv, tv[1:]):
        k = (bl > u + 0.4) & (bl < w - 0.4)
        if w - u > 1.2 and k.any() and acc[k].mean() < 0.34:
            P = np.round(
                np.linspace(px((u, c) if i == 0 else (c, u)), px((w, c) if i == 0 else (c, w)), 20)
            ).astype(int)
            P = np.clip(P, 0, [gr.shape[1] - 1, gr.shape[0] - 1])
            if (gr[P[:, 1], P[:, 0]] > 0.012).mean() < 0.5:
                return False, "carta pulita fra due elementi"
    if g >= 8 and lung < 0.74:
        return False, "vuoto lungo senza traccia continua"
    if tr >= (0.5 if g < 15 else 0.65):
        return True, "traccia nel vuoto"

    # what stops the two ends: a crossing line that passes over the end
    def ferma(x):
        m = (
            (B[:, i] < x + 0.5)
            & (B[:, 2 + i] > x - 0.5)
            & (B[:, 1 - i] < c + 0.5)
            & (B[:, 3 - i] > c - 0.5)
            & (B[:, 2 + i] - B[:, i] < 2 + 0.8 * (B[:, 3 - i] - B[:, 1 - i]))
        )
        return any(T[k]["v"] != a["v"] for k in np.where(m)[0])

    # grain or dark pencil tone over the gap
    f0, f1 = ferma(x0), ferma(x1)
    P = (
        np.linspace(px((x0, c) if i == 0 else (c, x0)), px((x1, c) if i == 0 else (c, x1)), 40)
        .round()
        .astype(int)
    )
    P = np.clip(P, 0, [gr.shape[1] - 1, gr.shape[0] - 1])
    coperto = float(((gr[P[:, 1], P[:, 0]] > 0.012) | (TONO[P[:, 1], P[:, 0]] > 0.11)).mean()) > 0.7
    vic = [
        s
        for s in L
        if s["v"] == a["v"]
        and 0.25 < abs(s["c"] - c) < 4
        and intervallo(s)[0] < x0 - 1
        and intervallo(s)[1] > x1 + 1
    ]
    corto = g < 3 or g < 0.5 * min(a["L"], b["L"])
    if f0 and f1:
        return False, "fermata da due elementi"
    if not coperto and g > 3:
        return False, "carta chiara, niente linea"
    if coperto and g < 25 and corto:
        return True, "coperta dalla matita"
    if g < 3:
        return True, "vuoto corto"
    if vic and coperto and g < 25:
        return True, "le parallele compagne continuano"
    return False, "nessun appoggio"


def collinea(T, Ms=None, gr=None):
    """line by line: the pieces on the same line become one segment, a gap remains only if it is intended.
    Without Ms it joins only the adjacent ones
    """
    out = [s for s in T if s["v"] == "i"]
    n = 0
    G = {}
    B = np.array([np.r_[np.minimum(s["p"], s["q"]), np.maximum(s["p"], s["q"])] for s in T])
    lu = [s for s in T if s["v"] != "i" and s["L"] > 15]
    for s in T:
        if s["v"] != "i":
            G.setdefault(s["filo"], []).append(s)
    for f, L in G.items():
        L.sort(key=lambda s: intervallo(s)[0])
        cur = L[0]
        CONTI["rette_a_pezzi"] += Ms is not None and len(L) > 1
        for s in L[1:]:
            g = intervallo(s)[0] - intervallo(cur)[1]
            if s["zona"] == "scala" and g < 25:
                ok, per = True, "caselle piene"
            elif modulo(cur) or modulo(s):
                ok, per = g < 0.05, "serie, capi decisi dal modulo"
            elif Ms is None or g < VUOTO:
                ok, per = g < VUOTO, "contigui"
            else:
                ok, per = vuoto(Ms, gr, T, B, cur, s, lu)
            if Ms is not None and g >= VUOTO:
                k = "uniti" if ok else "lasciati"
            if Ms is not None and g >= VUOTO and per != "serie, capi decisi dal modulo":
                LISTA.append(
                    (
                        round(g, 1),
                        cur["v"],
                        round(cur["c"], 2),
                        round(intervallo(cur)[1], 1),
                        round(intervallo(s)[0], 1),
                        ok,
                        per,
                    )
                )
                CONTI["vuoti"] += 1
                CONTI[k] += 1
                CONTI[k + "_perche"][per] = CONTI[k + "_perche"].get(per, 0) + 1
            if ok:
                cur["pezzi"] = cur.get("pezzi", 1) + s.get("pezzi", 1)
                cur["perche"] = (
                    cur.get("perche", [])
                    + ([(intervallo(cur)[1], intervallo(s)[0], per)] if g >= VUOTO else [])
                    + s.get("perche", [])
                )
                w = (cur["L"], s["L"])
                cur["A"], cur["larg"] = np.average([cur["A"], s["A"]], weights=w), np.average(
                    [cur["larg"], s["larg"]], weights=w
                )
                cur["vuoti"] = (
                    cur.get("vuoti", [])
                    + ([[intervallo(cur)[1], intervallo(s)[0]]] if g >= VUOTO else [])
                    + s.get("vuoti", [])
                )
                if s.get("fisso") and not cur.get("fisso"):
                    cur["fisso"], cur["serie"] = 1, s.get("serie")
                if intervallo(s)[1] > intervallo(cur)[1]:
                    cur["q"] = s["q"]
                cur["L"] = float(np.hypot(*(cur["q"] - cur["p"])))
                n += 1
            else:
                out.append(cur)
                cur = s
        out.append(cur)
    return out, n


def incrocio(s, z):
    """point where the line of s meets the line of z; None if parallel or if z does not reach it (tolerance
    GI)
    """
    d, e = s["q"] - s["p"], z["q"] - z["p"]
    D = d[0] * e[1] - d[1] * e[0]
    if abs(D) < 0.1 * np.hypot(*d) * np.hypot(*e):
        return None
    w = z["p"] - s["p"]
    k = (w[0] * d[1] - w[1] * d[0]) / D
    m = GI / np.hypot(*e)
    if k < -m or k > 1 + m:
        return None
    P = z["p"] + e * k
    if s["v"] == "o":
        P[1] = s["c"]
    if s["v"] == "v":
        P[0] = s["c"]
    if z["v"] == "v" and s["v"] != "v":
        P[0] = z["c"]
    if z["v"] == "o" and s["v"] != "o":
        P[1] = z["c"]
    return P


def giunzioni(T, Ms):
    B = np.array([np.r_[np.minimum(s["p"], s["q"]), np.maximum(s["p"], s["q"])] for s in T])
    att = lunghi = 0
    nuovi = []
    for i, s in enumerate(T):
        u = (s["q"] - s["p"]) / np.hypot(*(s["q"] - s["p"]))
        N = {}
        for cap, e, ver in (("p", s["p"], -1), ("q", s["q"], 1)):
            f = e + u * ver * LUNGO
            a, b = np.minimum(e, f) - SPORGE - 0.1, np.maximum(e, f) + SPORGE + 0.1
            k = np.where((B[:, 0] <= b[0]) & (B[:, 2] >= a[0]) & (B[:, 1] <= b[1]) & (B[:, 3] >= a[1]))[0]
            C = []
            for j in k:
                if j == i:
                    continue
                P = incrocio(s, T[j])
                if P is not None:
                    d = float((P - e) @ u * ver)
                    if -SPORGE <= d <= LUNGO and s["L"] + d > 0.3:
                        C.append((d, P))
            vic = [c for c in C if -SPORGE <= c[0] <= GI]
            if vic:
                N[cap] = min(vic, key=lambda c: abs(c[0]))[1]
                att += 1
            else:  # is there a stroke up to the next crossing? up to three crossings ahead
                e0 = e
                for d, P in sorted((c for c in C if c[0] > GI), key=lambda c: c[0])[:3]:
                    if d > max(2.0, 0.8 * s["L"]):
                        break
                    if ponte(Ms, dict(q=px(e0)), dict(p=px(P))):
                        N[cap] = P
                        e0 = P
                        lunghi += 1
                    else:
                        break
        nuovi.append(
            {}
            if (s.get("serie") or "").endswith(
                (
                    "travicelli",
                    "travetti sopra la volta",
                    "listelli della volta",
                    "sotto i coppi",
                    "graticcio della torre",
                )
            )
            else N
        )
    for s, N in zip(T, nuovi):
        for c, P in N.items():
            s[c] = P.copy()
        s["L"] = float(np.hypot(*(s["q"] - s["p"])))
        s["attaccati"] = sorted(N)
    return att, lunghi


def orfani(T, corto=9.0):
    """in the building a short stroke that neither touches nor crosses anything is grain, shadow or part of a
    freehand shape: out
    """
    while True:
        P, Q = np.array([s["p"] for s in T]), np.array([s["q"] for s in T])
        via = set()
        for i, s in enumerate(T):
            if s["zona"] != "edificio" or s["L"] >= corto or s.get("fisso"):
                continue
            t = np.linspace(0, 1, max(3, int(s["L"] / 0.3)))[:, None]
            X = s["p"] + (s["q"] - s["p"]) * t
            d = Q - P
            k = np.clip(((X[:, None] - P) * d).sum(2) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            D = np.hypot(*np.moveaxis(X[:, None] - P - k[..., None] * d, 2, 0)).min(0)
            D[i] = 9
            # a parallel next to it is not enough
            u = (s["q"] - s["p"]) / max(s["L"], 0.1)
            par = np.abs(d @ u) > 0.97 * np.hypot(*d.T)
            D[par] = 9
            if D.min() > 0.6:
                via.add(i)
        if not via:
            return T
        T = [s for i, s in enumerate(T) if i not in via]


def rilegge(T, Ms, col):
    """deviation of the observed stroke from the primitive, width, colour"""
    S, D = [np.clip(a * 1000, -30000, 30000).astype(np.int16) for a in canali(col)]
    for s in T:
        p, q = px(s["p"]), px(s["q"])
        t, e, Z = striscia(Ms[s["canale"]], p, q, semi=12)
        tt, yy, ww, ll = centri(t, e, Z, 20 if len(t) >= 60 else 12, 4.5)
        s["rms"] = float(np.sqrt(np.average(yy**2, weights=np.minimum(ww, 6)))) / 10 if len(yy) else None
        s["medio"] = float(np.average(yy, weights=ww)) / 10 if len(yy) else None
        if len(ll):
            s["larg"] = float(np.median(ll)) / 10
        R = []
        for M in (S, D):
            z = striscia(M, p, q, semi=9)[2] * 100 / 1000
            f = np.median(z, 0) if len(z) > 30 else z.mean(0)
            c0 = s["medio"] * 10 if s["medio"] is not None else 0
            c = f[np.abs(e[np.abs(e) <= 9] - c0) <= 1].max()
            b = np.minimum(
                np.median(f[(e[np.abs(e) <= 9] < c0 - 3)]), np.median(f[(e[np.abs(e) <= 9] > c0 + 3)])
            )
            R.append(c - b)
        s["dS"], s["dD"] = float(R[0]), float(R[1])
        s["colore"] = "seppia" if s["dS"] > 0.22 * max(s["dD"], 0.02) else "grafite"
        # the darker half: the stroke, not the gaps
        n = np.array([-(q - p)[1], (q - p)[0]]) / max(np.hypot(*(q - p)), 1e-6)
        c = (np.linspace(p, q, 60) + n * c0).round().astype(int)
        c = np.clip(c, 0, [col.shape[1] - 1, col.shape[0] - 1])
        k = col[c[:, 1], c[:, 0]]
        s["bgr"] = np.median(k[np.argsort(k.sum(1))[:30]], 0)


def falsi(T, Mn, M2, gr, col):
    """lines without support in the sepia channel: grain (out), edge of a shadow (goes to the tones) or ruled
    pencil (stays, separate class)
    """
    D = np.clip(canali(col)[1] * 3000, -30000, 30000).astype(np.int16)
    tieni, ombre, via = [], [], 0
    for s in T:
        if s.get("fisso") or s["zona"] != "edificio":
            tieni.append(s)
            continue
        p, q = px(s["p"]), px(s["q"])
        m = 10
        on = []
        forza = 0.0
        for M in (Mn, M2):
            t, e, Z = striscia(M, p, q, semi=12)
            v = []
            for ix in np.array_split(np.arange(len(t)), max(1, len(t) // m)):
                f = cv2.GaussianBlur(Z[ix].mean(0)[None], (0, 0), 1.2)[0]
                k = np.where(np.abs(e) <= 2.5)[0]
                j = k[np.argmax(f[k])]
                v.append(f[j] - max(f[np.abs(e - e[j] + 4) <= 1].mean(), f[np.abs(e - e[j] - 4) <= 1].mean()))
            on.append(float((np.array(v) > 0.9).mean()))
            forza = max(forza, float(np.median(v)))
        t, e, Z = striscia(D, p, q, semi=14)
        f = np.median(Z, 0) * 100 / 3000
        lato = abs(f[(e < -8)].mean() - f[(e > 8)].mean())
        P = np.linspace(p, q, 30).round().astype(int)
        P = np.clip(P, 0, [gr.shape[1] - 1, gr.shape[0] - 1])
        g = float(np.median(gr[P[:, 1], P[:, 0]]))
        s["seppia"] = round(on[0], 2)
        if s["L"] < 14 and g > 0.018 and on[0] < 0.75:
            via += 1
        elif on[0] >= 0.5:
            tieni.append(s)
        elif lato > 0.10 and s["L"] < 28:
            ombre.append(
                dict(
                    x1=round(float(s["p"][0]), 2),
                    y1=round(float(s["p"][1]), 2),
                    x2=round(float(s["q"][0]), 2),
                    y2=round(float(s["q"][1]), 2),
                    salto=round(float(lato), 2),
                )
            )
        elif lato <= 0.10 and g > 0.016 and not (on[1] >= 0.8 and s["L"] >= 12 and forza > 2.5):
            via += 1
        elif lato <= 0.10 and on[1] < 0.5 and on[0] < 0.35:
            via += 1
        else:
            s.update({} if lato > 0.10 else dict(matita=1))
            tieni.append(s)
    print(
        "senza appoggio seppia: via",
        via,
        "bordi d'ombra",
        len(ombre),
        "a matita",
        sum(bool(s.get("matita")) for s in tieni),
    )
    return tieni, ombre


def doppioni(T):
    """the same line read twice: parallel at less than 0.3 mm (less than any real double line) and covered for
    80%: the one of the series is kept, or the longer
    """
    out = []
    n = 0
    for s in sorted(T, key=lambda s: (-s.get("fisso", 0), -s["L"])):
        if s["v"] != "i" and not s.get("fisso"):
            a, b = intervallo(s)
            m = sorted(
                (max(a, intervallo(z)[0]), min(b, intervallo(z)[1]))
                for z in out
                if z["v"] == s["v"]
                and abs(z["c"] - s["c"]) < 0.3
                and intervallo(z)[1] > a
                and intervallo(z)[0] < b
            )
            cop, x = 0.0, a
            for u, w in m:
                cop += max(0, w - max(u, x))
                x = max(x, w)
            if m and cop > 0.8 * (b - a):
                n += 1
                continue
        out.append(s)
    print("doppioni tolti", n)
    return out


def classi(T, k=4):
    x = np.array([s["larg"] for s in T])
    w = np.array([s["L"] for s in T])
    c = np.quantile(x, [0.2, 0.6, 0.9, 0.985][:k])
    for _ in range(60):
        i = np.abs(np.log(x[:, None] / c[None])).argmin(1)
        c = np.array([np.average(x[i == j], weights=w[i == j]) if (i == j).any() else c[j] for j in range(k)])
    c = np.round(c, 2)
    for s, j in zip(T, i):
        s["sp"] = float(c[j])
    return [
        dict(spessore_mm=float(c[j]), n=int((i == j).sum()), lunghezza_mm=round(float(w[i == j].sum()), 0))
        for j in range(k)
    ]


def squadratura(col):
    """exact rectangles: means of the four sides. The thin line is searched between 4.5 and 8 mm from the
    outer edge, in the red-brown channel and in the dark one
    """
    q = inf["squadratura_letta"]
    W = q["des"]["esterno"] - q["sin"]["esterno"]
    H = q["basso"]["esterno"] - q["alto"]["esterno"]
    sp = {k: abs(v["interno"] - v["esterno"]) for k, v in q.items()}
    C = canali(col)
    M = [np.clip(c * 3000, -30000, 30000).astype(np.int16) for c in (C[1] + C[0], C[0])]
    sot = {}
    for n, P, Q, ver in (
        ("sin", (SOTTILE, 20), (SOTTILE, H - 20), 1),
        ("des", (W - SOTTILE, 20), (W - SOTTILE, H - 20), -1),
        ("alto", (20, SOTTILE), (W - 20, SOTTILE), 1),
        ("basso", (20, H - SOTTILE), (W - 20, H - SOTTILE), -1),
    ):
        # the profile is averaged over the whole side following the slope read on the outer edge: it comes out
        # even where the line is nearly faded
        pe = np.radians(q[n]["pendenza_residua_gradi"])
        i = 0 if n in ("sin", "des") else 1
        l = (Q[1 - i] - P[1 - i]) / 2
        P, Q = list(P), list(Q)
        P[i] -= pe * l
        Q[i] += pe * l
        best = None
        # the normal of a vertical drawn downwards points left
        s = -1 if i == 0 else 1
        base = {"sin": SOTTILE, "des": W - SOTTILE, "alto": SOTTILE, "basso": H - SOTTILE}[n]
        for m in M:
            t, e, Z = striscia(m, px(P), px(Q), semi=30)
            g = np.median(Z, 0)[None]
            f = (cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 14))[0]
            r = picco(f, e, 0, 14)
            if r is None:
                continue
            v = []
            for ix in np.array_split(np.arange(len(t)), 40):
                g = np.median(Z[ix], 0)[None]
                x = picco((cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 14))[0], e, r[0], 6)
                if x and x[1] > 0.15:
                    v.append(x)
            if best is None or r[1] > best["contrasto"]:
                best = dict(
                    pos=float(base + r[0] * s / 10),
                    contrasto=round(float(r[1]), 2),
                    tratti_leggibili="%d su 40" % len(v),
                    dispersione_mm=round(float(np.std([x[0] for x in v]) / 10), 2) if v else None,
                    larg_mm=round(float(np.median([x[2] for x in v]) / 10), 2) if v else 0,
                )
        sot[n] = best
    sm = float(np.mean(list(sp.values())))
    r = lambda v: round(float(v), 2)
    lato = lambda n: dict(
        scarto_max_mm=q[n]["scarto_max_dal_rettangolo"],
        pendenza_letta_gradi=q[n]["pendenza_residua_gradi"],
        arco_rms_mm=q[n]["arco_rms"],
    )
    cb = np.median(
        np.r_[
            col[int((1.5 - O[1]) * 10), slice(*progetto("border.colour_sample_px.horizontal"), 7)],
            col[slice(*progetto("border.colour_sample_px.vertical"), 7), int((1.5 - O[0]) * 10)],
        ],
        0,
    )
    return dict(
        unita="mm",
        spessa=dict(
            esterno=[0, 0, r(W), r(H)],
            spessore=r(sm),
            asse=[r(sm / 2), r(sm / 2), r(W - sm / 2), r(H - sm / 2)],
            spessori_letti={k: r(v) for k, v in sp.items()},
            colore="seppia",
            bgr=cb.tolist(),
        ),
        sottile=dict(
            asse=[r(sot["sin"]["pos"]), r(sot["alto"]["pos"]), r(sot["des"]["pos"]), r(sot["basso"]["pos"])],
            spessore=r(np.median([s["larg_mm"] for s in sot.values() if s["larg_mm"]])),
            colore="seppia",
            letture=sot,
        ),
        lati={n: lato(n) for n in q},
    )


if __name__ == "__main__":
    t0 = time.time()
    prova = len(sys.argv) > 2
    col = cv2.imread("work/disegno_colore.png")
    Ms = [
        np.load("work/m1n.npy" if NV else "work/m1.npy", mmap_mode="r"),
        np.load("work/m2.npy", mmap_mode="r"),
    ]
    from ricalco import _rumore

    D0 = canali(col)[1]
    gr = np.zeros(D0.shape, np.float32)
    TONO = cv2.GaussianBlur(np.asarray(D0, np.float32), (0, 0), 6)
    TR = cv2.imread("work/tratti.png", 0)
    for j in range(0, D0.shape[0], 1500):
        a, b = max(0, j - 80), min(D0.shape[0], j + 1580)
        gr[j : j + 1500] = _rumore(D0[a:b], 0.001)[j - a : j - a + 1500]
    T = carica(prova)
    db = deboli(T)
    print(len(db), "deboli accettati")
    T += db
    n0 = len(T)
    D = distanze(T)
    h = np.histogram(D, np.arange(0, 3.05, 0.1))[0]
    doppia = float(np.quantile(D[D > 0.2], 0.02))
    soglia = round(min(0.2, 0.5 * doppia), 3)
    print(
        n0,
        "tratti; distanze fra parallele vicine",
        h.tolist(),
        "minima credibile %.2f, soglia del filo %.3f" % (doppia, soglia),
    )
    nf = fili(T, soglia)
    T, nu = collinea(T)
    LU0 = [s["L"] for s in T]
    at, lu = giunzioni(T, Ms)
    T = vivi(T)
    T, nu2 = collinea(T, Ms, gr)
    at2, lu2 = giunzioni(T, Ms)
    T = vivi(T)
    T, nu3 = collinea(T)
    appoggio(T, Ms, TR)
    T = respezza(T)
    appoggio(T, Ms, TR)
    T = [s for s in T if s["L"] > 0.8]
    rilegge(T, Ms, col)
    T = [
        s
        for s in T
        if s.get("fisso")
        or s["rms"] is not None
        and (
            s["L"] > 12
            or (
                (s["dD"] > 0.025 or s["dS"] > 0.012)
                and (s.get("attaccati") or s["L"] > 6 and s["dD"] > 0.05 or s["dD"] > 0.1)
            )
        )
        and s["dS"] > -0.015
    ]
    T, OMB = falsi(T, Ms[0], Ms[1], gr, col) if NV else (T, [])
    T = doppioni(T)
    n1 = len(T)
    T = orfani(T)
    print(n1 - len(T), "isolati tolti")
    penne = classi(T)
    sep = [s for s in T if s["colore"] == "seppia"]
    gra = [s for s in T if s["colore"] == "grafite"]
    cm = lambda L: (
        np.average(
            [s["bgr"] for s in L], 0, weights=[s["L"] * s["dD"] ** 3 if s["dD"] > 0 else 0 for s in L]
        ).tolist()
        if L
        else [0, 0, 0]
    )
    pen = dict(
        classi=penne,
        colori_bgr=dict(seppia=cm(sep), grafite=cm(gra)),
        soglia_filo_mm=soglia,
        minima_doppia_mm=doppia,
        istogramma_distanze_0_3mm_passo_01=h.tolist(),
        fili=nf,
        uniti=nu + nu2 + nu3,
        estremi_attaccati=at,
        estremi_prolungati=lu + lu2,
    )
    f = lambda v: round(float(v), 2)
    hv, ob = [], []
    for k, s in enumerate(sorted(T, key=lambda s: (s["zona"], s["v"], s["c"] or 0, s["p"][0]))):
        z = dict(
            id="%s%05d" % (s["v"], k),
            zona=s["zona"],
            x1=f(s["p"][0]),
            y1=f(s["p"][1]),
            x2=f(s["q"][0]),
            y2=f(s["q"][1]),
            spessore=s["sp"],
            larghezza_letta=f(s["larg"]),
            colore=s["colore"],
            scarto_rms=round(s["rms"], 3) if s["rms"] is not None else None,
            scarto_medio=round(s["medio"], 3) if s["medio"] is not None else None,
            contrasto=round(float(s["A"]), 1),
        )
        z["appoggio"] = f(s["appoggio"])
        z["pezzi"] = s.get("pezzi", 1)
        if s.get("serie"):
            z["serie"] = s["serie"]
        if s.get("matita"):
            z["classe"] = "matita"
        if s.get("ricostruito"):
            z["ricostruito"] = True
        if s.get("vuoti"):
            z["vuoti"] = [[f(a), f(b)] for a, b in s["vuoti"] if b - a >= VUOTO]
        if s["v"] == "i":
            z.update(
                angolo=round(
                    float(np.degrees(np.arctan2(s["q"][1] - s["p"][1], s["q"][0] - s["p"][0])) % 180), 3
                ),
                famiglia=s["fam"],
            )
            ob.append(z)
        else:
            z.update(verso="orizzontale" if s["v"] == "o" else "verticale", filo=s["filo"])
            hv.append(z)
    d = "vector/model/" if not prova else "work/prova_"
    w = lambda n, v: open(d + n, "w").write("[\n" + ",\n".join(json.dumps(r) for r in v) + "\n]")
    w("linee_hv.json", hv)
    w("linee_oblique.json", ob)
    json.dump(pen, open(d + "penne.json", "w"), indent=1)
    if not prova:
        json.dump(squadratura(col), open(d + "squadratura.json", "w"), indent=1)
    if NV:
        json.dump(OMB, open("work/ombre_linee.json", "w"))
    json.dump(LISTA, open("work/vuoti.json", "w"))
    LU1 = [s["L"] for s in T]
    q = lambda x: dict(
        n=len(x), mediana_mm=round(float(np.median(x)), 2), p90_mm=round(float(np.quantile(x, 0.9)), 2)
    )
    json.dump(
        dict(
            prima_dell_unione=q(LU0),
            dopo=q(LU1),
            senza_serie=q([s["L"] for s in T if not s.get("serie")]),
            ricostruiti=sum(bool(s.get("ricostruito")) for s in T),
            **CONTI,
        ),
        open("work/unione.json", "w"),
        indent=1,
    )
    print(open("work/unione.json").read())
    print(
        "orizzontali %d, verticali %d, oblique %d; fili %d, uniti %d, attaccati %d, prolungati %d, %.0f s"
        % (
            sum(z["verso"][0] == "o" for z in hv),
            sum(z["verso"][0] == "v" for z in hv),
            len(ob),
            nf,
            nu + nu2 + nu3,
            at,
            lu + lu2,
            time.time() - t0,
        )
    )
    print(penne, pen["colori_bgr"], "seppia", len(sep), "grafite", len(gra))
