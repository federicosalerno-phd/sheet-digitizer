"""From the readings of 53 to the model of the construction lines: horizontal levels, mirrored vertical axes and edges, constant steps, slanted lines, arcs.

Usage: 54_modello_costruzione.py      reads work/costruzione_letture.json and construction.model of project.json
Writes: vector/model/linee_hv.json, linee_oblique.json, archi.json, serie.json (same format as the twin sheet, for rails and lens) and costruzione.json (names, uncertainties, deviations: the file to read when drawing).
A value of the model is the weighted mean of the readings; uncertainty = the larger of scatter of the readings / square root of their number and mean of the read uncertainties. A reading more than 0.6 mm (or four times the median deviation) from the median has no weight: it is the line next to it. The deviation of each reading from the model stays written.
"""

import sys, os, json, math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from comune import progetto

L = json.load(open("work/costruzione_letture.json"))
M = progetto("construction.model")
HV, OB, AR, SE, NO = (
    [],
    [],
    [],
    [],
    dict(
        unita="mm, assi del disegno", livelli={}, assi={}, fili={}, oblique={}, punti={}, archi={}, passi={}
    ),
)
rr = lambda v, n=2: round(float(v), n)


def letture(ch):
    return [
        (k, q)
        for k, q in L.items()
        if any(k == c or k.startswith(c + " ") and k[len(c) + 1 :].isdigit() for c in ch)
    ]


def media(Q, chiave="posto"):
    v = np.array([q[chiave] for _, q in Q])
    i = np.array([q.get("incertezza") or 0.3 for _, q in Q])
    w = 1 / (i**2 + 0.1**2)
    d = np.abs(v - np.median(v))
    w = np.where((d > max(0.6, 4 * np.median(d))) & (len(v) > 2), 0, w)
    v = np.where(w > 0, v, np.average(v, weights=w))
    m = float((w * v).sum() / w.sum())
    n = int((w > 0).sum())
    return (
        m,
        max(float(v.std()) / math.sqrt(n), float(i.mean()) / math.sqrt(n), 0.03),
        {k: rr(q[chiave] - m) for k, q in Q},
    )


def hv(id, verso, f, a, b, sc, ap, nome):
    o = verso == "orizzontale"
    HV.append(
        dict(
            id=id,
            zona="costruzione",
            nome=nome,
            x1=rr(a if o else f),
            y1=rr(f if o else a),
            x2=rr(b if o else f),
            y2=rr(f if o else b),
            spessore=0.27,
            larghezza_letta=0.27,
            colore="seppia",
            scarto_rms=rr(sc, 3),
            scarto_medio=0.0,
            contrasto=ap,
            appoggio=1.0,
            pezzi=1,
            verso=verso,
            filo=len(HV),
        )
    )


rms = lambda s: float(np.sqrt(np.mean([v * v for v in s.values()]))) if s else 0.0
# axis of symmetry: median of the midpoints of the pairs
C = []
for n, a, b in M["pairs"]:
    C.append((n, (L[a]["posto"] + L[b]["posto"]) / 2, (L[b]["posto"] - L[a]["posto"]) / 2, a, b))
S = float(np.median([c[1] for c in C]))
si = 1.4826 * float(np.median(np.abs([c[1] - S for c in C]))) / math.sqrt(len(C)) * 1.2533
NO["assi"]["simmetria"] = dict(
    x=rr(S),
    incertezza=rr(max(si, 0.05)),
    da="%d coppie, da %.2f a %.2f" % (len(C), min(c[1] for c in C), max(c[1] for c in C)),
)
print("asse di simmetria %.2f +- %.2f  (%s)" % (S, si, NO["assi"]["simmetria"]["da"]))
X = {}
for n, m, d, a, b in C:
    ya, yb = min(L[a]["da"], L[b]["da"]), max(L[a]["a"], L[b]["a"])
    for k, x, l in ((a, S - d, a), (b, S + d, b)):
        X[k] = x
        NO["fili"][k] = dict(
            x=rr(x),
            incertezza=rr(max(abs(L[l]["posto"] - x) / 2, L[l]["incertezza"] or 0.1)),
            scarto=rr(L[l]["posto"] - x),
            y=[ya, yb],
        )
        hv("v%03d" % len(HV), "verticale", x, ya, yb, abs(L[l]["posto"] - x), 10.0, k)
for n, da, y0, y1 in M["single"]:
    m, i, s = media(letture(da))
    X[n] = m
    NO["fili"][n] = dict(x=rr(m), incertezza=rr(i), scarti=s, y=[y0, y1])
    hv("v%03d" % len(HV), "verticale", m, y0, y1, rms(s), 10.0, n)
# axes at a constant step, symmetric: position = S + sign * (k * step)
for n, passi, y0, y1 in M["axes"]:  # steps: [[name, multiple, [readings of the two sides]]]
    P = [(q[0], q[1], np.mean([L[k]["posto"] for k in q[2]])) for q in passi]
    k = np.array([p[1] for p in P])
    x = np.array([p[2] for p in P])
    p = float((k * (x - S)).sum() / (k * k).sum()) if len(P) > 1 else 0.0
    r = x - S - k * p
    NO["passi"][n] = dict(
        passo=rr(p, 3), origine=rr(S), scarto_rms=rr(np.sqrt((r**2).mean())), scarto_max=rr(np.abs(r).max())
    )
    print("%-28s passo %.3f  scarti %s" % (n, p, np.round(r, 2)))
    SE.append(
        dict(
            nome=n,
            numero=len(P),
            verso="verticale",
            scarto_rms=rr(np.sqrt((r**2).mean()), 3),
            scarto_max=rr(np.abs(r).max(), 3),
            posizioni=[rr(S + a * p) for a in k],
        )
    )
    for q, a, xx in P:
        NO["assi"][q] = dict(
            x=rr(S + a * p),
            scarto=rr(xx - S - a * p),
            incertezza=rr(np.sqrt((r**2).mean()) / math.sqrt(len(P)) + 0.05),
            y=[y0, y1],
        )
        hv("v%03d" % len(HV), "verticale", S + a * p, y0, y1, abs(xx - S - a * p), 5.0, q)
# mirrored axes without a step: d = readings on the left, da = on the right
for n, d, da, y0, y1 in M["mirror_axes"]:
    a, b = np.mean([L[k]["posto"] for k in d]), np.mean([L[k]["posto"] for k in da])
    h = (b - a) / 2
    for q, x, v in ((n + " sinistra", S - h, a), (n + " destra", S + h, b)):
        NO["assi"][q] = dict(x=rr(x), scarto=rr(v - x), incertezza=rr(max(abs(v - x) / 2, 0.08)), y=[y0, y1])
        hv("v%03d" % len(HV), "verticale", x, y0, y1, abs(v - x), 5.0, q)
    print("%-28s S -+ %.2f  scarto %.2f" % (n, h, a - (S - h)))
if M.get("wing_axis"):
    v = [(L[a]["posto"] + L[b]["posto"]) / 2 if b else L[a]["cx"] for a, b in M["wing_axis"]["pairs"]]
    XA = float(np.median(v))
    NO["assi"][M["wing_axis"]["name"]] = dict(
        x=rr(XA), incertezza=rr(max(np.std(v) / math.sqrt(len(v)), 0.05)), letture=[rr(q) for q in v]
    )
    hv("v%03d" % len(HV), "verticale", XA, *M["wing_axis"]["y"], np.std(v), 5.0, M["wing_axis"]["name"])
    print("asse dell'ala %.2f %s" % (XA, np.round(v, 2)))
# levels
Y = {}
for n, da, x0, x1 in M["levels"]:
    m, i, s = media(letture(da))
    Y[n] = m
    NO["livelli"][n] = dict(y=rr(m), incertezza=rr(i), scarti=s, x=[x0, x1])
for n, base, da, x0, x1 in M["courses"]:  # courses at a constant step: base = name of course 0
    T = [[media(letture([d]))[0], k] for k, d in enumerate(da)]
    k = np.array([t[1] for t in T])
    y = np.array([t[0] for t in T])
    p, q = np.polyfit(k, y, 1)
    r = y - q - p * k
    NO["passi"][n] = dict(
        passo=rr(p, 3), origine=rr(q), scarto_rms=rr(np.sqrt((r**2).mean())), scarto_max=rr(np.abs(r).max())
    )
    print("%-28s passo %.3f da %.2f, scarti %s" % (n, p, q, np.round(r, 2)))
    SE.append(
        dict(
            nome=n,
            numero=len(T),
            verso="orizzontale",
            scarto_rms=rr(np.sqrt((r**2).mean()), 3),
            scarto_max=rr(np.abs(r).max(), 3),
            posizioni=[rr(q + p * a) for a in k],
        )
    )
    for a in k:
        nn = base[a]
        Y[nn] = q + p * a
        NO["livelli"][nn] = dict(
            y=rr(q + p * a),
            incertezza=rr(np.sqrt((r**2).mean()) / math.sqrt(len(k)) + 0.03),
            scarto=rr(r[a]),
            x=[x0, x1],
        )
for n, v in NO["livelli"].items():
    hv(
        "o%03d" % len(HV),
        "orizzontale",
        v["y"],
        *v["x"],
        rms(v["scarti"]) if "scarti" in v else abs(v["scarto"]),
        10.0,
        n,
    )
# slanted lines in pairs, mirrored around S with a single angle
PEND = {}
# a on the left, b on the right; xa = distance from the axis where the slope ends; y_to = optional level where
# it stops; come = slanted line it is parallel to (same slope, read on the first)
for n, a, b, xa, y_to, *come in M["gables"]:
    f = lambda q: ((q["q"][1] - q["p"][1]) / (q["q"][0] - q["p"][0]), q["p"])
    (ma, pa), (mb, pb) = f(L[a]), f(L[b])
    g = (mb - ma) / 2
    ya, yb = pa[1] + ma * (S - pa[0]), pb[1] + mb * (S - pb[0])
    yv = (ya + yb) / 2
    g0 = g
    g = PEND[come[0]] if come else g
    PEND[n] = g
    # turns around the midpoint of the readings
    if come:
        xm = (
            abs(np.mean([L[a]["p"][0], L[a]["q"][0]]) - S) + abs(np.mean([L[b]["p"][0], L[b]["q"][0]]) - S)
        ) / 2
        yv += (g0 - g) * xm
    ang = math.degrees(math.atan(g))
    d = (Y[y_to] - yv) / g if y_to else xa
    NO["punti"][n + ", vertice"] = dict(x=rr(S), y=rr(yv), incertezza=rr(max(abs(ya - yb) / 2, 0.1)))
    NO["oblique"][n] = dict(
        angolo=rr(ang),
        angoli_letti=[rr(L[a]["angolo"]), rr(L[b]["angolo"])],
        vertici_letti=[rr(ya), rr(yb)],
        piede=[rr(S - d), rr(S + d), rr(yv + g * d)],
    )
    print(
        "%-28s angolo %.2f (letti %.2f %.2f) vertice y %.2f (%.2f %.2f) piedi x %.2f %.2f y %.2f"
        % (n, ang, L[a]["angolo"], L[b]["angolo"], yv, ya, yb, S - d, S + d, yv + g * d)
    )
    for s in (-1, 1):
        OB.append(
            dict(
                id="i%03d" % len(OB),
                zona="costruzione",
                nome=n,
                x1=rr(S),
                y1=rr(yv),
                x2=rr(S + s * d),
                y2=rr(yv + g * d),
                spessore=0.27,
                larghezza_letta=0.27,
                colore="seppia",
                scarto_rms=0.1,
                scarto_medio=0.0,
                contrasto=10.0,
                appoggio=1.0,
                pezzi=1,
                angolo=rr(ang if s > 0 else 180 - ang, 3),
                famiglia=n,
            )
        )
for n, a, y0, y1 in M["slopes"]:
    q = L[a]
    g = (q["q"][1] - q["p"][1]) / (q["q"][0] - q["p"][0])
    yy = [Y[v] if isinstance(v, str) else v for v in (y0, y1)]
    xx = [q["p"][0] + (v - q["p"][1]) / g for v in yy]
    NO["oblique"][n] = dict(
        angolo=rr(q["angolo"]),
        da=[rr(xx[0]), rr(yy[0])],
        a=[rr(xx[1]), rr(yy[1])],
        incertezza=rr(q["incertezza"]),
    )
    OB.append(
        dict(
            id="i%03d" % len(OB),
            zona="costruzione",
            nome=n,
            x1=rr(xx[0]),
            y1=rr(yy[0]),
            x2=rr(xx[1]),
            y2=rr(yy[1]),
            spessore=0.27,
            larghezza_letta=0.27,
            colore="seppia",
            scarto_rms=rr(q["rms"]),
            scarto_medio=0.0,
            contrasto=10.0,
            appoggio=1.0,
            pezzi=1,
            angolo=rr(q["angolo"], 3),
            famiglia=n,
        )
    )
    print(
        "%-28s angolo %.2f da %s a %s"
        % (n, q["angolo"], np.round((xx[0], yy[0]), 2), np.round((xx[1], yy[1]), 2))
    )
for n, a, x in M["arcs"]:
    q = L[a]
    cx = NO["assi"][x]["x"] if x else q["cx"]
    NO["archi"][n] = dict(cx=rr(cx), cy=rr(q["cy"]), raggio=rr(q["raggio"]), scarto_rms=rr(q["rms"]))
    AR.append(
        dict(
            id="a%03d" % len(AR),
            nome=n,
            tipo="arco",
            zona="costruzione",
            cx=rr(cx),
            cy=rr(q["cy"]),
            raggio=rr(q["raggio"]),
            a1=180.0,
            a2=360.0,
            spessore=0.27,
            colore="seppia",
            concentrico=None,
            scarto_rms=rr(q["rms"], 3),
            appoggio=1.0,
            gruppo=None,
        )
    )
s = lambda f, J: json.dump(J, open("vector/model/" + f, "w", encoding="utf8"), ensure_ascii=False, indent=1)
s("linee_hv.json", HV)
s("linee_oblique.json", OB)
s("archi.json", dict(unita="mm, gradi con y in giu'", archi=AR))
s("serie.json", SE)
s("costruzione.json", NO)
for k in ("livelli", "fili", "assi"):
    print("--", k)
    [
        print(
            "  %-42s %8.2f +- %.2f" % (n, v.get("y") if k == "livelli" else v["x"], v["incertezza"]),
            (
                ""
                if k == "livelli" and "scarti" not in v
                else (
                    "scarto max %.2f" % max(map(abs, v["scarti"].values()))
                    if "scarti" in v
                    else "scarto %+.2f" % v.get("scarto", 0)
                )
            ),
        )
        for n, v in NO[k].items()
    ]
