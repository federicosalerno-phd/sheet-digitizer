"""Rooms: every room or space as a closed shape, with the vertices of the skeleton.

Usage: 84_ambienti.py
Writes: vector/model/ambienti.json and checks/11d_ambienti.jpg.
A room is a round of pieces: L(id, from, to) follows the outline of the skeleton piece from the vertex nearest to 'from' to the one nearest to 'to' (along the shorter stretch);
(x, y) is a point: each coordinate goes onto the equal one of the skeleton or of a construction line if it lies within 0.35 mm; y (or x) can be the name of a slanted line.
"""

import sys, os, json
import numpy as np, cv2

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "pipeline",
    ),
)
from tavola import R, METODO

cv2.setNumThreads(4)
from forme import anelli, poligono

_n = cv2.getNumThreads()
from comune import progetto, SCARTO

cv2.setNumThreads(_n)
D = json.load(open(R + "/vector/model/scheletro.json", encoding="utf8"))
TUTTI = D["forme"] + D["terreno"] + D["sezionati_in_legno"]
PZ = {f["id"]: f for f in TUTTI}
OB = {l["id"]: l for l in json.load(open(R + "/vector/model/linee_oblique.json", encoding="utf8"))}
HV = json.load(open(R + "/vector/model/linee_hv.json", encoding="utf8"))
FX = {v for f in TUTTI if f["tipo"] != "manto" for c in f["contorno"] if len(c) > 2 for v in [c[-2]]}
FY = {v for f in TUTTI if f["tipo"] != "manto" for c in f["contorno"] if len(c) > 2 for v in [c[-1]]}
LX = {l["x1"] for l in HV if l["verso"] == "verticale" and abs(l["y1"] - l["y2"]) > 8}
LY = {l["y1"] for l in HV if l["verso"] == "orizzontale" and abs(l["x1"] - l["x2"]) > 8}


def ag(v, *S):
    for s in S:
        c = min(s, key=lambda q: abs(q - v))
        if abs(c - v) <= 0.35:
            return c
    print("   fuori filo", v)
    return v


def L(i, a, b):
    return ("lungo", i, a, b)


def tratto(i, a, b):
    c = PZ[i]["contorno"][:-1]
    V = [(k[-2], k[-1]) for k in c]
    n = len(V)
    if V[0] == V[-1]:
        V.pop()
        n -= 1
        arc = c[1:n] + [c[n]]
    else:
        arc = c[1:] + [["L", *V[0]]]
    q = lambda p: min(range(n), key=lambda k: (V[k][0] - p[0]) ** 2 + (V[k][1] - p[1]) ** 2)
    u, v = q(a), q(b)
    for p, k in ((a, u), (b, v)):
        if np.hypot(V[k][0] - p[0], V[k][1] - p[1]) > 0.9:
            print("   vertice lontano", i, p, V[k])
    av = []
    k = u
    while k != v:
        av.append(arc[k])
        k = (k + 1) % n
    rv = []
    k = u
    while k != v:
        h = (k - 1) % n
        g = arc[h]
        rv.append(["A", *g[1:4], -g[4], *V[h]] if g[0] == "A" else ["L", *V[h]])
        k = h
    lun = lambda P, z: sum(
        np.hypot(x[-2] - y[0], x[-1] - y[1]) for x, y in zip(P, [z] + [(p[-2], p[-1]) for p in P[:-1]])
    )
    return V[u], (av if lun(av, V[u]) <= lun(rv, V[u]) else rv)


CP, SO, TE = "corpo_principale", "solaio_quota_450", "terreno"
AMB = [
    ("secondo_piano", "stanza del secondo piano", [L(CP, (187.05, 440.7), (187.05, 420.8))]),
    (
        "primo_piano",
        "stanza del primo piano sotto la volta ribassata",
        [L(CP, (318.6, 509.3), (187.0, 486.5)), (187.0, 550.32), (318.6, 550.32)],
    ),
    (
        "vano_muro_primo",
        "passaggio nel muro fra foyer e corridoio, primo piano",
        [L(CP, (332.19, 509.29), (318.6, 509.29)), (318.6, 550.32), (332.19, 550.32)],
    ),
    (
        "corridoio_secondo_ordine",
        "corridoio dei palchi del secondo ordine",
        [L(CP, (361.99, 466.5), (332.19, 504.07)), (361.99, 504.07)],
    ),
    (
        "vano_palchi_secondo",
        "passaggio dal corridoio ai palchi, secondo ordine",
        [L(CP, (370.44, 466.5), (361.99, 466.5)), (361.99, 504.07), (370.44, 504.07)],
    ),
    (
        "retropalco_secondo",
        "palco del secondo ordine in sezione",
        [
            L(CP, (406.9, 462.3), (370.44, 466.5)),
            (370.44, 504.07),
            L(CP, (406.4, 504.07), (407.36, 489.3)),
            (407.36, 462.27),
        ],
    ),
    (
        "corridoio_primo_ordine",
        "corridoio dei palchi del primo ordine",
        [L(CP, (361.99, 511.9), (332.19, 509.29)), (332.19, 550.32), (361.99, 550.32)],
    ),
    (
        "vano_palchi_primo",
        "passaggio dal corridoio ai palchi, primo ordine",
        [L(CP, (370.44, 511.9), (361.99, 511.9)), (361.99, 550.32), (370.44, 550.32)],
    ),
    (
        "retropalco_primo",
        "palco del primo ordine in sezione",
        [
            L(CP, (406.8, 508.26), (370.44, 511.9)),
            (370.44, 550.32),
            L(SO, (413.9, 550.32), (413.3, 536.1)),
            (413.3, 508.26),
        ],
    ),
    (
        "loggione",
        "loggione, dalla guscia alla balaustrata",
        [L(CP, (622.28, 416.4), (411.2, 442.87)), (622.28, 442.87)],
    ),
    (
        "sottotetto_falda_bassa",
        "sottotetto sotto la falda bassa",
        [
            (190.05, 349.08),
            L("puntone_falda", (185.8, 394.7), (185.8, 394.7)),
        ],
    ),
    (
        "sottotetto_capriata",
        "sottotetto della capriata, sotto il puntone",
        [L("puntone_falda", (196.4, 394.67), (196.4, 394.67)), (318.6, 394.67), (318.6, "i00271")],
    ),
    (
        "sottotetto_sala",
        "sottotetto della sala, con l'orditura",
        [
            (329.67, "i00271"),
            L("puntone_falda", (384.4, 294.3), (384.4, 288.6)),
            (384.4, 288.08),
            (622.5, 288.08),
            (622.5, 375.33),
            (329.67, 375.33),
        ],
    ),
    (
        "sottotetto_boccascena",
        "sottotetto sopra il boccascena",
        [(630.3, 288.08), (676.73, 288.08), (676.73, 378.45), (630.3, 378.45)],
    ),
    (
        "cassone_boccascena",
        "cassone vuoto sopra il boccascena",
        [(623.19, 379.68), (683.99, 379.68), L(CP, (683.99, 416.9), (623.19, 415.6))],
    ),
    (
        "sottotetto_torre",
        "torre scenica sopra la graticcia",
        [(681.2, 288.08), (860.63, 288.08), (860.63, 353.72), (681.2, 353.72)],
    ),
    (
        "torre_scenica",
        "torre scenica dalla graticcia al palcoscenico",
        [
            (683.99, 356.93),
            (860.63, 356.93),
            L("tavolato_palco", (860.63, 611.0), (686.01, 618.6)),
            L(CP, (686.01, 378.64), (683.99, 378.64)),
        ],
    ),
    (
        "atrio",
        "atrio al piano terra",
        [L(SO, (315.89, 569.97), (189.06, 568.94)), (189.06, 634.31), (315.89, 634.31)],
    ),
    (
        "vano_muro_terra",
        "passaggio nel muro fra atrio e corridoio, piano terra",
        [L(SO, (333.37, 569.97), (315.89, 569.97)), (315.89, 634.31), (333.37, 634.31)],
    ),
    (
        "corridoio_terra_1",
        "primo corridoio del piano terra",
        [L(SO, (363.71, 569.97), (333.37, 569.97)), (333.37, 634.31), "T334", (363.71, "terreno")],
    ),
    (
        "vano_corridoi_terra",
        "passaggio fra i corridoi del piano terra",
        [L(SO, (375.63, 569.97), (363.71, 569.97)), (363.71, "terreno"), (375.63, "terreno")],
    ),
    (
        "corridoio_terra_2",
        "secondo corridoio del piano terra",
        [L(SO, (401.06, 574.4), (375.63, 569.97)), (375.63, "terreno"), (401.06, "terreno")],
    ),
    (
        "vano_platea",
        "ingresso alla platea",
        [L(SO, (412.74, 574.4), (401.06, 574.4)), (401.06, "terreno"), "T404", (412.74, 636.62)],
    ),
    (
        "sala",
        "sala: palchi in vista, boccascena e platea",
        [
            L(CP, (411.2, 442.87), (411.46, 462.27)),
            (411.26, 462.27),
            L(CP, (411.26, 489.27), (418.8, 508.26)),
            (416.74, 508.26),
            L(SO, (416.74, 536.1), (412.74, 574.4)),
            (412.74, 636.62),
            L(TE, (437.9, 636.62), (595.9, 645.97)),
            (686.01, 645.97),
            L(CP, (686.01, 417.8), (622.28, 416.4)),
            (622.28, 442.87),
        ],
    ),
    (
        "sottopalco",
        "sottopalco",
        [L("trave_palco", (686.41, 624.7), (860.63, 617.1)), (860.63, 673.06), (686.41, 673.06)],
    ),
]
cl = cv2.imread(R + "/work/classi.png", 0)
K = json.load(open(R + "/work/classi.json"))["classi"]
ter = np.array([(c[1], c[2]) for c in PZ[TE]["contorno"][:-1] if c[2] < 680])


def su(n, x):
    if n == "terreno":
        return round(float(np.interp(x, ter[:7, 0], ter[:7, 1])), 2)
    l = OB[n]
    return round(l["y1"] + (l["y2"] - l["y1"]) / (l["x2"] - l["x1"]) * (x - l["x1"]), 2)


from shapely.ops import unary_union

SOL = [poligono(f) for f in TUTTI]
OUT = []
for i, nome, giro in AMB:
    cm = []
    for g in giro:
        if isinstance(g, str):
            v = min(ter.tolist(), key=lambda q: abs(q[0] - float(g[1:])))
            g = tuple(v)
        if g[0] == "lungo":
            p, c = tratto(*g[1:])
            c = [["L", *p]] + c
        else:
            x = ag(g[0], FX, LX)
            y = su(g[1], x) if isinstance(g[1], str) else ag(g[1], FY, LY)
            c = [["L", x, y]]
        for k in c:
            if not cm or (cm[-1][-2], cm[-1][-1]) != (k[-2], k[-1]):
                cm.append(k)
    if i == "sottotetto_falda_bassa":  # triangle between wall, beam and rafter: closed on the intersections
        l = OB["i00272"]
        xq = round(l["x1"] + (349.08 - l["y1"]) / ((l["y2"] - l["y1"]) / (l["x2"] - l["x1"])), 2)
        xf = ag(190.05, FX)
        cm = [["L", xf, 349.08], ["L", xq, 349.08], ["L", xf, su("i00272", xf)]]
    if (cm[-1][-2], cm[-1][-1]) == (cm[0][-2], cm[0][-1]) and cm[-1][0] == "L":
        cm.pop()
    cm[0] = ["M", *cm[0][-2:]]
    f = {
        "id": "amb_" + i,
        "tipo": "ambiente",
        "nome": nome,
        "classe": None,
        "z": 10,
        "penna": None,
        "contorno": cm + [["Z"]],
        "fori": [],
    }
    p = poligono(f)
    x0, y0, x1, y1 = [int((v + SCARTO[j % 2]) * 10) for j, v in enumerate(p.bounds)]
    m = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
    cv2.fillPoly(
        m,
        [
            np.array(
                [((x + SCARTO[0]) * 10 - x0, (y + SCARTO[1]) * 10 - y0) for x, y in anelli(f)[0]]
            ).astype(np.int32)
        ],
        1,
    )
    v = np.bincount(cl[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]][m > 0], minlength=len(K))
    gr = v[3:6]
    f["classe"] = K[3 + int(gr.argmax())] if gr.sum() > 0.25 * v.sum() else "carta"
    f["quota_grafite"] = round(float(gr.sum() / v.sum()), 2)
    f["area_mm2"] = round(p.area, 1)
    sv = sum(p.intersection(q).area for q in SOL) if p.is_valid else -1
    f["sopra_lo_scheletro_mm2"] = round(sv, 2)
    OUT.append(f)
    print(
        "%-26s area %8.1f valido %s  %-15s grafite %.2f  sovrapposto allo scheletro %.2f"
        % (i, p.area, p.is_valid, f["classe"], f["quota_grafite"], sv)
    )
PO = [poligono(f) for f in OUT]
print(
    "ambienti",
    len(OUT),
    "sovrapposti fra loro %.2f mm2"
    % sum(a.intersection(b).area for k, a in enumerate(PO) for b in PO[k + 1 :]),
)
json.dump(
    {
        "unita": "mm, assi del disegno, y in giu'",
        "nota": "solo il contorno dell'ambiente: ombre, luci e arredi sono delle zone. classe = grafite prevalente",
        "forme": OUT,
    },
    open(R + "/vector/model/ambienti.json", "w", encoding="utf8"),
    indent=1,
    ensure_ascii=False,
)
X0, Y0, X1, Y1 = progetto("checks.rooms_window_mm")
k = 1800 / (X1 - X0)
q = 2
a = np.full((int((Y1 - Y0) * k) * q, 1800 * q, 3), 255, np.uint8)
T = lambda r: np.round((np.array(r) - (X0, Y0)) * k * q * 16).astype(np.int32)
for j, f in enumerate(OUT):
    c = cv2.cvtColor(np.uint8([[[(j * 67) % 180, 85, 235]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    r = [T(anelli(f)[0])]
    cv2.fillPoly(a, r, c, cv2.LINE_AA, 4)
    cv2.polylines(a, r, True, [int(v * 0.55) for v in c], 2, cv2.LINE_AA, 4)
for f in D["terreno"] + D["sezionati_in_legno"] + D["forme"]:
    r = [T(anelli(f)[0])]
    cv2.fillPoly(
        a,
        r,
        {"terreno": (225, 228, 236), "legno": (190, 220, 238)}.get(f["classe"], (205, 200, 244)),
        cv2.LINE_AA,
        4,
    )
    cv2.polylines(a, r, True, (90, 90, 110), 1, cv2.LINE_AA, 4)
a = cv2.resize(a, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA)
le = np.full((112, 1800, 3), 255, np.uint8)
for j, (f, p) in enumerate(zip(OUT, PO), 1):
    c = p.representative_point()
    w = cv2.getTextSize(str(j), 0, 0.5, 1)[0][0]
    cv2.putText(
        a,
        str(j),
        (int((c.x - X0) * k - w / 2), int((c.y - Y0) * k + 5)),
        0,
        0.5,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        le,
        "%d  %s" % (j, f["id"][4:].replace("_", " ")),
        (12 + ((j - 1) // 5) * 360, 18 + ((j - 1) % 5) * 20),
        0,
        0.42,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
a = np.vstack([a, le])
cv2.imwrite(R + "/checks/11d_ambienti.jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 88])
