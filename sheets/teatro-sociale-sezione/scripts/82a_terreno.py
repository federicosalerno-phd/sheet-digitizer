"""Ground as a shaded field without a contour, plus the ground line in a single piece -> entries of
vector/model/unione/correzioni.json (group "terreno").

Usage: 82a_terreno.py
On the sheet the pink follows the profile of the ground and fades out in about 26-30 mm (30 is used): red minus
green read on the mosaic is 19-23 at the edge and 13-14, that is paper, 25-28 mm below.
One shape per stretch: linear gradient where the edge is straight, radial at the corners. Where the ground turns
around the pit: quarter circle centred on the corner, pink at the centre. Solid corner of the ground: square of
side 30 with the centre of the gradient on the inner corner, paper at the centre and full pink beyond the radius.
The block behind the back wall lies entirely beyond the radius, so it is an even pink, as on the sheet.
"morbido": 82_unione.py reaches the paper with zero slope, mixing the two finished colours (accent already
applied), so no edge remains. Along shared sides two neighbouring stretches give the same colour; the first one
runs S further under the second, so that antialiasing leaves no thread of paper.
"""

import sys, json, os, numpy as np, cv2, importlib.util

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "pipeline",
    ),
)
from tavola import R, METODO

s = importlib.util.spec_from_file_location("elementi", METODO + "/70_elementi.py")
E = importlib.util.module_from_spec(s)
s.loader.exec_module(E)
from comune import SCARTO

D = 30.0
# pit, block behind the back wall, floor of the stalls, bottom of the pit, floor on the right
S = 0.4
x0, x1 = 860.63, 897.32
f0 = 686.41
ys, yf, yd = 645.97, 673.06, 630.34
ar = [
    ["L", 172.9, 635.75],
    ["A", 175.3454, 631.1508, 5.2089, 1, 172.2913, 635.3704],
    ["A", 172.7041, 634.8, 0.7041, 1, 172.0, 634.8],
    ["L", 172.0, 634.31],
]
arco = lambda cx, cy, x, y: ["A", cx, cy, D, 1, x, y]
sx, dx = 122.0, 926.0  # centres of the two quarter circles in which the ground fades out at the ends
# name, contour (points, or commands), three points with the value of t (0 at the edge, 1 where the paper is
# back)
LINEARI = [
    (
        "marciapiede",
        [
            (sx, 640.77),
            (143.15, 641.3),
            (143.15, 637.76),
            (172.9, 637.76),
            *ar,
            (172.95 + S, 634.31),
            (172.95 + S, 636 + D),
            (sx, 640.4 + D),
        ],
        [(sx, 640.4, 0), (172.95, 636, 0), (sx, 640.4 + D, 1)],
    ),
    (
        "atrio",
        [(172.95, 634.31), (334.03 + S, 634.31), (334.03 + S, 634.31 + D), (172.95, 636 + D)],
        [(172.95, 636, 0), (334.03, 634.31, 0), (334.03, 634.31 + D, 1)],
    ),
    (
        "corridoi",
        [
            (334.03, 634.31),
            (404.04, 636.62),
            (404.04 + S, 636.62),
            (404.04 + S, 636.62 + D),
            (334.03, 634.31 + D),
        ],
        [(334.03, 634.31, 0), (404.04, 636.62, 0), (404.04, 636.62 + D, 1)],
    ),
    (
        "ingresso alla platea",
        [(404.04, 636.62), (438.02 + S, 636.65), (438.02 + S, 636.62 + D), (404.04, 636.62 + D)],
        [(404.04, 636.62, 0), (438.02, 636.62, 0), (438.02, 636.62 + D, 1)],
    ),
    (
        "platea inclinata",
        [(438.02, 636.62), (596.02, ys), (596.02 + S, ys), (596.02 + S, ys + D), (438.02, 636.62 + D)],
        [(438.02, 636.62, 0), (596.02, ys, 0), (596.02, ys + D, 1)],
    ),
    (
        "boccascena",
        [(596.02, ys), (f0 - D + S, ys), (f0 - D + S, ys + D), (596.02, ys + D)],
        [(596.02, ys, 0), (f0, ys, 0), (596.02, ys + D, 1)],
    ),
    (
        "sotto la fossa",
        [(f0 - S, yf), (x0 + S, yf), (x0 + S, yf + D), (f0 - S, yf + D)],
        [(f0, yf, 0), (x0, yf, 0), (x0, yf + D, 1)],
    ),
    (
        "dietro il muro di fondo, fianco della fossa",
        [(x0, yd + D - S), (x0 + D, yd + D - S), (x0 + D, yf + S), (x0, yf + S)],
        [(x0, yd, 0), (x0, yf, 0), (x0 + D, yf, 1)],
    ),
    (
        "piano a destra",
        [(x0 + D - S, yd), (dx + S, yd), (dx + S, yd + D), (x0 + D - S, yd + D)],
        [(x1, yd, 0), (dx, yd, 0), (dx, yd + D, 1)],
    ),
]
RADIALI = [  # name, centre, colour at the centre, contour
    (
        "coda a sinistra",
        (sx, 640.4),
        "filo",
        [
            (sx, 640.4),
            (sx + S, 640.79),
            (sx + S, 640.4 + D),
            (sx, 640.4 + D),
            arco(sx, 640.4, sx - D, 640.4),
            (sx - D, 640.01),
            (99.5, 640.2),
            (sx, 640.77),
        ],
    ),
    (
        "angolo del boccascena",
        (f0 - D, ys + D),
        "carta",
        [(f0 - D, ys), (f0, ys), (f0, yf + S), (f0 - D, yf + S)],
    ),
    ("angolo della fossa a sinistra", (f0, yf), "filo", [(f0, yf), (f0, yf + D), arco(f0, yf, f0 - D, yf)]),
    ("angolo della fossa a destra", (x0, yf), "filo", [(x0, yf), (x0 + D, yf), arco(x0, yf, x0, yf + D)]),
    (
        "angolo dietro il muro di fondo",
        (x0 + D, yd + D),
        "carta",
        [(x0, 610.99), (x1, 610.99), (x1, yd + S), (x0 + D, yd + S), (x0 + D, yd + D), (x0, yd + D)],
    ),
    ("coda a destra", (dx, yd), "filo", [(dx, yd), (dx + D, yd), arco(dx, yd, dx, yd + D)]),
]
PROFILO = [
    ["M", 99.5, 640.2],
    ["L", 143.15, 641.3],
    ["L", 143.15, 637.76],
    ["L", 172.9, 637.76],
    *ar,
    *[
        ["L", *p]
        for p in (
            (334.03, 634.31),
            (404.04, 636.62),
            (438.02, 636.62),
            (596.02, 645.97),
            (686.41, 645.97),
            (686.41, 673.06),
            (x0, 673.06),
            (x0, 610.99),
            (x1, 610.99),
            (x1, 630.34),
            (951.75, 630.34),
        )
    ],
]


def salva(U, J):
    with open(U + ".n", "w", encoding="utf8") as f:
        json.dump(J, f, ensure_ascii=False, indent=1)
    os.replace(U + ".n", U)


def comandi(c):
    o = [q if isinstance(q, list) else ["L", round(q[0], 3), round(q[1], 3)] for q in c]
    return [["M", *o[0][1:]], *o[1:], ["Z"]]


# colour at the edge: median between 1 and 4 mm below the profile, along the horizontal stretches; paper of
# the class at the bottom
I = cv2.imread(R + "/work/disegno_colore.png")
P = [
    I[
        int((y + (SCARTO[1] + 1)) * 10) : int((y + (SCARTO[1] + 4)) * 10),
        int((a + SCARTO[0]) * 10) : int((b + SCARTO[0]) * 10),
    ].reshape(-1, 3)
    for a, b, y in (
        (180, 330, 634.31),
        (600, 680, 645.97),
        (690, 855, 673.06),
        (864, 894, 610.99),
        (900, 945, 630.34),
    )
]
filo = E.esa(np.median(np.concatenate(P), 0))
print("terreno al filo", filo, [E.esa(np.median(p, 0)) for p in P])
carta = E.leggi(R + "/vector/model/tavolozza.json")["versioni"]["foglio"]["classi"]["carta"]
V = []


def lineare(T):
    A = np.array([(x, y, 1.0) for x, y, _ in T])
    a, b, e = np.linalg.solve(A, [t for *_, t in T])
    g = np.array([a, b])
    p = np.array(T[0][:2])
    q = p + g / (g @ g)
    return dict(
        asse="linea",
        da=[[round(float(v), 3) for v in p], filo],
        a=[[round(float(v), 3) for v in q], carta],
        morbido=True,
        versione="foglio",
    )


def radiale(c, centro):
    return dict(
        tipo="radiale",
        cx=c[0],
        cy=c[1],
        r=D,
        fermi=[[0, filo], [1, carta]] if centro == "filo" else [[0, carta], [1, filo]],
        morbido=centro,
        versione="foglio",
    )


TUTTI = (
    [(n, c, radiale(o, k)) for n, o, k, c in RADIALI if k == "carta"]
    + [(n, c, lineare(T)) for n, c, T in LINEARI]
    + [(n, c, radiale(o, k)) for n, o, k, c in RADIALI if k == "filo"]
)
for i, (n, c, g) in enumerate(TUTTI):
    V.append(
        dict(
            azione="aggiungi",
            gruppo="terreno",
            perche="terreno sfumato, senza penna",
            forma=dict(
                id="unione-terreno-%02d" % i,
                tipo="terreno",
                nome="terreno, " + n,
                classe="terreno",
                z=50,
                penna=None,
                contorno=comandi(c),
                fori=[],
                gradiente=g,
            ),
        )
    )
V.append(
    dict(
        azione="aggiungi",
        gruppo="terreno",
        perche="linea di terra in un pezzo solo, dai due tratti di z13 e z14 e dal profilo dello scheletro",
        forma=dict(
            id="unione-linea-di-terra",
            tipo="linea di terra",
            nome="linea di terra",
            classe=None,
            z=60,
            penna="sezione",
            contorno=PROFILO,
            fori=[],
            aperta=True,
        ),
    )
)
U = R + "/vector/model/unione/correzioni.json"
J = E.leggi(U)
J["voci"] = [v for v in J["voci"] if v.get("gruppo") != "terreno"] + V
salva(U, J)
U = R + "/vector/model/unione/esclusi.json"
J = E.leggi(U)


def riq0(z, n):
    S = E.leggi(
        R + ("/vector/model/scheletro.json" if z == "scheletro" else "/vector/model/zone/%s.json" % z)
    )
    q = next(q for k in ("forme", "sezionati_in_legno", "terreno") for q in S.get(k, []) if q["nome"] == n)
    P = E.appiana(E.da_comune(q["contorno"]), 0.5)
    return [round(float(v), 2) for v in (*P.min(0), *P.max(0))]


J["voci"] = [v for v in J["voci"] if v.get("gruppo") != "terreno"] + [
    dict(
        gruppo="terreno",
        zona=z,
        nome=n,
        riq=riq0(z, n),
        perche="terreno e linea di terra rifatti dall'unione (82a_terreno.py)",
    )
    for z, n in (
        ("scheletro", "terreno sezionato sotto marciapiede, atrio, platea e sottopalco"),
        ("z13", "linea di terra"),
        ("z14", "terreno a sinistra, sfumato"),
        ("z14", "linea di terra"),
    )
]
salva(U, J)
