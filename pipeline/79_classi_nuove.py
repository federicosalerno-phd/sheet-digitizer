"""Colour classes that the twin sheet does not have: measured on the mosaic inside the boxes of classes.new (project.json), with the same criterion as 73_zona_pilota.py.

Usage: 79_classi_nuove.py      reads work/zone60/edificio (33_zona.py, 16 px/mm), writes vector/model/classi_nuove.json (which 78_tavolozza.py adds to the palette) and work/classi_nuove_misure.json
Mode "pigmento": hatched pastel, median of the pixels beyond the given percentile, counted along the hue that separates the class from the paper; "verso_ab" = imposed direction (a, b), for strokes that are a minority in the box (like the glass in the twin sheet); mode "mediana": flat field. The k-means on the patches of the roof tiles (classes.new_groups) are only printed: they do not give clear groups, because the hatching mixes them, and the colours of the roof tiles are read tile by tile.
A class with "colore" and without boxes was read elsewhere (coppo_canale: 288 pan tiles, tile by tile) and passes as it is.
Boxes [x, y, width, height] in mm of the drawing, away from stains, wave shadows and glare.
"""

import importlib.util, os, sys, json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def mod(n, f):
    sp = importlib.util.spec_from_file_location(
        n, os.path.join(os.path.dirname(os.path.abspath(__file__)), f)
    )
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


t60 = mod("t60", "60_testi.py")
np, cv2 = t60.np, t60.cv2
from comune import progetto

R = t60.RAD
Z = t60.Zona(os.path.join(R, "work/zone60/edificio"))
T = json.load(open(R + "/work/pilota/tavolozza_letta.json", encoding="utf8"))["classi"]
esa = lambda v: "#%02x%02x%02x" % tuple(int(round(float(c))) for c in v[::-1])
bgr = lambda h: np.array([int(h[i : i + 2], 16) for i in (5, 3, 1)], np.float32)
carta = bgr(T["carta"])
lab = lambda u: cv2.cvtColor((np.atleast_2d(u)[None] / 255).astype(np.float32), cv2.COLOR_BGR2LAB)[0]
de = lambda a, b: float(np.linalg.norm(lab(a) - lab(b)))


def pixel(b):
    return Z.taglia((b[0], b[1], b[0] + b[2], b[1] + b[3]), 16).astype(np.float32)


# the paper around the building is not that of the whole sheet: each class is brought to the paper of the
# palette with the ratio between the two papers
C = np.concatenate([pixel(b).reshape(-1, 3) for b in progetto("classes.new_paper")])
cl = np.median(C, 0)
k = carta / cl
print("carta attorno all'edificio", esa(cl), "tavolozza", T["carta"], "rapporto", np.round(k, 3))
O, M = {}, {}


def pigmento(q, p, v=None):
    d = lab(q)[:, 1:] - lab(carta)[:, 1:]
    d = d @ (np.median(d, 0) if v is None else np.float32(v))
    return np.median(q[d >= np.percentile(d, p)], 0)


for n, v in progetto("classes.new").items():
    if "colore" in v:
        O[n] = v["colore"]
        print("%-20s letto altrove %s" % (n, v["colore"]))
        continue
    q = np.concatenate([pixel(b).reshape(-1, 3) for b in v["boxes"]]) * k
    m = np.median(q, 0)
    c = pigmento(q, v["percentile"], v.get("verso_ab")) if v["modo"] == "pigmento" else m
    pr = [
        esa(
            (
                pigmento(pixel(b).reshape(-1, 3) * k, v["percentile"], v.get("verso_ab"))
                if v["modo"] == "pigmento"
                else np.median(pixel(b).reshape(-1, 3) * k, 0)
            )
        )
        for b in v["boxes"]
    ]
    M[n] = dict(
        che_cosa=v["che_cosa"],
        modo=v["modo"],
        mediana=esa(m),
        colore=esa(c),
        mm2=round(len(q) / 256, 1),
        riquadri=pr,
        dalla_carta=round(de(c, carta), 1),
        vicina=min((round(de(c, bgr(h)), 1), z) for z, h in T.items() if z != "carta"),
    )
    print(
        "%-20s mediana %s  colore %s  dE carta %.1f  piu' vicina %s  riquadri %s"
        % (n, esa(m), esa(c), M[n]["dalla_carta"], M[n]["vicina"], pr)
    )
    if v.get("tieni", True):
        O[n] = esa(c)
g = progetto("classes.new_groups")
q = (
    np.concatenate(
        [
            cv2.resize(
                cv2.GaussianBlur(pixel(b), (0, 0), 3), None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA
            ).reshape(-1, 3)
            for b in g["boxes"]
        ]
    )
    * k
)
L = lab(q).astype(np.float32)
cv2.setRNGSeed(1)
for K in range(2, 8):
    s, e, ce = cv2.kmeans(L, K, None, (3, 100, 0.01), 8, cv2.KMEANS_PP_CENTERS)
    D = np.linalg.norm(L[:, None] - ce[None], axis=2)
    D2 = np.sort(D, 1)
    print(
        "   gruppi",
        K,
        "scarto medio %.2f  nettezza %.2f" % (D2[:, 0].mean(), np.mean(1 - D2[:, 0] / D2[:, 1])),
        [
            (esa(np.median(q[e[:, 0] == i], 0)), round(float((e == i).mean()), 3))
            for i in np.argsort(-ce[:, 0])
        ],
    )
json.dump(
    dict(carta_attorno=esa(cl), rapporto=k.tolist(), classi=M),
    open(R + "/work/classi_nuove_misure.json", "w", encoding="utf8"),
    ensure_ascii=False,
    indent=1,
)
json.dump(
    dict(
        nota="scritta da pipeline/79_classi_nuove.py: colori letti sul mosaico, riportati alla carta della tavolozza",
        classi=O,
    ),
    open(R + "/" + progetto("classes.new_file"), "w", encoding="utf8"),
    ensure_ascii=False,
    indent=1,
)
print(O)
