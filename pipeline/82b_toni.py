"""Single scale of the graphites: every field takes the step nearest to the tone read on the sheet.

Usage: 82b_toni.py
Reads: work/unione/toni_letti.json (82_unione.py --toni). Writes: vector/model/unione/toni.json, applied by
82_unione.py
Rules: 1) flat fields of the same type and class in the same zone have a single tone (median weighted by area),
unless the readings differ by more than a step and a half; 2) gradients: straight line on the medians of the bands
read, both ends on a step; 3) a flat field becomes a gradient only if it is larger than 40 mm2 and the bands go down
or up regularly by at least two steps; 4) fields too small to be read: the step of their class.
"""

import sys, json, os, collections, importlib.util, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

s = importlib.util.spec_from_file_location("unione", METODO + "/82_unione.py")
U = importlib.util.module_from_spec(s)
s.loader.exec_module(U)
E = U.E
M = U.applica(U.carica([]), [], toni=False)
LET = E.leggi(R + "/work/unione/toni_letti.json")
rgb = lambda h: np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], float)
from comune import progetto

PASSI = list(progetto("greys.steps"))  # mean brightness (R + G + B) / 3 on the sheet; the paper is 201
flat = [r for r in LET if r["classe"].startswith("grafite")]
W = np.array([r["mm2"] for r in flat])
Lz = np.array([r["L"] for r in flat])
C = np.array([rgb(r["mediana"]) for r in flat])
# no graphite field, or only one (test of the chain): the scale stays the usual one, only the read tone is
# missing
if len({round(float(v)) for v in Lz}) < 2:
    print("campi a grafite letti:", len(flat), "- resta la sola scala")
# hue: line between the colours read (R-G and G-B as functions of brightness), weighted by area: all the steps
# belong to the same pencil
C = C.reshape(-1, 3)
m = C.mean(1)
p1, p2 = [
    np.polyfit(m, v, 1, w=np.sqrt(W)) if len({round(float(t)) for t in Lz}) > 1 else np.zeros(2)
    for v in (C[:, 0] - C[:, 1], C[:, 1] - C[:, 2])
]


def tinta(l):
    a, b = np.polyval(p1, l), np.polyval(p2, l)
    g = l - (a - b) / 3
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in (g + a, g, g - b))


# a step rounded to 8 bits changes hue by one level and the accent enlarges it: the nearby hexadecimal is
# chosen that, in the main version, falls on the same warm hue for all the steps
# CONTRASTO: ratio between a step and the paper in the finished drawing = 1 - (1 - ratio read on the sheet) *
# CONTRASTO. At 1 the ratios are those read (without this line the factor of the version lightens the neutral
# greys more than the paper and the drawing loses 3-4%); above 1 the whole scale goes down together, order and
# proportions do not change: a flat fill has no pencil grain, which on the sheet makes the fields look darker
# than their median
CONTRASTO = float(os.environ.get("CONTRASTO", 1.5))
CARTA_F = rgb(M["tavolozza"]["versioni"]["foglio"]["classi"]["carta"]).mean()
VP = M["tavolozza"]["versioni"]["seppia_leggera"]
CARTA_V = rgb(VP["classi"]["carta"]).mean()
KV = np.array(VP["fattore"])


def gradino(l):
    f = U.campitura(M, "seppia_leggera")
    q = CARTA_V * (1 - (1 - l / CARTA_F) * CONTRASTO)
    c = np.round((q + np.array([1.7, 0.2, -1.9])) / KV).astype(int)
    L = []
    for d in np.ndindex(5, 5, 5):
        k = "#%02x%02x%02x" % tuple(c + np.array(d) - 2)
        r, g, b = rgb(f(k))
        L.append((abs((r - g) - 2.6) + abs((g - b) - 5.0) + 0.5 * abs((r + g + b) / 3 - q), k))
    return min(L)[1]


SC = [dict(nome="grafite_%d" % (i + 1), L=l, letto=tinta(l), foglio=gradino(l)) for i, l in enumerate(PASSI)]
print([(q["nome"], q["foglio"]) for q in SC])
passo = lambda l: 0 if l > 193.5 else int(np.argmin([abs(l - p) for p in PASSI])) + 1  # 0 = paper
F = {q["n"]: q for q in M["forme"]}
V = []
gr = collections.defaultdict(list)
fatti = set()
rend = lambda k: "carta" if k == 0 else "grafite_%d" % k


def dove(r):
    k = r["chiave"]
    q = M["prototipi"][k[1]]["forme"][k[2]] if k[0] == "p" else None
    return (
        dict(prototipo=k[1], nome=q["nome"], riq=[round(v, 2) for v in U.riq(q)])
        if q
        else dict(zona=F[k[1]]["zona"], nome=F[k[1]]["nome"], riq=[round(v, 2) for v in U.riq(F[k[1]])])
    )


for r in LET:
    if not r["classe"].startswith("grafite"):
        continue
    k = tuple(r["chiave"])
    q = F[k[1]] if k[0] == "f" else M["prototipi"][k[1]]["forme"][k[2]]
    g = q.get("gradiente")
    if g and "fasce_" + g["asse"] in r:
        x, y = np.array(r["pos_" + g["asse"]]), np.array(r["fasce_" + g["asse"]])
        a, b = np.polyfit(x, y, 1)
        e = [passo(a * g[h][0] + b) for h in ("da", "a")]
    elif g:
        e = [passo(rgb(g[h][1]).mean()) for h in ("da", "a")]
    else:
        e = None
        for ax in "yx":
            if r["mm2"] > 40 and "fasce_" + ax in r:
                x, y = np.array(r["pos_" + ax]), np.array(r["fasce_" + ax])
                if abs(np.corrcoef(x, y)[0, 1]) > 0.85 and abs(y[:2].mean() - y[-2:].mean()) >= 18:
                    a, b = np.polyfit(x, y, 1)
                    e = [passo(a * v + b) for v in (x[0], x[-1])]
                    g = dict(asse=ax, da=[float(x[0])], a=[float(x[-1])])
                    r["nuova"] = True
                    break
        if e is None:
            gr[(r["zona"], q["tipo"], r["classe"], k[0] == "p")].append(r)
            continue
    if e[0] == e[1]:
        V.append(dict(**dove(r), prima=r["classe"], letto=r["L"], classe=rend(e[0])))
    else:
        V.append(
            dict(
                **dove(r),
                prima=r["classe"],
                letto=r["L"],
                sfuma=dict(asse=g["asse"], da=[g["da"][0], rend(e[0])], a=[g["a"][0], rend(e[1])]),
                **({"nuova": True} if r.get("nuova") else {}),
            )
        )
    fatti.add(k)
# greys.glass_by_level: the glass has levels measured pane by pane (vector/model/vetri.json): a single tone
# per level over all zones, always in order and never two levels on the same step
VE = collections.defaultdict(list)
for k in [k for k in gr if progetto("greys.glass_by_level") and k[1] == "grafite sul vetro"]:
    VE[k[2]] += gr.pop(k)
pv = {c: float(np.average([r["L"] for r in L], weights=[r["mm2"] for r in L])) for c, L in VE.items()}
g0 = 9
for c in sorted(pv, key=pv.get):
    g0 = min(passo(pv[c]), g0 - 1)
    print("vetri", c, "letto %.0f" % pv[c], rend(g0))
    for r in VE[c]:
        V.append(dict(**dove(r), prima=c, letto=r["L"], classe=rend(g0)))
        fatti.add(tuple(r["chiave"]))
for (z, t, c, p), L in gr.items():
    l = np.array([r["L"] for r in L])
    w = np.array([r["mm2"] for r in L])
    o = np.argsort(l)
    med = l[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)]
    for r in L:
        V.append(
            dict(
                **dove(r),
                prima=r["classe"],
                letto=r["L"],
                classe=rend(passo(med if abs(r["L"] - med) <= 15 else r["L"])),
            )
        )
        fatti.add(tuple(r["chiave"]))
J = dict(
    contrasto=CONTRASTO,
    nota="gradini della grafite per campo, scritti da pipeline/82b_toni.py dalle letture sul foglio; 'classe' piatta o 'sfuma' fra due gradini",
    scala=SC,
    predefiniti={"grafite_chiara": "grafite_2", "grafite_media": "grafite_4", "grafite_scura": "grafite_6"},
    campi=V,
)
U.scrivi(U.U + "toni.json", J)
c = collections.Counter(v.get("classe") or "sfumatura" for v in V)
print(
    len(V),
    "campi:",
    dict(c),
    "| sfumature nuove:",
    [(v["nome"], v["sfuma"]) for v in V if v.get("nuova") and "nome" in v],
)
d = [
    (
        abs(PASSI[int(v["classe"][-1]) - 1] - v["letto"]),
        v.get("nome") or v["prototipo"],
        v["classe"],
        v["letto"],
    )
    for v in V
    if v.get("classe", "").startswith("graf")
]
print(
    "scarto dal letto: mediana %.1f, oltre 10: %d"
    % (np.median([q[0] for q in d] or [0]), sum(q[0] > 10 for q in d))
)
