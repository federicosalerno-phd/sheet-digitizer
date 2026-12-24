"""Unified colour classes: table declared below, colour measured on the sheet (median of the interior pixels of all
the shapes of the class, over all the zones).

Usage: 82c_classi.py
Writes: vector/model/unione/classi.json, checks/20_classi.jpg
The timbers lie on a single scale between the paper and the timber of the palette: read one by one they are almost
paper, tinted pink by the nearby lines, and came out rosy instead of yellow. Coloured pastels: the colour is the
pigment, that is the median of the more saturated half of the pixels; saturation is counted after dividing by the
paper, otherwise a light blue on yellow paper looks like the least saturated pixel. The ochre timber is the one of
the shared palette, confirmed by the median read (#bba78d). Paper, glass, pencil, cut timber and ground keep the
colour of the shared palette.
"""

import json, os, sys, collections, importlib.util, numpy as np, cv2

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = importlib.util.spec_from_file_location("unione", R + "/pipeline/82_unione.py")
U = importlib.util.module_from_spec(s)
s.loader.exec_module(U)
E = U.E
from PIL import Image, ImageDraw, ImageFont

UNI = {  # unified class: (what it is, [zone:class])
    "legno_chiaro": (
        "Orditura del tetto, trave di colmo, panche",
        ["z07:legno_chiaro", "z07:legno", "z15:legno_chiaro", "z08:legno_panca"],
    ),
    "legno_medio": (
        "Capriata, travi tagliate, ballatoi, sottopalco",
        [
            "scheletro:legno",
            "z05:legno",
            "z12:legno",
            "z12:legno_chiaro",
            "z12:legno_giallo",
            "z13:legno_chiaro",
            "z08:ombra_sul_legno",
        ],
    ),
    "legno_ocra": ("Colonnine e lesene dei palchi, boccascena", ["z09:legno", "z11:legno_chiaro"]),
    "coppo": ("Coppi", ["z15:coppo", "z05:coppo"]),
    "mattoni": ("Mattoni in vista", ["z07:mattoni_in_vista"]),
    "marmo": ("Marmo dei gradini", ["z02:marmo"]),
    "boiserie": ("Rivestimento della platea", ["z10:boiserie"]),
    "zoccolo": ("Zoccolo della platea", ["z10:zoccolo_parete"]),
    "telaio": ("Telaio della porta di platea", ["z10:telaio_porta"]),
    "rosone_fondo": ("Fondo dei rosoni", ["z11:rosone_fondo"]),
    "rosone_petalo": ("Petali dei rosoni", ["z11:rosone_petalo"]),
    "inchiostro_seppia": ("Inchiostro della squadratura", ["z14:inchiostro_seppia"]),
}
# single scale of the timbers: share between the paper (0) and the timber of the palette (1); the brightness
# follows the reading, the hue is that of the timber
LEGNI = dict(legno_chiaro=0.32, legno_medio=0.58)
PASTELLI = (
    "cartiglio_azzurro",
    "rosetta_rosa",
    "fascia_verde",
    "poltrona_arancio",
    "parete_rosa",
    "linea_rossa",
)


def pigmento(p, carta, giu=50):
    """median of the most saturated pixels (BGR), counted relative to the paper and only on the side of the
    mean hue of the class
    """
    p = p.astype(np.float32)
    lab = lambda q: cv2.cvtColor(
        np.clip(q / carta, 0, 1.2)[None].astype(np.float32) / 1.2, cv2.COLOR_BGR2Lab
    )[0][:, 1:]
    v = lab(p)
    u = np.median(v, 0)
    u = u / (np.hypot(*u) + 1e-9)
    t = v @ u
    return E.esa(np.median(p[t >= np.percentile(t, giu)], 0))


def rispetto_carta(M, p):
    """hexadecimal of the sheet that, with factor and accent, shows in the main version the deviation from the
    paper read on the sheet, multiplied by the accent: a light pastel keeps its hue (the accent alone
    starts from grey and lights up the yellow of the paper)
    """
    V = M["tavolozza"]["versioni"]["seppia_leggera"]
    k = np.array(V["fattore"])[::-1]
    c = np.array(U.bgr(M["tavolozza"]["versioni"]["foglio"]["classi"]["carta"]), float)
    o = lambda q: np.array(E.oklab(np.clip(np.array(q, float) * k, 0, 255)))
    m = o(c) + (o(p) - o(c)) * np.array([1, V.get("accento", 1.0), V.get("accento", 1.0)])
    q = np.array(p, float)
    f = U.campitura(M, "seppia_leggera")
    t = np.array(E.da_oklab(m), float)
    for _ in range(60):
        q = np.clip(q + 0.5 * (t - np.array(U.bgr(f(E.esa(q))), float)) / k, 0, 255)
    return E.esa(q)


# first the measure with the colours of the zones
mappa = {k: n for n, (_, L) in UNI.items() for k in L}
vec = E.leggi(U.U + "classi.json")
U.scrivi(U.U + "classi.json", dict(mappa={}, unificate={}))
try:
    M = U.applica(U.carica([]), [], toni=False)
    o, G = U.misura_classi(M)
except Exception:
    U.scrivi(U.U + "classi.json", vec or {})
    raise
CARTA = np.array(U.bgr(M["tavolozza"]["versioni"]["foglio"]["classi"]["carta"]), np.float32)
let = {(r["zona"], r["classe"]): r for r in o}
P = collections.defaultdict(list)
uni = {}
for k, L in G.items():
    n = mappa.get(k[0] + ":" + k[1])
    if n:
        P[n] += L
for n, (t, L) in UNI.items():
    if not any(tuple(k.split(":")) in let for k in L):
        continue
    A = sum(len(v) for v in P[n])
    ad = [let[tuple(k.split(":"))]["adesso"] for k in L if tuple(k.split(":")) in let]
    mis = E.esa(np.median(np.concatenate(P[n]), 0)) if A >= 1000 else None
    if n in LEGNI:
        a_, b_ = (
            np.array(U.bgr(M["tavolozza"]["versioni"]["foglio"]["classi"][k]), float)
            for k in ("carta", "legno")
        )
        print("  ", n, "letto", mis, "meta' satura", pigmento(np.concatenate(P[n]), CARTA))
        mis = E.esa(a_ + (b_ - a_) * LEGNI[n])
    if n == "legno_ocra":
        mis = M["tavolozza"]["versioni"]["foglio"]["classi"]["legno"]
    uni[n] = dict(
        che_cosa=t,
        foglio=mis or (ad[0] if ad else "#ff00ff"),
        fonte=(
            "mediana di %.0f mm2 sul foglio" % (A / 100)
            if mis
            else "colore della zona: troppo sottile per misurarla"
        ),
    )
# on the sheet it is a rosy pastel: the median, mixed with the paper, turned orange with the accent
q = np.concatenate(P["rosone_fondo"]).astype(np.float32)
m_ = uni["rosone_fondo"]["foglio"]
q = q[q.mean(1) > 165]
r_ = (q[:, 2] - q[:, 1]) / q.mean(1)
q = q[r_ >= np.percentile(r_, 50)]
p_ = np.median(q, 0)
uni["rosone_fondo"].update(
    foglio=rispetto_carta(M, p_),
    fonte="pastello: meta' piu' rosa fuori dai fili bruni, %.0f mm2; mediana di tutto %s"
    % (len(q) / 100, m_),
)
print(
    "   rosone_fondo mediana",
    m_,
    "meta' rosa",
    uni["rosone_fondo"]["foglio"],
    "nella versione",
    U.campitura(M, "seppia_leggera")(uni["rosone_fondo"]["foglio"]),
)
prima = dict(M["tavolozza"]["versioni"]["foglio"]["classi"])
for n in PASTELLI:
    L = [v for k, v_ in G.items() if k[2] == n and k[0] != "z01" for v in v_]
    if not L:
        continue
    # the shared palette was already pigment (higher percentile, 73_zona_pilota.py): the more vivid of the two
    # is kept, counted relative to the paper
    nuovo = pigmento(np.concatenate(L), CARTA)
    viv = lambda h: float(
        np.hypot(
            *cv2.cvtColor(
                (np.array(U.bgr(h), np.float32) / CARTA / 1.2)[None, None].astype(np.float32),
                cv2.COLOR_BGR2Lab,
            )[0, 0, 1:]
        )
    )
    ten = viv(prima[n]) >= viv(nuovo)
    print(
        "  vivezza",
        n,
        "tavolozza",
        prima[n],
        round(viv(prima[n]), 1),
        "meta' satura",
        nuovo,
        round(viv(nuovo), 1),
    )
    uni[n] = dict(
        che_cosa="Pastello: pigmento",
        foglio=prima[n] if ten else nuovo,
        fonte="%s; meta' piu' satura su %.0f mm2: %s, tavolozza comune: %s"
        % (
            "tenuta la tavolozza, piu' viva" if ten else "meta' piu' satura",
            sum(map(len, L)) / 100,
            nuovo,
            prima[n],
        ),
        pastello=True,
    )
# pink: on the sheet it is a salmon. The colour is chosen in the main version: hue and lightness as read (cut
# walls, a flat watercolour: median of the whole field; pink wall, pastel: the pinker half), chroma of the
# pinkest tenth; then it goes back to the sheet dividing by the factor
VP = M["tavolozza"]["versioni"]["seppia_leggera"]
KV = np.array(VP["fattore"])[::-1]


def lch(c):
    L_, a_, b_ = E.oklab(c)
    return float(L_), float(np.hypot(a_, b_)), float(np.degrees(np.arctan2(b_, a_)) % 360)


for n, q in (("sezione", 0), ("parete_rosa", 50)):
    p = np.concatenate([v for k, v_ in G.items() if k[2] == n and k[0] != "z01" for v in v_])
    L_, _, h_ = lch(np.array(U.bgr(pigmento(p, CARTA, q))) * KV)
    C_ = lch(np.array(U.bgr(pigmento(p, CARTA, 90))) * KV)[1]
    fg = E.esa(
        np.clip(E.da_oklab([L_, C_ * np.cos(np.radians(h_)), C_ * np.sin(np.radians(h_))]) / KV, 0, 255)
    )
    let_ = E.esa(np.median(p, 0))
    fin = lch(E.accenta(np.clip(np.array(U.bgr(fg)) * KV, 0, 255), VP))
    fo = lch(U.bgr(let_))
    fv = lch(np.array(U.bgr(let_)) * KV)
    print(
        "  rosa %s: foglio %s C %.4f h %.0f | foglio nella versione C %.4f h %.0f | classe era %s, ora %s | con accento L %.3f C %.4f h %.0f, croma / foglio nella versione %.2f"
        % (n, let_, fo[1], fo[2], fv[1], fv[2], prima[n], fg, *fin, fin[1] / fv[1])
    )
    uni[n] = dict(
        che_cosa="Rosa salmone: tinta letta, croma del pigmento",
        foglio=fg,
        fonte="mediana letta %s; nella tavolozza era %s" % (let_, prima[n]),
        pastello=True,
    )
U.scrivi(
    U.U + "classi.json",
    dict(
        nota="scritta da pipeline/82c_classi.py; colori letti sul foglio, le altre versioni si ricavano con i fattori di tavolozza.json",
        mappa=mappa,
        unificate=uni,
    ),
)
# ---- sheet: real sample, present colours by zone, unified colour
F = U.piatte(M)
et, D = U.interni(F)
im = U.foglio_casa()
ft = lambda n: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", n)
fa = np.array(M["tavolozza"]["versioni"]["seppia_leggera"]["fattore"])
rgb = lambda h: tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))
idx = collections.defaultdict(list)
for i, q in enumerate(F):
    if q["classe0"]:
        idx[(q["zona"], q["classe0"])].append(i)
base = [
    c
    for c in M["tavolozza"]["versioni"]["foglio"]["classi"]
    if c not in ("legno", "grafite_chiara", "grafite_media", "grafite_scura")
]
T = E.leggi(U.U + "toni.json")
gz = collections.defaultdict(list)
righe = [(n, t, L, uni[n]["foglio"]) for n, (t, L) in UNI.items() if n in uni] + [
    (
        c,
        "Pigmento: metà più satura dei pixel" if c in uni else "Tavolozza comune, invariata",
        sorted({z + ":" + c for (z, k) in idx if k == c}),
        uni[c]["foglio"] if c in uni else M["colori"][c],
    )
    for c in base
]


def campione(L):
    v = [i for k in L for i in idx.get(tuple(k.split(":")), [])]
    if not v:
        return None
    m = np.isin(et, v)
    d = np.where(m, D, 0)
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    r = max(4, min(30, int(d[y, x])))
    return im[max(0, y - r) : y + r, max(0, x - r) : x + r]


X = Image.new("RGB", (1800, 90 + 74 * len(righe) + 130), "white")
d = ImageDraw.Draw(X)
d.text((20, 14), "Classi di colore unificate", (30, 30, 30), font=ft(26))
for x, t in (
    (20, "Classe"),
    (470, "Campione del foglio"),
    (650, "Colore di adesso, zona per zona (sotto: letto sul foglio)"),
    (1450, "Unificato, foglio"),
    (1620, "Unificato, seppia 0,40"),
):
    d.text((x, 58), t, (110, 110, 110), font=ft(16))
y = 88
for n, t, L, h in righe:
    d.text((20, y + 8), n.replace("_", " ").capitalize(), (30, 30, 30), font=ft(19))
    d.text((20, y + 34), t[:62], (120, 120, 120), font=ft(14))
    c = campione(L)
    if c is not None:
        X.paste(
            Image.fromarray(
                cv2.resize(
                    c, (150, 60), interpolation=cv2.INTER_CUBIC if c.shape[1] < 150 else cv2.INTER_AREA
                )[..., ::-1]
                if abs(c.shape[1] - c.shape[0]) > 9999
                else cv2.resize(c[: max(2, int(c.shape[0] * 0.4))], (150, 60), interpolation=cv2.INTER_CUBIC)[
                    ..., ::-1
                ]
            ),
            (470, y),
        )
    x = 650
    w = min(98, 780 // max(1, len(L)))
    for k in L:
        r = let.get(tuple(k.split(":")))
        if not r:
            continue
        d.rectangle((x, y, x + w - 6, y + 28), fill=rgb(r["adesso"]))
        d.rectangle((x, y + 29, x + w - 6, y + 44), fill=rgb(r["letto"]) if r["letto"] else (255, 255, 255))
        d.text(
            (x, y + 45),
            r["zona"].replace("scheletro", "schel.").replace("pilota_a", "pil. a"),
            (120, 120, 120),
            font=ft(13),
        )
        x += w
    d.rectangle((1450, y, 1600, y + 60), fill=rgb(h))
    d.rectangle((1620, y, 1770, y + 60), fill=tuple(int(min(255, v * f)) for v, f in zip(rgb(h), fa)))
    y += 74
d.text((20, y + 8), "Scala della grafite", (30, 30, 30), font=ft(19))
d.text((20, y + 34), "Otto gradini, tinta letta sul foglio", (120, 120, 120), font=ft(14))
for i, q in enumerate(T["scala"] if T else []):
    d.rectangle((470 + i * 162, y, 470 + i * 162 + 152, y + 50), fill=rgb(q["foglio"]))
    d.rectangle(
        (470 + i * 162, y + 50, 470 + i * 162 + 152, y + 90),
        fill=tuple(int(min(255, v * f)) for v, f in zip(rgb(q["foglio"]), fa)),
    )
    d.text(
        (470 + i * 162, y + 94),
        "%d: %d campi"
        % (i + 1, sum(v.get("classe") == q["nome"] or q["nome"] in str(v.get("sfuma")) for v in T["campi"])),
        (120, 120, 120),
        font=ft(14),
    )
X.save(R + "/checks/20_classi.jpg", quality=92)
for n, q in uni.items():
    print(
        n,
        q["foglio"],
        q["fonte"],
        [
            (k, let[tuple(k.split(":"))]["adesso"], let[tuple(k.split(":"))]["letto"])
            for k in UNI.get(n, (0, []))[1]
            if tuple(k.split(":")) in let
        ],
    )
