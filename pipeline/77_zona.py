"""Single driver of a zone: builds, measures, writes model and SVG, checks in Chrome, saves the sheets.

Usage: 77_zona.py NAME [LABEL] [--due] [--versione foglio|carta_bianca|seppia_leggera] [--zoom X0,Y0,X1,Y1 ...]
Reads:  vector/zones/NAME.py (RIQ, costruisci(E)); the view of the zone is rendered if it is missing or does
        not cover RIQ (16 px/mm, 1-2 minutes)
Writes: vector/model/zone/NAME.json, NAME_prototipi.json; out/zone/NAME.svg; checks/NAME_a.jpg (sheet, vector,
        contours; NAME_a2.jpg ... for a large zone), checks/NAME.jpg (final sheet); in work/zone/NAME:
        misure.json, manca.jpg (in red the ink without an edge nearby), giro_LABEL.jpg
--zoom  three enlarged panels only, in zoom.jpg, without measures or Chrome
Exits with code 1 on an ERROR (contour that crosses itself, group not merged, different prototype with the
same name).
"""

import sys, os, json, math, glob, argparse, importlib.util, subprocess, tempfile, shutil, collections, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

s = importlib.util.spec_from_file_location("zp", METODO + "/73_zona_pilota.py")
Z = importlib.util.module_from_spec(s)
s.loader.exec_module(Z)
E, np, cv2 = Z.E, Z.np, Z.cv2
FU = E.FU
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon
from shapely.validation import explain_validity

T0 = time.time()
a = argparse.ArgumentParser()
a.add_argument("nome")
a.add_argument("giro", nargs="?", default="")
a.add_argument("--due", action="store_true")
a.add_argument("--versione")
a.add_argument("--zoom", nargs="+", default=[])
a = a.parse_args()
N = a.nome
ERR, AVV = [], []
ft = lambda n: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", n)
rgb = lambda m: Image.fromarray(m[..., ::-1])
bgr = lambda h: [float(int(h[i : i + 2], 16)) for i in (5, 3, 1)]
f1 = lambda v: ("%.3f" % v).rstrip("0").rstrip(".")
slug = (
    lambda n: "".join(c if c.isalnum() and c.isascii() else "-" for c in n.lower())
    .strip("-")
    .replace("--", "-")
)
TINTA = (236, 236, 236)


def scrivi(f, J):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(J, open(f, "w", encoding="utf8"), ensure_ascii=False, indent=1)


# ---- view and zone
m = E.modulo_zona(N)
r = m.RIQ
pil = N.startswith("pilota")
mg = getattr(m, "MARGINE", 0)
W = R + ("/work/pilota/" if pil else "/work/zone/%s/" % N)
os.makedirs(W, exist_ok=True)
if not pil:
    v = E.leggi(W + N + ".json")
    c = (r[0] - mg - 4, r[1] - mg - 4, r[2] + mg + 4, r[3] + mg + 4)
    if (
        not v
        or v["origine"][0] > r[0] - mg
        or v["origine"][1] > r[1] - mg
        or v["origine"][0] + v["dim"][0] / v["ppm"] < r[2] + mg
        or v["origine"][1] + v["dim"][1] / v["ppm"] < r[3] + mg
    ):
        PM = getattr(m, "PPMM", 16)
        print("vista della zona a %g px/mm..." % PM, flush=True)
        subprocess.check_call(
            [sys.executable, "-I", METODO + "/71_vista.py", *map(str, c), str(PM), N, "work/zone/" + N]
        )
z = m.costruisci(E)
F = z.tutte()
RM = (r[0] - mg, r[1] - mg, r[2] + mg, r[3] + mg)
# ---- colours: those of the shared palette; only new classes and gradients are measured
TV = E.leggi(R + "/vector/model/tavolozza.json")
PR = a.versione or TV["principale"]
letti = {k: bgr(h) for k, h in TV["versioni"]["foglio"]["classi"].items()}


def pezzo_mosaico(z, q):
    x0, y0 = [int(round((q[i] - z.ori[i]) * z.ppm)) for i in (0, 1)]
    return z.img[y0 : y0 + round((q[3] - q[1]) * z.ppm), x0 : x0 + round((q[2] - q[0]) * z.ppm)]


def colori():
    pm = 16 if (r[2] - r[0]) * (r[3] - r[1]) < 40000 else 10
    et = E.etichette(F, r, pm)
    h, w = et.shape
    im = cv2.resize(pezzo_mosaico(z, r), (w, h), interpolation=cv2.INTER_AREA)
    b = np.zeros((h, w), np.uint8)
    d = et[:, 1:] != et[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    d = et[1:] != et[:-1]
    b[1:] |= d
    b[:-1] |= d
    D = cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)
    nuove, G = collections.defaultdict(list), collections.defaultdict(list)
    for i, q in enumerate(F):
        if not q["classe"] or not (q["classe"] not in letti or q["grad"]):
            continue
        n = et == i
        k = n & (D > 0.3125 * pm)
        k = k if k.sum() > 20 else n & (D > 0.125 * pm)
        if k.sum() < 5:
            AVV.append("%s: troppo piccola o coperta per leggerne il colore" % q["nome"])
            continue
        p = im[k].astype(np.float32)
        if q["classe"] not in letti:
            nuove[q["classe"]].append(p)
        if q["grad"]:
            g = q["grad"].split()[0]
            U = np.nonzero(k)
            if g == "auto":
                l = p.mean(1)
                g = "x" if abs(np.corrcoef(U[1], l)[0, 1]) > abs(np.corrcoef(U[0], l)[0, 1]) else "y"
            ax = 1 if g == "x" else 0
            u = U[ax] / pm + r[0 if ax else 1]
            A, B = np.percentile(u, (4, 96))
            s_ = (B - A) / 6
            ta, tb = np.median(p[u < A + s_], 0), np.median(p[u > B - s_], 0)
            ta = (
                np.array(letti["carta"]) if "carta" in q["grad"] or q["tipo"] == "ombra della colonna" else ta
            )
            j = q["ist"]
            if j is not None:
                v = z.ist[j]
                o_, s1 = (v["x"], v["sx"]) if ax else (v["y"], v["sy"])
                A, B = (A - o_) * s1, (B - o_) * s1
            G[(v["proto"] if j is not None else None, q["ifo"])].append((g, float(A), ta, float(B), tb))
    for (p, i), L in G.items():  # gradient of a prototype: median over all its instances
        g = L[0][0]
        q = (z.proto[p].ord() if p else z.forme)[i]
        q["toni"] = dict(
            asse=g,
            a=(float(np.median([l[1] for l in L])), np.median([l[2] for l in L], 0).tolist()),
            b=(float(np.median([l[3] for l in L])), np.median([l[4] for l in L], 0).tolist()),
        )
    return {k: np.median(np.concatenate(v), 0).tolist() for k, v in nuove.items()}


nuove = colori()
# classes that the zone adds to the palette it reads: they are written to its JSON, otherwise the union does
# not know them
IN_FILE = json.load(open(R + "/vector/model/tavolozza.json", encoding="utf8"))["versioni"]["foglio"]["classi"]
LOC = {
    c: h
    for c, h in TV["versioni"]["foglio"]["classi"].items()
    if c not in IN_FILE and any(q["classe"] == c for q in F)
}
for k, v in nuove.items():
    AVV.append("classe nuova %s: %s letta sul foglio, proposta nel JSON della zona" % (k, E.esa(v)))


def versione(n):
    """BGR colours of the classes, factor, and shapes with their gradients brought to the version"""
    V = TV["versioni"][n]
    k = np.array(V["fattore"])[::-1]
    tv = {c: bgr(h) for c, h in V["classi"].items()}
    tv.update({c: np.clip(np.array(v) * k, 0, 255).tolist() for c, v in nuove.items()})
    tv = {c: E.accenta(v, V) for c, v in tv.items()}
    E.PENNE = E.penne(V)
    for q in F:
        if q.get("sche") or q.get("ifo") is None:
            continue
        u = z.ist[q["ist"]] if q["ist"] is not None else None
        o = (z.proto[u["proto"]].ord() if u else z.forme)[q["ifo"]].get("toni")
        if o:
            q["toni"] = E.toni_colori(
                E.toni_istanza(o, *((u["x"], u["y"], u["sx"], u["sy"]) if u else (0, 0))),
                lambda c: E.accenta(np.clip(np.array(c) * k, 0, 255).tolist(), V),
            )
    return tv, k


tav, KF = versione(PR)
CA = tuple(tav["carta"])


def tre(q, larg):
    """mosaic, vector and contours of a crop, each 'larg' px wide"""
    p = max(8, min(24, math.ceil(larg / (q[2] - q[0]) * 1.3)))
    mo = pezzo_mosaico(z, q)
    h = round(larg * (q[3] - q[1]) / (q[2] - q[0]))
    sz = lambda x: cv2.resize(
        x, (larg, h), interpolation=cv2.INTER_AREA if x.shape[1] > larg else cv2.INTER_CUBIC
    )
    return [
        sz(mo),
        sz(E.raster(F, q, p, tav, sfondo=CA, ss=2)),
        sz(E.raster(F, q, p, None, pieni=False, sfondo=mo // 2 + 127, solo=((40, 40, 210), 0.14), ss=2)),
    ]


def righe(Q, f, L=1800, g=14):
    w = (L - 4 * g) // 3
    P = [tre(q, w) for q in Q]
    H = sum(p[0].shape[0] + 34 for p in P) + 40
    o = Image.new("RGB", (L, H), "white")
    d = ImageDraw.Draw(o)
    y = 8
    for i, n in enumerate(("Mosaico delle foto", "Vettoriale per elementi", "Contorni sul mosaico")):
        d.text((g + i * (w + g), y), n, (30, 30, 30), font=ft(18))
    y = 40
    for q, p in zip(Q, P):
        for i, x in enumerate(p):
            o.paste(rgb(x), (g + i * (w + g), y))
        y += p[0].shape[0] + 2
        d.text((g, y), "x %.0f-%.0f, y %.0f-%.0f mm" % (q[0], q[2], q[1], q[3]), (110, 110, 110), font=ft(15))
        y += 32
    os.makedirs(os.path.dirname(f), exist_ok=True)
    o.save(f, quality=90)


if a.zoom:
    righe([tuple(map(float, q.split(","))) for q in a.zoom], W + "zoom.jpg")
    print("zoom in", W + "zoom.jpg", "%.0f s" % (time.time() - T0))
    sys.exit()
nx, ny = max(1, round((RM[2] - RM[0]) / 120)), max(1, round((RM[3] - RM[1]) / 120))
X, Y = np.linspace(RM[0], RM[2], nx + 1), np.linspace(RM[1], RM[3], ny + 1)
Q = [(X[i], Y[j], X[i + 1], Y[j + 1]) for j in range(ny) for i in range(nx)]
for f in glob.glob(R + "/checks/%s_a*.jpg" % N):
    if os.path.basename(f)[len(N) + 2 : -4].isdigit():
        os.remove(f)
for i in range(0, len(Q), 3):
    righe(Q[i : i + 3], R + "/checks/%s_a%s.jpg" % (N, "" if i == 0 else i // 3 + 1))
if a.giro:
    shutil.copy(R + "/checks/%s_a.jpg" % N, W + "giro_%s.jpg" % a.giro)
# ---- checks on the shapes
G = [(None, z)] + list(z.proto.items())
usati = {u["proto"] for u in z.ist} | {u["proto"] for u in z.ist_fuse}
curve = 0
for p, g in G:
    if p and p not in usati:
        AVV.append("prototipo %s mai usato: non si esporta" % p)
        continue
    dove = (p + ", ") if p else ""
    ERR += ["non fuso, " + v for v in g.guasti]
    AVV += [dove + v for v in [*g.avvisi, *g.fessure]]
    for q in g.forme:
        if getattr(g, "preso", None):
            break  # already checked in its own zone
        for c in [q["c"], *q["fori"]]:
            P = E.appiana(c, 0.04)
            n = dove + q["nome"]
            if q.get("aperta"):
                continue
            if not np.isfinite(P).all() or len(P) < 3:
                ERR.append(n + ": contorno non valido")
                continue
            S = Polygon(P)
            if not S.is_valid:
                ERR.append("%s: il contorno si incrocia, %s" % (n, explain_validity(S)))
            if S.area < 1e-3:
                AVV.append(n + ": area nulla")
            e = FU.controlla(c, ornato=q["penna"] == "ornato", spigoli=q.get("spigoli") or ())
            curve += len(e)
            AVV += ["%s: %s" % (n, v) for v in e]
        if p is None and (
            P[:, 0].max() < RM[0] or P[:, 0].min() > RM[2] or P[:, 1].max() < RM[1] or P[:, 1].min() > RM[3]
        ):
            AVV.append(q["nome"] + ": tutta fuori dal riquadro")


# ---- model
def forma(q, i):
    o = dict(
        id=i,
        tipo=q["tipo"],
        nome=q["nome"],
        classe=q["classe"],
        z=q["liv"],
        penna=q["penna"],
        contorno=E.comune(q["c"]),
        fori=[E.comune(h) for h in q["fori"]],
    )
    if q.get("aperta"):
        o["contorno"].pop()
        o["aperta"] = True
    if q.get("toni"):
        o["gradiente"] = E.toni_comuni(q["toni"])
    for k in ("parti", "ambiente"):
        if q.get(k):
            o[k] = q[k]
    if q.get("spigoli"):
        o["spigoli"] = [[round(float(v), 4) for v in p] for p in q["spigoli"]]
    return o


com = {}
for f in [R + "/vector/model/prototipi.json", *sorted(glob.glob(R + "/vector/model/zone/*_prototipi.json"))]:
    for n, p in (E.leggi(f) or {}).get("prototipi", {}).items():
        com.setdefault(n, (p.get("zona"), p["forme"], os.path.basename(f)))
P = {}
for n, g in z.proto.items():
    if n not in usati:
        continue
    L = [forma(q, "%s-%s-%d" % (N, slug(n), i)) for i, q in enumerate(g.ord())]
    k = lambda M: [(q["classe"], q["penna"], q["contorno"], q["fori"]) for q in M]
    if getattr(g, "preso", None):
        continue
    if n in com and com[n][0] != N:
        if k(com[n][1]) == k(L):
            continue
        AVV.append(
            "prototipo \"%s\" gia' definito in %s con un disegno diverso: se e' un'altra cosa cambia nome, altrimenti prendi quello"
            % (n, com[n][2])
        )
    P[n] = dict(zona=N, forme=L)
forme = [forma(q, "%s-%03d" % (N, i)) for i, q in enumerate(z.forme)]
lv = lambda u: u["liv"] if u["liv"] is not None else z.proto[u["proto"]].ord()[0]["liv"]
ist = lambda L: [
    dict(
        prototipo=u["proto"],
        tipo=u["tipo"],
        x=u["x"],
        y=u["y"],
        sx=u["sx"],
        sy=u["sy"],
        z=lv(u),
        **({"fuso": u["fuso"]} if u.get("fuso") else {}),
    )
    for u in L
]
# ---- measures
mis, V, ink, dv = Z.misura(z, F)
D = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5) / 10
d = D[V]
mis = {
    k: {t: (None if isinstance(v, float) and math.isnan(v) else v) for t, v in q.items()}
    for k, q in mis.items()
}
if len(d):
    mis["scarto_dei_bordi_mm"] = dict(
        mediana=round(float(np.median(d)), 2), p95=round(float(np.percentile(d, 95)), 2)
    )
mo = cv2.resize(pezzo_mosaico(z, r), V.shape[::-1], interpolation=cv2.INTER_AREA)
mo = mo // 2 + 127
mo[cv2.dilate((ink & (dv > 0.5)).astype(np.uint8), np.ones((2, 2))) > 0] = (0, 0, 220)
mo[V] = (190, 120, 40)
cv2.imwrite(W + "manca.jpg", mo, [1, 88])
# ---- SVG in mm, axes of the drawing, in the chosen version
nid = 0
grad = []
cl = [c for c in E.CLASSI if c in tav]


def path(q):
    global nid
    k = " ".join(
        x for x in ("f-" + q["classe"] if q["classe"] else "", "p-" + q["penna"] if q["penna"] else "") if x
    )
    st = ""
    if q.get("toni") and q["toni"]["asse"] == "radiale":
        i = "%s-g%d" % (N, nid)
        nid += 1
        grad.append(
            E.svg_radiale(
                E.toni_comuni(q["toni"]),
                i,
                lambda h: E.esa(E.accenta(np.clip(np.array(bgr(h)) * KF, 0, 255), TV["versioni"][PR])),
            )
        )
        st = ' style="fill:url(#%s)"' % i
    elif q.get("toni"):
        t = q["toni"]
        i = "%s-g%d" % (N, nid)
        nid += 1
        A, B = f1(t["a"][0]), f1(t["b"][0])
        c = [
            E.esa(E.accenta(np.clip(np.array(v[1]) * KF, 0, 255), TV["versioni"][PR]))
            for v in (t["a"], t["b"])
        ]
        grad.append(
            '<linearGradient id="%s" gradientUnits="userSpaceOnUse" %s><stop offset="0" stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient>'
            % (
                i,
                ('x1="%s" x2="%s" y1="0" y2="0"' if t["asse"] == "x" else 'y1="%s" y2="%s" x1="0" x2="0"')
                % (A, B),
                *c,
            )
        )
        st = ' style="fill:url(#%s)"' % i
    return '<path class="%s"%s%s d="%s"/>' % (
        k,
        st,
        ' fill-rule="evenodd"' if q["fori"] else "",
        " ".join(E.d_svg(c, chiudi=not q.get("aperta")) for c in [q["c"], *q["fori"]]),
    )


sim = [
    '<symbol id="%s-%s" overflow="visible"><title>%s</title>%s</symbol>'
    % (N, slug(n), n, "".join(path(q) for q in g.ord()))
    for n, g in z.proto.items()
    if n in {u["proto"] for u in z.ist}
]
E_ = (
    [((q["liv"], -1, i), "scheletro", path(q)) for i, q in enumerate(z.sche)]
    + [((q["liv"], 0, i), q["tipo"], path(q)) for i, q in enumerate(z.forme)]
    + [
        (
            (lv(u), 1, j),
            u["tipo"],
            '<use href="#%s-%s" transform="translate(%s %s)%s"/>'
            % (
                N,
                slug(u["proto"]),
                f1(u["x"]),
                f1(u["y"]),
                " scale(%d %d)" % (u["sx"], u["sy"]) if (u["sx"], u["sy"]) != (1, 1) else "",
            ),
        )
        for j, u in enumerate(z.ist)
    ]
)
E_.sort(key=lambda v: v[0])
w, h = RM[2] - RM[0], RM[3] - RM[1]
o = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="%smm" height="%smm" viewBox="%s %s %s %s">'
    % tuple(map(f1, (w, h, RM[0], RM[1], w, h))),
    "<title>Zona %s</title>" % N,
    "<style>",
    "path{stroke-linejoin:round;stroke:none;fill:none}",
    *[".f-%s{fill:%s}" % (c, E.esa(tav[c])) for c in cl],
    *[".p-%s{stroke:%s;stroke-width:%s}" % (k, b, s_) for k, (s_, b) in E.PENNE.items()],
    "</style>",
    "<defs>",
    *sim,
    *grad,
    "</defs>",
    '<g id="%s"><rect class="foglio f-carta" x="%s" y="%s" width="%s" height="%s"/>'
    % (N, *map(f1, (RM[0], RM[1], w, h))),
]
ult = None
for _, t, d_ in E_:
    if t != ult:
        o.append(("</g>" if ult else "") + '<g data-tipo="%s">' % t.replace('"', ""))
        ult = t
    o.append(d_)
o.append(("</g>" if ult else "") + "</g></svg>")
svg = R + "/out/zone/%s.svg" % N
os.makedirs(os.path.dirname(svg), exist_ok=True)
open(svg, "w", encoding="utf8").write("\n".join(o))
# ---- headless Chrome with a temporary profile
sc = 2
k = 96 / 25.4 * sc
prof = tempfile.mkdtemp(prefix="profilo_", dir=W)
us = W + "browser.png"
if os.path.exists(us):
    os.remove(us)
CH = next(
    (
        c
        for c in (
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        )
        if os.path.exists(c)
    ),
    None,
)
try:
    subprocess.run(
        [
            CH,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--user-data-dir=" + prof,
            "--hide-scrollbars",
            "--force-device-scale-factor=%d" % sc,
            "--window-size=%d,%d" % (int(w * k / sc) + 1, int(h * k / sc) + 1),
            "--screenshot=" + us,
            "file:///" + svg.replace("\\", "/"),
        ],
        capture_output=True,
        timeout=180,
    )
    A = cv2.imread(us)
    pm = 8
    M = E.raster(F, RM, pm, tav, sfondo=CA)
    T_ = np.float32([[k / pm, 0, -0.5 + 0.5 * k / pm], [0, k / pm, -0.5 + 0.5 * k / pm]])
    A = cv2.warpAffine(
        A, T_, M.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    A, M = [cv2.GaussianBlur(v, (0, 0), 1.0).astype(np.float32) for v in (A, M)]
    g = lambda v: cv2.cvtColor(v / 255, cv2.COLOR_BGR2GRAY)
    sh, _ = cv2.phaseCorrelate(g(A), g(M))
    d = np.abs(A - M).max(2)
    mis["chrome"] = dict(
        differenza_media=round(float(d.mean()), 2),
        differenza_p99=round(float(np.percentile(d, 99)), 1),
        spostamento_mm=[round(v / pm, 3) for v in sh],
    )
    if d.mean() > 4 or max(map(abs, sh)) > 0.1 * pm:
        ERR.append("l'SVG in Chrome non coincide con il disegno di controllo: %s" % mis["chrome"])
except Exception as e:
    ERR.append("controllo in Chrome non riuscito: %r" % e)
shutil.rmtree(prof, ignore_errors=True)
tipi = collections.Counter(q["tipo"] for q in z.forme)
pi = collections.Counter(
    u["proto"] for u in [*z.ist_fuse, *z.ist] if not u["proto"].endswith(", parti libere")
)
aperte = collections.Counter(q["tipo"] for q in z.forme if q.get("aperta"))
scrivi(
    R + "/vector/model/zone/%s.json" % N,
    dict(
        zona=N,
        unita="mm, assi del disegno, y in giu'",
        riquadro=list(r),
        forme=forme,
        istanze=ist(z.ist),
        istanze_fuse=ist(z.ist_fuse),
        classi_nuove={**{k: E.esa(v) for k, v in nuove.items()}, **LOC},
        scheletro_usato=[q["id"] for q in z.sche],
        binari=z.binari,
        misure=mis,
    ),
)
scrivi(
    R + "/vector/model/zone/%s_prototipi.json" % N,
    dict(unita="mm, origine propria di ogni prototipo", prototipi=P),
)
storia = (E.leggi(W + "misure.json") or {}).get("storia", [])
scrivi(
    W + "misure.json",
    dict(
        mis,
        errori=ERR,
        avvisi=AVV,
        storia=[
            *storia,
            dict(giro=a.giro, ora=time.strftime("%H:%M"), tratti=mis["tratti"], seppia=mis["seppia"]),
        ][-30:],
    ),
)


# ---- final sheet: mosaic and vector, prototypes, colours used
def finale(L=1800, g=16):
    col = [tav]
    w2 = (L - 3 * g) // 2
    I = Image.new("RGB", (L, 12000), "white")
    d = ImageDraw.Draw(I)
    y = 10
    alto = (w / h) > 2.6
    W2 = L - 2 * g if alto else w2
    H2 = round(W2 * h / w)
    p = max(6, math.ceil(W2 / w * 1.3))
    im = [
        ("Mosaico delle foto", cv2.resize(pezzo_mosaico(z, RM), (W2, H2), interpolation=cv2.INTER_AREA)),
        (
            "Vettoriale per elementi",
            cv2.resize(E.raster(F, RM, p, tav, sfondo=CA, ss=2), (W2, H2), interpolation=cv2.INTER_AREA),
        ),
    ]
    if a.due:
        for n in TV["versioni"]:
            if n != PR:
                tv, _ = versione(n)
                im.append(
                    (
                        "Versione " + n.replace("_", " "),
                        cv2.resize(
                            E.raster(F, RM, p, tv, sfondo=tuple(tv["carta"]), ss=2),
                            (W2, H2),
                            interpolation=cv2.INTER_AREA,
                        ),
                    )
                )
        versione(PR)
    for i, (n, x) in enumerate(im):
        X0 = g if alto else g + (i % 2) * (W2 + g)
        d.text((X0, y), n, (30, 30, 30), font=ft(20))
        I.paste(rgb(x), (X0, y + 32))
        if alto or i % 2 or i == len(im) - 1:
            y += H2 + 50
    pr = [(n, z.proto[n]) for n in z.proto if n in usati]
    if pr:
        d.text((g, y), "Prototipi", (30, 30, 30), font=ft(20))
        y += 34
        x = g
        riga = 0
        for n, q in pr:
            X = np.vstack([E.appiana(c["c"], 0.2) for c in q.ord()])
            b = (X[:, 0].min() - 0.6, X[:, 1].min() - 0.6, X[:, 0].max() + 0.6, X[:, 1].max() + 0.6)
            k = min(24, 260 / (b[2] - b[0]), 200 / (b[3] - b[1]))
            t = E.raster(q.ord(), b, k, tav, sfondo=CA)
            lt = max(t.shape[1], 150)
            if x + lt > L - g:
                x = g
                y += riga + 58
                riga = 0
            I.paste(rgb(t), (int(x), y))
            T_ = "%s, %d" % (n, pi.get(n, 0)) if pi.get(n) else n
            r_ = [""]
            for v in T_.split():
                if d.textlength(r_[-1] + " " + v, font=ft(15)) > lt and r_[-1]:
                    r_.append(v)
                else:
                    r_[-1] = (r_[-1] + " " + v).strip()
            for i, v in enumerate(r_[:3]):
                d.text(
                    (x, y + t.shape[0] + 4 + 17 * i),
                    v[:1].upper() + v[1:] if i == 0 else v,
                    (90, 90, 90),
                    font=ft(15),
                )
            x += lt + 26
            riga = max(riga, t.shape[0])
        y += riga + 66
    us_ = [c for c in cl if any(q["classe"] == c for q in F)]
    pw = min(150, (L - 2 * g) / max(1, len(us_)))
    d.text((g, y), "Colori delle classi usate", (30, 30, 30), font=ft(20))
    y += 34
    for i, c in enumerate(us_):
        X0 = int(g + i * pw)
        d.rectangle((X0, y, X0 + int(pw) - 10, y + 60), fill=tuple(int(round(v)) for v in tav[c][::-1]))
        d.multiline_text((X0, y + 66), c.replace("_", "\n", 1).capitalize(), (90, 90, 90), font=ft(14))
    I.crop((0, 0, L, y + 110)).save(R + "/checks/%s.jpg" % N, quality=90)


finale()
print(
    "%s: %d forme uniche, %d prototipi, %d istanze, linee aperte %s"
    % (N, len(z.forme), len(pi), sum(pi.values()), dict(aperte) or "nessuna")
)
print("tipi:", dict(tipi))
print("prototipi:", dict(pi))
print("misure:", json.dumps(mis, ensure_ascii=False))
print("classi nuove:", {k: E.esa(v) for k, v in nuove.items()} or "nessuna")
for v in ERR:
    print("ERRORE:", v)
for v in AVV[:25]:
    print("avviso:", v)
if len(AVV) > 25:
    print("... altri %d avvisi in %smisure.json" % (len(AVV) - 25, W))
print(
    "fogli: checks/%s_a.jpg, checks/%s.jpg; inchiostro non spiegato: %smanca.jpg; %.0f s"
    % (N, N, W, time.time() - T0)
)
sys.exit(1 if ERR else 0)
