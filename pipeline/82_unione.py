"""Union of all the zones in one sheet.

Usage: 82_unione.py [--versioni] [--niente-fogli] [--analisi] [--classi] [--toni] [--giunti] [--vicino]
Reads:  vector/model/scheletro.json, vector/model/zone/<ZONE>.json with the prototypes, out/testi.svg
        (lettering), vector/model/squadratura.json, vector/model/tavolozza.json, PENNE of 70_elementi.py
        vector/model/unione/esclusi.json     shapes and instances not to be loaded
                                             {"voci": [{"zona", "nome", "riq" | "prototipo","x","y", "perche"}]}
        vector/model/unione/classi.json      {"unificate": {name: {"foglio": "#rrggbb"}}, "mappa": {"zone:class": name}}
        vector/model/unione/correzioni.json  {"voci": [{"azione": "livello" | "classe" | "penna" | "contorno" |
                                             "aggiungi" | "forme_prototipo" ...}]}
Writes: vector/model/tavola.json, out/tavola_elementi.svg, checks/20_tavola_vettoriale.jpg, checks/20_tavola.jpg
        --versioni: also one out/tavola_elementi_VERSION.svg per version of the palette; --analisi: duplicates and
        holes in work/unione/analisi.json; --classi: work/unione/classi.json; --toni: work/unione/toni_letti.json
Shapes are recognised by zone + name + box (mm, tolerance 0.3), not by their running number: when a zone is
built again the number changes, the box does not.
"""

import sys, os, json, math, glob, argparse, importlib.util, subprocess, tempfile, shutil, collections, time, re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

s = importlib.util.spec_from_file_location("elementi", METODO + "/70_elementi.py")
E = importlib.util.module_from_spec(s)
s.loader.exec_module(E)
np, cv2 = E.np, E.cv2
cv2.setNumThreads(3)
from comune import progetto, ORIGINE, SCARTO

T0 = time.time()
ZONE = list(progetto("zones.names"))
FOGLIO = (*ORIGINE, *(o + v for o, v in zip(ORIGINE, progetto("drawing.size_mm"))))
U = R + "/vector/model/unione/"
W = R + "/work/unione/"
os.makedirs(W, exist_ok=True)
os.makedirs(U, exist_ok=True)
bgr = lambda h: [float(int(h[i : i + 2], 16)) for i in (5, 3, 1)]
f1 = lambda v: ("%.3f" % v).rstrip("0").rstrip(".")
slug = lambda n: re.sub(
    "-+", "-", "".join(c if c.isalnum() and c.isascii() else "-" for c in n.lower())
).strip("-")


def scrivi(f, J):
    json.dump(J, open(f, "w", encoding="utf8"), ensure_ascii=False, indent=1)


def riq(q):
    P = E.appiana(E.da_comune(q["contorno"]), 0.5)
    return [float(v) for v in (*P.min(0), *P.max(0))]


stesso = lambda a, b, t=0.3: all(abs(x - y) <= t for x, y in zip(a, b))


def carica(avvisi):
    """everything in the common format: shapes (zone, z, ...), prototypes {key: shapes}, instances. The
    classes of the zones become the unified ones
    """
    TV = E.leggi(R + "/vector/model/tavolozza.json")
    base = TV["versioni"]["foglio"]["classi"]
    CL = E.leggi(U + "classi.json") or {}
    mappa = CL.get("mappa", {})
    col = dict(base)
    col.update({k: v["foglio"] for k, v in CL.get("unificate", {}).items()})
    nuove = {}
    S = E.leggi(R + "/vector/model/scheletro.json") if progetto("drawing.cut_section") else {}
    forme, proto, ist, saltate, caricate = [], {}, [], [], []
    for k in ("forme", "sezionati_in_legno", "terreno"):
        for q in sorted(S.get(k, []), key=lambda q: q["z"]):
            forme.append(dict(q, zona="scheletro", z=E.SEZIONE, zs=q["z"]))
    altri = {}
    for f in [
        R + "/vector/model/prototipi.json",
        *sorted(glob.glob(R + "/vector/model/zone/*_prototipi.json")),
    ]:
        for n, p in (E.leggi(f) or {}).get("prototipi", {}).items():
            altri.setdefault(n, p)
    for N in ZONE:
        J = E.leggi(R + "/vector/model/zone/%s.json" % N)
        if not J:
            saltate.append(N)
            continue
        caricate.append(N)
        nuove.update({N + ":" + c: h for c, h in J.get("classi_nuove", {}).items()})
        mie = (E.leggi(R + "/vector/model/zone/%s_prototipi.json" % N) or {}).get("prototipi", {})
        forme += [dict(q, zona=N) for q in J["forme"]]
        for i, u in enumerate(J["istanze"]):
            n = u["prototipo"]
            p = mie.get(n) or altri.get(n)
            if not p:
                avvisi.append("%s: prototipo mancante %s" % (N, n))
                continue
            k = n if n not in proto or proto[n]["forme"] == p["forme"] else "%s (%s)" % (n, N)
            proto.setdefault(k, dict(zona=p.get("zona", N), forme=p["forme"]))
            ist.append(dict(u, prototipo=k, zona=N, id="%s-i%03d" % (N, i)))
    # classes: the zone that drew the prototype decides the name
    servite = set()

    def cl(N, c):
        if not c:
            return c
        m = mappa.get(N + ":" + c) or mappa.get("*:" + c)
        if m:
            servite.update((N + ":" + c, "*:" + c))
            return m
        if c in col:
            return c
        k = N + "_" + c
        col.setdefault(
            k, nuove.get(N + ":" + c) or next((h for t, h in nuove.items() if t.endswith(":" + c)), "#ff00ff")
        )
        return k

    for q in forme:
        q["classe0"] = q["classe"]
        q["classe"] = cl(q["zona"], q["classe"])
    for p in proto.values():
        p["forme"] = [dict(q, classe=cl(p["zona"], q["classe"]), classe0=q["classe"]) for q in p["forme"]]
    ERRORI.extend("classi.json: nessuna forma usa la classe " + k for k in mappa if k not in servite)
    return dict(
        forme=forme,
        prototipi=proto,
        istanze=ist,
        colori=col,
        caricate=caricate,
        saltate=saltate,
        tavolozza=TV,
    )


# entries of corrections, exclusions, tones and classes that do not find their shape: they stop the run
# (ferma())
ERRORI = []


def ferma():
    if ERRORI:
        L = list(dict.fromkeys(ERRORI))
        ERRORI.clear()
        raise RuntimeError(
            "ERRORE: %d voci dell'unione non trovano la loro forma (chiave: zona + nome + riquadro)\n"
            % len(L)
            + "\n".join("  " + e for e in L)
        )


def trova(M, v, avvisi=None):
    """shapes or instances named by an entry of esclusi.json or correzioni.json. Key: zone + name + box of the
    shape as the zone draws it (tolerance 0.3 mm), never the number, which changes when the zone is built
    again. "quante": how many it must find (1 if missing)
    """
    if "prototipo" in v:
        C = [u for u in M["istanze"] if u["zona"] == v["zona"] and u["prototipo"] == v["prototipo"]]
        L = [
            u
            for u in C
            if ("x" not in v or abs(u["x"] - v["x"]) < 0.3)
            and ("y" not in v or abs(u["y"] - v["y"]) < 0.3)
            and (
                "dentro" not in v
                or v["dentro"][0] <= u["x"] <= v["dentro"][2]
                and v["dentro"][1] <= u["y"] <= v["dentro"][3]
            )
        ]
    elif "nome" not in v or "riq" not in v or "id" in v:
        ERRORI.append(
            "voce senza nome e riquadro, o con il numero: %s"
            % {k: v[k] for k in v if k not in ("perche", "contorno", "forma")}
        )
        return []
    else:
        C = [q for q in M["forme"] if q["zona"] == v["zona"] and q["nome"] == v["nome"]]
        L = [q for q in C if stesso(q.get("riq0") or riq(q), v["riq"])]
    if len(L) != v.get("quante", 1):
        ERRORI.append(
            "%s: attese %d, trovate %d; con lo stesso nome: %s"
            % (
                {k: v[k] for k in v if k in ("azione", "zona", "nome", "prototipo", "riq", "x", "y")},
                v.get("quante", 1),
                len(L),
                [[round(t, 2) for t in riq(q)] if "contorno" in q else (q["x"], q["y"]) for q in C[:6]],
            )
        )
        return []
    return L


def applica(M, avvisi, toni=True):
    esclusi = (E.leggi(U + "esclusi.json") or {}).get("voci", [])
    corr = (E.leggi(U + "correzioni.json") or {}).get("voci", [])
    via = set()
    M["escluse"] = []
    nomi_corr = {(v["zona"], v["nome"]) for v in [*esclusi, *corr] if "nome" in v and "zona" in v}
    for q in M["forme"]:
        # the box of the zone, before the corrections: the key of the entries
        if (q["zona"], q["nome"]) in nomi_corr:
            q["riq0"] = riq(q)
    for v in esclusi:
        for q in trova(M, v, avvisi):
            via.add(id(q))
            M["escluse"].append((q["zona"], q.get("nome") or q["prototipo"], v["perche"]))
    M["forme"] = [q for q in M["forme"] if id(q) not in via]
    M["istanze"] = [q for q in M["istanze"] if id(q) not in via]
    # "dopo": overrides the single scale of the greys, which would otherwise rewrite class and gradient
    dopo = [(v, trova(M, v, avvisi)) for v in corr if v.get("dopo") and v["azione"] != "curva"]
    for v in corr:
        if v.get("dopo") or v["azione"] == "curva":
            continue
        a = v["azione"]
        if a == "aggiungi":
            M["forme"].append(dict(dict(zona="unione", fori=[], penna=None), **v["forma"]))
            M["forme"][-1]["classe0"] = M["forme"][-1]["classe"]
            continue
        if a == "forme_prototipo":  # replaces all the shapes of a prototype
            if v["prototipo"] not in M["prototipi"]:
                ERRORI.append("correzione: prototipo assente " + v["prototipo"])
                continue
            M["prototipi"][v["prototipo"]]["forme"] = [dict(q, classe0=q["classe"]) for q in v["forme"]]
            continue
        if a == "vetro":  # pane drawn again with the shared function E.vetro
            p = M["prototipi"].get(v["prototipo"])
            x0, y0, x1, y1 = v["lastra"]
            if not p:
                avvisi.append("vetro: prototipo assente " + v["prototipo"])
                continue
            via_ = [
                i
                for i, q in enumerate(p["forme"])
                if q["tipo"] in ("vetro", "riflesso del vetro", "contorno del vetro", "ombra della traversa")
                and (
                    lambda r: r[0] >= x0 - 0.4 and r[1] >= y0 - 0.4 and r[2] <= x1 + 0.4 and r[3] <= y1 + 0.4
                )(riq(q))
            ]
            if not via_:
                avvisi.append("vetro: lastra non trovata in " + v["prototipo"])
                continue
            z = p["forme"][via_[0]]["z"]
            g = E.Gruppo("vetro")
            E.vetro(g, x0, y0, x1, y1, z, filo=v.get("filo", "fine"), riflesso=v.get("riflesso", "carta"))
            nu = [
                dict(
                    id="%s-vetro-%d" % (slug(v["prototipo"]), i),
                    tipo=q["tipo"],
                    nome=q["nome"],
                    classe=q["classe"],
                    classe0=q["classe"],
                    z=z,
                    penna=q["penna"],
                    contorno=E.comune(q["c"]),
                    fori=[],
                )
                for i, q in enumerate(g.forme)
            ]
            L = [q for i, q in enumerate(p["forme"]) if i not in via_]
            p["forme"] = L[: via_[0]] + nu + L[via_[0] :]
            continue
        for q in trova(M, v, avvisi):
            if a == "livello":
                q["z"] = v["z"]
            elif a == "classe":
                q["classe"] = v["a"]
            elif a == "penna":
                q["penna"] = v["a"]
            elif a == "contorno":
                q["contorno"] = v["contorno"]
                q["fori"] = v.get("fori", q["fori"])
            elif a == "gradiente":
                q["gradiente"] = {
                    k: ([w[0], M["colori"].get(w[1], w[1])] if k in ("da", "a") else w)
                    for k, w in dict(v["gradiente"], versione="foglio").items()
                }
            elif a == "togli_penna":
                q["penna"] = None
            elif a == "sposta":
                q["x"] += v.get("dx", 0)
                q["y"] += v.get("dy", 0)
            else:
                raise ValueError("azione sconosciuta: " + a)
    for i, q in enumerate(M["forme"]):
        q["n"] = i
    TO = E.leggi(U + "toni.json") if toni else None
    if TO:  # single scale of the graphites
        co = M["colori"]
        co.update({q["nome"]: q["foglio"] for q in TO["scala"]})
        K = {}
        pre = TO["predefiniti"]

        def met(q, v):
            if v.get("sfuma"):
                g = v["sfuma"]
                q["gradiente"] = dict(
                    asse=g["asse"],
                    da=[g["da"][0], co[g["da"][1]]],
                    a=[g["a"][0], co[g["a"][1]]],
                    versione="foglio",
                )
                q["classe"] = (
                    max(g["da"][1], g["a"][1])
                    if "carta" not in (g["da"][1], g["a"][1])
                    else next(t for t in (g["da"][1], g["a"][1]) if t != "carta")
                )
            else:
                q["classe"] = v["classe"]
                q.pop("gradiente", None)

        for v in TO["campi"]:
            if "prototipo" in v:
                K.setdefault(("p", v["prototipo"], v["nome"]), []).append(v)
            else:
                K.setdefault((v["zona"], v["nome"]), []).append(v)

        # each entry goes to the shape with the same name and the nearest box, one entry per shape
        def assegna(L, chiave):
            G = collections.defaultdict(list)
            for q in L:
                if chiave(q) in K:
                    G[chiave(q)].append((q, riq(q)))
            for k, l in G.items():
                libere = list(range(len(l)))
                for v in K.pop(k):
                    c = sorted(
                        (sum(abs(a - b) for a, b in zip(l[i][1], v["riq"])), i)
                        for i in libere
                        if stesso(l[i][1], v["riq"]) and l[i][0]["classe"] == v["prima"]
                    )
                    if not c:
                        ERRORI.append("toni.json: %s %s %s senza forma" % (k, v["riq"], v["prima"]))
                        continue
                    met(l[c[0][1]][0], v)
                    libere.remove(c[0][1])

        for n, p in M["prototipi"].items():
            assegna(p["forme"], lambda q, n=n: ("p", n, q["nome"]))
            for q in p["forme"]:  # reflection of a leaf in shadow: the tone of the leaf
                if (
                    q["tipo"] == "riflesso del vetro"
                    and q["classe"].startswith("grafite")
                    and (p["forme"][0]["classe"] or "").startswith("grafite")
                ):
                    q["classe"] = p["forme"][0]["classe"]
                    q.pop("gradiente", None)
        assegna(M["forme"], lambda q: (q["zona"], q["nome"]))
        ERRORI.extend("toni.json: nessuna forma si chiama %s" % (k,) for k in K)
        for q in [*M["forme"], *[q for p in M["prototipi"].values() for q in p["forme"]]]:
            q["classe"] = pre.get(q["classe"], q["classe"])
    nomi = lambda w: [w[0], M["colori"].get(w[1], w[1])]
    for v, L in dopo if TO else []:
        for q in L:
            if v["azione"] == "classe":
                q["classe"] = v["a"]
                q.pop("gradiente", None)
            elif v["azione"] == "gradiente":
                g = v["gradiente"]
                q["gradiente"] = dict(asse=g["asse"], da=nomi(g["da"]), a=nomi(g["a"]), versione="foglio")
            # gradient with several stops: [position, tone read on the sheet]; the tone becomes a colour on
            # the single scale of the graphites
            elif v["azione"] == "letture":
                S = sorted([(201.0, co["carta"]), *((q_["L"], q_["foglio"]) for q_ in TO["scala"])])
                tono = lambda t: E.esa(
                    [float(np.interp(t, [a_ for a_, _ in S], [bgr(h)[i] for _, h in S])) for i in range(3)]
                )
                F = [[y, tono(t)] for y, t in v["fermi"]]
                q["gradiente"] = dict(asse=v["asse"], da=F[0], a=F[-1], mezzi=F[1:-1], versione="foglio")
            # a ring of the cove takes the colour that the wall next to it has at the height of its top
            elif v["azione"] == "rampa":
                g = next(p for p in M["forme"] if p["zona"] == v["zona"] and p["nome"] == v["come"])[
                    "gradiente"
                ]
                # the cove as a single shape: the same two tones as the wall, from the ceiling (full radius)
                # towards the centre
                if q["gradiente"].get("tipo") == "radiale":
                    F = q["gradiente"]["fermi"]
                    q["gradiente"] = dict(
                        q["gradiente"], fermi=[[F[0][0], g["a"][1]], [F[-1][0], g["da"][1]]]
                    )
                    continue
                t = min(1, max(0, (riq(q)[1] - g["da"][0]) / (g["a"][0] - g["da"][0])))
                h = "#%02x%02x%02x" % tuple(
                    round(int(g["da"][1][i : i + 2], 16) * (1 - t) + int(g["a"][1][i : i + 2], 16) * t)
                    for i in (1, 3, 5)
                )
                q["gradiente"] = dict(
                    q["gradiente"], da=[q["gradiente"]["da"][0], h], a=[q["gradiente"]["a"][0], h]
                )
            else:
                raise ValueError("azione non prevista dopo i toni: " + v["azione"])
    # course read on the sheet for all the gradients of a zone that go from one point to the other: the key is
    # the two ends
    for v in [v for v in corr if v["azione"] == "curva"] if TO else []:
        L = [
            q
            for q in M["forme"]
            if q["zona"] == v["zona"]
            and (g := q.get("gradiente"))
            and g["asse"] == v["asse"]
            and abs(g["da"][0] - v["da"]) < 0.3
            and abs(g["a"][0] - v["a"]) < 0.3
        ]
        if len(L) != v["quante"]:
            ERRORI.append(
                "curva: attese %d sfumature, trovate %d: %s %s-%s"
                % (v["quante"], len(L), v["zona"], v["da"], v["a"])
            )
        for q in L:
            q["gradiente"] = dict(q["gradiente"], esp=v["esp"])
    ferma()
    # gradients of the timbers on the single scale
    for q in [*M["forme"], *[q for p in M["prototipi"].values() for q in p["forme"]]]:
        g = q.get("gradiente")
        if g and g.get("tipo") == "radiale":
            if q["classe"].startswith("grafite") and TO:
                g["fermi"] = [[t, senza_rosa(M, h)] for t, h in g["fermi"]]
        elif g and q["classe"] in ("legno_chiaro", "legno_medio") and g.get("versione", "foglio") == "foglio":
            g["da"][1], g["a"][1] = scala_legno(M, g["da"][1]), scala_legno(M, g["a"][1])
        elif g and (q["classe"] == "carta" or q["classe"].startswith("grafite")) and TO:
            g["da"][1], g["a"][1] = senza_rosa(M, g["da"][1]), senza_rosa(M, g["a"][1])
    return M


def senza_rosa(M, h):
    """end of a graphite gradient that reads pinker than the scale of the graphites (sepia lines nearby,
    shadows of the folds): same brightness, hue of the scale; the yellows of the walls are left alone
    """
    p = sorted(
        [
            np.array(bgr(M["colori"][k]), float)
            for k in M["colori"]
            if k == "carta" or k[:8] == "grafite_" and k[8:].isdigit()
        ],
        key=lambda v: v.mean(),
    )
    v = np.array(bgr(h), float)
    L = [q.mean() for q in p]
    e = np.array([np.interp(v.mean(), L, [q[i] for q in p]) for i in range(3)])
    return E.esa(e + v.mean() - e.mean()) if (v[2] - v[1]) - (e[2] - e[1]) > 1.5 else h


def scala_legno(M, h):
    """colour read on the sheet -> same brightness on the single scale of the timbers: line from paper to the
    timber of the palette; below the timber it returns gradually to the colour read (timber in shadow, with
    graphite over it)
    """
    T = M["tavolozza"]["versioni"]["foglio"]["classi"]
    c, w, v = (np.array(bgr(x), float) for x in (T["carta"], T["legno"], h))
    l, lc, lw = v.mean(), c.mean(), w.mean()
    t = np.clip((lc - l) / (lc - lw), 0, 1)
    r = c + (w - c) * t if l >= lw else w * l / lw
    m = np.clip((l - lw + 10) / 10, 0, 1)
    return E.esa(r * m + v * (1 - m))


def ordine(M):
    """elements in stacking order: (level, skeleton first, then shapes, then instances), like the driver of
    the zones
    """
    ZI = {n: i for i, n in enumerate(["scheletro", *ZONE, "unione"])}
    L = [
        ((q["z"], -1 if q["zona"] == "scheletro" else 0, ZI[q["zona"]], i), "f", q)
        for i, q in enumerate(M["forme"])
    ] + [((u["z"], 1, ZI[u["zona"]], i), "i", u) for i, u in enumerate(M["istanze"])]
    L.sort(key=lambda t: t[0])
    return L


def piatte(M, k=None):
    """shapes of the library (paths, levels) in order, with their zone, for raster and labels. k: BGR factor
    of the version for the gradients
    """
    o = []
    PF = {
        n: sorted([dict(E.forma_comune(q), classe0=q["classe0"]) for q in p["forme"]], key=lambda q: q["liv"])
        for n, p in M["prototipi"].items()
    }
    for _, t, q in ordine(M):
        if t == "f":
            n = dict(E.forma_comune(q), zona=q["zona"], ref=q, classe0=q["classe0"])
            # the check raster knows only x and y: the solid colour is enough here
            if (n.get("toni") or {}).get("asse") == "linea":
                n["toni"] = None
                n["obliquo"] = q["gradiente"]
            o.append(n)
            continue
        x, y, sx, sy = q["x"], q["y"], q["sx"], q["sy"]
        for p in PF[q["prototipo"]]:
            n = dict(
                p,
                c=E.trasf(p["c"], x, y, sx, sy),
                fori=[E.trasf(h, x, y, sx, sy) for h in p["fori"]],
                zona=q["zona"],
                ref=q,
            )
            if p.get("toni"):
                n["toni"] = E.toni_istanza(p["toni"], x, y, sx, sy)
            o.append(n)
    if k is not None:
        for q in o:
            if q.get("toni"):
                q["toni"] = E.toni_colori(q["toni"], lambda c: np.clip(np.array(c) * k, 0, 255).tolist())
    return o


def versione(M, ver):
    """(version that gives factor and accent, final step). carta_bianca has the colours of the main version
    moved to its paper (E.su_carta)
    """
    VV = M["tavolozza"]["versioni"]
    V = VV[ver]
    if "tinta_da" not in V:
        return V, lambda c: c
    P = VV[V["tinta_da"]]
    a, b = bgr(P["classi"]["carta"]), bgr(V["classi"]["carta"])
    return P, lambda c: E.su_carta(c, a, b)


def campitura(M, ver):
    """colour read on the sheet -> colour of the fill in the version, accent included (classes and gradient
    stops)
    """
    V, su = versione(M, ver)
    k = np.array(V["fattore"])[::-1]
    return lambda h: E.esa(su(E.accenta(np.clip(np.array(bgr(h)) * k, 0, 255), V)))


def colori(M, ver):
    """class -> hexadecimal in the version (fills with the accent of the palette: E.accenta), function for the
    lettering, without accent, pens (E.penne: width and colour from PENNE of the library)
    """
    # f: colour without accent, for the stops; ft: lettering, strengthened in the vivid versions (E.marca)
    V, su = versione(M, ver)
    k = np.array(V["fattore"])
    f = lambda h: E.esa(su(np.clip(np.array(bgr(h)) * k[::-1], 0, 255)))
    ft = lambda h: E.esa(su(E.marca(np.clip(np.array(bgr(h)) * k[::-1], 0, 255), V, "scritta")))
    return (
        {c: campitura(M, ver)(h) for c, h in M["colori"].items()},
        f,
        {n: (s_, E.esa(su(E.marca(bgr(c), V)))) for n, (s_, c) in E.penne(V).items()},
        ft,
    )


# from the solid colour almost in a straight line, to the paper with zero slope
MORBIDO = [(i / 10, (lambda u: u + u * u - u**3)(i / 10)) for i in range(11)]


def mescola(a, b, w):
    return E.esa(np.array(bgr(a), float) * (1 - w) + np.array(bgr(b), float) * w)


def fermate(g, r, fc, fa=None):
    """stops of a linear gradient. Where an end falls inside the shape the ramp runs into a flat field: with a
    straight ramp its corner is visible as a lighter halo (Mach bands), so there the slope goes to zero.
    esp: course read on the sheet
    """
    if g.get("mezzi"):
        a, b = g["da"][0], g["a"][0]
        CF = np.mean(
            bgr(E.leggi(R + "/vector/model/tavolozza.json")["versioni"]["foglio"]["classi"]["carta"])
        )
        v = lambda h: mescola(fa(h), fc(h), min(1.0, abs(np.mean(bgr(h)) - CF) / 15))
        return "".join(
            '<stop offset="%s" stop-color="%s"/>' % (f1((y - a) / (b - a)), v(h))
            for y, h in (g["da"], *g["mezzi"], g["a"])
        )
    a, b = g["da"][0], g["a"][0]
    k = 0 if g["asse"] == "x" else 1
    lo, hi = r[k], r[k + 2]
    dentro = lambda t: lo + 0.5 < t < hi - 0.5
    s0, s1 = (0 if dentro(t) else 1 for t in (a, b))
    c = [np.array(bgr(fc(g[h][1])), float) for h in ("da", "a")]
    if s0 and s1 and g.get("esp", 1) == 1:
        L = [0, 1]
    else:
        L = np.linspace(0, 1, 11)

    def w(u):
        # rises at once and fades out flat
        if "esp" in g:
            return (1 - (1 - u) ** g["esp"]) * u * 1.05 / (u + 0.05)
        return u if s0 and s1 else 3 * u * u - 2 * u**3 + s0 * (u**3 - 2 * u * u + u) + s1 * (u**3 - u * u)

    return "".join(
        '<stop offset="%s" stop-color="%s"/>' % (f1(float(u)), E.esa(c[0] + (c[1] - c[0]) * w(float(u))))
        for u in L
    )


def svg(M, ver, file, scritte=True):
    # segno: a line drawn as a shaded ribbon (the lines in shadow of z09) is a pen stroke: in the vivid
    # versions it takes the colour of the pens (no accent, strengthened with E.marca). In the others it keeps
    # the accent of the fills
    col, fa, penne, ft = colori(M, ver)
    fc = campitura(M, ver)
    grad = []
    usate = set()
    VS = versione(M, ver)[0]
    viva = any(k in VS for k in ("segno_scuro", "segno_croma"))
    segno = lambda h: E.esa(E.marca(bgr(fa(h)), VS))

    def path(q):
        usate.add(q["classe"])
        k = " ".join(
            x
            for x in ("f-" + q["classe"] if q["classe"] else "", "p-" + q["penna"] if q["penna"] else "")
            if x
        )
        st = ""
        if q.get("gradiente"):
            g = q["gradiente"]
            i = "g%d" % len(grad)
            r_ = riq(q)
            fc_ = segno if viva and not q.get("penna") and min(r_[2] - r_[0], r_[3] - r_[1]) <= 0.34 else fc
            if g.get("tipo") == "radiale" and g.get("morbido"):
                p, c = (g["fermi"][k][1] for k in ((0, 1) if g["morbido"] == "filo" else (1, 0)))
                L = [(t if g["morbido"] == "filo" else 1 - t, mescola(fc_(p), fc_(c), w)) for t, w in MORBIDO]
                grad.append(E.svg_radiale(dict(g, fermi=sorted(L)), i, lambda h: h))
            elif g.get("tipo") == "radiale":
                grad.append(E.svg_radiale(g, i, fc_))
            elif g["asse"] == "linea":
                grad.append(
                    '<linearGradient id="%s" gradientUnits="userSpaceOnUse" x1="%s" y1="%s" x2="%s" y2="%s">%s</linearGradient>'
                    % (
                        i,
                        *map(f1, (*g["da"][0], *g["a"][0])),
                        "".join(
                            '<stop offset="%s" stop-color="%s"/>'
                            % (f1(t), mescola(fc_(g["da"][1]), fc_(g["a"][1]), w))
                            for t, w in (MORBIDO if g.get("morbido") else ((0, 0), (1, 1)))
                        ),
                    )
                )
            else:
                grad.append(
                    '<linearGradient id="%s" gradientUnits="userSpaceOnUse" %s>%s</linearGradient>'
                    % (
                        i,
                        (
                            'x1="%s" x2="%s" y1="0" y2="0"'
                            if g["asse"] == "x"
                            else 'y1="%s" y2="%s" x1="0" x2="0"'
                        )
                        % (f1(g["da"][0]), f1(g["a"][0])),
                        fermate(g, riq(q), fc_, fa),
                    )
                )
            st = ' style="fill:url(#%s)"' % i
        return '<path class="%s"%s%s d="%s"/>' % (
            k,
            st,
            ' fill-rule="evenodd"' if q["fori"] else "",
            " ".join(
                E.d_svg(E.da_comune(c), chiudi=not q.get("aperta")) for c in [q["contorno"], *q["fori"]]
            ),
        )

    us = collections.Counter(u["prototipo"] for u in M["istanze"])
    ids = {}
    for n in M["prototipi"]:
        i = slug(n)
        ids[n] = i if i not in ids.values() else i + "-%d" % len(ids)
    sim = [
        '<symbol id="%s" overflow="visible"><title>%s</title>%s</symbol>'
        % (ids[n], n, "".join(path(q) for q in sorted(p["forme"], key=lambda q: q["z"])))
        for n, p in M["prototipi"].items()
        if us[n]
    ]
    corpo = []
    ult = None
    nz = None
    nomi = {
        0: "carta",
        10: "ambienti",
        15: "ombre",
        20: "luci",
        30: "arredo",
        40: "ornato",
        50: "sezione",
        60: "serramenti",
    }
    for (z, *_), t, q in ordine(M):
        b = max(k for k in nomi if k <= z)
        if b != nz:
            corpo.append(("</g></g>" if nz is not None else "") + '<g id="%s">' % nomi[b])
            nz = b
            ult = None
        k = (q["zona"], q["tipo"])
        if k != ult:
            corpo.append(
                ("</g>" if ult else "") + '<g data-zona="%s" data-tipo="%s">' % (k[0], k[1].replace('"', ""))
            )
            ult = k
        corpo.append(
            path(q)
            if t == "f"
            else '<use href="#%s" transform="translate(%s %s)%s"/>'
            % (
                ids[q["prototipo"]],
                f1(q["x"]),
                f1(q["y"]),
                " scale(%d %d)" % (q["sx"], q["sy"]) if (q["sx"], q["sy"]) != (1, 1) else "",
            )
        )
    corpo.append("</g></g>")
    x0, y0, x1, y1 = FOGLIO
    te = ""
    if scritte:
        t = open(R + "/out/testi.svg", encoding="utf8").read()
        te = t[
            t.index('<g id="testo-tracciati">') : (
                t.index('<g id="segni-di-quota">')
                if progetto("lettering.level_marks_zone") in M["caricate"]
                else t.rindex("</svg>")
            )
        ]
        te = re.sub(r'(fill|stroke)="(#[0-9a-f]{6})"', lambda m: '%s="%s"' % (m.group(1), ft(m.group(2))), te)
    cl = [c for c in M["colori"] if c in usate or c == "carta"]
    o = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%smm" height="%smm" viewBox="%s %s %s %s">'
        % tuple(map(f1, (x1 - x0, y1 - y0, x0, y0, x1 - x0, y1 - y0))),
        "<title>" + progetto("output.title") + "</title>",
        "<style>",
        *[".f-%s{fill:%s}" % (c, col[c]) for c in cl],
        *[".p-%s{stroke:%s;stroke-width:%s}" % (n, c, s_) for n, (s_, c) in penne.items()],
        "</style>",
        "<defs>",
        *sim,
        *grad,
        "</defs>",
        '<rect id="foglio" class="f-carta" fill="%s" x="%s" y="%s" width="%s" height="%s"/>'
        % (col["carta"], *map(f1, (x0, y0, x1 - x0, y1 - y0))),
        '<g id="disegno" fill="none" stroke-linejoin="round">',
        *corpo,
        "</g>",
        te,
        "</svg>",
    ]
    open(file, "w", encoding="utf8").write("\n".join(o))


def chrome(file, larg=None, riquadro=FOGLIO, ppm=None):
    """photographs an SVG (whole sheet) in headless Chrome; with riquadro it renders only that part at ppm
    px/mm
    """
    if larg:
        ppm = larg / (FOGLIO[2] - FOGLIO[0])
    w, h = riquadro[2] - riquadro[0], riquadro[3] - riquadro[1]
    pr = tempfile.mkdtemp(prefix="profilo_", dir=W)
    us = W + "browser.png"
    ht = W + "vista.html"
    A = None
    P, H = round(w * ppm), round(h * ppm)
    open(ht, "w", encoding="utf8").write(
        '<!doctype html><style>html,body{margin:0;overflow:hidden}img{position:absolute;left:%.3fpx;top:%.3fpx;width:%.3fpx;height:%.3fpx}</style><img src="file:///%s">'
        % (
            (FOGLIO[0] - riquadro[0]) * ppm,
            (FOGLIO[1] - riquadro[1]) * ppm,
            (FOGLIO[2] - FOGLIO[0]) * ppm,
            (FOGLIO[3] - FOGLIO[1]) * ppm,
            file.replace("\\", "/"),
        )
    )
    if os.path.exists(us):
        os.remove(us)
    CH = next(
        c
        for c in (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        )
        if os.path.exists(c)
    )
    try:
        subprocess.run(
            [
                CH,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--allow-file-access-from-files",
                "--user-data-dir=" + pr,
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--window-size=%d,%d" % (P, H),
                "--screenshot=" + us,
                "file:///" + ht.replace("\\", "/"),
            ],
            capture_output=True,
            timeout=240,
        )
        A = cv2.imread(us)
    finally:
        shutil.rmtree(pr, ignore_errors=True)
    if A is None:
        raise RuntimeError("Chrome non ha reso " + file)
    return A[:H, :P]


# boundary lines between the zones: (name, "v" or "h", position, from, to)
CONFINI = list(progetto("checks.seams"))


def giunti(F, p=12, lato=26.0, passo=60.0):
    """pairs sheet | vector along every boundary: 8 boxes of 60 x 26 mm per page -> checks/20_giunti_NN.jpg"""
    from PIL import Image, ImageDraw, ImageFont

    X = progetto("checks.tiles_x_mm")
    Y = progetto("checks.tiles_y_mm")
    V = np.vstack(
        [np.hstack([chrome(F, None, (a, c, b, d), p) for a, b in zip(X, X[1:])]) for c, d in zip(Y, Y[1:])]
    )
    m = cv2.imread(R + "/work/disegno_colore.png")
    T = []
    for n, v, c, a, b in CONFINI:
        k = int(np.ceil((b - a) / passo))
        for i in range(k):
            s = a + i * (b - a) / k
            e = s + passo
            q = (c - lato / 2, s, c + lato / 2, e) if v == "v" else (s, c - lato / 2, e, c + lato / 2)
            q = (max(q[0], CASA[0]), max(q[1], CASA[1]), min(q[2], CASA[2]), min(q[3], CASA[3]))
            f = m[
                round((q[1] + SCARTO[1]) * 10) : round((q[3] + SCARTO[1]) * 10),
                round((q[0] + SCARTO[0]) * 10) : round((q[2] + SCARTO[0]) * 10),
            ]
            t = V[
                round((q[1] - CASA[1]) * p) : round((q[3] - CASA[1]) * p),
                round((q[0] - CASA[0]) * p) : round((q[2] - CASA[0]) * p),
            ]
            f = cv2.resize(f, t.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            T.append(
                (
                    v,
                    "%s  x %.0f-%.0f  y %.0f-%.0f" % (n, q[0], q[2], q[1], q[3]),
                    (
                        np.hstack([f, np.full((f.shape[0], 6, 3), 255, np.uint8), t])
                        if v == "v"
                        else np.vstack([f, np.full((6, f.shape[1], 3), 255, np.uint8), t])
                    ),
                )
            )
    for f in os.listdir(R + "/checks"):
        if f.startswith("20_giunti_"):
            os.remove(R + "/checks/" + f)
    ft = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
    N = 0
    for v, nc, nr, w, h in (("v", 3, 3, 640, 750), ("h", 2, 4, 740, 660)):
        L = [t for t in T if t[0] == v]
        for i in range(0, len(L), nc * nr):
            N += 1
            I = Image.new("RGB", (nc * w, nr * h), "white")
            d = ImageDraw.Draw(I)
            for j, (_, t, A) in enumerate(L[i : i + nc * nr]):
                x, y = j % nc * w, j // nc * h
                d.text((x + 4, y + 2), t, font=ft, fill="#333")
                I.paste(Image.fromarray(A[..., ::-1]), (x, y + 26))
            I.save(R + "/checks/20_giunti_%02d.jpg" % N, quality=88)


# unified class -> family, to compare equivalent classes: graphites with each other, timbers with each other
FAMIGLIE = {}


def famiglia(c):
    return (
        "grafite"
        if c.startswith("grafite") or c in ("matita_scura",)
        else (
            "legno"
            if "legno" in c or c in ("coppo", "boiserie")
            else (
                "chiaro"
                if c in ("carta", "sezione", "parete_rosa", "terreno", "marmo")
                or c.startswith(("zoccolo", "telaio"))
                else c
            )
        )
    )


def analisi(M):
    """possible duplicates between different zones and uncovered areas -> work/unione/analisi.json"""
    from shapely.geometry import Polygon, box
    from shapely.strtree import STRtree
    from shapely.ops import unary_union

    P = piatte(M)
    G = []
    I = []
    for q in P:
        if q.get("aperta") or not q["classe"]:
            continue
        g = Polygon(
            E.appiana(q["c"], 0.3), [E.appiana(h, 0.3) for h in q["fori"] if len(E.appiana(h, 0.3)) > 2]
        ).buffer(0)
        if g.area > 0.05:
            G.append(g)
            I.append(q)
    T = STRtree(G)
    D = {}
    for i, g in enumerate(G):
        for j in T.query(g):
            j = int(j)
            if j <= i or I[i]["zona"] == I[j]["zona"]:
                continue
            a = g.intersection(G[j]).area
            m = min(g.area, G[j].area)
            fam = famiglia(I[i]["classe"]) == famiglia(I[j]["classe"])
            # same material: half of the smaller one; different material: only if they have nearly the same
            # outline
            if a > 0.2 and (a > 0.5 * m if fam else a > 0.75 * max(g.area, G[j].area)):
                k = (id(I[i]["ref"]), id(I[j]["ref"]))
                d = D.setdefault(
                    k,
                    dict(
                        a=[I[i]["zona"], I[i]["ref"]["id"], I[i]["nome"], I[i]["classe"], I[i]["liv"]],
                        b=[I[j]["zona"], I[j]["ref"]["id"], I[j]["nome"], I[j]["classe"], I[j]["liv"]],
                        area=0.0,
                        aree=[round(g.area, 1), round(G[j].area, 1)],
                        quota=0,
                        riq=[round(v, 1) for v in g.intersection(G[j]).bounds],
                    ),
                )
                d["area"] = round(d["area"] + a, 2)
                d["quota"] = max(d["quota"], round(a / m, 2))
                d["simili"] = round(a / max(g.area, G[j].area), 2)
    # shapes that another zone covers almost entirely
    et = E.etichette(P, progetto("drawing.building_area_mm"), 5)
    vis = np.bincount(et[et >= 0], minlength=len(P))
    sep = []
    for i, q in enumerate(P):
        if not q["classe"] or q.get("aperta"):
            continue
        X = np.round((E.appiana(q["c"], 0.3) - np.array(CASA[:2])) * 5 - 0.5).astype(np.int32)
        a0, b0 = X.min(0)
        a1, b1 = X.max(0) + 1
        if a0 < 0 or b0 < 0 or a1 > et.shape[1] or b1 > et.shape[0]:
            continue
        k = np.zeros((b1 - b0, a1 - a0), np.uint8)
        cv2.fillPoly(k, [X - (a0, b0)], 1)
        t = et[b0:b1, a0:a1][k > 0]
        if len(t) < 25 or vis[i] > 0.1 * len(t):
            continue
        c = collections.Counter(P[j]["zona"] for j in t if j >= 0 and j != i)
        z, n = c.most_common(1)[0]
        if z != q["zona"] and n > 0.5 * len(t):
            sep.append(
                dict(
                    zona=q["zona"],
                    id=q["ref"]["id"],
                    nome=q["nome"],
                    classe=q["classe"],
                    z=q["liv"],
                    mm2=round(len(t) / 25, 1),
                    coperta_da=z,
                    forma=collections.Counter(P[j]["ref"]["id"] for j in t if P[j]["zona"] == z).most_common(
                        1
                    )[0][0],
                    riq=[
                        round(float(v), 1) for v in (*(X.min(0) / 5 + CASA[:2]), *(X.max(0) / 5 + CASA[:2]))
                    ],
                )
            )
    dop = sorted(D.values(), key=lambda d: -d["area"])
    U_ = unary_union([g.buffer(0.01) for g in G])
    B = []
    amb = [
        (
            q["nome"],
            q["id"],
            Polygon(
                E.appiana(E.da_comune(q["contorno"]), 0.3),
                [E.appiana(E.da_comune(h), 0.3) for h in q.get("fori", [])],
            ).buffer(0),
        )
        for q in (
            E.leggi(R + "/vector/model/ambienti.json") if progetto("drawing.cut_section") else {"forme": []}
        )["forme"]
    ]
    parti = lambda g: [p for p in getattr(g, "geoms", [g]) if p.area > 0]
    for n, i, g in amb:
        for p in parti(g.difference(U_).buffer(-0.05).buffer(0.05)):
            if p.area > 2:
                B.append(
                    dict(
                        ambiente=n,
                        id=i,
                        area=round(p.area, 1),
                        riq=[round(v, 1) for v in p.bounds],
                        punto=[round(v, 1) for v in p.representative_point().coords[0]],
                    )
                )
    casa = unary_union([U_.intersection(box(*CASA))] + [a[2] for a in amb])
    pieno = unary_union([Polygon(p.exterior) for p in parti(casa.buffer(0.4))]).buffer(-0.4)
    for p in parti(pieno.difference(unary_union([U_] + [a[2] for a in amb])).buffer(-0.05).buffer(0.05)):
        if p.area > 2:
            B.append(
                dict(
                    ambiente="fuori dagli ambienti",
                    id=None,
                    area=round(p.area, 1),
                    riq=[round(v, 1) for v in p.bounds],
                    punto=[round(v, 1) for v in p.representative_point().coords[0]],
                )
            )
    B.sort(key=lambda b: -b["area"])
    scrivi(W + "analisi.json", dict(doppioni=dop, sepolte=sep, buchi=B))
    return dop, B, sep


CASA = progetto("drawing.building_area_mm")  # box of the building for the measures


def foglio_casa():
    f = W + "casa_10ppmm.png"
    if not os.path.exists(f):
        im = cv2.imread(R + "/work/disegno_colore.png")
        x0, y0 = [round((CASA[i] - FOGLIO[i]) * 10) for i in (0, 1)]
        cv2.imwrite(
            f, im[y0 : y0 + round((CASA[3] - CASA[1]) * 10), x0 : x0 + round((CASA[2] - CASA[0]) * 10)]
        )
    return cv2.imread(f)


def interni(P, pm=10):
    """index of the visible shape per pixel and distance from the nearest visible edge (px)"""
    et = E.etichette(P, CASA, pm)
    b = np.zeros(et.shape, np.uint8)
    d = et[:, 1:] != et[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    d = et[1:] != et[:-1]
    b[1:] |= d
    b[:-1] |= d
    return et, cv2.distanceTransform(1 - b, cv2.DIST_L2, 3)


def misura_toni(M):
    """readings of every graphite field (unique shapes one by one, shapes of the prototypes over all the
    instances) -> work/unione/toni_letti.json
    """
    P = piatte(M)
    et, D = interni(P)
    im = foglio_casa()
    H, w = et.shape
    ok = (et >= 0) & (D > 3)
    idx = np.nonzero(ok.ravel())[0]
    v = et.ravel()[idx]
    o = np.argsort(v, kind="stable")
    v, idx = v[o], idx[o]
    t = np.r_[0, np.nonzero(np.diff(v))[0] + 1, len(v)]
    K = {}
    C = im.reshape(-1, 3)
    PF = {
        n: sorted(range(len(p["forme"])), key=lambda i: p["forme"][i]["z"]) for n, p in M["prototipi"].items()
    }
    cont = collections.Counter()
    chi = []
    for q in P:  # key of every flat shape: unique shape or (prototype, index)
        r = q["ref"]
        if "prototipo" in r:
            k = cont[id(r)]
            cont[id(r)] += 1
            chi.append(("p", r["prototipo"], PF[r["prototipo"]][k]))
        else:
            chi.append(("f", r["n"]))
    G = collections.defaultdict(list)
    for a, z in zip(t[:-1], t[1:]) if len(v) else ():
        q = P[v[a]]
        if (
            q["classe0"]
            and (q["classe0"].startswith("grafite") or q.get("toni"))
            and q["classe0"] != "matita_scura"
            and (q.get("toni") or {}).get("asse") != "radiale"
        ):
            G[chi[v[a]]].append((q, idx[a:z]))
    o = []
    for k, L in G.items():
        n = sum(len(i) for _, i in L)
        q = L[0][0]
        r = dict(chiave=list(k), zona=q["zona"], nome=q["nome"], classe=q["classe0"], mm2=round(n / 100, 1))
        if n < 25:
            continue
        c = np.concatenate([C[i] for _, i in L]).astype(np.float32)
        r["mediana"] = E.esa(np.median(c, 0))
        r["L"] = round(float(np.median(c.mean(1))), 1)
        if q.get("toni"):
            r["sfuma"] = [[round(q["toni"][h][0], 1), E.esa(q["toni"][h][1])] for h in "ab"]
            r["asse"] = q["toni"]["asse"]
        if k[0] == "f" and n > 4000:  # course along x and y: medians of ten bands
            i = L[0][1]
            Y, X = np.divmod(i, w)
            l = c.mean(1)
            for ax, u in (("x", X), ("y", Y)):
                e = np.percentile(u, np.linspace(0, 100, 11))
                m = [float(np.median(l[(u >= a) & (u <= b)])) for a, b in zip(e[:-1], e[1:])]
                r["fasce_" + ax] = [round(x, 1) for x in m]
                r["pos_" + ax] = [
                    round(float((a + b) / 20 + CASA[0 if ax == "x" else 1]), 1) for a, b in zip(e[:-1], e[1:])
                ]
        o.append(r)
    scrivi(W + "toni_letti.json", o)
    return o


def blocchi(M, passo=4.0):
    """map of the tones: mean of the sheet and of the vector (version foglio, with the lines) in squares of
    'passo' mm -> work/unione/toni.png and statistics
    """
    k = {c: bgr(h) for c, h in M["colori"].items()}
    P = piatte(M)
    V = E.raster(P, CASA, 4, k, sfondo=tuple(k["carta"]), ss=2).astype(np.float32)
    I = foglio_casa()
    n = int(passo * 4)
    h, w = V.shape[0] // n, V.shape[1] // n
    f = lambda A: cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = f(I[: h * int(passo * 10), : w * int(passo * 10)])
    b = f(V[: h * n, : w * n])
    d = b.mean(2) - a.mean(2)
    return a, b, d


def misura_classi(M):
    """for every zone and class: shapes, current colour, median read on the sheet (inside the visible shapes,
    0.3 mm from the edge, gradients excluded) -> work/unione/classi.json
    """
    q0 = progetto("drawing.building_area_mm")
    pm = 10
    P = piatte(M)
    et = E.etichette(P, q0, pm)
    h, w = et.shape
    im = cv2.imread(R + "/work/disegno_colore.png")
    x0, y0 = [round((q0[i] - FOGLIO[i]) * 10) for i in (0, 1)]
    im = im[y0 : y0 + h, x0 : x0 + w].copy()
    b = np.zeros((h, w), np.uint8)
    d = et[:, 1:] != et[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    d = et[1:] != et[:-1]
    b[1:] |= d
    b[:-1] |= d
    D = cv2.distanceTransform(1 - b, cv2.DIST_L2, 3)
    ok = (et >= 0) & (D > 3)
    v = et[ok]
    c = im[ok]
    o = np.argsort(v, kind="stable")
    v, c = v[o], c[o]
    t = np.r_[0, np.nonzero(np.diff(v))[0] + 1, len(v)]
    G = collections.defaultdict(list)
    N = collections.Counter()
    A = collections.Counter()
    for q in P:
        if q["classe"]:
            N[(q["zona"], q["classe0"], q["classe"])] += 1
    for a, z in zip(t[:-1], t[1:]) if len(v) else ():
        q = P[v[a]]
        k = (q["zona"], q["classe0"], q["classe"])
        A[k] += z - a
        if not q.get("toni") and z - a >= 8:
            G[k].append(c[a:z])
    o = [
        dict(
            zona=k[0],
            classe=k[1],
            unificata=k[2],
            forme=n,
            mm2=round(A[k] / 100, 1),
            adesso=M["colori"][k[2]],
            letto=E.esa(np.median(np.concatenate(G[k]), 0)) if G[k] else None,
            forme_lette=len(G[k]),
        )
        for k, n in sorted(N.items(), key=lambda t: (t[0][2], t[0][0]))
    ]
    scrivi(W + "classi.json", o)
    return o, G


def main():
    a = argparse.ArgumentParser()
    for k in ("versioni", "niente-fogli", "analisi", "classi", "giunti", "vicino", "toni"):
        a.add_argument("--" + k, action="store_true")
    a = a.parse_args()
    avv = []
    M = applica(carica(avv), avv, toni=not a.toni)
    PR = M["tavolozza"]["principale"]
    J = dict(
        unita="mm, assi del disegno, y in giu'; colori letti sul foglio (versione 'foglio')",
        zone=M["caricate"],
        mancanti=M["saltate"],
        colori=M["colori"],
        penne={k: list(v) for k, v in E.PENNE_LETTE.items()},
        forme=[{k: v for k, v in q.items() if k not in ("n", "zs", "classe0", "riq0")} for q in M["forme"]],
        prototipi={
            k: dict(
                zona=p["zona"], forme=[{t: v for t, v in q.items() if t != "classe0"} for q in p["forme"]]
            )
            for k, p in M["prototipi"].items()
            if any(u["prototipo"] == k for u in M["istanze"])
        },
        istanze=M["istanze"],
    )
    scrivi(R + "/vector/model/tavola.json", J)
    F = R + "/out/tavola_elementi.svg"
    svg(M, PR, F)
    if a.versioni:
        for v in M["tavolozza"]["versioni"]:
            if v != PR:
                svg(M, v, R + "/out/tavola_elementi_%s.svg" % v)
    print(
        "zone caricate %s; mancanti %s; %d forme, %d prototipi, %d istanze, %d escluse; svg %.0f KB; %.0f s"
        % (
            " ".join(M["caricate"]),
            " ".join(M["saltate"]) or "nessuna",
            len(M["forme"]),
            len(J["prototipi"]),
            len(M["istanze"]),
            len(M["escluse"]),
            os.path.getsize(F) / 1024,
            time.time() - T0,
        ),
        flush=True,
    )
    if not a.niente_fogli:
        A = chrome(F, 3600)
        cv2.imwrite(R + "/checks/20_tavola_vettoriale.jpg", A, [1, 90])
        print(
            "checks/20_tavola_vettoriale.jpg %dx%d, %.0f s" % (*A.shape[1::-1], time.time() - T0), flush=True
        )
        c = W + "foglio_1800.png"
        if not os.path.exists(c):
            m = cv2.imread(R + "/work/disegno_colore.png")
            cv2.imwrite(
                c, cv2.resize(m, (1793, round(1793 * m.shape[0] / m.shape[1])), interpolation=cv2.INTER_AREA)
            )
        m = cv2.imread(c)
        v = cv2.resize(A, m.shape[1::-1], interpolation=cv2.INTER_AREA)
        cv2.imwrite(
            R + "/checks/20_tavola.jpg",
            np.hstack([m, np.full((m.shape[0], 14, 3), 255, np.uint8), v]),
            [1, 90],
        )
    if a.analisi:
        d, b, se = analisi(M)
        print("%d sospetti doppioni, %d buchi; %.0f s" % (len(d), len(b), time.time() - T0))
        for q in d[:70]:
            print("DOPPIO", q["area"], q["quota"], q["simili"], q["a"], q["b"], q["riq"])
        for q in b[:40]:
            print("BUCO", q)
        print(len(se), "forme sepolte da un'altra zona")
        for q in se[:60]:
            print("SEPOLTA", *q.values())
    if a.toni:
        o = misura_toni(M)
        print(len(o), "campi letti; %.0f s" % (time.time() - T0))
    if a.classi:
        o, _ = misura_classi(M)
        for q in o:
            print(
                q["unificata"],
                q["zona"],
                q["classe"],
                q["forme"],
                q["mm2"],
                q["adesso"],
                q["letto"],
                q["forme_lette"],
            )
        print("%.0f s" % (time.time() - T0))
    if a.giunti:
        giunti(F)
        print("checks/20_giunti_NN.jpg, %.0f s" % (time.time() - T0))
    if a.vicino:
        Q = progetto("checks.close_views_mm")
        L = 880
        m = cv2.imread(R + "/work/disegno_colore.png")
        for i, q in enumerate(Q):
            p = L / (q[2] - q[0])
            v = chrome(F, None, q, p)
            c = m[
                int((q[1] + SCARTO[1]) * 10) : int((q[3] + SCARTO[1]) * 10),
                int((q[0] + SCARTO[0]) * 10) : int((q[2] + SCARTO[0]) * 10),
            ]
            cv2.imwrite(
                R + "/checks/20a_%02d.jpg" % (i + 1),
                np.hstack(
                    [
                        cv2.resize(c, v.shape[1::-1], interpolation=cv2.INTER_CUBIC),
                        np.full((v.shape[0], 14, 3), 255, np.uint8),
                        v,
                    ]
                ),
                [1, 90],
            )
        print("checks/20a_01..15.jpg, %.0f s" % (time.time() - T0))
    for v in avv:
        print("avviso:", v)
    return M


if __name__ == "__main__":
    main()
