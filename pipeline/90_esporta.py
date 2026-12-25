"""Final exports of the joined sheet, to be run every time the sheet changes (after 82_unione.py).

Usage: python -I pipeline/90_esporta.py [--versione NAME] [--salta-png]
       (NAME: any version of tavolozza.json except the main one, which is the default)
Reads:  out/tavola_elementi.svg (or the chosen version), vector/model/tavola.json: read only
Writes: out/finale/FILE_NAME[_VERSION].svg .pdf .dxf .png, LEGGIMI.txt; work/finale/controllo.jpg,
        controllo.json (FILE_NAME: output.file_name of project.json)
PDF: headless Chrome, then the page is brought to its exact size with PyMuPDF. PNG: the PDF rendered in strips with
PyMuPDF. DXF: ASCII AC1015 written here.
"""

import sys, os, re, json, math, argparse, collections, importlib.util, subprocess, tempfile, shutil, time, ctypes, datetime
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

R = R.replace("\\", "/")
s = importlib.util.spec_from_file_location("elementi", METODO + "/70_elementi.py")
E = importlib.util.module_from_spec(s)
s.loader.exec_module(E)
np, cv2 = E.np, E.cv2
cv2.setNumThreads(3)
from comune import progetto
import pymupdf as fitz
from PIL import Image

OUT, W, NS = R + "/out/finale/", R + "/work/finale/", "{http://www.w3.org/2000/svg}"
T0 = time.time()
DPI = 300
TITOLO = progetto("output.title")
os.makedirs(OUT, exist_ok=True)
os.makedirs(W, exist_ok=True)
slug = lambda n: re.sub(
    "-+", "-", "".join(c if c.isalnum() and c.isascii() else "-" for c in n.lower())
).strip("-")


def posa(tmp, f):
    try:
        os.replace(tmp, f)
    except PermissionError:
        raise SystemExit("%s e' aperto in un altro programma: chiuderlo e rilanciare" % f)


def leggi(ver):
    """SVG and model of the same run of the union: every shape must have the same contour, class and pen in
    the two files. If the union is still writing, it waits (up to 5 minutes)
    """
    f = R + "/out/tavola_elementi%s.svg" % ("_" + ver if ver else "")
    C = collections.Counter
    for giro in range(60):
        try:
            t = open(f, encoding="utf8").read()
            r = ET.fromstring(t.encode("utf8"))
            J = json.load(open(R + "/vector/model/tavola.json", encoding="utf8"))
            te = [g for g in r.iter(NS + "g") if g.get("id") == "testo-tracciati"]
            scr = {id(p) for g in te for p in g.iter()}
            usati = {i["prototipo"] for i in J["istanze"]}

            def firma(q):
                return (
                    "" if q.get("gradiente") else q["classe"] or "",
                    q["penna"] or "",
                    " ".join(
                        E.d_svg(E.da_comune(c), chiudi=not q.get("aperta"))
                        for c in [q["contorno"], *q["fori"]]
                    ),
                )

            def firma_svg(p):
                k = p.get("class", "").split()
                return (
                    (
                        ""
                        if "url(#" in p.get("style", "")
                        else next((c[2:] for c in k if c.startswith("f-")), "")
                    ),
                    next((c[2:] for c in k if c.startswith("p-")), ""),
                    p.get("d"),
                )

            a = C(
                map(
                    firma,
                    [*J["forme"], *(q for k, v in J["prototipi"].items() if k in usati for q in v["forme"])],
                )
            )
            b = C(firma_svg(p) for p in r.iter(NS + "path") if id(p) not in scr)
            d = sum((a - b).values()) + sum((b - a).values())
            n = len(J["istanze"]) - sum(1 for _ in r.iter(NS + "use"))
            if not d and not n:
                return t, r, J, te
            motivo = "%d forme e %d istanze diverse" % (d, abs(n))
        except (ET.ParseError, ValueError) as e:
            motivo = str(e)
        if not giro:
            print("SVG e tavola.json non coincidono (%s): aspetto che l'unione finisca" % motivo, flush=True)
        time.sleep(5)
    raise SystemExit(
        "SVG e tavola.json non vengono dallo stesso giro (%s): rilanciare 82_unione.py%s"
        % (motivo, " --versioni" if ver else "")
    )


def svg_pulito(t, r):
    vivi = [
        e.tag for e in r.iter() if e.tag in (NS + "text", NS + "image", NS + "script", NS + "foreignObject")
    ]
    fuori = re.findall(r'(?:href|src)="(?!#)[^"]*"|url\((?!#)[^)]*\)|@import|@font-face', t)
    assert not vivi and not fuori, "nell'SVG ci sono testo vivo, immagini o riferimenti esterni: %s %s" % (
        vivi[:3],
        fuori[:3],
    )
    d = progetto("output.description")
    t = t if t.lstrip().startswith("<?xml") else '<?xml version="1.0" encoding="UTF-8"?>\n' + t
    t = (
        re.sub(r"\s*<desc>.*?</desc>", "", t, count=1, flags=re.S)
        if re.search(r"</title>\s*<desc>", t)
        else t
    )
    return t.replace("</title>", "</title>\n<desc>%s</desc>" % escape(d), 1)


def pdf(t, w, h, f):
    pr = tempfile.mkdtemp(prefix="profilo_", dir=W)
    ht, gr = W + "stampa.html", W + "grezzo.pdf"
    CH = next(
        c
        for c in (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        )
        if os.path.exists(c)
    )
    open(ht, "w", encoding="utf8").write(
        '<!doctype html><meta charset="utf-8"><style>@page{size:%gmm %gmm;margin:0}html,body{margin:0;padding:0}svg{display:block;position:absolute;left:0;top:0}*{print-color-adjust:exact}</style>%s'
        % (w, h, t[t.index("<svg") :])
    )
    if os.path.exists(gr):
        os.remove(gr)
    try:
        subprocess.run(
            [
                CH,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--user-data-dir=" + pr,
                "--no-pdf-header-footer",
                "--print-to-pdf=" + gr,
                "file:///" + ht,
            ],
            capture_output=True,
            timeout=300,
        )
    finally:
        shutil.rmtree(pr, ignore_errors=True)
    if not os.path.exists(gr):
        raise SystemExit("Chrome non ha scritto il PDF")
    D = fitz.open(gr)
    p0 = D[0].rect
    assert len(D) == 1, "%d pagine" % len(D)
    k = 72 / 25.4
    a, b = w * k, h * k
    H = p0.height
    assert abs(p0.width - a) < 2 and abs(H - b) < 2, "pagina di Chrome %s" % p0
    # the top left corner stays fixed
    D.xref_set_key(D[0].xref, "MediaBox", "[0 %.4f %.4f %.4f]" % (H - b, a, H))
    [D.xref_set_key(D[0].xref, x, "null") for x in ("CropBox", "TrimBox", "BleedBox", "ArtBox")]
    D.set_metadata(dict(title=TITOLO, creator="pipeline/90_esporta.py", producer="Chrome, PyMuPDF"))
    D.save(f + ".tmp", garbage=3, deflate=True)
    D.close()
    posa(f + ".tmp", f)


def png(fp, w, h, f):
    P, H = round(w / 25.4 * DPI), round(h / 25.4 * DPI)
    A = np.empty((H, P, 3), np.uint8)
    D = fitz.open(fp)
    p = D[0]
    k = DPI / 72
    L = p.get_displaylist()
    for y in range(0, H, 1000):
        n = min(1000, H - y)
        q = L.get_pixmap(
            matrix=fitz.Matrix(k, k),
            colorspace=fitz.csRGB,
            alpha=False,
            clip=fitz.Rect(0, y / k, p.rect.width, (y + n) / k),
        )
        X = (
            np.frombuffer(q.samples, np.uint8)
            .reshape(q.height, q.stride)[:, : q.width * 3]
            .reshape(q.height, q.width, 3)
        )
        o = y - q.y
        assert 0 <= o and q.height - o >= n - 1 and q.width >= P - 1, (y, q.irect)
        X = X[o : o + n, :P]
        A[y : y + len(X), : X.shape[1]] = X
        if len(X) < n:
            A[y + len(X) : y + n] = A[y + len(X) - 1]
        if X.shape[1] < P:
            A[y : y + n, X.shape[1] :] = A[y : y + n, X.shape[1] - 1 : X.shape[1]]
    Image.fromarray(A).save(f + ".tmp", "PNG", dpi=(DPI, DPI), compress_level=6)
    posa(f + ".tmp", f)
    return A


# ---- DXF
PESI = [0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100]


def polilinea(c, chiusa, fx, fy):
    """contour of the common format (arcs with their centre) -> vertices (x, y, bulge). fy flips the axis, so
    the direction of the arcs changes
    """
    V = []
    p = None

    def a(x, y, b=0.0):
        nonlocal p
        if p is not None and math.dist(p, (x, y)) < 1e-6:
            return
        if V:
            V[-1][2] = b
        V.append([fx(x), fy(y), 0.0])
        p = (x, y)

    for k in c:
        if k[0] in "ML":
            a(*k[1:])
        elif k[0] == "A":
            _, cx, cy, r, senso, x, y = k
            v = 1 if senso > 0 else -1
            d = (math.atan2(y - cy, x - cx) - math.atan2(p[1] - cy, p[0] - cx)) * v % (2 * math.pi)
            a(x, y, -v * math.tan(d / 4))
        elif k[0] == "C":
            for q in E.appiana([("M", *p), tuple(k)], 0.05, chiudi=False)[1:]:
                a(*map(float, q))
        elif k[0] == "Q":
            a0 = np.array(p)
            b, e = np.array(k[1:3]), np.array(k[3:5])
            n = max(1, math.ceil(math.sqrt(np.hypot(*(a0 - 2 * b + e)) / (4 * 0.005))))
            for u in np.linspace(0, 1, n + 1)[1:]:
                a(*map(float, a0 * (1 - u) ** 2 + 2 * b * u * (1 - u) + e * u * u))
    if chiusa and len(V) > 2 and math.dist(V[0][:2], V[-1][:2]) < 1e-6:
        V.pop()
    return V


def comandi(d):
    """absolute SVG path -> commands, one at a time, split into contours"""
    o = []
    n = dict(M=2, L=2, Q=4, C=6, A=7, Z=0)
    for c, v in re.findall(r"([MLQCAZ])([^A-Za-z]*)", d):
        v = [float(x) for x in re.findall(r"-?[\d.]+(?:e-?\d+)?", v)]
        if c == "M":
            o.append([])
        for i in range(0, max(1, len(v)), n[c] or 1):
            o[-1].append((c, *v[i : i + n[c]]))
    assert not re.search(r"[a-zHVST]", re.sub(r"\de-?\d", "", d)), "comandi SVG non previsti"
    return o


def aci(h):
    """CAD colour nearest to the hue, darkened so that it can be read on a white background too"""
    c = np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], float)
    c *= min(1, 125 / max(c.mean(), 1))
    T = {}
    for i in range(10, 250):
        t, l, m = (i // 10 - 1) * 15, [1, 0.65, 0.5, 0.3, 0.15][i % 10 // 2], i % 2
        r = [max(0, min(1, abs((t / 60 + o) % 6 - 3) - 1)) for o in (0, 4, 2)]
        T[i] = np.array([255 * l * (1 - (1 - x) * (0.5 if m else 1)) for x in r])
    for i, g in zip(range(250, 256), (51, 91, 132, 173, 214, 255)):
        T[i] = np.array([g] * 3, float)
    return min(T, key=lambda i: ((T[i] - c) ** 2).sum())


def dxf(J, te, riq, f):
    x0, y0, x1, y1 = riq
    X, Y = (lambda x: x - x0), (lambda y: y1 - y)
    L = []
    n = [0x100]
    piani = {}

    def h():
        n[0] += 1
        return "%X" % n[0]

    def g(*a):
        for c, v in zip(a[::2], a[1::2]):
            L.append("%d\n%s" % (c, ("%.6f" % (v + 0.0)) if isinstance(v, float) else v))

    def piano(q):
        cl, pe = q["classe"], q["penna"]
        k = (
            cl + ("" if pe else "-campitura")
            if cl
            else "sfumatura" + ("" if pe else "-campitura") if q.get("gradiente") else "linea_" + pe
        )
        piani.setdefault(k, J["colori"].get(cl, "#808080") if cl else J["penne"][pe][1] if pe else "#808080")
        return k, min(PESI, key=lambda p: abs(p - 100 * J["penne"][pe][0])) if pe else 0

    def poli(V, chiusa, liv, peso, pad):
        g(
            0,
            "LWPOLYLINE",
            5,
            h(),
            330,
            pad,
            100,
            "AcDbEntity",
            8,
            liv,
            370,
            peso,
            100,
            "AcDbPolyline",
            90,
            len(V),
            70,
            int(chiusa),
            43,
            0.0,
        )
        for x, y, b in V:
            g(10, x, 20, y)
            if b:
                g(42, b)

    def forma(q, fx, fy, pad):
        liv, peso = piano(q)
        ch = not q.get("aperta")
        for c in [q["contorno"], *q["fori"]]:
            V = polilinea(c, ch, fx, fy)
            if len(V) > 1:
                poli(V, ch, liv, peso, pad)

    usati = [k for k in J["prototipi"] if any(i["prototipo"] == k for i in J["istanze"])]
    nomi = {}
    T = {k: h() for k in "VPORT LTYPE LAYER STYLE VIEW UCS APPID DIMSTYLE BLOCK_RECORD".split()}
    for k in usati:
        b = slug(k)
        nomi[k] = b if b not in nomi.values() else b + "-%d" % len(nomi)
    rec = {b: h() for b in ("*Model_Space", "*Paper_Space", *nomi.values())}
    for b, k in [("*Model_Space", None), ("*Paper_Space", None), *((v, k) for k, v in nomi.items())]:
        g(
            0,
            "BLOCK",
            5,
            h(),
            330,
            rec[b],
            100,
            "AcDbEntity",
            8,
            "0",
            100,
            "AcDbBlockBegin",
            2,
            b,
            70,
            0,
            10,
            0.0,
            20,
            0.0,
            30,
            0.0,
            3,
            b,
            1,
            "",
        )
        if k:
            for q in sorted(J["prototipi"][k]["forme"], key=lambda q: q["z"]):
                forma(q, lambda x: x, lambda y: -y, rec[b])
        g(0, "ENDBLK", 5, h(), 330, rec[b], 100, "AcDbEntity", 8, "0", 100, "AcDbBlockEnd")
    blocchi, L = L, []
    ms = rec["*Model_Space"]
    for q in sorted(J["forme"], key=lambda q: q["z"]):
        forma(q, X, Y, ms)
    for i in J["istanze"]:
        g(
            0,
            "INSERT",
            5,
            h(),
            330,
            ms,
            100,
            "AcDbEntity",
            8,
            "0",
            100,
            "AcDbBlockReference",
            2,
            nomi[i["prototipo"]],
            10,
            float(X(i["x"])),
            20,
            float(Y(i["y"])),
            30,
            0.0,
            41,
            float(i["sx"]),
            42,
            float(i["sy"]),
            43,
            1.0,
        )
    for t in te:
        for p in t.iter(NS + "path"):
            piani.setdefault("scritte", p.get("fill") or "#806050")
            for c in comandi(p.get("d")):
                V = polilinea(c, True, X, Y)
                if len(V) > 1:
                    poli(V, True, "scritte", 0, ms)
    piani["foglio"] = "#b0b0b0"
    poli(
        [[0.0, 0.0, 0.0], [x1 - x0, 0.0, 0.0], [x1 - x0, y1 - y0, 0.0], [0.0, y1 - y0, 0.0]],
        True,
        "foglio",
        0,
        ms,
    )
    corpo, L = L, []
    REC = "AcDbSymbolTableRecord"

    def tab(k, voci):
        g(0, "TABLE", 2, k, 5, T[k], 330, 0, 100, "AcDbSymbolTable", 70, len(voci))
        if k == "DIMSTYLE":
            g(100, "AcDbDimStyleTable", 71, 0)
        for v in voci:
            g(0, k, 5, rec[v[3]] if k == "BLOCK_RECORD" else h(), 330, T[k], 100, REC, *v)
        g(0, "ENDTAB")

    w, a = x1 - x0, y1 - y0
    g(0, "SECTION", 2, "TABLES")
    tab(
        "VPORT",
        [
            (
                100,
                "AcDbViewportTableRecord",
                2,
                "*Active",
                70,
                0,
                10,
                0.0,
                20,
                0.0,
                11,
                1.0,
                21,
                1.0,
                12,
                w / 2,
                22,
                a / 2,
                13,
                0.0,
                23,
                0.0,
                14,
                10.0,
                24,
                10.0,
                15,
                10.0,
                25,
                10.0,
                16,
                0.0,
                26,
                0.0,
                36,
                1.0,
                17,
                0.0,
                27,
                0.0,
                37,
                0.0,
                40,
                a * 1.05,
                41,
                1.6,
                42,
                50.0,
                43,
                0.0,
                44,
                0.0,
                50,
                0.0,
                51,
                0.0,
                71,
                0,
                72,
                1000,
                73,
                1,
                74,
                3,
                75,
                0,
                76,
                0,
                77,
                0,
                78,
                0,
            )
        ],
    )
    tab(
        "LTYPE",
        [
            (100, "AcDbLinetypeTableRecord", 2, x, 70, 0, 3, "", 72, 65, 73, 0, 40, 0.0)
            for x in ("ByBlock", "ByLayer", "Continuous")
        ],
    )
    tab(
        "LAYER",
        [
            (100, "AcDbLayerTableRecord", 2, x, 70, 0, 62, 7 if x == "0" else aci(c), 6, "Continuous")
            for x, c in [("0", ""), *sorted(piani.items())]
        ],
    )
    tab(
        "STYLE",
        [
            (
                100,
                "AcDbTextStyleTableRecord",
                2,
                "Standard",
                70,
                0,
                40,
                0.0,
                41,
                1.0,
                50,
                0.0,
                71,
                0,
                42,
                2.5,
                3,
                "txt",
                4,
                "",
            )
        ],
    )
    tab("VIEW", [])
    tab("UCS", [])
    tab("APPID", [(100, "AcDbRegAppTableRecord", 2, "ACAD", 70, 0)])
    tab("DIMSTYLE", [])
    tab("BLOCK_RECORD", [(100, "AcDbBlockTableRecord", 2, b, 340, 0) for b in rec])
    g(0, "ENDSEC")
    d1, d2 = h(), h()
    tabelle, L = L, []
    g(
        0,
        "SECTION",
        2,
        "HEADER",
        9,
        "$ACADVER",
        1,
        "AC1015",
        9,
        "$DWGCODEPAGE",
        3,
        "ANSI_1252",
        9,
        "$INSUNITS",
        70,
        4,
        9,
        "$MEASUREMENT",
        70,
        1,
        9,
        "$LUNITS",
        70,
        2,
        9,
        "$EXTMIN",
        10,
        0.0,
        20,
        0.0,
        30,
        0.0,
        9,
        "$EXTMAX",
        10,
        w,
        20,
        a,
        30,
        0.0,
        9,
        "$LIMMIN",
        10,
        0.0,
        20,
        0.0,
        9,
        "$LIMMAX",
        10,
        w,
        20,
        a,
        9,
        "$HANDSEED",
        5,
        "%X" % (n[0] + 1),
        0,
        "ENDSEC",
        0,
        "SECTION",
        2,
        "CLASSES",
        0,
        "ENDSEC",
    )
    L += tabelle
    g(0, "SECTION", 2, "BLOCKS")
    L += blocchi
    g(0, "ENDSEC", 0, "SECTION", 2, "ENTITIES")
    L += corpo
    g(
        0,
        "ENDSEC",
        0,
        "SECTION",
        2,
        "OBJECTS",
        0,
        "DICTIONARY",
        5,
        d1,
        330,
        0,
        100,
        "AcDbDictionary",
        281,
        1,
        3,
        "ACAD_GROUP",
        350,
        d2,
        0,
        "DICTIONARY",
        5,
        d2,
        330,
        d1,
        100,
        "AcDbDictionary",
        281,
        1,
        0,
        "ENDSEC",
        0,
        "EOF",
    )
    open(f + ".tmp", "w", encoding="ascii", newline="\r\n").write("\n".join(L) + "\n")
    posa(f + ".tmp", f)


# ---- checks
def rileggi_dxf(f):
    """reader independent of the writer: code-value pairs -> counts and polylines, with the blocks exploded"""
    R_ = open(f, encoding="ascii").read().split("\n")
    C = [(int(a), b.strip()) for a, b in zip(R_[::2], R_[1::2]) if a.strip()]
    N = collections.Counter()
    H = collections.Counter()
    sez = blo = None
    ent = []
    blk = {}
    e = None
    liv = set()
    arc = 0
    for i, (c, v) in enumerate(C):
        if c == 0:
            e = [v, []]
            N[(sez, v)] += 1
            (blk.setdefault(blo, []) if sez == "BLOCKS" else ent if sez == "ENTITIES" else []).append(e)
        elif e:
            e[1].append((c, v))
        if c == 2 and C[i - 1] == (0, "SECTION"):
            sez = v
        if c == 2 and sez == "BLOCKS" and e[0] == "BLOCK":
            blo = v
            blk[blo] = []
        if c in (5, 105) and sez != "HEADER":
            H[v] += 1

    def linee(es):
        nonlocal arc
        o = []
        for t, g in es:
            # in the SVG the edge of the sheet is a rectangle, not a line
            if t == "LWPOLYLINE" and dict(g)[8] != "foglio":
                V = []
                ch = int(dict(g)[70]) & 1
                liv.add(dict(g)[8])
                for c, v in g:
                    if c == 10:
                        V.append([float(v), 0.0, 0.0])
                    elif c == 20:
                        V[-1][1] = float(v)
                    elif c == 42:
                        V[-1][2] = float(v)
                        arc += 1
                assert len(V) == int(dict(g)[90])
                P = []
                for a, b in zip(V, V[1:] + V[:1] if ch else V[1:]):
                    P.append(a[:2])
                    if a[2]:
                        an = 4 * math.atan(a[2])
                        m = complex(*a[:2])
                        q = complex(*b[:2])
                        z = (m + q) / 2 + (q - m) / 2 * 1j / math.tan(an / 2)
                        k = max(2, int(abs(m - z) * abs(an) / 0.1))
                        P += [
                            [
                                (z + (m - z) * complex(math.cos(an * u / k), math.sin(an * u / k))).real,
                                (z + (m - z) * complex(math.cos(an * u / k), math.sin(an * u / k))).imag,
                            ]
                            for u in range(1, k)
                        ]
                P.append((V[0] if ch else V[-1])[:2])
                o.append(np.array(P))
        return o

    G = {b: linee(v) for b, v in blk.items()}
    na = arc
    P = linee(ent)
    for t, g in ent:
        if t == "INSERT":
            d = dict(g)
            P += [l * (float(d[41]), float(d[42])) + (float(d[10]), float(d[20])) for l in G[d[2]]]
    assert max(H.values()) == 1, "maniglie doppie"
    return N, P, arc, len(liv)


def linee_svg(r, riq):
    """the same lines read from the published SVG, with the symbols exploded: y is turned upwards"""

    def di(e):
        return [
            (
                E.appiana(
                    [k for k in c if k[0] != "Z"] if not any(k[0] in "AQ" for k in c) else conv(c),
                    0.1,
                    chiudi=False,
                )
                if len(c)
                else None
            )
            for c in comandi(e.get("d"))
        ], e.get("d").count("Z")

    def conv(c):
        o = []
        for k in c:
            if k[0] == "A":
                o.append(("A", k[1], int(k[4]), int(k[5]), k[6], k[7]))
            elif k[0] == "Q":
                a = np.array(o[-1][-2:])
                b, e = np.array(k[1:3]), np.array(k[3:5])
                o.append(("C", *(a + 2 / 3 * (b - a)), *(e + 2 / 3 * (b - e)), *e))
            elif k[0] != "Z":
                o.append(k)
        return o

    def tutte(e):
        L, z = di(e)
        return [np.vstack([l, l[:1]]) if z else l for l in L]

    S = {y.get("id"): [l for p in y.iter(NS + "path") for l in tutte(p)] for y in r.iter(NS + "symbol")}
    dentro = {id(p) for y in r.iter(NS + "symbol") for p in y.iter()}
    P = [l for p in r.iter(NS + "path") if id(p) not in dentro for l in tutte(p)]
    for u in r.iter(NS + "use"):
        v = [float(x) for x in re.findall(r"-?[\d.]+", u.get("transform"))]
        sc = v[2:4] if len(v) > 2 else (1, 1)
        P += [l * sc + v[:2] for l in S[u.get("href")[1:]]]
    return [np.stack([l[:, 0] - riq[0], riq[3] - l[:, 1]], 1) for l in P]


def confronta(A, B, w, h, k=8):
    """distance between two sets of lines, mm (raster at 8 px/mm)"""

    def m(P):
        I = np.full((int(h * k), int(w * k)), 255, np.uint8)
        cv2.polylines(I, [np.round(p * k * 16).astype(np.int32) for p in P], False, 0, 1, cv2.LINE_8, 4)
        return I

    a, b = m(A), m(B)
    o = []
    for p, q in ((a, b), (b, a)):
        d = cv2.distanceTransform(q, cv2.DIST_L2, 5)[p == 0] / k
        o.append(round(float(d.max()), 3))
    return o


def ram():
    class M(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("f", ctypes.c_uint32)] + [
            (c, ctypes.c_size_t) for c in "abcdefgh"
        ]

    m = M()
    m.cb = ctypes.sizeof(M)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(m), m.cb)
    return m.a / 2**30


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument(
        "--versione",
        choices=[
            v
            for v in json.load(open(R + "/vector/model/tavolozza.json", encoding="utf8"))["versioni"]
            if v != "seppia_leggera"
        ],
    )
    a.add_argument("--salta-png", action="store_true")
    a = a.parse_args()
    ver = a.versione
    B = OUT + progetto("output.file_name") + ("_" + ver if ver else "")
    t, r, J, te = leggi(ver)
    vb = [float(v) for v in r.get("viewBox").split()]
    w, h = vb[2:]
    riq = (vb[0], vb[1], vb[0] + w, vb[1] + h)
    assert (r.get("width"), r.get("height")) == ("%gmm" % w, "%gmm" % h)
    q = {}
    senza = {c for p in r.iter(NS + "path") for c in p.get("class", "").split()} - set(
        re.findall(r"\.([fp]-[\w-]+)\{", t)
    )
    if senza:
        q["ATTENZIONE_classi_senza_colore_nell_svg"] = sorted(senza)
    t = svg_pulito(t, r)
    ET.fromstring(t.encode("utf8"))
    open(B + ".svg.tmp", "w", encoding="utf8", newline="\n").write(t)
    posa(B + ".svg.tmp", B + ".svg")
    pdf(t, w, h, B + ".pdf")
    D = fitz.open(B + ".pdf")
    p = D[0]
    dr = p.get_cdrawings()
    q["pdf"] = dict(
        pagina_mm=[round(v / 72 * 25.4, 3) for v in (p.rect.width, p.rect.height)],
        pagine=len(D),
        immagini=len(p.get_images(full=True)),
        caratteri=len(p.get_fonts()),
        tracciati=len(dr),
        riempiti=sum("f" in d["type"] for d in dr),
    )
    D.close()
    dxf(J, te, riq, B + ".dxf")
    N, P, arc, liv = rileggi_dxf(B + ".dxf")
    q["dxf"] = dict(
        entita={k[1]: v for k, v in N.items() if k[0] == "ENTITIES" and k[1] not in ("SECTION", "ENDSEC")},
        nei_blocchi={
            k[1]: v for k, v in N.items() if k[0] == "BLOCKS" and k[1] not in ("SECTION", "ENDSEC", "ENDBLK")
        },
        archi=arc,
        piani_usati=liv,
        distanza_massima_da_svg_mm=confronta(P, linee_svg(r, riq), w, h),
    )
    if not a.salta_png:
        A = png(B + ".pdf", w, h, B + ".png")
        q["png"] = dict(px=[A.shape[1], A.shape[0]], dpi=DPI)
        C = cv2.resize(A[:, :, ::-1], (1600, round(1600 * h / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(W + "controllo.jpg", C, [1, 88])
    oggi = datetime.date.today().strftime("%d/%m/%Y")
    open(OUT + "LEGGIMI.txt", "w", encoding="utf8").write(
        """%s: SVG (originale vettoriale a colori), PDF (vettoriale, da stampare al 100%%), DXF (contorni per CAD, un layer per materiale, senza campiture), PNG (immagine a %d dpi).
Scala: il disegno e' in scala %s (%g mm = 1 m) e i file sono al vero rispetto al foglio, %g x %g mm.
Unita': millimetri; nel DXF l'origine e' l'angolo in basso a sinistra del foglio e y va verso l'alto. Le scritte sono tracciati, non serve nessun carattere.
Versioni: senza suffisso = carta seppia leggera (la principale); _foglio = colori del foglio com'e' oggi; _carta_bianca = su carta bianca; _viva_1, _viva_2, _viva_3 = stessa carta della principale, colori via via piu' pieni, linee e scritte piu' scure; _seppia_scritte = la principale con le sole scritte piu' marcate.
Data: %s. Ridisegno dalle fotografie della tavola; si rigenera con: python -I pipeline/90_esporta.py [--versione NOME]
"""
        % (
            progetto("output.short_title"),
            DPI,
            progetto("drawing.scale"),
            progetto("drawing.mm_per_metre"),
            w,
            h,
            oggi,
        )
    )
    q["mb"] = {f: round(os.path.getsize(OUT + f) / 1e6, 2) for f in sorted(os.listdir(OUT))}
    q["ram_massima_gb"] = round(ram(), 2)
    q["secondi"] = round(time.time() - T0)
    json.dump(q, open(W + "controllo.json", "w", encoding="utf8"), indent=1)
    print(json.dumps(q, indent=1))
