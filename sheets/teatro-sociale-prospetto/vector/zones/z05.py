"""Zone z05, ground floor: string course (whole, also on the wing), rusticated piers, five French windows with surround and yellow band, plinth with blocks.

Units mm, axes of the drawing. The main body is written on the left and mirrored on the axis.
"""

import json

# the corona of the string course projects beyond the corner of the wall
RIQ = (280, 619, 664, 708.5)
MARGINE = 2


def costruisci(E):
    T, rett, poli = E.T, E.rett, E.poli
    E.classe("membratura_ombra")
    z = E.Zona("z05", RIQ, margine=MARGINE)
    K = json.load(open(E.R + "/vector/model/costruzione.json", encoding="utf8"))
    Y = {n: q["y"] for n, q in K["livelli"].items()}
    X = {n: q["x"] for n, q in [*K["assi"].items(), *K["fili"].items()]}
    # the other half
    AX = X["simmetria"]
    dx = lambda x: 2 * AX - x

    # ---- levels
    # corona, gola, fillet, fascia: median of 16 stretches
    m0, m4 = Y["marcapiano, filo alto"], Y["marcapiano, filo basso (corso 0)"]
    m1, m2, m3 = 623.4, 625.25, 625.7
    # seven equal courses
    zo, te = Y["corso 7 (zoccolo, filo alto)"], Y["terreno"]
    H = (zo - m4) / 7
    # surround; frame: outside, inside, inside, outside
    mo, or_ = Y["porte, mostra, filo alto"], Y["corso 2 (orecchie delle porte)"]
    f0, f1, f2, f3 = Y["porte, battuta, filo alto"], 640.95, 705.45, 706.1
    # glass: step, first upper edge, height (from the four rows of the five doors)
    PV, V0, HV = 15.51, 642.98, 13.62

    # ---- plan of the facade: axes of the doors and edges of the piers
    # half width of the opening between the piers: doors 1 2 4 5 (a single measure) and central door
    W, WC = 23.7, 24.7
    p1, p2 = X["campata esterna, asse, sinistra"], X["campata 2, asse"]
    mu, ala, fine = X["muro, filo sinistro"], X["muro, filo destro"], X["ala, muro, filo destro"]
    av = 363.4  # corner of the central projection: on the left of it the pier is set back
    MASCHI = [
        ("maschio d'angolo", mu, p1 - W),
        ("maschio, parte arretrata", p1 + W, av),
        ("maschio dell'avancorpo", av, p2 - W),
        ("maschio centrale", p2 + W, AX - WC),
    ]

    # ---- rusticated piers: seven equal courses and the plinth
    for n, a, b in MASCHI:
        P = z.prototipo(n + ", bugnato")
        for k in range(7):
            P.f(
                "bugnato",
                "bugnato_azzurro",
                "vista",
                rett(0, k * H, b - a, (k + 1) * H),
                E.LUCE,
                nome="corso %d" % (k + 1),
                staccata=True,
            )
        P.f("zoccolo", "zoccolo_azzurro", "vista", rett(0, zo - m4, b - a, te - m4), E.LUCE, staccata=True)
        z.usa(n + ", bugnato", a, m4, tipo="bugnato")
        z.usa(n + ", bugnato", dx(a), m4, sx=-1, tipo="bugnato")

    # ---- string course: the moulding runs on and projects over every pier; the corona extends S beyond the
    # edge
    # the gola is an exact quarter circle
    S = 2.8
    Q = S - 0.3 - (m2 - m1)

    def modanatura(G, a, b, sa, sb, liv):
        """Corona, gola (quarter round at the ends), fillet and fascia from a to b; sa, sb: True if that end
        projects.
        """
        u, w = a - S * sa, b + S * sb
        g = T(u + 0.3 * sa, m1 - m0)
        g.verso(90).fino(a - Q, m2 - m0) if sa else g.v(m2 - m0)
        if sb:
            q = T(w - 0.3, m1 - m0).verso(90).fino(b + Q, m2 - m0)
            g.o(b + Q)
            g.c += E.rovescia(q.c)[1:]
        else:
            g.o(w).v(m1 - m0)
        G.f(
            "marcapiano",
            "zoccolo_azzurro",
            "vista",
            rett(u, 0, w, m1 - m0),
            liv,
            nome="corona",
            staccata=True,
        )
        G.f("marcapiano", "bugnato_azzurro", "vista", g, liv, nome="gola", staccata=True)
        G.f(
            "marcapiano",
            "bugnato_azzurro",
            "vista",
            rett(a - 0.45 * sa, m2 - m0, b + 0.45 * sb, m3 - m0),
            liv,
            nome="listello",
            staccata=True,
        )
        G.f(
            "marcapiano",
            "zoccolo_azzurro",
            "vista",
            rett(a, m3 - m0, b, m4 - m0),
            liv,
            nome="fascia",
            staccata=True,
        )

    ca = (p1 - W, dx(p1 - W))
    P = z.prototipo("marcapiano, tratto fra i maschi")
    modanatura(P, ca[0], ca[1], 0, 0, E.OMBRA)
    z.usa("marcapiano, tratto fra i maschi", 0, m0, tipo="marcapiano")
    P = z.prototipo("marcapiano, ala")
    modanatura(P, ala, fine, 0, 0, E.OMBRA)
    z.usa("marcapiano, ala", 0, m0, tipo="marcapiano")
    for (n, a, b), (sa, sb) in zip(MASCHI, ((1, 1), (1, 0), (1, 1), (1, 1))):
        n = "marcapiano, risalto sul " + n
        P = z.prototipo(n)
        modanatura(P, 0, b - a, sa, sb, E.ARREDO)
        z.usa(n, a, m0, tipo="marcapiano")
        z.usa(n, dx(a), m0, sx=-1, tipo="marcapiano")
    # on the wing: the projection of the main body (above) covers the joint
    for n, a, b, sa in (
        ("sinistro", ala, X["ala, pilastro sinistro"], 0),
        ("destro", X["ala, pilastro destro"], fine, 1),
    ):
        n = "marcapiano, risalto sul maschio %s dell'ala" % n
        P = z.prototipo(n)
        modanatura(P, 0, b - a, sa, 1, E.ARREDO - 1)
        z.usa(n, a, m0, tipo="marcapiano")

    # ---- French windows: yellow opening, surround with ears, frame, two leaves with astragal, glass 2 x 4
    def porta(nome, w, o, j, q0, q1, v1, v0, c):
        """Half widths: opening, ears, surround, frame outside and inside, glass outside and inside, astragal."""
        P = z.prototipo(nome)
        y = lambda v: v - m4
        M, L = E.SERRAMENTO, "carta"
        P.f("fascia gialla", "fascia_gialla", "vista", rett(-w, 0, w, y(zo)), E.LUCE)
        P.f(
            "mostra",
            "membratura_chiara",
            "vista",
            poli(
                (-j, y(zo)),
                (-j, y(or_)),
                (-o, y(or_)),
                (-o, y(mo)),
                (o, y(mo)),
                (o, y(or_)),
                (j, y(or_)),
                (j, y(zo)),
            ),
            E.ARREDO,
            nome="mostra con orecchie",
            staccata=True,
        )
        P.f("porta-finestra", L, "vista", rett(-q0, y(f0), q0, y(f3)), M, nome="telaio fisso", staccata=True)
        for s in (-1, 1):
            P.f("porta-finestra", L, "fine", rett(s * q1, y(f1), s * c, y(f2)), M, nome="anta", staccata=True)
        P.f("porta-finestra", L, "fine", rett(-c, y(f1), c, y(f2)), M, nome="coprigiunto", staccata=True)
        return [[(a, y(V0 + k * PV)) for a in (-v1, v0)] for k in range(4)], v1 - v0

    VP = porta("porta-finestra", W, 21.05, 18.6, 15.95, 14.95, 13.1, 1.85, 0.65)
    VC = porta("porta-finestra centrale", WC, WC, 23.35, 20.85, 19.9, 17.1, 2.75, 0.8)
    for x in (p1, p2, dx(p2), dx(p1)):
        z.usa("porta-finestra", x, m4)
    z.usa("porta-finestra centrale", AX, m4)
    # prototypes and map of the graphite in vetri.py, shared with z04
    for n, q, (v, l) in (
        ("vetro della porta-finestra", [(1, p1), (2, p2), (4, dx(p2)), (5, dx(p1))], VP),
        ("vetro della porta centrale", [(3, AX)], VC),
    ):
        E.modulo_zona("vetri").lastre(E, z, n, "porta", q, m4, v, l, HV)

    # ---- plinth under the doors: two blocks and the threshold
    for n, w, q in (("dado dello zoccolo", W, 15.95), ("dado dello zoccolo, porta centrale", WC, 20.85)):
        P = z.prototipo(n)
        P.f("dado dello zoccolo", "zoccolo_azzurro", "vista", rett(q, zo - m4, w, te - m4), E.ARREDO)
        s = n.replace("dado dello zoccolo", "soglia")
        P = z.prototipo(s)
        P.f("soglia", "zoccolo_azzurro", "vista", rett(-q, f3 - m4, q, te - m4), E.ARREDO)
        for x in (p1, p2, dx(p2), dx(p1)) if w == W else (AX,):
            z.usa(s, x, m4, tipo="soglia")
            for v in (1, -1):
                z.usa(n, x, m4, sx=v)

    # ---- only on the right: blue strokes along the two corners of the set-back part, course by course (the
    # joints stay visible)
    P = z.prototipo("ombra allo spigolo")
    g = 0.16
    for k in range(7):
        P.f(
            "ombra allo spigolo",
            "zoccolo_azzurro",
            None,
            rett(0.14, k * H + g, 1.45, (k + 1) * H - g),
            E.LUCE + 1,
        )
    z.usa("ombra allo spigolo", dx(av), m4)
    z.usa("ombra allo spigolo", dx(p1 + W), m4, sx=-1)
    return z
