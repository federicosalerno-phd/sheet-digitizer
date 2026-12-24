"""MODULE"""

VOLUTA = (
    7.0,
    -0.3,
    2.35,
    0.84,
    1.75,
    206,
)  # centre of the eye, starting radius, ratio, turns, starting angle
RIQ = (511, 489.2, 623, 554.2)


def prototipi_palchi(E, z, H=29.49):
    """prototypes of bay and pilaster: origin at the top (edge of the ceiling of the box); the shadow hangs
    from the ceiling, the parts in light go down to the sill (H)
    """
    T, rett, poli, simm = E.T, E.rett, E.poli, E.simm
    L0, L1 = E.LUCE, E.LUCE + 1
    # bay 4: x = 0 on the right edge of the left pilaster (515.45); width 33.72
    P = z.prototipo("campata del palco, tipo 4")
    P.f("vano del palco", "grafite_scura", "vista", rett(0, 0, 33.72, H), E.AMBIENTE)
    P.f(
        "parete di fondo in ombra",
        "grafite_media",
        None,
        poli((19.32, 0), (33.72, 0), (33.72, 3.1), (19.95, 14.75), (19.32, 15.5)),
        E.OMBRA,
    )
    P.f("parete di fondo rosa", "parete_rosa", "ombra", rett(9.78, 15.5, 19.32, H), L0)
    P.f(
        "parete in luce",
        "carta",
        "ombra",
        poli((19.32, 15.5), (19.95, 14.75), (33.72, 3.1), (33.72, H), (19.32, H)),
        L0,
    )
    # bay 5: x = 0 at 552.32
    P = z.prototipo("campata del palco, tipo 5")
    P.f("vano del palco", "grafite_scura", "vista", rett(0, 0, 34.88, H), E.AMBIENTE)
    P.f("fianco del palco in ombra", "grafite_media", None, rett(0, 0, 9.66, H), E.OMBRA)
    P.f("parete di fondo rosa", "parete_rosa", "ombra", rett(9.66, 18.0, 25.6, H), L0)
    P.f(
        "parete in luce", "carta", "ombra", poli((25.6, 18.0), (31.7, 4.6), (33, 4.6), (33, H), (25.6, H)), L0
    )
    # bay 6: x = 0 at 587.20
    P = z.prototipo("campata del palco, tipo 6")
    P.f("vano del palco", "grafite_scura", "vista", rett(0, 0, 33.5, H), E.AMBIENTE)
    P.f(
        "parete di fondo rosa",
        "parete_rosa",
        "ombra",
        poli((8.58, 17.1), (17.13, 17.8), (17.13, H), (8.58, H)),
        L0,
    )
    P.f(
        "parete in luce",
        "parete_rosa",
        "ombra",
        poli((18.63, 14.95), (33.0, 16.7), (33.0, H), (18.63, H)),
        L0,
    )
    P.f("stipite", "carta", "matita_fine", rett(17.13, 14.95, 18.63, H), L1)
    # pilasters: width 3.15; the first is symmetric (axis at 0), the second is seen from the side (0 on the
    # left edge of the shaft, bracket and foot on the left)
    P = z.prototipo("lesena frontale")
    A = E.ARREDO
    P.f("fusto", "legno", "legno", rett(-1.575, 0, 1.575, H), A)
    P.f("specchiatura", "legno", "legno", rett(-0.8, 4.7, 0.8, H - 3.1), A)
    P.f("abaco", "legno", "legno", rett(-1.8, 0, 1.8, 0.65), A)
    P.f(
        "capitello",
        "legno",
        "legno",
        simm(T(0, 0.65).o(1.7).verso(90).biarco(1.05, 3.5, 90).o(0)),
        A,
        staccata=True,
    )
    P.f("collarino", "legno", "legno", rett(-1.3, 3.5, 1.3, 4.0), A, staccata=True)
    P.f("base", "legno", "legno", rett(-1.75, H - 2.4, 1.75, H), A)
    P = z.prototipo("lesena con mensola")
    P.f(
        "fusto con mensola e piede",
        "legno",
        "legno",
        T(-2.2, 0)
        .o(3.15)
        .v(H)
        .o(-2.1)
        .v(H - 1.25)
        .arco(1.05, 90)
        .biarco(0, H - 4.4, -90)
        .v(9.2)
        .biarco(-2.2, 1.2, -90),
        A,
    )
    P.f("abaco", "legno", "legno", rett(-2.35, 0, 3.15, 0.65), A)
    P.f("specchiatura", "legno", "legno", rett(0.5, 4.7, 1.8, H - 3.1), A)
    P.f("voluta del piede", "legno", "legno", E.cerchio(-1.05, H - 1.25, 0.55), A)


def prototipi_fregio(E, z):
    """from the mean motif (74_motivo.py): only tangent circular arcs and lines, a quarter or a half plus its
    mirror. The ochre parts that touch each other merge by themselves and are filleted
    """
    T, simm4, nastro = E.T, E.simm4, E.nastro
    O = E.ORNATO
    g = ("girale_ocra", "ornato")
    P = z.prototipo("rosetta", raccordo=0.5)
    P.f("cornice della rosetta", *g, E.cerchio(0, 0, 3.0), O + 1)
    P.f(
        "attacco dello stelo",
        *g,
        nastro(T(-3.9, 0).o(3.9), 0.24, teste=("innesto", "innesto")),
        O + 1,
        spigoli=[(s * 3.9, q * 0.12) for s in (1, -1) for q in (1, -1)],
    )
    for s in (-1, 1):
        P.f("pomello", *g, E.cerchio(0, 3.05 * s, 0.72), O + 1)
    P.f("rosetta", "rosetta_rosa", "ornato", E.cerchio(0, 0, 2.4), O + 2)
    P = z.prototipo("cartiglio", raccordo=0.45)
    P.f(
        "cornice del cartiglio",
        *g,
        simm4(T(0, -3.15).verso(0).arco(3.0, 40).arco(1.6, -40).biarco(6.75, 0, 90)),
        O + 1,
    )
    for s in (-1, 1):
        for q in (-1, 1):
            P.f("orecchio del cartiglio", *g, E.cerchio(5.65 * s, 2.0 * q, 0.85), O + 1)
    P.f(
        "cartiglio",
        "cartiglio_azzurro",
        "ornato",
        simm4(T(0, -2.5).verso(0).arco(2.35, 40).arco(2.25, -40).biarco(6.1, 0, 90)),
        O + 2,
    )
    # from the rosette to the cartouche: thin straight stem on the axis of the band, leaf, flower with two
    # almond petals and a small ring. Equal above and below. Origin at the centre of the rosette, towards the
    # right
    P = z.prototipo("tralcio", raccordo=0.17)
    P.f(
        "stelo",
        *g,
        nastro(T(3.8, 0).o(12.2), 0.24, teste=("innesto", "innesto")),
        O + 1,
        spigoli=[(x, q * 0.12) for x in (3.8, 12.2) for q in (1, -1)],
    )
    P.f("foglia", *g, E.ovale(5.35, 0, 0.8, 0.42), O + 1)
    for s in (-1, 1):
        P.f(
            "petalo",
            *g,
            T(8.0, 0).a(3.1, 1 if s > 0 else 0, 8.0, 2.9 * s).a(3.1, 1 if s > 0 else 0, 8.0, 0),
            O + 1,
        )
    P.f("fiore", "rosetta_rosa", "ornato", E.cerchio(8.0, 0, 0.46), O + 2)
    # palmette with the two scrolls: a single piece. Right half plus mirror: the base runs flat, rises and
    # curls into a polycentric volute
    P = z.prototipo("palmetta con girali", raccordo=0.3)
    vo = E.spirale(*VOLUTA)
    asse = T(0, 2.5).verso(0).arco(14, -9).biarco(*vo.c[0][1:], vo.inizio)
    asse.c += vo.c[1:]
    asse.verso(vo.dir())
    arco = nastro(
        T(0, -2.65).verso(0).biarco(2.5, 0.1, 90).fino(1.6, 2.45), 0.72, teste=("innesto", "innesto")
    )
    r = E.poli((9.75, 0), (10.6, -0.8), (11.45, 0), (10.6, 0.8))
    for s in (1, -1):
        for n, q in (
            ("girale", nastro(asse, (0.74, 0.34), teste=("innesto", ("occhio", 0.4)))),
            ("arco della palmetta", arco),
            ("stelo", nastro(T(8.6, 0).o(14.4), 0.32, teste=("innesto", "innesto"))),
            ("bottone", r),
        ):
            m = T(0, 0)
            m.c = E.trasf(q.c, 0, 0, s, 1)
            P.f(n, *g, m, O + 1, spigoli=[(14.4 * s, 0.16), (14.4 * s, -0.16)] if n == "stelo" else ())
    P.f("cuore della palmetta", *g, E.cerchio(0, -0.15, 0.95), O + 1)
    P.f(
        "gambo del cuore",
        *g,
        nastro(T(0, 0).verso(90).dritto(2.5), 0.95, teste=("innesto", "innesto")),
        O + 1,
    )
    P.f("pomello della palmetta", *g, E.cerchio(0, -3.15, 0.62), O + 1)
    P = z.prototipo("cartiglio piccolo")
    P.f("cartiglio", "cartiglio_azzurro", "ornato", E.ovale(0, 0, 4.6, 2.45), O + 2)


def costruisci(E):
    rett = E.rett
    z = E.Zona("pilota_b", RIQ, "zb")
    X0, X1 = RIQ[0] - 4, 622.3
    a, b = 524, 620
    y3 = [
        z.by(v, a, b, "parapetto del terzo ordine, " + n)
        for v, n in (
            (489.27, "davanzale"),
            (490.35, "davanzale, sotto"),
            (491.0, "listello"),
            (492.38, "fascia"),
            (493.27, "fregio, sopra"),
            (502.55, "fregio, sotto"),
            (504.34, "gocciolatoio"),
            (506.61, "soffitto dei palchi"),
        )
    ]
    y2 = [
        z.by(v, a, b, "parapetto del secondo ordine, " + n, r=0.22)
        for v, n in (
            (536.1, "davanzale"),
            (537.0, "davanzale, sotto"),
            (537.57, "listello"),
            (538.9, "fascia"),
            (539.4, "tondino"),
            (539.9, "fregio, sopra"),
            (548.24, "fregio, sotto"),
            (550.05, "listello basso"),
            (551.97, "gocciolatoio"),
            (553.62, "soffitto dei palchi"),
        )
    ]
    l = [
        (
            p if p == 584.05 else z.bx(p, 511, 534, "lesena, filo sinistro"),
            z.bx(q, 511, 534, "lesena, filo destro"),
        )
        for p, q in ((512.3, 515.45), (549.17, 552.32), (584.05, 587.2), (619.18, 622.3))
    ]
    asse = [round((p + q) / 2, 2) for p, q in l]
    prototipi_palchi(E, z, round(y2[0] - y3[-1], 2))
    prototipi_fregio(E, z)

    # ---- openings of the boxes: second tier (whole) and top of the first
    for y in (y3[-1], y2[-1]):
        z.f(
            "vano del palco",
            "grafite_scura",
            "vista",
            rett(X0, y, l[0][0], y + 29.49),
            E.AMBIENTE,
            nome="campata 3, solo il bordo",
        )
        if y == y3[-1]:
            z.f(
                "parete in luce",
                "carta",
                "ombra",
                E.poli((X0, y + 19.6), (l[0][0], y + 18.6), (l[0][0], y + 29.49), (X0, y + 29.49)),
                E.LUCE,
                nome="campata 3, parete in luce",
            )
        for n, i in ((4, 0), (5, 1), (6, 2)):
            z.usa("campata del palco, tipo %d" % n, l[i][1], y, tipo="campata del palco")
        for i in (0, 1):
            z.usa("lesena frontale", asse[i], y, tipo="lesena")
        for i in (2, 3):
            z.usa("lesena con mensola", l[i][0], y, tipo="lesena")
        z.f(
            "filetto della lesena",
            "carta",
            "matita_fine",
            rett(586.4, y + 0.65, l[2][1], y + 29.49),
            E.ARREDO + 1,
        )
    # ---- parapets: closed bands from one end of the hall to the other (here from the edge of the box)
    for ys, c in (
        (
            y3,
            ("linea_rossa", "carta", "fascia_verde", "carta", "fascia_verde", "fascia_verde", "fascia_verde"),
        ),
        (y2, ("linea_rossa", "carta", "carta", "carta", "carta", "carta", "carta", "carta", "carta")),
    ):
        for i, k in enumerate(c):
            z.f(
                (
                    "fascia del fregio"
                    if ys[i + 1] - ys[i] > 5
                    else "davanzale" if i == 0 else "cornice del parapetto"
                ),
                k,
                "vista" if i == 0 or ys[i + 1] - ys[i] > 5 or i == len(c) - 1 else "fine",
                rett(X0, ys[i], X1, ys[i + 1]),
                E.ARREDO + 2,
            )
    # ---- friezes: rosette (or palmette) on the axis of the pilaster, cartouche in the middle of the bay
    yf, yg = round((y3[4] + y3[5]) / 2, 2), 544.2
    mezzi = [round((asse[i] + asse[i + 1]) / 2, 2) for i in range(3)]
    # everything that is ochre and touches is a single piece: mouldings, stems, leaves. The stem of the
    # scrolls stops on the contour of the small cartouche, which has no moulding
    U, V = "fregio del terzo ordine", "fregio del secondo ordine"
    z.fusione(U, "girale_ocra")
    z.fusione(V, "girale_ocra", meno="cartiglio piccolo")
    for x in asse:
        for s in (-1, 1):
            z.usa("tralcio", x, yf, s, fuso=U)
        z.usa("rosetta", x, yf, fuso=U)
        z.usa("palmetta con girali", x, yg, fuso=V)
    for x in mezzi:
        z.usa("cartiglio", x, yf, fuso=U)
        z.usa("cartiglio piccolo", x, yg)
    z.f("pilastro del boccascena", "carta", "vista", rett(X1, RIQ[1] - 4, RIQ[2] + 4, RIQ[3] + 4), E.SEZIONE)
    return z
