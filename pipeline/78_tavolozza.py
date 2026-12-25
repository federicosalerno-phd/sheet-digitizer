"""Shared palette of the classes, in three versions.

Usage: 78_tavolozza.py [STRENGTH] [--accento A] [--scuro S]        -> vector/model/tavolozza.json (STRENGTH of the tint, 0 = white paper, 1 = the sheet as it is today; if missing, the written one stays, 0.4 at the start)
foglio: colours as read (work/pilota/tavolozza_letta.json, frozen from the pilot area), plus the classes of the files named in classes.new_file and classes.twin_file of project.json (they cannot change the existing ones). seppia_leggera = foglio x (white / paper) x tint, tint = 1 - strength x (1 - paper / white).
carta_bianca = finished colours of seppia_leggera moved onto white paper with E.su_carta (same OKLCH hue, lightness in the ratio of the papers): "tinta_da" tells whoever draws. The plain product by the factor gave blue greys and lilac pinks; its "fattore" stays written for the drafts of a zone.
accento (OKLCH chroma of the fills, 1 = as is) and accento_scuro (maximum drop of lightness, share) are in versioni.seppia_leggera; if not given, the written ones stay. E.accenta (70_elementi.py) applies them when drawing: the colours in this file have no accent.
penne: copy derived from PENNE of 70_elementi.py with E.penne, for whoever reads only the JSON; driver and union do not use it. Pens are changed only in 70_elementi.py, then this script is run again.
"""

import sys, os, json, importlib.util
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO
from comune import progetto

U = R + "/vector/model/tavolozza.json"
L = json.load(open(R + "/work/pilota/tavolozza_letta.json", encoding="utf8"))
NUOVE, GEM = progetto("classes.new_file"), progetto("classes.twin_file")
L["classi"].update(
    {
        k: v
        for k, v in (json.load(open(NUOVE, encoding="utf8"))["classi"] if NUOVE else {}).items()
        if k not in L["classi"]
    }
)
L["classi"].update(
    {
        k: v["foglio"]
        for k, v in (json.load(open(GEM, encoding="utf8"))["unificate"] if GEM else {}).items()
        if k not in L["classi"]
    }
)
BIANCO = np.array([243.0, 242, 238])
_s = importlib.util.spec_from_file_location("elementi", METODO + "/70_elementi.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
rgb = lambda h: np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], float)
esa = lambda v: "#%02x%02x%02x" % tuple(int(round(min(255, max(0, x)))) for x in v)


def costruisci(forza, accento=1.0, scuro=0.0):
    ca = rgb(L["classi"]["carta"])
    K = {
        "foglio": np.ones(3),
        "carta_bianca": BIANCO / ca,
        "seppia_leggera": BIANCO / ca * (1 - forza * (1 - ca / BIANCO)),
    }
    T = {k: {c: esa(rgb(v) * f) for c, v in L["classi"].items()} for k, f in K.items()}
    J = dict(
        nota="scritta da pipeline/78_tavolozza.py: non si modifica a mano. I tre 'fattore' (RGB) portano un colore letto sul foglio nella versione",
        principale="seppia_leggera",
        forza=forza,
        bianco=esa(BIANCO),
        versioni={
            k: dict(
                **(
                    dict(accento=accento, accento_scuro=scuro)
                    if k == "seppia_leggera"
                    else dict(accento=1.0, accento_scuro=0.0)
                ),
                fattore=[round(float(x), 5) for x in K[k]],
                classi=T[k],
                penne={
                    c: dict(spessore=s, colore=v)
                    for c, (s, v) in E.penne(dict(fattore=[round(float(x), 5) for x in K[k]])).items()
                },
            )
            for k in K
        },
    )
    P, B = J["versioni"]["seppia_leggera"], J["versioni"]["carta_bianca"]
    bgr = lambda h: rgb(h)[::-1]
    f = lambda c: E.esa(E.su_carta(c, bgr(P["classi"]["carta"]), BIANCO[::-1]))
    B.update(
        tinta_da="seppia_leggera",
        classi={c: f(E.accenta(bgr(h), P)) for c, h in P["classi"].items()},
        penne={n: dict(q, colore=f(bgr(q["colore"]))) for n, q in P["penne"].items()},
    )
    for n, q in VIVE.items():
        J["versioni"][n] = dict(
            P,
            **q,
            penne={m: dict(v, colore=E.esa(E.marca(bgr(v["colore"]), q))) for m, v in P["penne"].items()},
        )
    return J


# more vivid versions: same paper and same starting colours as seppia_leggera, fills with more accent
# (E.accenta), pens and lettering darker and more coloured (E.marca, keys segno_* and scritta_*). The main
# version does not change
VIVE = {
    "viva_1": dict(
        accento=2.0,
        accento_scuro=0.04,
        segno_scuro=0.10,
        segno_croma=1.2,
        scritta_scuro=0.20,
        scritta_croma=1.3,
    ),
    "viva_2": dict(
        accento=2.6,
        accento_scuro=0.08,
        segno_scuro=0.17,
        segno_croma=1.4,
        scritta_scuro=0.30,
        scritta_croma=1.5,
    ),
    "viva_3": dict(
        accento=3.3,
        accento_scuro=0.12,
        segno_scuro=0.24,
        segno_croma=1.6,
        scritta_scuro=0.40,
        scritta_croma=1.7,
    ),
    # the main version as it is (fills and pens), with only the lettering strengthened as in viva_2
    "seppia_scritte": dict(scritta_scuro=0.30, scritta_croma=1.5),
}
if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("forza", nargs="?", type=float)
    a.add_argument("--accento", type=float)
    a.add_argument("--scuro", type=float)
    a = a.parse_args()
    G = json.load(open(U, encoding="utf8")) if os.path.exists(U) else {}
    P = G.get("versioni", {}).get("seppia_leggera", {})
    s = lambda v, d: d if v is None else v
    f, ac, sc = (
        s(a.forza, G.get("forza", 0.4)),
        s(a.accento, P.get("accento", 1.0)),
        s(a.scuro, P.get("accento_scuro", 0.0)),
    )
    J = costruisci(f, ac, sc)
    json.dump(J, open(U + ".nuovo", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    os.replace(U + ".nuovo", U)
    print("forza", f, "accento", ac, "accento_scuro", sc, J["versioni"]["seppia_leggera"]["classi"])
