"""Final calibration (s from the scale bar), register of the photos and report.

Usage: 11_registro.py PHOTOS WORK S SCALE_ERROR
Writes: WORK/calib.json, WORK/registration.json, WORK/registration_report.md
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibra import *

wk = sys.argv[2]
s = float(sys.argv[3])
G = json.load(open(os.path.join(wk, "globale.json")))
KF = G["k_foto"]
k = KF[BASE]
bordi = json.load(open(os.path.join(wk, "bordi.json")))
c = calib(bordi, k)
c2 = calib(bordi, k, progetto("camera.other_focal_px"))
c["s"] = s
c["s_incertezza"] = float(sys.argv[4])
c["s_dietro_mm"] = c["D"] * (s - 1)
c["con_f_%.0f" % progetto("camera.other_focal_px")] = {q: c2[q] for q in ("C", "D", "inclinazione_gradi")}
C = np.array(c["C"])
S = np.array([[s, 0, C[0] * (1 - s)], [0, s, C[1] * (1 - s)], [0, 0, 1]])
c["nota"] = (
    "mm_carta = S * H * undist(px); undist: x_u = c + (x-c)(1 + k1 r^2 + k2 r^4 + k3 r^6), r = |x-c|/%.0f. H e' la foto base sul piano della cornice (s = 1)."
    % F0
)
json.dump(c, open(os.path.join(wk, "calib.json"), "w"), indent=1)
Z = np.load(os.path.join(wk, "inlier.npz"))
fl = foto(sys.argv[1])
e = {n: {} for n in fl}
ep = {n: [] for n in fl}
for q in Z.files:
    a, b = q.split("_")
    m = Z[q]
    r = np.linalg.norm(
        app(S @ np.array(G["H"][a]), undist(m[:, :2], KF[a]))
        - app(S @ np.array(G["H"][b]), undist(m[:, 2:], KF[b])),
        axis=1,
    )
    e[a][b] = r
    e[b][a] = r
    r = np.linalg.norm(
        app(S @ np.array(G["H_pura"][a]), m[:, :2]) - app(S @ np.array(G["H_pura"][b]), m[:, 2:]), axis=1
    )
    ep[a].append(r)
    ep[b].append(r)
u = np.linspace(0, 1, 11)[:-1, None]
A = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
bordo = np.vstack([A[j] + u * (A[(j + 1) % 4] - A[j]) for j in range(4)])
classe = lambda v: (
    "insieme" if v * NORM < 8 else "larga" if v * NORM < 14.5 else "media" if v * NORM < 30 else "primo piano"
)
F = {}
for n in fl:
    if n not in G["H"]:
        F[n] = dict(H=None)
        continue
    M = S @ np.array(G["H"][n])
    M /= M[2, 2]
    v = np.concatenate(list(e[n].values())) if e[n] else np.array([np.nan])
    vp = np.concatenate(ep[n]) if ep[n] else np.array([np.nan])
    mp = S @ np.array(G["H_pura"][n])
    o = max(e[n], key=lambda b: len(e[n][b])) if e[n] else None
    pm = float(scala_px_mm(M, C0, KF[n])[0])
    md = {b: float(np.median(r)) for b, r in e[n].items()}
    F[n] = dict(
        H=M.tolist(),
        k=KF[n],
        H_pura=(mp / mp[2, 2]).tolist(),
        classe=classe(pm),
        px_mm=pm,
        agganciata_a=o,
        inlier=int(sum(len(r) for r in e[n].values())),
        inlier_aggancio=len(e[n][o]) if o else 0,
        vicine=len(e[n]),
        mediana_mm=float(np.median(v)),
        rms_mm=float(np.sqrt((v**2).mean())),
        p95_mm=float(np.percentile(v, 95)),
        p95_pura_mm=float(np.percentile(vp, 95)),
        peggiore=max(md, key=md.get) if md else None,
        peggiore_mediana_mm=max(md.values()) if md else None,
        impronta_mm=app(M, undist(bordo, KF[n])).round(2).tolist(),
    )
area = (S @ np.array([*progetto("sheet.paper_in_frame_mm"), [1, 1]]))[:2].T.ravel()
json.dump(
    dict(
        unita="mm sul piano della carta, origine angolo esterno alto-sinistra della cornice",
        lente=dict(
            abcd=G["lente_abcd"],
            legge="k1 = a + b * px_mm(cornice)/%g, k2 = c, k3 = d; il k gia pronto sta in ogni foto" % RIF,
            centro=C0.tolist(),
            F0=F0,
            uso="mm = H * undist(px, k della foto); H_pura va usata direttamente sui px pieni, senza lente",
        ),
        area_utile_mm=area.round(2).tolist(),
        foto=F,
    ),
    open(os.path.join(wk, "registration.json"), "w"),
    indent=1,
)
L = [
    "# Registrazione globale, tappa 1",
    "",
    "Foto registrate: %d su %d. Lente: k1 = %.4f %+.4f (px/mm)/%g, k2 = %.4f, k3 = %.4f. s = %.5f."
    % (
        sum(v["H"] is not None for v in F.values()),
        len(F),
        *G["lente_abcd"][:2],
        RIF,
        *G["lente_abcd"][2:],
        s,
    ),
    "",
    "Residui in mm sulla carta, misurati sugli inlier di tutte le coppie dopo l'aggiustamento globale (gli inlier erano stati scelti con soglia 1 mm sull'omografia della singola coppia, quindi le code sono in parte tagliate).",
    "",
    "| foto | classe | px/mm | vicine | agganciata a | inlier (aggancio / totale) | mediana | RMS | p95 | p95 senza lente | coppia peggiore (mediana) |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for n, v in F.items():
    if v["H"] is None:
        L.append("| %s | fallita |" % n)
        continue
    L.append(
        "| %s | %s | %.1f | %d | %s | %d / %d | %.2f | %.2f | %.2f | %.2f | %s (%.2f) |"
        % (
            n,
            v["classe"],
            v["px_mm"],
            v["vicine"],
            v["agganciata_a"],
            v["inlier_aggancio"],
            v["inlier"],
            v["mediana_mm"],
            v["rms_mm"],
            v["p95_mm"],
            v["p95_pura_mm"],
            v["peggiore"],
            v["peggiore_mediana_mm"] or np.nan,
        )
    )
L += ["", "## Per classe", "", "| classe | foto | mediana | p95 | p95 senza lente |", "|---|---|---|---|---|"]
for q in ("insieme", "larga", "media", "primo piano"):
    ns = [n for n, v in F.items() if v.get("classe") == q]
    v = np.concatenate([r for n in ns for r in e[n].values()])
    vp = np.concatenate([r for n in ns for r in ep[n]])
    L.append(
        "| %s | %d | %.2f | %.2f | %.2f |"
        % (q, len(ns), np.median(v), np.percentile(v, 95), np.percentile(vp, 95))
    )
L += ["", "## Fallite o dubbie", ""] + (
    [
        "- %s: %s"
        % (
            n,
            (
                "fallita"
                if v["H"] is None
                else "inlier totali %d, vicine %d, mediana %.2f, p95 %.2f"
                % (v["inlier"], v["vicine"], v["mediana_mm"], v["p95_mm"])
            ),
        )
        for n, v in F.items()
        if v["H"] is None
        or v["inlier"] < 200
        or v["vicine"] < 3
        or v["mediana_mm"] > 0.45
        or v["p95_mm"] > 1.1
    ]
    or ["nessuna"]
)
L += ["", "Fallite: nessuna." if all(v["H"] is not None for v in F.values()) else ""]
open(os.path.join(wk, "registration_report.md"), "w", encoding="utf8").write("\n".join(L) + "\n")
print("\n".join(L))
print(
    json.dumps(
        {
            q: c[q]
            for q in (
                "angoli_px",
                "C",
                "D",
                "s",
                "s_dietro_mm",
                "frecce_px",
                "riproiezione_px",
                "inclinazione_gradi",
                "con_f_%.0f" % progetto("camera.other_focal_px"),
            )
        }
    )
)
