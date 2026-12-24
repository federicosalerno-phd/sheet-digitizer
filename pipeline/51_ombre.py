"""Edges of the pencil shadows, kept apart from the lines.

Usage: 51_ombre.py
Writes: work/ombre_da_fare.json
bordi: the dark lines that separate a graphite field from the paper, removed from the lines
(44_giunzioni.falsi). campi: approximate polygons (1 mm) of the graphite fields of the building, with
area and mean tone.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *

O = np.array(ORIGINE)
Z = dict(
    orditura=progetto("drawing.pencil_areas_mm.roof"),
    falda_bassa=progetto("drawing.pencil_areas_mm.low_roof"),
    sala_alta=progetto("drawing.pencil_areas_mm.upper_room"),
    palchi=progetto("drawing.pencil_areas_mm.boxes"),
    torre=progetto("drawing.pencil_areas_mm.stage_tower"),
    torre_bassa=progetto("drawing.pencil_areas_mm.low_stage_tower"),
    sotto_palco=progetto("drawing.pencil_areas_mm.understage"),
    foyer=progetto("drawing.pencil_areas_mm.foyer"),
    platea=progetto("drawing.pencil_areas_mm.stalls"),
)
col = cv2.imread("work/disegno_colore.png")
S, D = canali(col)
G = cv2.GaussianBlur(D, (0, 0), 8)
m = ((G > 0.13) & (cv2.GaussianBlur(S, (0, 0), 8) < 0.06)).astype(np.uint8)
m = cv2.morphologyEx(
    cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)),
    cv2.MORPH_CLOSE,
    np.ones((15, 15), np.uint8),
)
C = []
for n, z in Z.items():
    a = [int((v - O[i % 2]) * 10) for i, v in enumerate(z)]
    k = m[a[1] : a[3], a[0] : a[2]]
    cs, _ = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        if cv2.contourArea(c) < 3000:
            continue
        q = np.zeros_like(k)
        cv2.drawContours(q, [c], -1, 1, -1)
        p = cv2.approxPolyDP(c, 10, True)[:, 0]
        C.append(
            dict(
                zona=n,
                area_mm2=round(cv2.contourArea(c) / 100, 0),
                tono=round(float(np.median(D[a[1] : a[3], a[0] : a[2]][(q > 0) & (k > 0)])), 3),
                vertici_mm=[
                    [
                        round(float((v[0] + a[0] + 0.5) / 10 + O[0]), 1),
                        round(float((v[1] + a[1] + 0.5) / 10 + O[1]), 1),
                    ]
                    for v in p
                ],
            )
        )
b = json.load(open("work/ombre_linee.json")) if os.path.exists("work/ombre_linee.json") else []
for s in b:
    s["zona"] = next(
        (
            n
            for n, z in Z.items()
            if z[0] <= (s["x1"] + s["x2"]) / 2 <= z[2] and z[1] <= (s["y1"] + s["y2"]) / 2 <= z[3]
        ),
        "altro",
    )
json.dump(dict(bordi=b, campi=C), open("work/ombre_da_fare.json", "w"), indent=1)
print(len(b), "bordi", len(C), "campi", {n: sum(c["zona"] == n for c in C) for n in Z})
