"""Mean motif: aligns the specimens of a motif along the bands of the parapets and takes their median, mirrored
copies included.

Usage: 74_motivo.py CATALOGUE.json OUTPUT.jpg [forme]
Writes: work/pilota/motivi/NAME.png (32 px/mm), motivi.json (centres read); with `forme` the drawn prototype
is added to the sheet
"""

import sys, os, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

W = R + "/work/pilota/"
os.makedirs(W + "motivi", exist_ok=True)
C = json.load(open(sys.argv[1], encoding="utf8"))
V = {}
P = 32


def vista(n):
    if n not in V:
        V[n] = (cv2.imread(W + n + "_colore.png"), json.load(open(W + n + ".json")))
    return V[n]


def taglia(n, cx, cy, a, b):
    im, J = vista(n)
    p = J["ppm"]
    k = p / P
    M = np.float32(
        [
            [k, 0, (cx - a - J["origine"][0]) * p - 0.5 + 0.5 * k],
            [0, k, (cy - b - J["origine"][1]) * p - 0.5 + 0.5 * k],
        ]
    )
    return cv2.warpAffine(
        im,
        M,
        (int(2 * a * P), int(2 * b * P)),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)


def norma(q):
    q = cv2.GaussianBlur(q, (0, 0), 0.22 * P)
    return q - np.median(q.reshape(-1, 3), 0)


O = {}
righe = []
for m in C:
    a, b = m["mezza"]
    E = [[v, x, y] for v, y, xs in m["esemplari"] for x in xs]
    sp = m["specchi"]
    g = 1.6
    med = None
    for giro in range(6):
        if med is None:
            med = taglia(*E[m.get("primo", 0)], a, b)
        t = norma(med)
        t = t[int(0.8 * P) : -int(0.8 * P), int(1.0 * P) : -int(1.0 * P)]
        nuovi = []
        voti = []
        for v, x, y in E:
            q = norma(taglia(v, x, y, a + g - 0.4, b + 0.5))
            r = cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)
            _, c, _, (i, j) = cv2.minMaxLoc(r)
            dx = i / P - 1.0 - (g - 0.4)
            dy = j / P - 0.8 - 0.5
            nuovi.append([v, x + dx * 0.8, y + dy * 0.8])
            voti.append(c)
        E = nuovi
        X = [taglia(v, x, y, a, b) for v, x, y in E]
        S = list(X)
        if "x" in sp:
            S += [q[:, ::-1] for q in S]
        if "y" in sp:
            S += [q[::-1] for q in S]
        med = np.median(np.stack(S), 0)
    cv2.imwrite(W + "motivi/%s.png" % m["file"], np.clip(med, 0, 255).astype(np.uint8))
    O[m["nome"]] = dict(
        file=m["file"],
        mezza=[a, b],
        specchi=sp,
        esemplari=[[v, round(x, 2), round(y, 2), round(float(c), 2)] for (v, x, y), c in zip(E, voti)],
    )
    print(
        m["nome"],
        len(E),
        [round(e[1], 1) for e in E],
        [round(e[2], 2) for e in E],
        [round(float(c), 2) for c in voti],
    )
    ordine = np.argsort(voti)[::-1][:3]
    righe.append((m, med, [X[i] for i in ordine], len(E)))
json.dump(O, open(W + "motivi/motivi.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
F = {}
if len(sys.argv) > 3:
    F = {m["nome"]: cv2.imread(W + "motivi/%s_forme.png" % m["file"]) for m, *_ in righe}
n = 5 if F else 4
L = 1800
g = 12
cw = (L - g * (n + 1)) // n
ft = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
hs = [int(2 * m["mezza"][1] * cw / 20) + 30 for m, *_ in righe]
T = Image.new("RGB", (L, sum(hs) + 60), "white")
d = ImageDraw.Draw(T)
y = 40
for i, t in enumerate(
    ["Esemplare 1", "Esemplare 2", "Esemplare 3", "Motivo medio (mediana)", "Prototipo disegnato"][:n]
):
    d.text((g + i * (cw + g), 10), t, (30, 30, 30), font=ft)
for (m, med, X, k), h in zip(righe, hs):
    d.text((g, y), "%s, %d esemplari" % (m["nome"], k), (110, 110, 110), font=ft)
    for i, q in enumerate(X + [med] + ([F[m["nome"]]] if F else [])):
        w = int(2 * m["mezza"][0] * cw / 20)
        q = cv2.resize(
            np.clip(q, 0, 255).astype(np.uint8),
            (w, int(2 * m["mezza"][1] * cw / 20)),
            interpolation=cv2.INTER_AREA,
        )
        T.paste(Image.fromarray(q[..., ::-1]), (g + i * (cw + g) + (cw - w) // 2, y + 24))
    y += h
T.save(sys.argv[2], quality=90)
