"""Border of the sheet: two exact rectangles from the readings of the four sides, even where the line is faded.

Usage: 47_squadratura.py      reads work/disegno_colore.png and vector/assi.json, writes vector/model/squadratura.json and work/squadratura_letture.json
Every 4 mm the profile across the line is read: thick line at half height on the density of green (the sepia ink weighs more there than on red).
The thin line is read after aligning the profiles to the outer edge read at that point: this way a wavy side does not blur it.
Positions = means of the readable stretches; width = that of the twin sheet if the reading agrees with it within border.width_tolerance_mm.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *

info = json.load(open("vector/assi.json"))
q = info["squadratura_letta"]
Mo = np.array(info["matrice_mosaico_mm_a_disegno_mm"])
col = cv2.imread("work/disegno_colore.png").astype(np.float32)
O = ORIGINE
SP = progetto("border.span_in_mosaic_mm")
W0, H0 = q["des"]["esterno"] - q["sin"]["esterno"], q["basso"]["esterno"] - q["alto"]["esterno"]
r = np.arange(-4, 14, 0.05)
LET = {}


def med(v):
    v = np.array(v)
    return float(np.median(v)), float(1.2533 * v.std() / max(len(v), 1) ** 0.5), float(v.std())


for n, c0, ver, sp in (
    ("sin", 0, 1, SP["left"]),
    ("des", W0, -1, SP["right"]),
    ("alto", 0, 1, SP["top"]),
    ("basso", H0, -1, SP["bottom"]),
):
    vert = n in ("sin", "des")
    o = info["origine_assi"][1 if vert else 0]
    R, A = [], []
    if n == "sin":
        TINTA = []
    for u in np.arange(sp[0] - o, sp[1] - o, 4.0):
        t = np.arange(u - 2, u + 2, 0.1)
        a, b = np.meshgrid(c0 + ver * r, t)
        X, Y = (a, b) if vert else (b, a)
        p = cv2.remap(
            col,
            ((X - O[0]) * 10 - 0.5).astype(np.float32),
            ((Y - O[1]) * 10 - 0.5).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        d = -np.log(np.maximum(np.median(p, 0), 5) / CARTA)
        g = d[:, 1]
        k = np.argmax(cv2.blur(g[None, :160].astype(np.float32), (41, 1))[0])
        f = np.median(np.r_[g[max(0, k - 80) : max(1, k - 50)], g[k + 50 : k + 80]])
        h = f + (np.median(g[k - 15 : k + 16]) - f) / 2
        if h - f < 0.008:
            continue
        i = k
        while i > 0 and g[i] > h:
            i -= 1
        j = k
        while j < len(g) - 1 and g[j] > h:
            j += 1
        e0 = r[i] + 0.05 * (h - g[i]) / max(g[i + 1] - g[i], 1e-6)
        e1 = r[j - 1] + 0.05 * (g[j - 1] - h) / max(g[j - 1] - g[j], 1e-6)
        if not 2 < e1 - e0 < 5:
            continue
        R.append((u, c0 + ver * e0, e1 - e0))
        TINTA.append(np.median(p[:, k - 15 : k + 16], (0, 1)))
        x = np.arange(4, 9, 0.05)
        A.append([np.interp(x, r - e0, d[:, c]) for c in (1, 2)])
    R = np.array(R)
    s = np.median(np.array(A), 0)
    s = s - cv2.GaussianBlur(s.astype(np.float32), (0, 0), 16, sigmaY=0.01)
    v = s.sum(0)
    i = 10 + int(np.argmax(v[10:-10]))
    m = v[i] / 2
    a = i
    while a > 0 and v[a] > m:
        a -= 1
    b = i
    while b < len(v) - 1 and v[b] > m:
        b += 1
    w = np.maximum(v[a : b + 1], 0)
    cs = float((w * x[a : b + 1]).sum() / w.sum())
    pe = np.polyfit(R[:, 0], R[:, 1], 1)
    LET[n] = dict(
        esterno=med(R[:, 1]),
        spessore=med(R[:, 2]),
        letture=len(R),
        da_a=[float(R[0, 0]), float(R[-1, 0])],
        pendenza_gradi=float(np.degrees(pe[0])),
        scarto_max=float(np.abs(R[:, 1] - np.median(R[:, 1])).max()),
        sottile_dal_filo=cs,
        sottile_larga=float(x[b] - x[a]),
        sottile_contrasto=float(v[i]),
        sottile_rumore=float(np.std(v[np.abs(np.arange(len(v)) - i) > 12])),
        punti=np.round(R, 2).tolist(),
    )
    print(
        n,
        {
            k: ([round(z, 3) for z in v] if isinstance(v, (list, tuple)) else round(v, 4))
            for k, v in LET[n].items()
            if k != "punti"
        },
    )
S = progetto("border.width_mm")
sl = float(np.median([LET[n]["spessore"][0] for n in LET]))
s = S if abs(sl - S) <= progetto("border.width_tolerance_mm") else round(sl, 2)
asse = {
    n: LET[n]["esterno"][0] + (1 if n in ("sin", "alto") else -1) * LET[n]["spessore"][0] / 2 for n in LET
}
W, H = asse["des"] - asse["sin"] + s, asse["basso"] - asse["alto"] + s
d0 = [asse["sin"] - s / 2, asse["alto"] - s / 2]
b = [
    p
    for n in LET
    if LET[n]["sottile_contrasto"] > 4 * LET[n]["sottile_rumore"]
    for p in [LET[n]["sottile_dal_filo"] - (LET[n]["spessore"][0] - s) / 2]
]
ds = float(np.mean(b))
rr = lambda v: round(float(v), 2)
print(
    "rettangolo esterno %.2f x %.2f, origine letta %+.3f %+.3f, spessore letto %.2f usato %.2f, sottile a %.2f (%d lati, %.2f-%.2f)"
    % (W, H, *d0, sl, s, ds, len(b), min(b), max(b))
)
ts = progetto("border.thin_line_width_mm")
json.dump(
    dict(
        unita="mm",
        spessa=dict(
            esterno=[0, 0, rr(W), rr(H)],
            spessore=s,
            asse=[rr(s / 2), rr(s / 2), rr(W - s / 2), rr(H - s / 2)],
            spessori_letti={n: rr(LET[n]["spessore"][0]) for n in LET},
            colore="seppia",
            bgr=[rr(v) for v in np.median(TINTA, 0)],
        ),
        sottile=dict(
            asse=[rr(ds), rr(ds), rr(W - ds), rr(H - ds)],
            spessore=ts,
            colore="seppia",
            letture={
                n: {
                    k: rr(v)
                    for k, v in LET[n].items()
                    if k.startswith("sottile") and "contrasto" not in k and "rumore" not in k
                }
                for n in LET
            },
        ),
        lati={
            n: dict(
                scarto_max_mm=rr(LET[n]["scarto_max"]),
                pendenza_letta_gradi=round(LET[n]["pendenza_gradi"], 3),
                leggibile_mm=LET[n]["da_a"],
            )
            for n in LET
        },
    ),
    open("vector/model/squadratura.json", "w"),
    indent=1,
)
json.dump(LET, open("work/squadratura_letture.json", "w"))
