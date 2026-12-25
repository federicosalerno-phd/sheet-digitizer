"""Views still shifted from the consensus after relief and fine shift: where the deviation exceeds the threshold they must not enter the high frequencies.

For each view (samples at 2 px/mm already moved by the fine shift: 30 fine, 31) the shift that makes it most similar to the consensus (median of the views) is searched in Gaussian windows of sigma 3 mm, band 0.5-3 mm, range +-2 mm in steps of 0.25 mm.
Among nearly equivalent shifts the shortest is kept: on a single line the deviation along the line cannot be measured and counts as zero. Where there is no mark nothing is measured (nan) and the view stays.
In each cell at least the view with the smallest deviation always stays.
Usage: 31c_consenso.py WORK [THRESHOLD_MM=0.5]     writes WORK/fuori_consenso.npz (names, deviation in mm per 4 mm cell, excluded) and WORK/fuori_consenso.md
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *
import time

wk = sys.argv[1]
SO = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
T0 = time.time()
Z = np.load(os.path.join(wk, "luce.npz"))
N = [str(n) for n in Z["nomi"]]
F = dict(zip(N, Z["F"]))
C = np.asarray(np.load(os.path.join(wk, "consenso_2ppmm.npy"), mmap_mode="r"), np.float32).mean(-1) / 40000
S = 8
gh, gw = -(-HB // S), -(-WB // S)
R = 8
SG = 6.0
hp = lambda a: G(a, 0.6) - G(a, 6.0)
Hc = hp(C)
H4 = [
    [
        cv2.warpAffine(
            Hc,
            np.float32([[1, 0, x / 2], [0, 1, y / 2]]),
            (WB, HB),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        for x in (0, 1)
    ]
    for y in (0, 1)
]
SC = np.full((len(N), gh, gw), np.nan, np.float32)
NC = np.zeros((len(N), gh, gw), np.float32)
L = [
    "# Viste spostate rispetto al consenso (dopo rilievo e spostamento fine), scarto in mm",
    "",
    "| foto | celle misurate | mediana | p95 | celle oltre %.2f mm | zona (mm) |" % SO,
    "|---|---|---|---|---|---|",
]
off = sorted(
    [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1) if dx * dx + dy * dy <= R * R],
    key=lambda t: t[0] ** 2 + t[1] ** 2,
)
for k, n in enumerate(N):
    z = np.load(os.path.join(wk, "campioni", n + ".npz"))
    j0, i0 = int(z["j0"]), int(z["i0"])
    v = z["v"]
    h, w = v.shape
    a = (z["im"] / np.maximum(alza(F[n], 5, j0, i0, h, w, PB), 5)).mean(-1).astype(np.float32)
    c = C[j0 : j0 + h, i0 : i0 + w]
    a[~v] = c[~v]
    a = np.clip(hp(a), -0.3, 0.3)
    m = cv2.erode(v.astype(np.uint8), np.ones((19, 19), np.uint8), borderValue=0).astype(np.float32)
    # cells aligned with the 4 mm cells of the canvas: centre of the cell in pixels of the crop
    cj, ci = np.arange(gh) * S + S // 2 - j0, np.arange(gw) * S + S // 2 - i0
    oj, oi = (cj >= 0) & (cj < h), (ci >= 0) & (ci < w)
    q = np.ix_(cj[oj], ci[oi])
    pr = lambda t: liscia(t, SG)[q]
    mm = pr(m)
    aa = pr(m * a * a)
    r = np.full((len(off), oj.sum(), oi.sum()), -1.0, np.float32)
    Hs = [[cv2.copyMakeBorder(t, R, R, R, R, cv2.BORDER_REPLICATE) for t in u] for u in H4]
    for t, (dx, dy) in enumerate(off):
        x, y = dx // 2, dy // 2
        d = Hs[dy % 2][dx % 2][R + j0 + y : R + j0 + y + h, R + i0 + x : R + i0 + x + w]
        r[t] = pr(m * a * d) / np.sqrt(np.maximum(aa * pr(m * d * d), 1e-12))
    e = np.sqrt(aa / np.maximum(mm, 1e-3))
    ec = np.sqrt(pr(m * Hc[j0 : j0 + h, i0 : i0 + w] ** 2) / np.maximum(mm, 1e-3))
    pk = r.max(0)
    ok = (mm > 0.5) & (np.minimum(e, ec) > 0.012) & (pk > 0.6)
    vic = r >= pk - 0.01
    t0 = vic.argmax(0)
    D = np.hypot(*np.array(off, np.float32).T) / PB / 2
    s = np.where(ok, D[t0], np.nan)
    g = np.full((gh, gw), np.nan, np.float32)
    g[np.ix_(oj, oi)] = s
    SC[k] = g
    u = np.zeros((gh, gw), np.float32)
    u[np.ix_(oj, oi)] = mm > 0.5
    NC[k] = u
    x = s[ok]
    f = g > SO
    if f.any():
        y_, x_ = np.where(f)
        zn = "x %d-%d, y %d-%d" % (
            AREA[0] + 4 * np.percentile(x_, 5),
            AREA[0] + 4 * np.percentile(x_, 95) + 4,
            AREA[1] + 4 * np.percentile(y_, 5),
            AREA[1] + 4 * np.percentile(y_, 95) + 4,
        )
    else:
        zn = "-"
    L.append(
        "| %s | %d | %.2f | %.2f | %d (%.0f%%) | %s |"
        % (
            n,
            len(x),
            np.median(x) if len(x) else 0,
            np.percentile(x, 95) if len(x) else 0,
            f.sum(),
            100 * f.sum() / max(len(x), 1),
            zn,
        )
    )
    print(L[-1], "%.0f s" % (time.time() - T0), flush=True)
fu = SC > SO
fu = np.stack([cv2.dilate(a.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for a in fu]) & (NC > 0)
# never a cell without views: if all those that see it are out, the one with the smallest deviation stays
tutte = ((NC > 0).any(0)) & ~((NC > 0) & ~fu).any(0)
mi = np.where(NC > 0, np.where(np.isnan(SC), 9, SC), 99).argmin(0)
j, i = np.where(tutte)
fu[mi[j, i], j, i] = False
np.savez_compressed(os.path.join(wk, "fuori_consenso.npz"), nomi=N, scarto=SC, fuori=fu)
L += ["", "Celle di 4 mm in cui tutte le viste erano oltre la soglia e ne resta una: %d." % tutte.sum()]
if tutte.any():
    L.append(
        "Zona: x %d-%d, y %d-%d mm."
        % (AREA[0] + 4 * i.min(), AREA[0] + 4 * i.max() + 4, AREA[1] + 4 * j.min(), AREA[1] + 4 * j.max() + 4)
    )
open(os.path.join(wk, "fuori_consenso.md"), "w", encoding="utf8").write("\n".join(L) + "\n")
print(L[-1])
print("totale %.0f s" % (time.time() - T0))
