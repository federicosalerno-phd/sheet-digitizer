"""Fine local alignment: for each photo a smooth shift field (4 mm cells) towards the mean of the other
views, with zero sum over the views, so the geometry of the relief is kept and double edges disappear.
Regularised Lucas-Kanade at 5 px/mm on the 0.2-3 mm band, from wide scales (50 mm) to fine ones (6 mm).
Then, on the aligned images: local contrast K (0.5-3 mm band) and sharpness Q (slope of the 0.15-0.5 mm
band on the mean of the others: noise does not count).

Usage: 31b_allinea.py WORK [tieni]    'tieni' keeps the shifts already written and redoes contrast and sharpness only
Reads: WORK/luce.npz. Writes: WORK/fine.npz
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *
import time

wk = sys.argv[1]
T0 = time.time()
cam, ril, pm = carica(wk)
Z = np.load(os.path.join(wk, "luce.npz"))
N = [str(n) for n in Z["nomi"]]
FL = dict(zip(N, Z["F"]))
P5 = 5
S = 20
WT, HT = round((AREA[2] - AREA[0]) * P5), round((AREA[3] - AREA[1]) * P5)
gw, gh = -(-WT // S), -(-HT // S)
V = {}
for n in N:
    z = np.load(os.path.join(wk, "campioni", n + ".npz"))
    h, w = z["v"].shape
    i0, j0 = int(z["i0"]) // 8 * 8, int(z["j0"]) // 8 * 8
    i1, j1 = min(WB, -(-(int(z["i0"]) + w) // 8) * 8), min(HB, -(-(int(z["j0"]) + h) // 8) * 8)
    ar = (AREA[0] + i0 / 2, AREA[1] + j0 / 2, AREA[0] + i1 / 2, AREA[1] + j1 / 2)
    im, v, res, b = vista(Foto(wk, n, pm[n]), cam[n], ril, n, ar, P5)
    J0, I0 = j0 * 5 // 2, i0 * 5 // 2
    f = alza(FL[n], 5, J0, I0, *v.shape, P5)
    L = (im / np.maximum(f, 1)).mean(-1).astype(np.float32)
    L[~v] = 1
    L = np.clip(L, 0, 1.4)
    e = cv2.erode(v.astype(np.uint8), np.ones((31, 31), np.uint8), borderValue=0) > 0
    V[n] = dict(
        L=np.float16(L),
        m=e,
        b=np.float16(b),
        res=float(np.median(res[v])),
        sl=np.s_[J0 : J0 + v.shape[0], I0 : I0 + v.shape[1]],
        sp=np.zeros((gh, gw, 2), np.float32),
    )
print("campionate a 5 px/mm: %.0f s" % (time.time() - T0), flush=True)


def spostata(n, a, w):
    """image a (already filtered) sampled with the current shift"""
    s = V[n]["sl"]
    h, w_ = a.shape
    d = alza(V[n]["sp"], 4, s[0].start, s[1].start, h, w_, P5) * P5
    x, y = np.meshgrid(np.arange(w_, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(a, x + d[..., 0], y + d[..., 1], w, borderMode=cv2.BORDER_REPLICATE)


def giro(s0, s1, sc, lam, passi):
    """s0, s1: band in pixels; sc: smoothing in cells"""
    num = np.zeros((HT, WT), np.float32)
    den = num.copy()
    D = {}
    for n in N:
        L = V[n]["L"].astype(np.float32)
        D[n] = np.clip((G(L, s0) if s0 else L) - G(L, s1), -0.35, 0.35)
    for n in N:
        s = V[n]["sl"]
        g = V[n]["b"].astype(np.float32) * V[n]["m"] * min(V[n]["res"], 15) ** 2
        num[s] += g * spostata(n, D[n], cv2.INTER_LINEAR)
        den[s] += g
    r = []
    for n in N:
        s = V[n]["sl"]
        g = V[n]["b"].astype(np.float32) * V[n]["m"] * min(V[n]["res"], 15) ** 2
        H0 = spostata(n, D[n], cv2.INTER_LINEAR)
        alt = den[s] - g
        ok = (alt > 0.5) & V[n]["m"]
        M = np.where(ok, (num[s] - g * H0) / np.maximum(alt, 0.5), 0)
        gx, gy = cv2.Sobel(M, -1, 1, 0, scale=1 / 8), cv2.Sobel(M, -1, 0, 1, scale=1 / 8)
        for _ in range(passi):
            H1 = spostata(n, D[n], cv2.INTER_LINEAR)
            e = (M - H1) * ok
            q = ok / (1 + (e / 0.05) ** 2)
            T = np.zeros((gh * S, gw * S), np.float32)
            c = []
            for a in (gx * gx * q, gx * gy * q, gy * gy * q, gx * e * q, gy * e * q):
                T[:] = 0
                T[s] = a
                c.append(G(cv2.resize(T, (gw, gh), interpolation=cv2.INTER_AREA), sc))
            a, b, d, u, v = c
            a, d = a + lam, d + lam
            t = a * d - b * b
            dx, dy = (d * u - b * v) / t / P5, (a * v - b * u) / t / P5
            V[n]["sp"] += np.clip(np.stack([dx, dy], -1), -0.4, 0.4)
        r.append(np.hypot(dx, dy)[a > 4 * lam])
    # zero sum over the views, cell by cell
    s_, w_ = np.zeros((gh, gw, 2), np.float32), np.zeros((gh, gw), np.float32)
    for n in N:
        T = np.zeros((gh * S, gw * S), np.float32)
        T[V[n]["sl"]] = V[n]["b"].astype(np.float32) * V[n]["m"]
        k = cv2.resize(T, (gw, gh), interpolation=cv2.INTER_AREA)
        V[n]["k"] = k
        s_ += V[n]["sp"] * k[..., None]
        w_ += k
    m = G(s_, 1.5) / np.maximum(G(w_, 1.5), 0.02)[..., None]
    for n in N:
        V[n]["sp"] -= m
    r = np.concatenate(r)
    print(
        "banda %.1f-%.1f px, liscio %.0f mm: ultimo passo mediana %.3f p95 %.3f mm   %.0f s"
        % (s0, s1, sc * 4, np.median(r), np.percentile(r, 95), time.time() - T0),
        flush=True,
    )


if len(sys.argv) > 2:
    D = np.load(os.path.join(wk, "fine.npz"))
    for n, a in zip(D["nomi"], D["sp"]):
        V[str(n)]["sp"] = a
    for n in N:
        T = np.zeros((gh * S, gw * S), np.float32)
        T[V[n]["sl"]] = V[n]["b"].astype(np.float32) * V[n]["m"]
        V[n]["k"] = cv2.resize(T, (gw, gh), interpolation=cv2.INTER_AREA)
else:
    giro(3, 20, 12, 1e-5, 3)
    giro(2, 15, 5, 1e-5, 2)
    giro(1, 15, 2.5, 1e-5, 2)
    giro(0.6, 15, 1.5, 1.5e-5, 2)
    giro(0.6, 15, 1.5, 1.5e-5, 2)
# contrast and sharpness on the aligned images
num = np.zeros((HT, WT), np.float32)
den = num.copy()
nm2, H2 = num.copy(), {}
R1 = {}
for n in N:
    L = V[n]["L"].astype(np.float32)
    s = V[n]["sl"]
    g = V[n]["b"].astype(np.float32) * V[n]["m"] * min(V[n]["res"], 15) ** 2
    a = spostata(n, G(L, 2.5) - G(L, 15), cv2.INTER_LINEAR)
    b = spostata(n, L - G(L, 2.5), cv2.INTER_CUBIC)
    R1[n], H2[n] = np.float16(a), np.float16(b)
    num[s] += g * a
    nm2[s] += g * b
    den[s] += g
K, Q, sp = [], [], []
print("foto  res  spostamento mediano / p95 mm   contrasto  nitidezza  rumore")
for n in N:
    s = V[n]["sl"]
    g = V[n]["b"].astype(np.float32) * V[n]["m"] * min(V[n]["res"], 15) ** 2
    alt = den[s] - g
    ok = (alt > 0.5) & V[n]["m"]
    o = []
    for tot, h, lam, sc in ((num, R1[n], 3e-4, 3), (nm2, H2[n], 2e-4, 3)):
        h = h.astype(np.float32)
        M = np.where(ok, (tot[s] - g * h) / np.maximum(alt, 0.5), 0)
        T = np.zeros((gh * S, gw * S), np.float32)
        c = []
        for a in (M * h, M * M):
            T[:] = 0
            T[s] = a
            c.append(cv2.resize(T, (gw, gh), interpolation=cv2.INTER_AREA))
        k0 = c[0].sum() / max(c[1].sum(), 1e-6)
        o.append((np.clip((G(c[0], sc) + lam * k0) / (G(c[1], sc) + lam), 0.3, 2.5), k0))
        ru = np.sqrt(np.mean((h - k0 * M)[ok] ** 2)) if ok.any() else 0
    K.append(o[0][0])
    Q.append(o[1][0])
    sp.append(V[n]["sp"])
    d = np.hypot(*V[n]["sp"].transpose(2, 0, 1))[V[n]["k"] > 0.3]
    print(
        n,
        "%5.1f  %.3f / %.3f   %.2f  %.2f  %.4f"
        % (V[n]["res"], np.median(d), np.percentile(d, 95), o[0][1], o[1][1], ru),
        flush=True,
    )
np.savez(os.path.join(wk, "fine.npz"), nomi=N, sp=np.stack(sp), K=np.stack(K), Q=np.stack(Q))
print("totale %.0f s" % (time.time() - T0))
