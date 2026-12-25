"""Evens out the light: for each photo one field per channel every 5 mm (F) such that photo / F =
consensus, with white paper at 1; plus the local contrast (K), because a veil of reflection lightens
the background and weakens the stroke.
First pass: F from the paper background (high percentile on 5 mm cells) outside the building, extended
under it. Next passes: F = median of photo / consensus, which also holds on the grey tones and does not
erase them. The consensus is the median of the views; its background is brought back to 1 outside the
building (cells smoothed at about 10 mm) and inside with the envelope of the bare paper (70 mm windows).

Usage: 31_luce.py WORK [CHECK.jpg]
Writes: WORK/luce.npz, WORK/consenso_2ppmm.npy (uint16, 1 = 40000)
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *
import time

wk = sys.argv[1]
T0 = time.time()
B = 10
gh, gw = -(-HB // B), -(-WB // B)
S = {}
for n in json.load(open(os.path.join(wk, "cameras_corrette.json")))["foto"]:
    z = np.load(os.path.join(wk, "campioni", n + ".npz"))
    S[n] = {k: z[k] for k in z.files}
N = list(S)
pol = poligono()
polb = cv2.resize(pol.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.02


def celle(a, v, j0, i0, q):
    """percentile q on 5 mm cells over the canvas grid; valid if at least 90% full"""
    A = np.zeros((gh * B, gw * B, 3), np.float32)
    V = np.zeros(A.shape[:2], bool)
    h, w = v.shape
    A[j0 : j0 + h, i0 : i0 + w] = a
    V[j0 : j0 + h, i0 : i0 + w] = v
    r = lambda t: t.reshape(gh, B, gw, B, -1).transpose(0, 2, 1, 3, 4).reshape(gh, gw, B * B, -1)
    A, V = r(A), r(V)[..., 0]
    ok = V.mean(-1) > 0.9
    o = np.zeros((gh, gw, 3), np.float32)
    o[ok] = np.percentile(np.where(V[ok][..., None], A[ok], np.median(A[ok], 1, keepdims=True)), q, axis=1)
    return o, ok


def su(F, j0, i0, h, w):
    M = np.float32([[1 / B, 0, (i0 + 0.5) / B - 0.5], [0, 1 / B, (j0 + 0.5) / B - 0.5]])
    return cv2.warpAffine(
        F, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )


def consenso(F, N=N):
    C = np.ones((HB, WB, 3), np.float32)
    num = np.zeros((HB, WB), np.uint8)
    for y in range(0, HB, 110):
        L = []
        y1 = min(HB, y + 110)
        for n in N:
            s = S[n]
            j0, i0 = int(s["j0"]), int(s["i0"])
            h, w = s["v"].shape
            a, b = max(y, j0), min(y1, j0 + h)
            if a >= b:
                continue
            t = np.full((y1 - y, WB, 3), 9.0, np.float32)
            t[a - y : b - y, i0 : i0 + w] = np.where(
                s["v"][a - j0 : b - j0, :, None], s["im"][a - j0 : b - j0] / su(F[n], a, i0, b - a, w), 9
            )
            L.append(t)
        L = np.sort(np.stack(L), 0)
        k = (L[..., 0] < 8).sum(0)
        num[y:y1] = k
        g = lambda i: np.take_along_axis(L, i[None, ..., None], 0)[0]
        C[y:y1] = np.where(
            k[..., None] > 0, 0.5 * (g(np.maximum((k - 1) // 2, 0)) + g(np.minimum(k // 2, len(L) - 1))), 1
        )
    return C, num


def fondo(C):
    """background field of the consensus: dividing by it brings the paper to 1"""
    c, _ = celle(C, np.ones((HB, WB), bool), 0, 0, 62)
    l, _ = celle(C, np.ones((HB, WB), bool), 0, 0, 75)
    l = np.where(polb, l.mean(-1), 0.5).astype(np.float32)
    e = np.zeros_like(l)
    r = 7
    for j in range(gh):
        for i in range(gw):
            if polb[j, i]:
                w = l[max(0, j - r) : j + r + 1, max(0, i - r) : i + r + 1]
                w = w[w > 0.5]
                e[j, i] = np.percentile(w, 93)
    env = riempi(e[..., None], polb, (10, 20, 40, 80))[..., 0]
    base = riempi(c, ~polb, (12, 24, 48, 96))
    q = c.mean(-1) / base.mean(-1)
    ok = ~polb & (q > 0.93) & (q < 1.12)
    ok[[0, -1]] = False
    ok[:, [0, 1, -2, -1]] = False
    base = riempi(c, ok, (12, 24, 48, 96))
    f = riempi(c, ok, (1.5, 3, 6, 12, 24, 48, 96))
    k = np.clip(env / base.mean(-1), 0.8, 1.15)
    d = G(polb.astype(np.float32), 1.0)[..., None]
    print(
        "  inviluppo dentro l'edificio: p5 %.3f  p50 %.3f  p95 %.3f"
        % tuple(np.percentile(k[polb], (5, 50, 95)))
    )
    return f * (1 - d) + base * k[..., None] * d


F = {}
for n in N:
    s = S[n]
    c, ok = celle(s["im"], s["v"], int(s["j0"]), int(s["i0"]), 65)
    ok &= ~polb
    F[n] = (
        riempi(np.maximum(c, 1), ok, (2, 4, 8, 16, 32, 64, 128))
        if ok.sum() > 20
        else np.full((gh, gw, 3), 180, np.float32)
    )
# photos that see little paper outside the drawing start from the consensus of the others: starting from a
# grey they would shift the colour where they are the majority
if progetto("light.seed_from_wide"):
    qt = {}
    for n in N:
        s = S[n]
        _, ok = celle(s["im"], s["v"], int(s["j0"]), int(s["i0"]), 65)
        qt[n] = (ok & ~polb).sum() / max(ok.sum(), 1)
    semi = [n for n in N if qt[n] > 0.3]
    C, num = consenso(F, semi)
    print(
        "foto che danno il primo consenso: %d su %d; area senza: %.1f%%"
        % (len(semi), len(N), 100 * (num == 0).mean()),
        flush=True,
    )
    for n in N:
        if n in semi:
            continue
        s = S[n]
        j0, i0 = int(s["j0"]), int(s["i0"])
        h, w = s["v"].shape
        sl = np.s_[j0 : j0 + h, i0 : i0 + w]
        c, ok = celle(s["im"] / np.maximum(C[sl], 0.05), s["v"] & (num[sl] > 0), j0, i0, 50)
        if ok.sum() > 20:
            F[n] = np.maximum(riempi(c, ok, (1.3, 2.6, 5, 10, 20, 40, 80)), 5)
C, num = consenso(F)
print("primo consenso %.0f s" % (time.time() - T0), flush=True)
for giro in range(4):
    v = []
    for n in N:
        s = S[n]
        j0, i0 = int(s["j0"]), int(s["i0"])
        h, w = s["v"].shape
        c, ok = celle(s["im"] / np.maximum(C[j0 : j0 + h, i0 : i0 + w], 0.05), s["v"], j0, i0, 50)
        f = riempi(c, ok, (1.3, 2.6, 5, 10, 20, 40, 80))
        v.append(np.abs(f / F[n] - 1)[ok].mean())
        F[n] = np.maximum(f, 5)
    C, num = consenso(F)
    b = fondo(C)
    C /= su(b.astype(np.float32), 0, 0, HB, WB)
    for n in N:
        F[n] = F[n] * b
    print("giro %d: cambio medio dei campi %.4f   %.0f s" % (giro, np.mean(v), time.time() - T0), flush=True)
# local contrast: slope of the 0.5-3 mm band with respect to the consensus
K = {}
Cg = C.mean(-1)
hp = lambda a: G(a, 1.0) - G(a, 6.0)
Hc = hp(Cg)
for n in N:
    s = S[n]
    j0, i0 = int(s["j0"]), int(s["i0"])
    h, w = s["v"].shape
    sl = np.s_[j0 : j0 + h, i0 : i0 + w]
    m = s["v"].astype(np.float32)
    m = cv2.erode(m, np.ones((25, 25)))
    H1 = hp((s["im"] / su(F[n], j0, i0, h, w)).mean(-1))
    a, b = m * H1 * Hc[sl], m * Hc[sl] ** 2
    k0 = a.sum() / b.sum()
    lam = 6e-5
    k = (G(a, 24) + lam * k0) / (G(b, 24) + lam)
    K[n] = np.full((gh, gw), k0, np.float32)
    q = cv2.warpAffine(
        k,
        np.float32([[B, 0, B / 2 - 0.5 - i0], [0, B, B / 2 - 0.5 - j0]]),
        (gw, gh),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    K[n] = np.clip(q, 0.5, 1.6)
    print(
        n,
        "contrasto %.2f  locale p5 %.2f p95 %.2f"
        % (k0, *np.percentile(k[m > 0] if (m > 0).any() else k, (5, 95))),
        flush=True,
    )
fuori = ~polb
carta = np.median([np.median(F[n][fuori & (F[n].sum(-1) > 0)], 0) for n in N], 0)
print("colore mediano della carta nelle foto (BGR)", carta.round(1))
np.savez(
    os.path.join(wk, "luce.npz"),
    nomi=N,
    F=np.stack([F[n] for n in N]).astype(np.float32),
    K=np.stack([K[n] for n in N]),
    carta=carta,
)
np.save(os.path.join(wk, "consenso_2ppmm.npy"), np.clip(C * 40000, 0, 65535).astype(np.uint16))
np.save(os.path.join(wk, "viste_2ppmm.npy"), num)
if len(sys.argv) > 2:
    n = progetto("photos.light_check")
    s = S[n]
    j0, i0 = int(s["j0"]), int(s["i0"])
    h, w = s["v"].shape
    a = s["im"]
    b = np.clip(s["im"] / su(F[n], j0, i0, h, w) * carta * 1.12, 0, 255).astype(np.uint8)
    b[~s["v"]] = 0
    f = np.clip(su(F[n], j0, i0, h, w), 0, 255).astype(np.uint8)
    o = np.concatenate(
        [a, np.zeros((h, 12, 3), np.uint8) + 255, f, np.zeros((h, 12, 3), np.uint8) + 255, b], 1
    )
    cv2.imwrite(
        sys.argv[2],
        cv2.resize(o, None, fx=1800 / o.shape[1], fy=1800 / o.shape[1], interpolation=cv2.INTER_AREA),
        [1, 88],
    )
print("totale %.0f s" % (time.time() - T0))
