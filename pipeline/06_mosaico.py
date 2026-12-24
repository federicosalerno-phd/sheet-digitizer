"""Rough mosaic at 4 px/mm (mean weighted by resolution, median where at least 3 photos overlap) and
resolution map. Also imported as a module for its sampling functions.

Usage: 06_mosaico.py PHOTOS WORK
Reads: WORK/registration.json
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json, tempfile


def leggi(f, red):
    """image reduced by 1, 2, 4, 8 with an area filter (pixel centres move by (red-1)/2)"""
    im = cv2.imread(f)
    return im if red == 1 else cv2.resize(im, (W // red, H // red), interpolation=cv2.INTER_AREA)


def griglia(R, n, area, ppm):
    """full pixel coordinates of photo n for every pixel of the box (centres), with H and lens of the register"""
    x0, y0, x1, y1 = area
    v = R["foto"][n]
    # map computed every 8 pixels and interpolated (smooth field: error below 0.02 px)
    w, h = round((x1 - x0) * ppm), round((y1 - y0) * ppm)
    st = 8
    nx, ny = w // st + 3, h // st + 3
    gx, gy = np.meshgrid(x0 + (np.arange(nx) * st + 0.5) / ppm, y0 + (np.arange(ny) * st + 0.5) / ppm)
    q = app(np.linalg.inv(np.array(v["H"])), np.stack([gx, gy], -1))
    c = redist(q, v["k"])
    # outside the photo the lens polynomial folds back: only what maps back onto itself is valid
    u = np.linspace(0, 1, 40)[:, None]
    A = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    e = undist(np.vstack([A[t] + u * (A[(t + 1) % 4] - A[t]) for t in range(4)]), v["k"])
    val = (
        (np.abs(undist(c, v["k"]) - q).max(-1) < 0.5)
        & (q > e.min(0) - 5).all(-1)
        & (q < e.max(0) + 5).all(-1)
    )
    c = c.astype(np.float32)
    ux, uy = np.meshgrid(np.arange(w, dtype=np.float32) / st, np.arange(h, dtype=np.float32) / st)
    # cv2.remap quantises to 1/32 of a cell: exact bilinear interpolation by hand
    i, j = ux.astype(np.int32), uy.astype(np.int32)
    a, b = (ux - i)[..., None], (uy - j)[..., None]
    r = (c[j, i] * (1 - a) + c[j, i + 1] * a) * (1 - b) + (c[j + 1, i] * (1 - a) + c[j + 1, i + 1] * a) * b
    r[~(val[j, i] & val[j, i + 1] & val[j + 1, i] & val[j + 1, i + 1])] = -1e5
    return r


def ritaglio(R, fl, n, area, ppm, im=None, red=None):
    p = griglia(R, n, area, ppm)
    if red is None:
        s = R["foto"][n]["px_mm"]
        red = max([r for r in (1, 2, 4, 8) if s / r >= 0.9 * ppm] or [1])
    if im is None:
        im = leggi(fl[n], red)
    q = (p - (red - 1) / 2) / red
    r = cv2.remap(
        im,
        q[..., 0].astype(np.float32),
        q[..., 1].astype(np.float32),
        cv2.INTER_LINEAR if red > 1 else cv2.INTER_CUBIC,
        borderValue=(0, 0, 0),
    )
    b = np.minimum(np.minimum(p[..., 0], W - 1 - p[..., 0]), np.minimum(p[..., 1], H - 1 - p[..., 1]))
    return r, np.clip(b / 500, 0, 1).astype(np.float32)  # weight that fades towards the edge of the photo


if __name__ == "__main__":
    wk = sys.argv[2]
    R = json.load(open(os.path.join(wk, "registration.json")))
    fl = foto(sys.argv[1])
    ppm = 4
    A = R["area_utile_mm"]
    w, h = round((A[2] - A[0]) * ppm), round((A[3] - A[1]) * ppm)
    num = np.zeros((h, w, 3), np.float32)
    den = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.uint8)
    ris = np.zeros((h, w), np.float32)
    tmp = []
    for n, v in R["foto"].items():
        if v["H"] is None:
            continue
        g = v["impronta_mm"]
        g = np.array(g)
        a = [
            max(A[0], g[:, 0].min()),
            max(A[1], g[:, 1].min()),
            min(A[2], g[:, 0].max()),
            min(A[3], g[:, 1].max()),
        ]
        i0, j0 = int((a[0] - A[0]) * ppm), int((a[1] - A[1]) * ppm)
        i1, j1 = min(w, int((a[2] - A[0]) * ppm) + 1), min(h, int((a[3] - A[1]) * ppm) + 1)
        ar = (A[0] + i0 / ppm, A[1] + j0 / ppm, A[0] + i1 / ppm, A[1] + j1 / ppm)
        r, m = ritaglio(R, fl, n, ar, ppm)
        s = v["px_mm"]
        ws = m * s * s + (m > 0) * 1e-3
        sl = np.s_[j0:j1, i0:i1]
        num[sl] += r * ws[..., None]
        den[sl] += ws
        cnt[sl] += m > 0
        ris[sl] = np.maximum(ris[sl], s * (m > 0))
        r[(m > 0) & (r.max(2) == 0)] = 1
        r[m <= 0] = 0
        tmp.append((j0, j1, i0, i1, r))
        print(n, r.shape, flush=True)
    med = num / np.maximum(den, 1e-9)[..., None]
    cv2.imwrite(os.path.join(wk, "mosaico_grezzo_4ppmm.png"), np.clip(med, 0, 255).astype(np.uint8))
    med = np.zeros((h, w, 3), np.uint8)
    for y in range(0, h, 96):
        y1 = min(h, y + 96)
        L = []
        for j0, j1, i0, i1, r in tmp:
            if j1 <= y or j0 >= y1:
                continue
            q = np.full((y1 - y, w, 3), 255, np.uint8)
            a, b = max(y, j0), min(y1, j1)
            t = r[a - j0 : b - j0]
            v = t.max(-1, keepdims=True) > 0
            q[a - y : b - y, i0:i1] = np.where(v, np.minimum(t, 254), 255)
            L.append(q)
        # 255 = missing, goes last
        L = np.sort(np.stack(L, -1), -1)
        n = (L < 255).sum(-1)
        g = (
            np.take_along_axis(L, np.maximum((n - 1) // 2, 0)[..., None], -1)[..., 0].astype(np.uint16)
            + np.take_along_axis(L, np.minimum(n // 2, L.shape[-1] - 1)[..., None], -1)[..., 0]
        )
        med[y:y1] = np.where(cnt[y:y1, :, None] >= 3, g // 2, 0)
    cv2.imwrite(os.path.join(wk, "mosaico_mediana_4ppmm.png"), med)
    cv2.imwrite(os.path.join(wk, "conteggio_foto_4ppmm.png"), cnt)
    np.save(os.path.join(wk, "risoluzione_px_mm.npy"), ris[::4, ::4])
    print("scoperti (0 foto): %.3f%%   <3 foto: %.1f%%" % (100 * (cnt == 0).mean(), 100 * (cnt < 3).mean()))
    for t in (8, 12, 20):
        print("risoluzione < %d px/mm (px pieni): %.1f%% dell'area" % (t, 100 * (ris < t).mean()))
