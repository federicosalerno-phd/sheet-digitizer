"""Shared functions of the merge (30, 31, 32, 33): photo cache, sampling with the fine shift,
light fields, multi-band merge of an area.
Canvas: AREA, in mm of the paper frame. Colours are divided by 255 and by the light field: 1 = paper.
"""

from geometria import *

# mm; px/mm of the low resolution canvas
AREA = progetto("sheet.mosaic_area_mm")
PB = 2
WB, HB = round((AREA[2] - AREA[0]) * PB), round((AREA[3] - AREA[1]) * PB)
# inside: building, shaded ground and seats, where a wide tone may be drawing and not light (mm)
EDIFICIO = np.array(progetto("sheet.building_with_ground_mm"), float)


def G(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REPLICATE)


def carica(wk):
    P = json.load(open(os.path.join(wk, "cameras_corrette.json")))["foto"]
    return (
        {n: Cam(P[n]) for n in P},
        Rilievo.leggi(os.path.join(wk, "rilievo.npz")),
        {n: P[n]["px_mm"] for n in P},
    )


def bil(a, x, y):
    """exact bilinear value of a field (h, w[, c]) at the points x, y in cells, edges repeated"""
    h, w = a.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    u, v = (x - i), (y - j)
    if a.ndim == 3:
        u, v = u[..., None], v[..., None]
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v


def mappa_s(cam, area, ppm, ril, sp=None):
    """like geometria.mappa, plus the fine shift sp (4 mm cells on the canvas, in mm): full pixels, local
    resolution px/mm, valid mask
    """
    x0, y0, x1, y1 = area
    w, h = round((x1 - x0) * ppm), round((y1 - y0) * ppm)
    st = max(2, int(2 * ppm)) if ppm < 8 else 16
    nx, ny = w // st + 3, h // st + 3
    gx, gy = np.meshgrid(x0 + (np.arange(nx) * st + 0.5) / ppm, y0 + (np.arange(ny) * st + 0.5) / ppm)
    if sp is not None:
        d = bil(sp, (gx - AREA[0]) / 4 - 0.5, (gy - AREA[1]) / 4 - 0.5)
        gx, gy = gx + d[..., 0], gy + d[..., 1]
    q = cam.ideali(gx, gy, ril(gx, gy))
    c = redist(q, cam.k)
    u = np.linspace(0, 1, 40)[:, None]
    A = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    e = undist(np.vstack([A[t] + u * (A[(t + 1) % 4] - A[t]) for t in range(4)]), cam.k)
    val = (
        (np.abs(undist(c, cam.k) - q).max(-1) < 0.5) & (q > e.min(0) - 5).all(-1) & (q < e.max(0) + 5).all(-1)
    )
    ax, ay = np.gradient(c, axis=1) * ppm / st, np.gradient(c, axis=0) * ppm / st
    res = np.sqrt(np.abs(ax[..., 0] * ay[..., 1] - ax[..., 1] * ay[..., 0])).astype(np.float32)
    M = np.float32([[1 / st, 0, 0], [0, 1 / st, 0]])
    up = lambda a: cv2.warpAffine(
        a, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    ux, uy = np.arange(w) / st, np.arange(h) / st
    i, j = ux.astype(int), uy.astype(int)
    a, b = (ux - i).astype(np.float32)[None, :, None], (uy - j).astype(np.float32)[:, None, None]
    c = c.astype(np.float32)
    r = c[:, i] * (1 - a) + c[:, i + 1] * a
    r = r[j] * (1 - b) + r[j + 1] * b
    v = val[j][:, i] & val[j][:, i + 1] & val[j + 1][:, i] & val[j + 1][:, i + 1]
    v &= (r[..., 0] > 2) & (r[..., 1] > 2) & (r[..., 0] < W - 3) & (r[..., 1] < H - 3)
    r[~v] = -1e5
    return r, cv2.resize(res[:, :], (w, h)) if min(w, h) < 2 else up(res), v


class Foto:
    """photos cached on disk (npy, already reduced by r0 for a close-up), read by crops"""

    def __init__(s, wk, n, px_mm):
        s.r0 = 2 if px_mm > 40 else 1
        s.f = os.path.join(wk, "cache_foto", n + ".npy")
        s.im = np.load(s.f, mmap_mode="r") if os.path.exists(s.f) else None

    def campiona(s, p, v, red):
        """values (uint8) at the full pixels p; red = total reduction with respect to the full pixels"""
        r = max(1, red // s.r0)
        o = np.zeros(p.shape[:2] + (3,), np.uint8)
        if not v.any():
            return o
        if v.all():
            j, i = [np.append(np.arange(0, t, 8), t - 1) for t in v.shape]
            a = p[j][:, i].reshape(-1, 2)
        else:
            a = p[v]
        x0, y0 = np.maximum((a.min(0) / s.r0 // r * r - 4 * r).astype(int), 0)
        x1, y1 = (a.max(0) / s.r0 + 5 * r).astype(int)
        im = np.asarray(s.im[y0:y1, x0:x1])
        h, w = im.shape[0] // r * r, im.shape[1] // r * r
        im = im[:h, :w]
        if r > 1:
            im = cv2.resize(im, (w // r, h // r), interpolation=cv2.INTER_AREA)
        R = r * s.r0
        q = (p - (R - 1) / 2) / R - np.float32([x0 / r, y0 / r])
        q[~v] = -1e4
        return cv2.remap(
            im,
            q[..., 0],
            q[..., 1],
            cv2.INTER_LINEAR if R > 1 else cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        ) * v[..., None].astype(np.uint8)


def bordo(p, v, m=500 / NORM):
    return np.where(
        v,
        np.clip(
            np.minimum(np.minimum(p[..., 0], W - 1 - p[..., 0]), np.minimum(p[..., 1], H - 1 - p[..., 1]))
            / m,
            0.001,
            1,
        ),
        0,
    ).astype(np.float32)


def vista(F, cam, ril, n, area, ppm, sp=None, px_mm=None):
    p, res, v = mappa_s(cam, area, ppm, ril, sp)
    rr = float(np.median(res[v])) if v.any() else 1
    return F.campiona(p, v, riduzione(rr, ppm)), v, res, bordo(p, v)


def poligono(ppm=PB):
    m = np.zeros((round((AREA[3] - AREA[1]) * ppm), round((AREA[2] - AREA[0]) * ppm)), np.uint8)
    cv2.fillPoly(m, [np.round((EDIFICIO - AREA[:2]) * ppm).astype(np.int32)], 1)
    return m > 0


def riempi(a, ok, s=(4, 8, 16, 32, 64, 128, 256)):
    """smooths the valid values at the first scale and fills the holes at wider and wider scales; a has shape
    (h, w, c)
    """
    o = ok.astype(np.float32)
    b = a * o[..., None]
    out = None
    for t in s[::-1]:
        d = G(o, t)
        q = G(b, t).reshape(a.shape) / np.maximum(d, 1e-6)[..., None]
        k = np.clip(d / 0.15, 0, 1)[..., None]
        out = q if out is None else q * k + out * (1 - k)
    return out


def alza(a, st, j0, i0, h, w, ppm):
    """field on cells of st mm -> crop (j0, i0, h, w) of the canvas at ppm"""
    s = st * ppm
    M = np.float32([[1 / s, 0, (i0 + 0.5) / s - 0.5], [0, 1 / s, (j0 + 0.5) / s - 0.5]])
    return cv2.warpAffine(
        a.astype(np.float32),
        M,
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def liscia(a, s):
    """wide Gaussian computed on a reduced image (same result within 0.3% of the paper value, much faster)"""
    f = max(1, int(s / 3))
    h, w = a.shape[:2]
    if f == 1:
        return G(a, s)
    b = cv2.resize(a, (max(4, round(w / f)), max(4, round(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(G(b, s / f), (w, h), interpolation=cv2.INTER_LINEAR)


class Fusione:
    """multi-band merge of any area: low frequencies (sigma 1 mm) from the robust consensus of all the views,
    high frequencies from the best views at that point (sharp, well resolved, free of reflections)
    """

    SIG = 1.0

    def __init__(s, wk, beta=8.0):
        s.cam, s.ril, s.pm = carica(wk)
        L, D = np.load(os.path.join(wk, "luce.npz")), np.load(os.path.join(wk, "fine.npz"))
        s.N = [str(n) for n in L["nomi"]]
        s.F = dict(zip(s.N, L["F"]))
        s.sp = dict(zip(s.N, D["sp"]))
        s.K = dict(zip(s.N, np.clip(D["K"], 0.65, 1.5)))
        s.carta = L["carta"]
        s.foto = {n: Foto(wk, n, s.pm[n]) for n in s.N}
        s.C = np.load(os.path.join(wk, "consenso_2ppmm.npy"), mmap_mode="r")
        f = os.path.join(wk, "fondo_inchiostro.npy")
        s.fi = np.load(f) if os.path.exists(f) else None
        s.pesi = (
            dict(zip(s.N, np.load(os.path.join(wk, "pesi.npy"))))
            if os.path.exists(os.path.join(wk, "pesi.npy"))
            else None
        )

    def J(s, n, ar, ppm, fine=True):
        """view n on the area, light evened out (1 = paper), valid mask, resolution"""
        p, res, v = mappa_s(s.cam[n], ar, ppm, s.ril, s.sp[n] if fine else None)
        if not v.any():
            return None
        h, w = v.shape
        im = s.foto[n].campiona(
            p,
            v,
            riduzione(
                float(np.median(res[::16, ::16][v[::16, ::16]])) if v[::16, ::16].any() else s.pm[n], ppm
            ),
        )
        return cv2.divide(im.astype(np.float32), np.maximum(s.campo(s.F[n], 5, ar, w, h), 5)), v, res

    def tocca(s, n, ar):
        i0, j0, i1, j1 = [int(np.floor((ar[k] - AREA[k % 2]) / 4)) for k in range(4)]
        return s.pesi[n][max(0, j0 - 1) : j1 + 2, max(0, i0 - 1) : i1 + 2].max(initial=0) > 0.03

    def campo(s, a, st, ar, w, h):
        k = (ar[2] - ar[0]) / w / st
        M = np.float32(
            [[k, 0, (ar[0] - AREA[0]) / st + 0.5 * k - 0.5], [0, k, (ar[1] - AREA[1]) / st + 0.5 * k - 0.5]]
        )
        return cv2.warpAffine(
            np.asarray(a, np.float32),
            M,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def basse(s, ar, w, h):
        m = 12
        i0, j0 = max(0, int((ar[0] - AREA[0]) * PB) - m), max(0, int((ar[1] - AREA[1]) * PB) - m)
        i1, j1 = min(WB, int((ar[2] - AREA[0]) * PB) + m), min(HB, int((ar[3] - AREA[1]) * PB) + m)
        c = G(np.asarray(s.C[j0:j1, i0:i1], np.float32) / 40000, s.SIG * PB)
        k = (ar[2] - ar[0]) / w * PB
        M = np.float32(
            [
                [k, 0, (ar[0] - AREA[0]) * PB + 0.5 * k - 0.5 - i0],
                [0, k, (ar[1] - AREA[1]) * PB + 0.5 * k - 0.5 - j0],
            ]
        )
        return cv2.warpAffine(
            c, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )

    def zona(s, area, ppm, solo=None):
        """area in mm -> float image (1 = paper) and resolution of the dominant view"""
        mg = 4.0
        ar = (area[0] - mg, area[1] - mg, area[2] + mg, area[3] + mg)
        w, h = round((ar[2] - ar[0]) * ppm), round((ar[3] - ar[1]) * ppm)
        num = np.zeros((h, w, 3), np.float32)
        den = np.zeros((h, w), np.float32) + 1e-6
        rs = np.zeros((h, w), np.float32)
        usate = []
        gs = {n: s.campo(s.pesi[n], 4, ar, w, h) for n in (solo or s.N) if s.tocca(n, ar)}
        for n, g in gs.items():
            u = g > 0.03
            if not u.any():
                continue
            y, x = np.where(u.any(1))[0], np.where(u.any(0))[0]
            e = int(3 * s.SIG * ppm)
            j0, j1, i0, i1 = max(0, y[0] - e), min(h, y[-1] + 1 + e), max(0, x[0] - e), min(w, x[-1] + 1 + e)
            q = (ar[0] + i0 / ppm, ar[1] + j0 / ppm, ar[0] + i1 / ppm, ar[1] + j1 / ppm)
            c = np.s_[j0:j1, i0:i1]
            t = s.J(n, q, ppm)
            if t is None:
                continue
            J, v, res = t
            g = g[c] * (g[c] > 0.02)
            if v.all():
                B = liscia(J, s.SIG * ppm)
            else:
                g = g * cv2.erode(v.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1)
                J[~v] = 0
                B = (
                    liscia(J, s.SIG * ppm)
                    / np.maximum(liscia(v.astype(np.float32), s.SIG * ppm), 1e-3)[..., None]
                )
            k = g / s.campo(s.K[n], 4, q, i1 - i0, j1 - j0)
            num[c] += cv2.subtract(J, B) * k[..., None]
            den[c] += g
            rs[c] += g * res
            usate.append(n)
        b = s.basse(ar, w, h)
        o = b + num / np.maximum(den, 0.02)[..., None]
        k = round(mg * ppm)
        lu = progetto("mosaic.glint_limit")
        # slivers of light: nothing can be lighter than the paper (1) or than the lightest area within 1.5 mm
        if lu is not None:
            z = round(ppm * 3) | 1
            t = np.maximum(cv2.dilate((b @ PESI).astype(np.float32), np.ones((z, z), np.uint8)), 1) + lu
            o = o * np.minimum(1, t / np.maximum(o @ PESI, 1e-3))[..., None]
        W_, H_ = round((area[2] - area[0]) * ppm), round((area[3] - area[1]) * ppm)
        c = np.s_[k : k + H_, k : k + W_]
        return o[c], (rs / den)[c], usate

    def colore(s, o):
        return np.clip(o * s.carta * 1.12 + 0.5, 0, 255).astype(np.uint8)

    def inchiostro(s, o, area):
        """grey image: paper 255, full stroke 0. Green and blue carry the weight, because the red-brown ink is
        dark there; outside the building it is divided by the local background (no waves, no ground tint);
        curve: 0.985 -> white, 0.40 -> black
        """
        l = (o @ PESI) / s.campo(s.fi, 1 / PB, area, o.shape[1], o.shape[0])
        return np.clip((l - 0.40) / 0.585 * 255 + 0.5, 0, 255).astype(np.uint8)


PESI = np.float32([0.4, 0.45, 0.15])
# polygons where the shadows of the waves are NOT removed from the ink map
DISEGNO = [np.array(p, float) for p in progetto("sheet.drawing_zones_mm")]


def fondo_inchiostro(C):
    """Paper background at 2 px/mm for the ink map: 6.5 mm morphological closing on the consensus outside the
    drawn areas, 1 inside.
    """
    l = cv2.morphologyEx(
        G(C @ PESI, 1.2), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    )
    l = np.clip(G(l, 3), 0.7, 1.3)
    m = np.zeros(l.shape, np.float32)
    [cv2.fillPoly(m, [np.round((p - AREA[:2]) * PB).astype(np.int32)], 1) for p in DISEGNO]
    m = G(m, 3)
    return l * (1 - m) + m
