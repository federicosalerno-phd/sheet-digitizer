"""3D geometry of the photographs: cameras with a pose, relief h(x, y) of the paper as a cubic
B-spline, sampling of a photo on the sheet. Module imported by 21, 22 and fusione.py.

z is POSITIVE TOWARDS THE CAMERA; inside the camera w = -z is used (right-handed frame):
p_cam = R (X, Y, -z) + t.
"""

from comune import *
import json, importlib.util

_sp = importlib.util.spec_from_file_location(
    "mo", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_mosaico.py")
)
mo = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(mo)


class Cam:
    def __init__(s, v):
        s.R = np.array(v["R"])
        s.t = np.array(v["t"])
        s.f = v["focale_px"]
        s.k = v["k"]
        s.C = np.array(v["C"])

    def ideali(s, X, Y, z):
        """mm (with height) -> pixels without lens"""
        p = X[..., None] * s.R[:, 0] + Y[..., None] * s.R[:, 1] - z[..., None] * s.R[:, 2] + s.t
        return C0 + s.f * p[..., :2] / p[..., 2:]

    def px(s, X, Y, z):
        return redist(s.ideali(X, Y, z), s.k)

    def su_piano(s, p, z=0.0):
        """full pixels -> mm at height z"""
        q = np.concatenate([(undist(p, s.k) - C0) / s.f, np.ones(np.shape(p)[:-1] + (1,))], -1) @ s.R
        c = -s.R.T @ s.t
        return c[:2] + q[..., :2] * ((-np.asarray(z) - c[2]) / q[..., 2])[..., None]


class CamH:
    """camera of the global registration: homography only, the relief does not affect it"""

    def __init__(s, v):
        s.Hi = np.linalg.inv(np.array(v["H"]))
        s.k = v["k"]

    def ideali(s, X, Y, z):
        return app(s.Hi, np.stack([X, Y], -1))


class Rilievo:
    """h = sum of uniform cubic B-splines; nodes c[j, i] at (x0 + (i-1) p, y0 + (j-1) p)"""

    def __init__(s, c, x0, y0, p):
        s.c, s.x0, s.y0, s.p = np.asarray(c, float), float(x0), float(y0), float(p)

    @staticmethod
    def leggi(f):
        z = np.load(f)
        return Rilievo(z["coef"], *z["origine"], z["passo"])

    def base(s, X, Y):
        """indices (N,16) and weights: value, d/dx, d/dy"""

        def b(u):
            v = 1 - u
            return (
                np.stack([v**3, 3 * u**3 - 6 * u**2 + 4, 3 * v**3 - 6 * v**2 + 4, u**3], -1) / 6,
                np.stack([-(v**2), 3 * u**2 - 4 * u, -3 * v**2 + 4 * v, u**2], -1) / 2,
            )

        ny, nx = s.c.shape
        a = np.clip((X - s.x0) / s.p, 0, nx - 3 - 1e-9)
        e = np.clip((Y - s.y0) / s.p, 0, ny - 3 - 1e-9)
        i, j = a.astype(int), e.astype(int)
        bx, dx = b(a - i)
        by, dy = b(e - j)
        I = ((j[:, None] + np.arange(4))[:, :, None] * nx + (i[:, None] + np.arange(4))[:, None, :]).reshape(
            -1, 16
        )
        f = lambda p, q: (p[:, :, None] * q[:, None, :]).reshape(-1, 16)
        return I, f(by, bx), f(by, dx) / s.p, f(dy, bx) / s.p

    def __call__(s, X, Y):
        X = np.asarray(X, float)
        I, B, _, _ = s.base(X.ravel(), np.asarray(Y, float).ravel())
        return (s.c.ravel()[I] * B).sum(1).reshape(X.shape)


def mappa(cam, area, ppm, ril=None):
    """full pixels of the photo for every pixel of the box (centres at x0 + (i + .5)/ppm); -1e5 outside the
    photo. The field is smooth: computed every 8 pixels (2 mm at most) and interpolated
    """
    x0, y0, x1, y1 = area
    w, h = round((x1 - x0) * ppm), round((y1 - y0) * ppm)
    st = 8
    nx, ny = w // st + 3, h // st + 3
    gx, gy = np.meshgrid(x0 + (np.arange(nx) * st + 0.5) / ppm, y0 + (np.arange(ny) * st + 0.5) / ppm)
    q = cam.ideali(gx, gy, ril(gx, gy) if ril else np.zeros_like(gx))
    c = redist(q, cam.k)
    u = np.linspace(0, 1, 40)[:, None]
    A = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    e = undist(np.vstack([A[t] + u * (A[(t + 1) % 4] - A[t]) for t in range(4)]), cam.k)
    val = (
        (np.abs(undist(c, cam.k) - q).max(-1) < 0.5) & (q > e.min(0) - 5).all(-1) & (q < e.max(0) + 5).all(-1)
    )
    c = c.astype(np.float32)
    # bilinear interpolation by hand, without the quantisation of cv2.remap
    ux, uy = np.arange(w) / st, np.arange(h) / st
    i, j = ux.astype(int), uy.astype(int)
    a, b = (ux - i).astype(np.float32)[None, :, None], (uy - j).astype(np.float32)[:, None, None]
    r = (c[j][:, i] * (1 - a) + c[j][:, i + 1] * a) * (1 - b) + (
        c[j + 1][:, i] * (1 - a) + c[j + 1][:, i + 1] * a
    ) * b
    r[~(val[j][:, i] & val[j][:, i + 1] & val[j + 1][:, i] & val[j + 1][:, i + 1])] = -1e5
    return r


def riduzione(px_mm, ppm):
    return max([r for r in (1, 2, 4, 8) if px_mm / r >= 0.9 * ppm] or [1])


def campiona(im, red, p, margine=500):
    """samples the image reduced by red at the full pixels p; the weight fades towards the edge of the photo"""
    q = (p - (red - 1) / 2) / red
    r = cv2.remap(
        im, q[..., 0], q[..., 1], cv2.INTER_LINEAR if red > 1 else cv2.INTER_CUBIC, borderValue=(0, 0, 0)
    )
    b = np.minimum(np.minimum(p[..., 0], W - 1 - p[..., 0]), np.minimum(p[..., 1], H - 1 - p[..., 1]))
    return r, np.clip(b / margine, 0, 1).astype(np.float32)
