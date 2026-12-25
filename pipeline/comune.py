"""Functions shared by the registration: lens, homographies, photo list.

Convention: all image coordinates are in FULL-size photo pixels (camera.image_size_px), centre of the
top-left pixel = (0,0). Lens: x_u = c + (x - c) * (1 + k1 r^2 + k2 r^4 + k3 r^6), r = |x-c|/F0.

"""

import os

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "3")
import glob, json
import tavola as _t  # picks the sheet (--sheet or SHEET) and moves to its folder
import numpy as np, cv2

cv2.setNumThreads(3)


def _tuple(v):
    if isinstance(v, list):
        return tuple(_tuple(x) for x in v)
    return {k: _tuple(x) for k, x in v.items()} if isinstance(v, dict) else v


PROGETTO = _t.PROGETTO
with open(PROGETTO, encoding="utf8") as _f:
    _progetto = _tuple(json.load(_f))


def progetto(chiave):
    """value from project.json, with a dotted key ("frame.size_mm"); lists come back as tuples"""
    v = _progetto
    for k in chiave.split("."):
        if not isinstance(v, dict) or k not in v:
            raise KeyError("manca la chiave %s in %s" % (chiave, PROGETTO))
        v = v[k]
    return v


# origin of the raster in the axes of the drawing (whole mm) and its opposite, added to a coordinate to reach
# the raster
ORIGINE = progetto("drawing.origin_mm")
SCARTO = tuple(int(-v) for v in ORIGINE)
if SCARTO != tuple(-v for v in ORIGINE):
    raise ValueError("drawing.origin_mm deve essere in mm interi: " + PROGETTO)

W, H = progetto("camera.image_size_px")
C0 = np.array([W / 2 - 0.5, H / 2 - 0.5])
F0 = progetto("camera.focal_px")
BASE = progetto("photos.base")
CORNICE = progetto("frame.size_mm")
# px/mm to which term b of the lens refers: k1 = a + b * (px_mm / RIF)
RIF = progetto("camera.reference_px_per_mm")
NORM = 58 / RIF  # brings px/mm back to the 8192 px camera, for thresholds written in those units
CELLA = W * 3 / 32  # side of the cell (px) used to thin out the points, 1/11 of a photo


def foto(cart):
    """Short name -> file. The short name is the time of the shot plus the suffix, if any
    (IMG_..._220646_1.jpg -> 2206461):     never an underscore, because photo pairs are named A_B.
    """
    a = progetto("photos.name_characters")[0]
    return {
        os.path.splitext(os.path.basename(f))[0][a:].replace("_", ""): f
        for f in sorted(glob.glob(os.path.join(cart, progetto("photos.file_pattern"))))
    }


def registrate(J):
    """Photos of registration.json that have a pose (rejected ones stay in the file with H null)."""
    return {n: v for n, v in J.items() if v.get("H")}


def _g(r2, k):
    return 1 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] if len(k) > 2 else 0)))


def undist(p, k):
    q = (np.asarray(p, float) - C0) / F0
    r2 = (q**2).sum(-1, keepdims=True)
    return C0 + q * F0 * _g(r2, k)


def redist(pu, k, it=10):
    """inverse of undist (fixed point)"""
    q = (np.asarray(pu, float) - C0) / F0
    x = q.copy()
    for _ in range(it):
        r2 = (x**2).sum(-1, keepdims=True)
        x = q / _g(r2, k)
    return C0 + x * F0


def app(M, p):
    p = np.asarray(p, float)
    w = p[..., 0] * M[2, 0] + p[..., 1] * M[2, 1] + M[2, 2]
    return np.stack(
        [
            (p[..., 0] * M[0, 0] + p[..., 1] * M[0, 1] + M[0, 2]) / w,
            (p[..., 0] * M[1, 0] + p[..., 1] * M[1, 1] + M[1, 2]) / w,
        ],
        -1,
    )


def scala_px_mm(M, p, k=(0, 0)):
    """local scale (px per mm) of the image -> mm map at the points p"""
    p = np.atleast_2d(p).astype(float)
    f = lambda q: app(M, undist(q, k))
    a, dx, dy = f(p), f(p + [1, 0]), f(p + [0, 1])
    J = np.abs((dx - a)[:, 0] * (dy - a)[:, 1] - (dx - a)[:, 1] * (dy - a)[:, 0])
    return 1 / np.sqrt(J)


KF = np.array([[F0, 0, C0[0]], [0, F0, C0[1]], [0, 0, 1.0]])


def posa_rigida(q, mm):
    """Homography from lens-free px to mm of a real camera (6 degrees of freedom, square pixels, known focal
    length) on the given points.
    """
    o = mm.mean(0)
    X3 = np.c_[mm - o, np.zeros(len(mm))]
    best = None
    n, rs, ts, _ = cv2.solvePnPGeneric(X3, q, KF, None, flags=cv2.SOLVEPNP_IPPE)
    for rv, tv in zip(rs, ts):
        rv, tv = cv2.solvePnPRefineLM(X3, q, KF, None, rv, tv)
        R = cv2.Rodrigues(rv)[0]
        M = KF @ np.c_[R[:, 0], R[:, 1], tv[:, 0] - R[:, :2] @ o]
        if np.linalg.det(M) == 0:
            continue
        M = np.linalg.inv(M)
        M /= M[2, 2]
        e = np.median(np.linalg.norm(app(M, q) - mm, axis=1))
        if best is None or e < best[0]:
            best = (e, M)
    return best and best[1]
