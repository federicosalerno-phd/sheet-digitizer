"""Shared functions of the registration: lens, homographies, list of the photos.

Convention: every image coordinate is in FULL pixels (8192 x 6144), with the centre of the
top left pixel at (0, 0). Lens: x_u = c + (x - c) * (1 + k1 r^2 + k2 r^4 + k3 r^6), r = |x - c| / F0.
"""

import os

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "3")
import glob, json
import numpy as np, cv2

cv2.setNumThreads(3)


def _tuple(v):
    if isinstance(v, list):
        return tuple(_tuple(x) for x in v)
    return {k: _tuple(x) for k, x in v.items()} if isinstance(v, dict) else v


PROGETTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project.json")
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


def foto(cart):
    return {
        os.path.basename(f)[slice(*progetto("photos.name_characters"))]: f
        for f in sorted(glob.glob(os.path.join(cart, progetto("photos.file_pattern"))))
    }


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
