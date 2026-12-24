"""Photo cache on disk, and sampling of every photo on the plane of the paper at 2 px/mm, with local
resolution and distance from the edge.

Usage: 30_campiona.py PHOTOS WORK [fine]    'fine' also applies the shifts of WORK/fine.npz (second pass, after 31b)
Writes: WORK/cache_foto/N.npy (about 5 GB, can be regenerated), WORK/campioni/N.npz (crop, crop on the canvas, resolution)
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *
import time

raw, wk = sys.argv[1:3]
cam, ril, pm = carica(wk)
fl = foto(raw)
D = np.load(os.path.join(wk, "fine.npz")) if len(sys.argv) > 3 else None
sp = dict(zip([str(n) for n in D["nomi"]], D["sp"])) if D else {}
for d in ("cache_foto", "campioni"):
    os.makedirs(os.path.join(wk, d), exist_ok=True)
for n in cam:
    t = time.time()
    F = Foto(wk, n, pm[n])
    if F.im is None:
        im = cv2.imread(fl[n])
        im = im if F.r0 == 1 else cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        np.save(F.f, im)
        F = Foto(wk, n, pm[n])
    r, v, res, b = vista(F, cam[n], ril, n, AREA, PB, sp.get(n))
    ys, xs = np.where(v.any(1))[0], np.where(v.any(0))[0]
    s = np.s_[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
    np.savez(
        os.path.join(wk, "campioni", n + ".npz"),
        im=r[s],
        v=v[s],
        res=res[s].astype(np.float16),
        b=b[s].astype(np.float16),
        i0=xs[0],
        j0=ys[0],
    )
    print(n, r[s].shape, "px/mm %.1f" % np.median(res[v]), "%.1f s" % (time.time() - t), flush=True)
