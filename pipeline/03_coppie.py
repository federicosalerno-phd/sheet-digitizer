"""Raw matches between all pairs of photos (ratio test, both ways).

Usage: 03_coppie.py WORK
Waits for the features if 02 is still running. Writes: WORK/coppie.npz
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import time

wk = sys.argv[1]
N = int(sys.argv[2])
while len(glob.glob(os.path.join(wk, "feat", "*.npz"))) < N:
    time.sleep(2)
time.sleep(2)
F = {}
for f in sorted(glob.glob(os.path.join(wk, "feat", "*.npz"))):
    z = np.load(f)
    m = np.flatnonzero(z["rk"] < 14)
    F[os.path.basename(f)[:-4]] = (m.astype(np.int32), z["d"][m])
ns = list(F)
out = {}
t = time.time()
for i, a in enumerate(ns):
    for b in ns[i + 1 :]:
        S = F[a][1] @ F[b][1].T
        l = []
        for M in (S, S.T):
            j = M.argmax(1)
            r = np.arange(len(j))
            v = M[r, j].copy()
            M[r, j] = -1
            w = M.max(1)
            M[r, j] = v
            l.append((j, (2 - 2 * v) < 0.80**2 * (2 - 2 * w)))
        (ja, oa), (jb, ob) = l
        pr = np.r_[np.c_[np.flatnonzero(oa), ja[oa]], np.c_[jb[ob], np.flatnonzero(ob)]]
        pr = np.unique(pr, axis=0)
        if len(pr) >= 12:
            out[a + "_" + b] = np.c_[F[a][0][pr[:, 0]], F[b][0][pr[:, 1]]]
    print(
        a,
        "%.0fs" % (time.time() - t),
        {k[7:]: len(v) for k, v in out.items() if k[:6] == a and len(v) > 150},
        flush=True,
    )
np.savez(os.path.join(wk, "coppie.npz"), **out)
