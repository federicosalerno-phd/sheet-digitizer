"""SIFT at about 4096 px of width on every photo.

Usage: 02_feature.py PHOTOS WORK
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import time

out = os.path.join(sys.argv[2], "feat")
os.makedirs(out, exist_ok=True)
R = 2 if W > 6000 else 1  # works at about 4096 px of width
for n, f in foto(sys.argv[1]).items():
    t = time.time()
    g = cv2.imread(f, cv2.IMREAD_REDUCED_GRAYSCALE_2 if R == 2 else cv2.IMREAD_GRAYSCALE)
    g = cv2.createCLAHE(3.0, (16, 12)).apply(cv2.GaussianBlur(g, (0, 0), 0.8))
    k, d = cv2.SIFT_create(60000, 3, 0.012, 12, 1.6).detectAndCompute(g, None)
    p = np.float32([q.pt for q in k]) * R + (R - 1) / 2
    s = np.float32([q.size for q in k]) * R
    r = np.float32([q.response for q in k])
    # the strongest, at most 90 per cell (24 x 18): this also covers the light pencil areas
    c = np.clip(p[:, 0] // (W / 24), 0, 23) * 18 + np.clip(p[:, 1] // (H / 18), 0, 17)
    o = np.lexsort((-r, c))
    cc = c[o]
    st = np.r_[0, np.flatnonzero(np.diff(cc)) + 1]
    rk = np.arange(len(o)) - np.repeat(st, np.diff(np.r_[st, len(o)]))
    keep = o[rk < 90]
    d = d[keep]
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-9)).astype(np.float32)
    np.savez(os.path.join(out, n + ".npz"), p=p[keep], s=s[keep], r=r[keep], rk=rk[rk < 90], d=d)
    print(n, len(k), len(keep), "%.1fs" % (time.time() - t), flush=True)
