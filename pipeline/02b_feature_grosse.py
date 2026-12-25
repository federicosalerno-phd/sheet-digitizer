"""Close-ups: adds features at the resolution reduced by features.coarse_reduction (strokes and letters, not the grain of the paper).

Usage: 02b_feature_grosse.py PHOTOS WORK

"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *

fl = foto(sys.argv[1])
R = progetto("features.coarse_reduction")
w5, h5 = int(W / R), int(H / R)
PP = [n for n in fl if any(a <= n <= b for a, b in progetto("photos.close_ups.ranges"))] + list(
    progetto("photos.close_ups.others")
)
for n in PP:
    f = os.path.join(sys.argv[2], "feat", n + ".npz")
    z = dict(np.load(f))
    m = z["rk"] < 200
    g = cv2.resize(cv2.imread(fl[n], 0), (w5, h5), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(4.0, (10, 8)).apply(cv2.GaussianBlur(g, (0, 0), 1))
    k, d = cv2.SIFT_create(12000, 4, 0.01, 12, 1.6).detectAndCompute(g, None)
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-9)).astype(np.float32)
    q = dict(
        p=np.float32([v.pt for v in k]) * R + (R - 1) / 2,
        s=np.float32([v.size for v in k]) * R,
        r=np.float32([v.response for v in k]),
        rk=np.full(len(k), 200),
        d=d,
    )
    np.savez(f, **{a: np.concatenate([z[a][m], q[a]]).astype(z[a].dtype) for a in z})
    print(n, m.sum(), "+", len(k), flush=True)
