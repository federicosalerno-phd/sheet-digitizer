"""Initial registration: from the base photo outwards, one photo at a time, strongest link first.

Usage: 04_crescita.py PHOTOS WORK K1
Writes: WORK/iniziali.json
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibra import *

wk = sys.argv[2]
k = (float(sys.argv[3]), 0.0)
c = calib(json.load(open(os.path.join(wk, "bordi.json"))), k)
CARTA = progetto("sheet.opening_mm")  # inner edge of the rebate minus 3-4 mm
dentro = (
    lambda m, g=0: (m[:, 0] > CARTA[0] - g)
    & (m[:, 0] < CARTA[2] + g)
    & (m[:, 1] > CARTA[1] - g)
    & (m[:, 1] < CARTA[3] + g)
)
Z = np.load(os.path.join(wk, "coppie.npz"))
ns = list(foto(sys.argv[1]))
M = {}
for q in Z.files:
    a, b = q.split("_")
    M[a, b] = Z[q]
    M[b, a] = Z[q][:, ::-1]
P = {n: undist(np.load(os.path.join(wk, "feat", n + ".npz"))["p"], k) for n in ns}
reg = {BASE: dict(H=np.array(c["H"]), a=None, n=0)}
cache = {}


def prova(u, r):
    m = M.get((u, r))
    if m is None:
        return None
    mm = app(reg[r]["H"], P[r][m[:, 1]])
    o = dentro(mm)
    m, mm = m[o], mm[o]
    if len(m) < 12:
        return None
    X, mask = cv2.findHomography(
        (P[u][m[:, 0]] - C0) / F0, mm, cv2.USAC_MAGSAC, 1.2, maxIters=20000, confidence=0.9999
    )
    if X is None:
        return None
    X = X @ np.array([[1 / F0, 0, -C0[0] / F0], [0, 1 / F0, -C0[1] / F0], [0, 0, 1]])
    X /= X[2, 2]
    i = mask.ravel() > 0
    q = P[u][m[i, 0]]
    if i.sum() < 15:
        return None
    # plausibility: all corners in front of the camera, scale between 0.02 and 0.25 mm/px, little anisotropy
    ang = np.array([[0, 0], [W, 0], [W, H], [0, H], [W / 2, H / 2]], float)
    w = ang @ X[2, :2] + X[2, 2]
    e = app(X, C0 + [[0, 0], [100, 0], [0, 100]])
    d = e[1:] - e[0]
    l = np.linalg.norm(d, axis=1) / 100
    ok = (
        (w > 0.4).all()
        and 0.008 < l[0] < 0.3
        and 0.7 < l[0] / l[1] < 1.4
        and d[0, 0] / 100 > 0.9 * l[0]
        and d[1, 1] / 100 > 0.9 * l[1]
    )
    sp = np.ptp(app(X, q), axis=0)
    return (int(i.sum()) if ok else 0, len(m), X, sp, float(1 / l[0]))


while len(reg) < len(ns):
    best = None
    for u in ns:
        if u in reg:
            continue
        for r in reg:
            if (u, r) not in cache:
                cache[u, r] = prova(u, r)
            v = cache[u, r]
            if v and v[0] >= 15 and (best is None or v[0] > best[0]):
                best = (v[0], u, r, v)
    if best is None:
        break
    n, u, r, v = best
    reg[u] = dict(H=v[2], a=r, n=n)
    print(
        u,
        "->",
        r,
        "inlier %d/%d" % (v[0], v[1]),
        "px/mm %.1f" % v[4],
        "estensione mm %.0fx%.0f" % tuple(v[3]),
        flush=True,
    )
print("agganciate", len(reg), "mancano", [n for n in ns if n not in reg])
for u in ns:
    if u not in reg:
        print(u, sorted([(v[0], v[1], r) for (a, r), v in cache.items() if a == u and v], reverse=True)[:4])
json.dump(
    dict(k=k, carta=CARTA, foto={n: dict(H=v["H"].tolist(), a=v["a"], n=v["n"]) for n, v in reg.items()}),
    open(os.path.join(wk, "iniziali.json"), "w"),
)
