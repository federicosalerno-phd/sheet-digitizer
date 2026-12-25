"""Bottom strip, photos left out by 04b: each photo is attached to a neighbour already in place with a similarity between the px
(same grip, phone shifted) estimated on the matches of coppie.npz that fall on the PAPER. If there are too few on the paper, those
on the wood of the frame are used, which stands d mm in front: the shift is reduced by D / (D + d). It is only a starting pose:
05_globale.py corrects it with the guided matches on the paper.

Usage: 04c_catena.py PHOTOS WORK     (completes iniziali.json)
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *

wk = sys.argv[2]
fI = os.path.join(wk, "iniziali.json")
I = json.load(open(fI))
k = I["k"]
Z = np.load(os.path.join(wk, "coppie.npz"))
ST = list(progetto("bottom_text.photos"))
CA = I["carta"]
P = {n: undist(np.load(os.path.join(wk, "feat", n + ".npz"))["p"], k) for n in ST}
d0 = progetto("frame.paper_depth_mm")
MIN = 10
TOL = 25 * W / 4096


def lega(u, r):
    q = u + "_" + r
    if q in Z.files:
        m = Z[q]
    elif r + "_" + u in Z.files:
        m = Z[r + "_" + u][:, ::-1]
    else:
        return None
    a, b = P[u][m[:, 0]], P[r][m[:, 1]]
    Hr = np.array(I["foto"][r]["H"])
    mm = app(Hr, b)
    D = F0 / float(scala_px_mm(Hr, C0)[0])
    o = []
    for nome, s in (
        ("carta", (mm[:, 1] < CA[3]) & (mm[:, 0] > CA[0]) & (mm[:, 0] < CA[2])),
        ("legno", mm[:, 1] > CA[3] + 10),
    ):
        if s.sum() < MIN:
            continue
        M, i = cv2.estimateAffinePartial2D(
            a[s], b[s], ransacReprojThreshold=TOL, maxIters=50000, confidence=0.9999
        )
        if (
            M is None
            or not 0.8 < np.hypot(M[0, 0], M[1, 0]) < 1.25
            or abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))) > 8
        ):
            continue
        if nome == "legno":
            M = M.copy()
            c = M[:, :2] @ C0 + M[:, 2]
            M[:, 2] += (c - C0) * (D / (D + d0) - 1)
        if i.sum() >= MIN:
            o.append((nome == "carta", int(i.sum()), nome, np.vstack([M, [0, 0, 1]]), int(s.sum())))
    return max(o, key=lambda t: t[:2]) if o else None


while True:
    best = None
    for u in ST:
        if u in I["foto"]:
            continue
        for r in ST:
            if r not in I["foto"]:
                continue
            t = lega(u, r)
            if t and (best is None or t[:2] > best[2][:2]):
                best = (u, r, t)
    if best is None:
        break
    u, r, t = best
    M = np.array(I["foto"][r]["H"]) @ t[3]
    M /= M[2, 2]
    I["foto"][u] = dict(H=M.tolist(), a=r, n=t[1])
    c = app(M, C0)
    print(u, "->", r, t[2], "inlier %d/%d" % (t[1], t[4]), "centro mm %.0f %.0f" % tuple(c), flush=True)
print("mancano", [n for n in foto(sys.argv[1]) if n not in I["foto"]])
json.dump(I, open(fI, "w"))
