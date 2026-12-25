"""Points on the four outer edges of the frame in the base photo.

Usage: 01_base.py PHOTOS WORK
Writes: WORK/bordi.json (px points for each side); prints the deviation of each side from a straight line.
A side outside the picture (frame.virtual_side) is not measured: points are placed on the line between its two corners,
given in frame.corners_px even outside the photo; 01c_cornice.py then corrects them with the other photos.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json

im = cv2.imread(foto(sys.argv[1])[BASE]).astype(np.float32)
g = im.mean(2)
P = dict(
    TL=progetto("frame.corners_px.top_left"),
    TR=progetto("frame.corners_px.top_right"),
    BR=progetto("frame.corners_px.bottom_right"),
    BL=progetto("frame.corners_px.bottom_left"),
)
# position of the edge read by eye (t along the side, offset in px inwards)
G = dict(
    top=("TL", "TR", list(progetto("frame.sides.top.offset_px")), progetto("frame.sides.top.range")),
    right=("TR", "BR", list(progetto("frame.sides.right.offset_px")), progetto("frame.sides.right.range")),
    bottom=("BR", "BL", list(progetto("frame.sides.bottom.offset_px")), progetto("frame.sides.bottom.range")),
    left=("BL", "TL", list(progetto("frame.sides.left.offset_px")), progetto("frame.sides.left.range")),
)
res = {}
VIRT = progetto("frame.virtual_side")
FIN = progetto("frame.search_px")
K0 = progetto("camera.lens_start")
for nome, (a, b, gu, (t0, t1)) in G.items():
    if nome == VIRT:
        e = undist(np.array([P[a], P[b]], float), K0)
        u = np.linspace(0.02, 0.98, 60)[:, None]
        res[nome] = redist(e[0] + u * (e[1] - e[0]), K0).tolist()
        print(nome, "fuori inquadratura: retta fra gli angoli")
        continue
    a, b = np.array(P[a], float), np.array(P[b], float)
    d = b - a
    L = np.linalg.norm(d)
    d /= L
    n = np.array([-d[1], d[0]])
    t = np.arange(t0 * L, t1 * L, 2.0)
    s = np.arange(-FIN, FIN + 0.01, 0.25)
    off = np.interp(t / L, *zip(*gu))
    X = a + t[:, None, None] * d + (off[:, None] + s)[..., None] * n
    v = cv2.remap(g, X[..., 0].astype(np.float32), X[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    m = len(t) // 20 * 20
    v = np.median(v[:m].reshape(-1, 20, len(s)), 1)  # median over 40 px along the side
    dv = cv2.GaussianBlur(np.gradient(v, axis=1), (0, 0), 4, sigmaY=0.01)
    # bottom: shadow -> wood; elsewhere: light -> wood
    dv = dv if nome == progetto("frame.dark_side") else -dv
    j = dv[:, 8:-8].argmax(1) + 8
    y0, y1, y2 = [dv[np.arange(len(j)), j + q] for q in (-1, 0, 1)]
    e = s[j] + 0.25 * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9)
    tt = t[:m].reshape(-1, 20).mean(1)
    o = np.interp(tt / L, *zip(*gu)) + e
    pf = np.polyfit(tt, o, 4)
    for _ in range(5):
        ok = np.abs(o - np.polyval(pf, tt)) < 2.0
        pf = np.polyfit(tt[ok], o[ok], 4)
    pt = a + tt[ok, None] * d + o[ok, None] * n
    res[nome] = pt.tolist()
    print(
        "%-6s punti %d/%d  rumore rms %.2f px"
        % (nome, ok.sum(), len(ok), np.std(o[ok] - np.polyval(pf, tt[ok])))
    )


def retta(p, w=None):
    c = p.mean(0)
    _, _, V = np.linalg.svd(p - c)
    return np.r_[V[1], -V[1] @ c]


for k in ((0, 0), (-0.01, 0), (0.01, 0), (0.02, 0), (0.03, 0)):
    fr = {}
    for nome, p in res.items():
        q = undist(p, k)
        l = retta(q)
        r = q @ l[:2] + l[2]
        # positive = outwards
        c = C0 @ l[:2] + l[2]
        r = -r * np.sign(c)
        x = np.linspace(-1, 1, len(r))
        fr[nome] = -np.polyfit(x, r, 2)[0]
    print("k1 %+.3f frecce verso l'esterno (px):" % k[0], {a: round(b, 1) for a, b in fr.items()})
json.dump(res, open(os.path.join(sys.argv[2], "bordi.json"), "w"))
