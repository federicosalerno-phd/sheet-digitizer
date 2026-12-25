"""High resolution raster of an area, in the axes of the DRAWING.

Usage: 71_vista.py X0 Y0 X1 Y1 PPMM NAME [FOLDER]    (mm of the drawing)
Writes: FOLDER/NAME_colore.png, NAME_seppia.png, NAME.json (FOLDER defaults to work/pilota; for the zones
work/zone/zNN, relative to the project root, created if missing)
Calls 33_zona.py on the paper with a 3 mm margin and straightens the result with vector/assi.json.
x = X0 + (col + 0.5)/PPMM.
"""

import sys, os, subprocess, json
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# comune changes the number of threads: here the previous number is kept
_n = cv2.getNumThreads()
from comune import progetto

cv2.setNumThreads(_n)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO

x0, y0, x1, y1, p = map(float, sys.argv[1:6])
us = os.path.join(R, sys.argv[7] if len(sys.argv) > 7 else "work/pilota", sys.argv[6])
os.makedirs(os.path.dirname(us), exist_ok=True)
M = np.array(json.load(open(os.path.join(R, "vector/assi.json")))["matrice_mosaico_mm_a_disegno_mm"])
I = np.linalg.inv(M)
q = (I @ np.array([[x0, x1, x0, x1], [y0, y0, y1, y1], [1, 1, 1, 1]]))[:2]
a, b = q.min(1) - 3, q.max(1) + 3
# wide view (the whole sheet): the raster of the drawing, already in its axes, is scaled down; at 16 px/mm the
# sheet would exceed 3 GB
if p < 10:
    from comune import ORIGINE

    D = cv2.imread(os.path.join(R, "work/disegno_colore.png"))
    D = cv2.GaussianBlur(D, (0, 0), 0.35 * 10 / p)
    w, h = round((x1 - x0) * p), round((y1 - y0) * p)
    k = 10 / p
    o = cv2.warpAffine(
        D,
        np.float64(
            [[k, 0, (x0 - ORIGINE[0]) * 10 + 0.5 * k - 0.5], [0, k, (y0 - ORIGINE[1]) * 10 + 0.5 * k - 0.5]]
        ),
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    cv2.imwrite(us + "_colore.png", o)
    json.dump(dict(origine=[x0, y0], ppm=p, dim=[w, h]), open(us + ".json", "w"))
    sys.exit()
subprocess.check_call(
    [
        sys.executable,
        "-I",
        os.path.join(METODO, "33_zona.py"),
        *["%.3f" % v for v in (*a, *b)],
        str(p),
        us + "_carta",
    ]
)
c = cv2.imread(us + "_carta_colore.png")
w, h = round((x1 - x0) * p), round((y1 - y0) * p)
# output px -> drawing mm -> paper mm -> paper px
T = (
    np.array([[p, 0, -a[0] * p - 0.5], [0, p, -a[1] * p - 0.5], [0, 0, 1]])
    @ I
    @ np.array([[1 / p, 0, x0 + 0.5 / p], [0, 1 / p, y0 + 0.5 / p], [0, 0, 1]])
)
o = cv2.warpAffine(
    c, T[:2], (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
)
cv2.imwrite(us + "_colore.png", o)
L = -np.log(np.maximum(o.astype(np.float32), 3) / np.array(progetto("sheet.paper_bgr"), np.float32))
S = L[..., 1] - L[..., 2]
S -= cv2.GaussianBlur(S, (0, 0), 2 * p)
cv2.imwrite(us + "_seppia.png", np.clip(235 - 900 * S, 0, 255).astype(np.uint8))
json.dump(dict(origine=[x0, y0], ppm=p, dim=[w, h]), open(us + ".json", "w"))
