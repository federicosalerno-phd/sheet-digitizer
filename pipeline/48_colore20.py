"""Colour raster at 20 px/mm in the axes of the drawing, for the dense areas.

Usage: 48_colore20.py
Writes: work/col20.npy (uint8, h x w x 3, origin and step in work/col20.json) in tiles of 80 x 70 mm;
work/col20_fatte.json lists the finished tiles. It can be stopped and resumed. About 25 s per tile with
3 threads.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusione import *
import time

O = np.array(ORIGINE)
P = 20
TX, TY = 80, 70
W20, H20 = [v * P for v in progetto("drawing.size_mm")]
# order of the areas: boxes and roof structure, roof tiles, walkways, string courses, stalls, scale bar, key
# section, rest of the building
ORD = list(progetto("drawing.dense_areas_mm"))


if __name__ == "__main__":
    wk = "work"
    f = wk + "/col20.npy"
    g = wk + "/col20_fatte.json"
    R = (
        np.lib.format.open_memmap(f, mode="r+")
        if os.path.exists(f)
        else np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(H20, W20, 3))
    )
    fatte = [tuple(z) for z in json.load(open(g))] if os.path.exists(g) else []
    M = np.array(json.load(open("vector/assi.json"))["matrice_mosaico_mm_a_disegno_mm"])
    Mi = np.linalg.inv(M)
    U = Fusione(wk)
    t0 = time.time()
    json.dump(
        dict(
            origine_mm=O.tolist(),
            px_per_mm=P,
            dimensioni_px=[W20, H20],
            formula="x = ox + (colonna + 0,5) / 20",
        ),
        open(wk + "/col20.json", "w"),
    )
    for z in ORD:
        for j in range(int((z[1] - O[1]) // TY), int((z[3] - O[1] - 1e-6) // TY) + 1):
            for i in range(int((z[0] - O[0]) // TX), int((z[2] - O[0] - 1e-6) // TX) + 1):
                if (i, j) in fatte:
                    continue
                a = O + [i * TX, j * TY]
                w, h = min(TX * P, W20 - i * TX * P), min(TY * P, H20 - j * TY * P)
                c = Mi @ np.array(
                    [[a[0], a[0] + TX, a[0], a[0] + TX], [a[1], a[1], a[1] + TY, a[1] + TY], [1, 1, 1, 1]]
                )
                m0 = np.floor(c[:2].min(1) - 0.5)
                m1 = np.ceil(c[:2].max(1) + 0.5)
                o, _, _ = U.zona((m0[0], m0[1], m1[0], m1[1]), P)
                col = U.colore(o)
                # drawing px -> px of the mosaic tile
                S = np.array([[1 / P, 0, a[0] + 0.5 / P], [0, 1 / P, a[1] + 0.5 / P], [0, 0, 1]])
                D = np.array([[P, 0, -m0[0] * P - 0.5], [0, P, -m0[1] * P - 0.5], [0, 0, 1]])
                T = (D @ Mi @ S)[:2]
                R[j * TY * P : j * TY * P + h, i * TX * P : i * TX * P + w] = cv2.warpAffine(
                    col,
                    T,
                    (w, h),
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                R.flush()
                fatte.append((i, j))
                json.dump(fatte, open(g, "w"))
                print(i, j, a.tolist(), "%.0f s" % (time.time() - t0), flush=True)
