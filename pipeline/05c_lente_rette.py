"""Lens from the straight lines of the base photo alone: edges of the frame (not the top one, which is
warped) and the drawn border.

Usage: 05c_lente_rette.py PHOTOS WORK
Writes: WORK/rette_base.json
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibra import *
import importlib.util

sp = importlib.util.spec_from_file_location(
    "sq", os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_squadratura.py")
)
sq = importlib.util.module_from_spec(sp)
sp.loader.exec_module(sq)
from scipy.optimize import least_squares

b = json.load(open(os.path.join(sys.argv[2], "bordi.json")))
k = (0.014, 0.0)
c = calib(b, k)
H1 = np.array(c["H"])
M = sq.misura(cv2.imread(foto(sys.argv[1])[BASE]), H1, k, c["C"], 1.0)
Hi = np.linalg.inv(H1)
gr = {}
for n in ("right", "bottom", "left", "top"):
    gr["cornice " + n] = np.array(b[n])[::2]
for n in M:
    w = np.array(M[n]["asse"]["punti"])
    gr["squadratura " + n] = redist(
        app(
            Hi,
            (
                w
                if n in ("sinistra", "destra") and False
                else (w[:, ::1] if n in ("alto", "basso") else w[:, ::-1])
            ),
        ),
        k,
    )


def res(k, nomi):
    o = []
    for n in nomi:
        q = undist(gr[n], k)
        d = q - q.mean(0)
        V = np.linalg.svd(d, full_matrices=False)[2]
        o.append(d @ V[1] / np.sqrt(len(d)))
    return np.concatenate(o)


tut = [n for n in gr if n != "cornice " + progetto("frame.warped_side")]
for nome, ns in (
    ("tutte le rette", tut),
    ("solo cornice", [n for n in tut if "corn" in n]),
    ("solo squadratura", [n for n in tut if "squa" in n]),
    ("senza lato sinistro disegnato", [n for n in tut if n != "squadratura sinistra"]),
):
    for q in (1, 2):
        r = least_squares(
            lambda x: res(np.r_[x, 0][:2], ns), np.zeros(q), loss="soft_l1", f_scale=0.1, x_scale=0.01
        )
        k_ = np.r_[r.x, 0][:2]
        print(
            "%-32s k1 %+.5f k2 %+.5f   rms px per retta:" % (nome, *k_),
            {n: round(float(np.sqrt((res(k_, [n]) ** 2).sum())), 2) for n in gr},
        )
print("k = 0 ->", {n: round(float(np.sqrt((res((0, 0), [n]) ** 2).sum())), 2) for n in gr})
json.dump({n: v.tolist() for n, v in gr.items()}, open(os.path.join(sys.argv[2], "rette_base.json"), "w"))
