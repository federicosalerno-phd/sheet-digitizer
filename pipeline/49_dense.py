"""Second reading of the lines with the 20 px/mm sepia channel.

Usage: 49_dense.py prova X0 Y0 X1 Y1 | tutto    (mm of the drawing)
Same search as the first pass (cerca in 42_hv.py) with the new sepia channel, brought to 10 px/mm, in place
of the old one; the dark channel stays the same.
Writes: work/m1n.npy (new channel where it exists, otherwise the old one), work/hv20.json,
work/inclinate20.json, work/hv_deboli20.json (with prova: work/prova20_*.json)
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *
from importlib import import_module

H42 = import_module("42_hv")
O = np.array(ORIGINE)


def m1n():
    """sepia at 10 px/mm: 2 x 2 mean of the px at 20; outside the rendered tiles the old map stays"""
    S = np.load("work/sep20.npy", mmap_mode="r")
    V = np.array(np.load("work/m1.npy", mmap_mode="r"))
    for i, j, _ in json.load(open("work/sep20_fatte.json")):
        a, b = i * 1600, j * 1400
        z = np.array(S[b : b + 1400, a : a + 1600]).astype(np.float32)
        h, w = z.shape
        z = cv2.resize(z, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        b2, a2 = b // 2, a // 2
        k = V[b2 : b2 + h // 2, a2 : a2 + w // 2]
        k[:] = np.round(z)[: k.shape[0], : k.shape[1]].astype(np.int16)
    np.save("work/m1n.npy", V)
    return V


if __name__ == "__main__":
    t0 = time.time()
    prova = sys.argv[1] == "prova"
    M1 = m1n()
    M2 = np.load("work/m2.npy", mmap_mode="r")
    col = cv2.imread("work/disegno_colore.png")
    hv, inc, deb = [], [], []
    for n, z in (dict(prova=[float(v) for v in sys.argv[2:6]]) if prova else ZONE).items():
        # pastel: with the new channel it is no longer needed as a veto
        a = [int((v - O[i % 2]) * 10) for i, v in enumerate(z)]
        q = np.s_[a[1] : a[3], a[0] : a[2]]
        m1, m2 = np.array(M1[q]), np.array(M2[q])
        pas = np.zeros(m1.shape, bool)
        gra = grana(col[q])
        for v in "ov":
            h, i, de = H42.cerca(m1, m2, v, pas, gra)
            for s in h + i + de:
                s["p"] = s["p"] + np.array(a[:2])
                s["q"] = s["q"] + np.array(a[:2])
                s["zona"] = n if not prova else "edificio"
            hv += h
            inc += i
            deb += de
        print(n, "%.0f s" % (time.time() - t0), flush=True)
    p = "work/prova20_" if prova else "work/"
    f = "" if prova else "20"
    for n, L in (("hv", hv), ("inclinate", inc), ("hv_deboli", deb)):
        H42.scrivi(p + n + f + ".json", L)
