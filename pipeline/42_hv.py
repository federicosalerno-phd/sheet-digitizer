"""Horizontal and vertical segments in the axes of the drawing.

Usage: 42_hv.py [prova X0 Y0 X1 Y1]    (mm of the drawing)
Reads: work/m1.npy, work/m2.npy (from 41). Writes: work/hv.json (raster px), work/inclinate.json (lines
that look horizontal or vertical but are not)
A line counts as inclined if the difference in height between its ends exceeds 0.25 mm, three times its
uncertainty AND a minimum angle: 0.45 degrees above 60 mm, 1 degree above 15, 2.8 below. Under those
angles the lines of the building already deviate because of the deformed paper (up to 0.25 degrees for
the long ones, see assi.json) and of the hand; the real inclined lines of the sheet are above 1.5 degrees.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricalco import *

ANG = lambda l: np.tan(np.radians(0.45 if l > 600 else 1.0 if l > 150 else 2.8))
MINA, MINF = 2.2, 7.5  # minimum contrast, and contrast x sqrt(length / 1.5 mm)


def cerca(M1, M2, verso, pas, gra):
    A = (M1, M2) if verso == "o" else (M1.T.copy(), M2.T.copy())
    T = []
    pas, gra = (pas, gra) if verso == "o" else (pas.T, gra.T)
    C = candidati_o(*A, lunghe=((12, 2.6), (40, 1.9)))
    DEB = []
    for k in C:
        if k[2] - k[0] < 8:
            continue
        for s in affina(A, k[:2], k[2:4]):
            if s["A"] < 1.3 or s["larg"] > min(11, max(3, 0.2 * s["lung"])):
                continue
            d = s["q"] - s["p"]
            if abs(d[1]) > 0.35 * abs(d[0]):
                continue
            if (
                s["A"] < MINA
                or s["A"] * np.sqrt(s["lung"] / 15) < MINF
                or (s["lung"] < 25 and s["A"] < (5 if s["lung"] < 15 else 3))
            ):
                # weak ones: 44 accepts them only between two lines already found
                if 10 <= s["lung"] <= 120 and s["rms"] < 1.5:
                    DEB.append(s)
                continue
            c = np.linspace(s["p"], s["q"], 9).round().astype(int)
            c = np.clip(c, 0, [pas.shape[1] - 1, pas.shape[0] - 1])
            if pas[c[:, 1], c[:, 0]].mean() > 0.5 and (s["A"] < 2 * MINA or s["rms"] > 0.8 or s["lung"] < 60):
                continue
            # over the grain of the graphite a line needs more contrast to be kept
            if (
                s["canale"] == 1
                and gra[c[:, 1], c[:, 0]].mean() > 0.5
                and s["A"] * np.sqrt(s["lung"] / 15) < 1.7 * MINF
            ):
                continue
            T.append(s)
    n0 = len(T)
    T, _ = senza_doppi(T, A[0].shape)
    n1 = len(T)
    T = unisci(A, T)
    T, _ = senza_doppi(T, A[0].shape)
    print("   tratti", n0, "senza doppi", n1, "uniti", len(T))
    hv, inc = [], []
    for s in T:
        d = s["q"] - s["p"]
        b = d[1] / d[0]
        e = max(s["sb"], 0.12 / s["lung"] * np.sqrt(12 / max(s["lung"] / 20, 1)))
        s["pend"] = float(b)
        st = abs(d[1]) > 2.5 and abs(b) > 3 * e and abs(b) > ANG(s["lung"])
        if s["lung"] < 25 and s["A"] < (5 if s["lung"] < 15 else 3):
            continue
        if not st and s["rms"] > max(1.6, 0.012 * s["lung"]):
            continue
        if verso == "v":
            s["p"], s["q"] = s["p"][::-1], s["q"][::-1]
        s["verso"] = verso
        (inc if st else hv).append(s)
    print(verso, len(C), "candidati,", len(hv), "tenuti,", len(inc), "inclinati", flush=True)
    DEB, _ = senza_doppi(DEB, A[0].shape, base=_)
    for s in DEB:
        if verso == "v":
            s["p"], s["q"] = s["p"][::-1], s["q"][::-1]
        s["verso"] = verso
    print("   deboli", len(DEB), flush=True)
    return hv, inc, DEB


def scrivi(f, L):
    json.dump(
        [
            {
                k: (
                    np.round(v, 3).tolist()
                    if isinstance(v, np.ndarray)
                    else round(v, 4) if isinstance(v, float) else v
                )
                for k, v in s.items()
            }
            for s in L
        ],
        open(f, "w"),
    )


if __name__ == "__main__":
    t0 = time.time()
    prova = len(sys.argv) > 2
    M1, M2 = np.load("work/m1.npy", mmap_mode="r"), np.load("work/m2.npy", mmap_mode="r")
    col = cv2.imread("work/disegno_colore.png")
    o = json.load(open("vector/assi.json"))["raster"]["origine_mm"]
    hv, inc, deb = [], [], []
    zone = dict(prova=[float(v) for v in sys.argv[2:6]]) if prova else ZONE
    for n, z in zone.items():
        a = [int((v - o[i % 2]) * 10) for i, v in enumerate(z)]
        m1, m2 = np.array(M1[a[1] : a[3], a[0] : a[2]]), np.array(M2[a[1] : a[3], a[0] : a[2]])
        pas = pastello(col[a[1] : a[3], a[0] : a[2]])
        gra = grana(col[a[1] : a[3], a[0] : a[2]])
        for v in "ov":
            h, i, de = cerca(m1, m2, v, pas, gra)
            for s in h + i + de:
                s["p"] = s["p"] + np.array([a[0], a[1]])
                s["q"] = s["q"] + np.array([a[0], a[1]])
                s["zona"] = n
            hv += h
            inc += i
            deb += de
        print(n, "%.0f s" % (time.time() - t0), flush=True)
    p = "work/prova_" if prova else "work/"
    scrivi(p + "hv.json", hv)
    scrivi(p + "inclinate.json", inc)
    scrivi(p + "hv_deboli.json", deb)
