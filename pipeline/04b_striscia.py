"""Strip of text at the bottom (bottom_text.photos): the wood fills half of the photo and there are few features on the paper.

Attached by correlation of the text band: the photo, straightened with the pose of bottom_text.pose_from (same grip, shifted),
is searched along the band in the medium-distance photos already attached; then affine ECC.
Usage: 04b_striscia.py PHOTOS WORK [VIEWS_FOLDER | rifinisci]     (completes iniziali.json)
'rifinisci', after 04c_catena.py: each photo starts from its own pose and is attached again to the text of the wide photos if it is found within 12 mm.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json

wk = sys.argv[2]
fl = foto(sys.argv[1])
I = json.load(open(os.path.join(wk, "iniziali.json")))
k = I["k"]
pp = 7
Y0, Y1 = progetto("bottom_text.band_mm")


def fascia(n, H, x0, x1, y0=Y0, y1=Y1):
    s = float(scala_px_mm(H, C0)[0])
    red = max(1, int(s / pp * 1.2))
    im = cv2.imread(fl[n])
    im = cv2.resize(im, (W // red, H_ // red), interpolation=cv2.INTER_AREA) if red > 1 else im
    gx, gy = np.meshgrid(np.arange(x0, x1, 1 / pp), np.arange(y0, y1, 1 / pp))
    p = (redist(app(np.linalg.inv(H), np.stack([gx, gy], -1)), k) - (red - 1) / 2) / red
    g = cv2.remap(
        im,
        p[..., 0].astype(np.float32),
        p[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderValue=(0, 0, 0),
    ).astype(np.float32)
    ok = g.max(2) > 0
    g = g[..., 1]
    m = cv2.GaussianBlur(g * ok, (0, 0), 12) / np.maximum(
        cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 12), 0.05
    )
    d = (g - m) * ok
    sd = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 25)) + 3
    return cv2.GaussianBlur(np.clip(d / sd, -3, 2), (0, 0), 0.8).astype(np.float32), ok


H_ = H


def spiana(d, ok, atteso, largo=6):
    """row of the thick line (minimum of the mean over 3.2 mm) column by column, robust line plus parabola"""
    g = cv2.blur(np.where(ok, d, 0), (1, int(3 * pp)))
    a = int(4 * pp)
    lo, hi = max(0, int((atteso - largo) * pp)), int((atteso + largo) * pp)
    y = lo + cv2.GaussianBlur(g, (0, 0), 6)[lo:hi].argmin(0)
    x = np.arange(len(y))
    v = ok.mean(0) > 0.5
    u = v.copy()
    for _ in range(8):
        pf = np.polyfit(x[u], y[u], 2)
        e = np.abs(y - np.polyval(pf, x))
        u = v & (e < max(2, 2 * np.median(e[u])))
    return np.polyval(pf, x)


def testo(
    d, yl, a=progetto("bottom_text.text_below_line_mm")[0], b=progetto("bottom_text.text_below_line_mm")[1]
):
    """text band (from a to b mm below the axis of the thick line), flattened"""
    X, Y = np.meshgrid(np.arange(d.shape[1]), np.arange(int((b - a) * pp)))
    return cv2.remap(d, X.astype(np.float32), (Y + yl[None] + a * pp).astype(np.float32), cv2.INTER_LINEAR)


rif = {}
for n, x0, x1 in ((BASE, *progetto("bottom_text.x_range_mm")), *progetto("bottom_text.references")):
    d, ok = fascia(n, np.array(I["foto"][n]["H"]), x0, x1)
    yl = spiana(d, ok, progetto("bottom_text.line_y_mm") - Y0)
    rif[n] = (testo(d, yl), yl, x0)
PF, u8 = progetto("bottom_text.pose_from"), W / 8192
if PF in I["foto"]:
    H610 = np.array(I["foto"][PF]["H"])
else:  # no photo of the strip attached: similarity from a point read by eye
    q = progetto("bottom_text.start_pose")
    c, s_ = (
        np.cos(np.radians(q["degrees"])) / q["px_per_mm"],
        np.sin(np.radians(q["degrees"])) / q["px_per_mm"],
    )
    A_ = np.array([[c, s_], [-s_, c]])
    H610 = np.eye(3)
    H610[:2, :2] = A_
    H610[:2, 2] = np.array(q["point_mm"]) - A_ @ np.array(q["point_px"])
a610 = app(H610, undist(np.array([[250.0, 1000], [7900, 1000]]) * u8, k))
x0, x1 = a610[0, 0] + 1, a610[1, 0] - 1
RIF_ = sys.argv[-1] == "rifinisci"
viste = []
YY0, YY1 = progetto("bottom_text.wide_band_mm")
for n in progetto("bottom_text.photos"):
    if RIF_:
        H610 = np.array(I["foto"][n]["H"])
        a610 = app(H610, undist(np.array([[250.0, 1000], [7900, 1000]]) * u8, k))
        x0, x1 = max(a610[0, 0] + 1, progetto("bottom_text.x_range_mm")[0]), a610[1, 0] - 1
    d, ok = fascia(n, H610, x0, x1, YY0, YY1)
    yl = spiana(d, ok, progetto("bottom_text.line_y_mm") - YY0)
    t = testo(d, yl)
    best = (-1,)
    for r, (rt, ry, rx) in rif.items():
        for s in np.arange(0.84, 1.17, 0.01):
            # the text is scaled, the band stays 10 mm wide
            q = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            q = testo(d, yl, 6.5 / s, 6.5 / s + 9 / s) if False else q
            c = int(progetto("bottom_text.text_below_line_mm")[0] * pp * (s - 1))
            hq = int(8 * pp)
            z = np.zeros((hq, q.shape[1]), np.float32)
            o = max(0, c)
            m = min(hq, q.shape[0] + c) - o
            z[o : o + m] = q[o - c : o - c + m]
            z = z[int(1.0 * pp) : hq - 4]
            R = cv2.matchTemplate(rt, z, cv2.TM_CCOEFF_NORMED)
            _, v, _, (mx, my) = cv2.minMaxLoc(R)
            if v > best[0]:
                R[:, max(0, mx - 25) : mx + 25] = -1
                best = (v, s, mx, my - int(1.0 * pp), R.max(), r)
    v, s, mx, my, v2, r = best
    ry, rx = rif[r][1:]
    # matches along the line and along the text -> affine mm(610) -> mm
    xs = np.linspace(20, d.shape[1] - 20, 12)
    src = []
    dst = []
    for dy in (0, progetto("bottom_text.text_row_mm")):
        for x in xs:
            X = mx + x * s
            if not 0 <= X < len(ry):
                continue
            src.append((x0 + x / pp, YY0 + np.interp(x, np.arange(len(yl)), yl) / pp + dy / s))
            dst.append(
                (rx + X / pp, Y0 + np.interp(X, np.arange(len(ry)), ry) / pp + dy + (my / pp if dy else 0))
            )
    A = np.vstack([cv2.estimateAffine2D(np.array(src), np.array(dst), ransacReprojThreshold=3)[0], [0, 0, 1]])
    H2 = A @ H610
    H2 /= H2[2, 2]
    xa, xb = app(H2, undist(np.array([[250.0, 1500], [7900, 1500]]) * u8, k))[:, 0]
    print(
        n,
        "NCC %.3f (secondo %.3f) rif %s scala %.2f  x mm %.0f...%.0f" % (v, v2, r, s, xa, xb),
        "affine",
        A[:2, :2].round(3).tolist(),
        flush=True,
    )
    i0, i1 = max(progetto("bottom_text.x_range_mm")[0], xa), min(progetto("bottom_text.x_range_mm")[1], xb)
    f = lambda z: np.clip(z * 40 + 150, 0, 255).astype(np.uint8)
    q1, q2 = f(fascia(r, np.array(I["foto"][r]["H"]), i0, i1)[0]), f(fascia(n, H2, i0, i1)[0])
    w = min(q1.shape[1], 1050)
    viste.append(
        cv2.copyMakeBorder(
            np.vstack([q1[:, :w], q2[:, :w]]), 0, 6, 0, 1050 - w, cv2.BORDER_CONSTANT, value=255
        )
    )
    if RIF_:
        q = np.array([[x0, YY0 + 13], [x1, YY0 + 13]])
        sp = np.linalg.norm(app(A, q) - q, axis=1).max()
        ok = v > 0.3 and v > v2 * 1.25 and sp < 12
        print("   spostata di %.1f mm: %s" % (sp, "riagganciata" if ok else "resta com'era"))
        if ok:
            I["foto"][n] = dict(H=H2.tolist(), a=r, n=0)
        elif v < 0.3:
            # faded text: only the height is corrected, with the thick line found again in the wide photo; x
            # stays as given by the chain
            d, ok = fascia(n, H610, x0, x1, YY0 - 6, YY1 + 6)
            yl = spiana(d, ok, progetto("bottom_text.line_y_mm") - YY0 + 6, 11)
            ry, rx = rif[BASE][1:]
            xs = np.array([0.15, 0.85]) * d.shape[1]
            a_ = YY0 - 6 + np.interp(xs, np.arange(len(yl)), yl) / pp
            X = x0 + xs / pp
            b_ = Y0 + np.interp((X - rx) * pp, np.arange(len(ry)), ry) / pp
            m_ = np.polyfit(X, b_ - a_, 1)
            print("   solo quota, dalla linea: %.1f e %.1f mm" % tuple(b_ - a_))
            if np.abs(b_ - a_).max() < 12:
                M = np.array([[1, 0, 0], [m_[0], 1, m_[1]], [0, 0, 1]]) @ H610
                I["foto"][n] = dict(H=(M / M[2, 2]).tolist(), a=I["foto"][n]["a"], n=0)
        continue
    if v > 0.4 and v > v2 * 1.25:
        I["foto"][n] = dict(H=H2.tolist(), a=r, n=0)
if len(sys.argv) > 3 and not RIF_:
    cv2.imwrite(os.path.join(sys.argv[3], "fasce.png"), np.vstack(viste))
print("mancano", [n for n in fl if n not in I["foto"]])
json.dump(I, open(os.path.join(wk, "iniziali.json"), "w"))
