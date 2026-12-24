"""Calibration of the base photo from the edges of the frame, for a given lens k.
Module imported by the other registration scripts.
"""

import json, os
from comune import *


def _retta(p):
    c = p.mean(0)
    V = np.linalg.svd(p - c)[2]
    return np.r_[V[1], -V[1] @ c]


def angoli(bordi, k, modo="estremi"):
    """mode 'rette': least squares line over the whole side. Mode 'estremi': chord between the ends of the
    parabola that fits the side (the top moulding is really warped, the corners are not).
    """
    L = {}
    fr = {}
    for n in ("top", "right", "bottom", "left"):
        q = undist(np.array(bordi[n]), k)
        l = _retta(q)
        d = np.array([-l[1], l[0]])
        x = q @ d
        y = q @ l[:2] + l[2]
        xm, xs = (x.max() + x.min()) / 2, (x.max() - x.min()) / 2
        pf = np.polyfit((x - xm) / xs, y, 2)
        sg = np.sign(C0 @ l[:2] + l[2])
        fr[n] = float(pf[0] * sg)
        if modo == "estremi":
            e = [d * (xm + u * xs) + l[:2] * (np.polyval(pf, u) - l[2]) for u in (-1, 1)]
            L[n] = np.cross(np.r_[e[0], 1], np.r_[e[1], 1])
        else:
            L[n] = l
    X = lambda a, b: (lambda v: v[:2] / v[2])(np.cross(L[a], L[b]))
    return np.array([X("top", "left"), X("top", "right"), X("bottom", "right"), X("bottom", "left")]), fr


def calib(bordi, k, f=F0, modo="estremi"):
    a, fr = angoli(bordi, k, modo)
    R = np.array([[0, 0], [CORNICE[0], 0], list(CORNICE), [0, CORNICE[1]]], float)
    Hc = cv2.getPerspectiveTransform(np.float32(a), np.float32(R))
    Hc = cv2.findHomography(a, R, 0)[0]
    K = np.array([[f, 0, C0[0]], [0, f, C0[1]], [0, 0, 1.0]])
    ok, rv, tv = cv2.solvePnP(np.c_[R, np.zeros(4)], a, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    Rm = cv2.Rodrigues(rv)[0]
    cam = (-Rm.T @ tv).ravel()
    rp = cv2.projectPoints(np.c_[R, np.zeros(4)], rv, tv, K, None)[0][:, 0]
    return dict(
        k=list(map(float, k)),
        f=float(f),
        modo=modo,
        angoli_px=a.tolist(),
        H=Hc.tolist(),
        K=K.tolist(),
        C=cam[:2].tolist(),
        D=float(abs(cam[2])),
        frecce_px=fr,
        riproiezione_px=float(np.abs(rp - a).max()),
        inclinazione_gradi=float(np.degrees(np.arccos(abs(Rm[2, 2])))),
    )


def H_carta(c, s):
    C = np.array(c["C"])
    S = np.array([[s, 0, C[0] * (1 - s)], [0, s, C[1] * (1 - s)], [0, 0, 1]])
    return S @ np.array(c["H"])
