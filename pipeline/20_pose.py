"""Camera poses from the photo register.

Usage: 20_pose.py WORK
Writes: WORK/cameras.json
Conventions: paper at z = 0, x to the right, y down, z POSITIVE TOWARDS THE CAMERA.
Camera: ray of pixel u (after undist) = R^T K^-1 (u,1); mm = intersection with z = 0.
X_seen = X + h (X - C)/(D - h). To keep proper rotations the code works with w = -z (w goes into the
sheet): p_cam = R (X, Y, w) + t. In cameras.json the centre is given with z towards the camera.
With a fixed focal length the pose has 6 degrees of freedom and the homography 8: the difference
between the two is the check.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *
import json
from scipy.optimize import least_squares


def Kf(f):
    return np.array([[f, 0, C0[0]], [0, f, C0[1]], [0, 0, 1.0]])


def H_da_posa(rv, t, f):
    """homography from lens-free px to mm on the plane"""
    R = cv2.Rodrigues(np.asarray(rv, float))[0]
    M = np.linalg.inv(Kf(f) @ np.c_[R[:, 0], R[:, 1], t])
    return M / M[2, 2]


def posa(M, k, f):
    """pose with focal length f from the homography M (lens-free px -> mm): analytic, then refined on the mm
    of a grid of points
    """
    A = Kf(1.0) @ np.eye(3)
    B = np.linalg.inv(Kf(f)) @ np.linalg.inv(M)
    s = (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1])) / 2
    if B[2] @ np.array([*app(M, C0), 1]) < 0:
        s = -s
    B = B / s
    U, _, V = np.linalg.svd(np.c_[B[:, 0], B[:, 1], np.cross(B[:, 0], B[:, 1])])
    R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    gx, gy = np.meshgrid(np.linspace(0, W, 13), np.linspace(0, H, 10))
    u = undist(np.c_[gx.ravel(), gy.ravel()], k)
    X = app(M, u)
    sc = np.r_[np.ones(3) * 1e-3, np.ones(3)]
    x0 = np.r_[cv2.Rodrigues(R)[0].ravel(), B[:, 2]]
    r = least_squares(lambda x: (app(H_da_posa(x[:3], x[3:6], f), u) - X).ravel(), x0, x_scale=sc)
    return r.x[:3], r.x[3:6], np.sqrt((r.fun.reshape(-1, 2) ** 2).sum(1).mean())


def scheda(rv, t, f, k):
    R = cv2.Rodrigues(np.asarray(rv, float))[0]
    c = -R.T @ t
    asse = R[2]
    return dict(
        C=[float(c[0]), float(c[1]), float(-c[2])],
        R=R.tolist(),
        t=list(map(float, t)),
        rvec=list(map(float, rv)),
        focale_px=float(f),
        k=list(map(float, k)),
        distanza_mm=float(-c[2]),
        inclinazione_gradi=float(np.degrees(np.arccos(np.clip(asse[2], -1, 1)))),
        centro_inquadrato_mm=(c[:2] - asse[:2] * c[2] / asse[2]).round(2).tolist(),
    )


if __name__ == "__main__":
    wk = sys.argv[1]
    J = json.load(open(os.path.join(wk, "registration.json")))["foto"]
    J = registrate(J)
    F = {}
    ang = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    for n, v in J.items():
        M = np.array(v["H"])
        k = v["k"]
        rv, t, e = posa(M, k, F0)
        U = undist(ang, k)
        d = np.linalg.norm(app(H_da_posa(rv, t, F0), U) - app(M, U), axis=1)
        g = (
            least_squares(
                lambda q: posa(M, k, q[0] * 1000)[2],
                [progetto("camera.focal_start_kpx")],
                diff_step=1e-3,
                bounds=progetto("camera.focal_range_kpx"),
            ).x[0]
            * 1000
        )
        r2, t2, e2 = posa(M, k, g)
        d2 = np.linalg.norm(app(H_da_posa(r2, t2, g), U) - app(M, U), axis=1)
        F[n] = scheda(rv, t, F0, k)
        F[n].update(
            classe=v["classe"],
            px_mm=v["px_mm"],
            scarto_angoli_mm=float(d.max()),
            scarto_medio_mm=float(e),
            focale_libera_px=float(g),
            scarto_angoli_focale_libera_mm=float(d2.max()),
        )
        print(
            "%s %-11s D %6.1f  incl %5.1f  C %7.1f %7.1f | scarto angoli %.2f (rms %.2f) | f libera %.0f -> %.2f"
            % (
                n,
                v["classe"],
                F[n]["distanza_mm"],
                F[n]["inclinazione_gradi"],
                *F[n]["C"][:2],
                d.max(),
                e,
                g,
                d2.max(),
            ),
            flush=True,
        )
    json.dump(
        dict(nota=__doc__, stadio="tappa 1, da omografie", foto=F),
        open(os.path.join(wk, "cameras.json"), "w"),
        indent=1,
    )
