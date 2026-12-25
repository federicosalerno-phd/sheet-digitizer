"""Regular series of the sheet, read in the sepia channel at 20 px/mm.

Usage: 50_serie.py
Writes: work/serie_linee.json (strokes in px at 10 px/mm, marked "fisso"), vector/model/serie.json
For each series the profiles of all the rows that repeat it are added up (the ruler drew them together),
the shared positions are found and the comb origin + k step is fitted; whoever lies within 0.15 mm takes the
exact position of the comb, the others stay single at the position read. An element is drawn in a row if the
channel shows it there, or if at least 60% of the other rows show it: in that case it is marked "dedotto".
"""

import sys, os

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "pipeline",
    ),
)
from ricalco import *
from scipy.signal import find_peaks

O = np.array(ORIGINE)
TOL = 0.15
S = np.load("work/sep20.npy", mmap_mode="r")
M1 = np.load("work/m1n.npy", mmap_mode="r")
LIN, SER = [], []
px = lambda x, y: [round((x + SCARTO[0]) * 10 - 0.5, 3), round((y + SCARTO[1]) * 10 - 0.5, 3)]


def cut(x0, y0, x1, y1):
    a = [int(round((v - O[i % 2]) * 20)) for i, v in enumerate((x0, y0, x1, y1))]
    return np.minimum(S[a[1] : a[3], a[0] : a[2]] / 100.0, 12).astype(np.float32)


def cs(p, s=1.6, d=6):
    """centre minus the darker of the two sides (0.3 mm)"""
    g = cv2.GaussianBlur(np.asarray(p, np.float32)[None], (0, 0), s)[0]
    return g - np.maximum(np.roll(g, d), np.roll(g, -d))


def picchi(p, x0, h, dist=8, s=1.6, d=6):
    r = cs(p, s, d)
    r[:d] = r[-d:] = 0
    k, _ = find_peaks(r, height=h, distance=dist)
    o = []
    for i in k:
        w = np.maximum(r[max(0, i - 3) : i + 4], 0)
        o.append(
            (
                x0 + ((w * np.arange(max(0, i - 3), max(0, i - 3) + len(w))).sum() / w.sum() + 0.5) / 20,
                float(r[i]),
            )
        )
    return o


def pettine(c, k=None, passo0=None):
    """robust origin and step of nearly regular positions; returns a, p, indices, deviations"""
    c = np.asarray(c, float)
    p = passo0 or float(np.median(np.diff(c)))
    k = np.round((c - c[0]) / p).astype(int) if k is None else k
    for _ in range(20):
        w = (
            np.ones(len(c))
            if _ == 0
            else np.clip(1 - (r / (4.7 * max(1.48 * np.median(np.abs(r)), 0.05))) ** 2, 0.02, None) ** 2
        )
        A = np.stack([np.ones(len(c)), k], 1)
        q = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * c))
        r = c - A @ q
        k2 = np.round((c - q[0]) / q[1]).astype(int)
        if (k2 != k).any():
            k = k2
            r = c - (q[0] + q[1] * k)
    return float(q[0]), float(q[1]), k, r


def comb(c, p0, forza=None):
    """series with an exact step: index of each element, least squares line position = a + p k over all the
    elements, then each one sits in its place. Two readings in the same place: the nearer one is kept; an
    empty place between two full ones: reconstructed element. Returns a, p, [(k, exact position, deviation
    or None if reconstructed)]
    """
    c = np.sort(np.asarray(c, float))
    k = np.asarray(indici(c, p0) if forza is None else forza)
    ok = np.ones(len(c), bool)
    for _ in range(6):
        p, a = np.polyfit(k[ok], c[ok], 1)
        r = c - a - p * k
        t = np.sort(np.abs(r))
        ok = np.abs(r) <= max(0.45, 2.5 * t[int(0.6 * (len(t) - 1))]) if len(c) > 4 else ok
    e = {}
    for i, d in zip(k, r):
        if i not in e or abs(d) < abs(e[i]):
            e[int(i)] = float(d)
    j0 = min(e)
    return float(a + p * j0), float(p), [(j - j0, float(a + p * j), e.get(j)) for j in range(j0, max(e) + 1)]


def indici(c, p):
    """place of each reading in the series, following the phase: a reading out of place does not shift the
    others
    """
    f = np.median([(x - c[0] + p / 2) % p for x in c[:5]]) - p / 2 + c[0]
    k = 0
    o = []
    for x in c:
        n = int(round((x - f) / p))
        d = x - f - n * p
        f += n * p + (0.35 * d if abs(d) < 0.25 * p else 0)
        k += n
        o.append(k)
    return o


# allowed deviation from a series: beyond it either the series is split, or the element leaves it, or the
# reading is wrong
FUORI = 0.3


def combs(c, p0, muri=(), n=4, chiaro=None):
    """series with an equal step, with repair. The row is split into runs of at least n elements and isolated
    elements, at minimum cost: squared deviation in units of 0.3 mm, cut at 2 per element, plus 2.5 for an
    isolated one, plus 5 for every run (2.5 if it starts across a wall, a post or a pillar). The line is
    then fitted again on the elements within 0.3 mm only: whoever stays beyond and has a clear stroke
    (chiaro(x)) leaves the series and keeps the position read; if the stroke is not clear it takes the
    place given by the series (reconstructed). Returns ([(origin, step, [(k, x, deviation or None)])], [x
    read outside the series])
    """
    c = np.sort(np.asarray(c, float))
    N = len(c)
    G = {}
    chiaro = chiaro or (lambda x: True)
    a_muro = lambda i: i == 0 or any(c[i - 1] < m < c[i] for m in muri)

    def retta(i, j):
        if (i, j) in G:
            return G[i, j]
        o = None
        for q in p0 * np.arange(0.94, 1.26, 0.02):
            k = np.asarray(indici(c[i:j], q))
            k = k - k[0]
            x = c[i:j]
            if len(set(k.tolist())) < len(k) or k[-1] > 1.35 * len(k) + 1:
                continue
            w = np.ones(len(x))
            for _ in range(8):
                p, a = np.polyfit(k, x, 1, w=np.sqrt(w))
                r = x - a - p * k
                w = np.where(np.abs(r) <= FUORI, 1.0, np.maximum(0.02, 1 - (np.abs(r) - FUORI) / 0.3))
            if not 0.93 * p0 < p < 1.27 * p0:
                continue
            z = float(np.minimum((r / FUORI) ** 2, 2).sum()) + 1.5 * (k[-1] + 1 - len(k))
            if o is None or z < o[0]:
                o = (z, a, p, k)
        G[i, j] = o
        return o

    B = [(0.0, None, 0)] + [None] * N
    for j in range(1, N + 1):
        o = [(B[j - 1][0] + 2.5, j - 1, 0)]
        for i in range(0, j - n + 1):
            g = retta(i, j)
            if g:
                o.append((B[i][0] + g[0] + (2.5 if a_muro(i) else 5), i, 1))
        B[j] = min(o)
    T, S1, j = [], [], N
    while j:
        _, i, t = B[j]
        (T.insert(0, (i, j)) if t else S1.insert(0, float(c[i])))
        j = i
    F = []
    for i, j in T:
        _, a, p, k = retta(i, j)
        x = c[i:j]
        r = x - a - p * k
        ok = np.abs(r) <= FUORI
        for _ in range(5):
            if ok.sum() < 3:
                break
            p, a = np.polyfit(k[ok], x[ok], 1)
            r = x - a - p * k
            ok = np.abs(r) <= FUORI
        e = {int(u): None for u in range(k[0], k[-1] + 1)}
        via = []
        for u, v, d in zip(k, x, r):
            if abs(d) <= FUORI:
                e[int(u)] = float(d)
            elif chiaro(v):
                via.append(int(u))
                S1.append(float(v))
        E = [
            (u, float(a + p * u), d)
            for u, d in e.items()
            if u not in via and (d is not None or not any(abs(a + p * u - v) < 0.65 * p for v in S1))
        ]
        F.append((float(a + p * E[0][0]), float(p), [(u - E[0][0], x_, d) for u, x_, d in E]))
    return F, sorted(S1)


def scheda(nome, F, fuori=0, **kw):
    """entry of serie.json with the measures of the step"""
    d = np.array([z[2] for f in F for z in f[2] if z[2] is not None])
    q = dict(
        nome=nome,
        numero=sum(len(f[2]) for f in F) + fuori,
        fuori_serie=fuori,
        ricostruiti=sum(z[2] is None for f in F for z in f[2]),
        pettini=[
            dict(origine=round(f[0], 3), passo=round(f[1], 3), numero=len(f[2]), ultimo=round(f[2][-1][1], 3))
            for f in F
        ],
        scarto_rms=round(float(np.sqrt((d**2).mean())), 3),
        scarto_max=round(float(np.abs(d).max()), 3),
        **kw,
    )
    SER.append(q)
    print(
        "SERIE %s: %d elementi (%d fuori serie, %d ricostruiti), passo %s, rms %.2f max %.2f"
        % (
            nome,
            q["numero"],
            fuori,
            q["ricostruiti"],
            ", ".join("%.3f x%d" % (g["passo"], g["numero"]) for g in q["pettini"]),
            q["scarto_rms"],
            q["scarto_max"],
        )
    )


def verso_linea(v, c, a, b, **kw):
    LIN.append(
        dict(
            p=px(a, c) if v == "o" else px(c, a),
            q=px(b, c) if v == "o" else px(c, b),
            verso=v,
            canale=0,
            fisso=1,
            zona="edificio",
            A=5.0,
            larg=3.2,
            lung=(b - a) * 10,
            **kw,
        )
    )


def tratti_o(c, x0, x1, buco=3.0, corto=1.0):
    """where a horizontal at a known height is drawn: sepia contrast and a Viterbi path, small gaps closed"""
    p, q = px(x0, c), px(x1, c)
    t, e, Z = striscia(M1, p, q, semi=9)
    u, r, A = guadagno(Z, e, 3.2, None)
    m = viterbi(u, 1.6)
    d = np.diff(np.r_[0, m.astype(int), 0])
    I = [[x0 + a / 10, x0 + (b - 1) / 10] for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
    o = []
    for i in I:
        if o and i[0] - o[-1][1] < buco:
            o[-1][1] = i[1]
        else:
            o.append(i)
    return [i for i in o if i[1] - i[0] > corto]


def blocchi(v, a0, a1, c0, c1, passo=1.5):
    """contrast across the line in blocks along it: R[block, position], several scales (fine stroke and stroke
    drawn twice)
    """
    Z = cut(a0, c0, a1, c1).T if v == "o" else cut(c0, a0, c1, a1)
    n = max(1, int(round((a1 - a0) / passo)))
    R = []
    for i in np.array_split(np.arange(Z.shape[0]), n):
        q = np.mean(Z[i], 0)
        r = np.maximum(cs(q, 1.6, 6), cs(q, 3.0, 11))
        r[:6] = r[-6:] = 0
        R.append(r)
    return np.array(R), np.linspace(a0, a1, n + 1)


def corri(on, g, buco, lungo, dens=0.45):
    """blocks that are on -> strokes, closing gaps up to `buco` mm; every stroke must have at least `dens`
    blocks on
    """
    k = np.where(on)[0]
    o = []
    for i in k:
        if o and g[i] - g[o[-1][1] + 1] <= buco:
            o[-1][1] = i
        else:
            o.append([i, i])
    return [(g[i], g[j + 1]) for i, j in o if g[j + 1] - g[i] >= lungo and on[i : j + 1].mean() >= dens]


def fascia(
    v, a0, a1, c0, c1, thr=0.9, quota=0.3, buco=12.0, lungo=10.0, dens=0.45, nome="cornici", passo=1.5
):
    """all the parallel ruled lines of a band: positions from the summed profiles, ends from the blocks. The
    position may wander by 0.2 mm because of the paper
    """
    R, g = blocchi(v, a0, a1, c0 - 0.6, c1 + 0.6, passo)
    P = np.clip(cv2.GaussianBlur(R, (0, 0), 1.5), 0, 2.5).mean(0)
    o = []
    for c, h in picchi0(P, c0 - 0.6, thr * quota, 7):
        if not c0 <= c <= c1:
            continue
        i = int((c - c0 + 0.6) * 20)
        w = R[:, max(0, i - 4) : i + 5]
        on = w.max(1) > thr
        pos = c0 - 0.6 + (max(0, i - 4) + w.argmax(1) + 0.5) / 20
        for a, b in corri(on, g, buco, lungo, dens):
            m = on & (g[:-1] >= a - 0.01) & (g[1:] <= b + 0.01)
            y = float(np.average(pos[m], weights=np.minimum(w.max(1)[m], 4)))
            o.append((y, a, b, float(on[(g[:-1] >= a - 0.01) & (g[1:] <= b + 0.01)].mean())))
    return o


def coppie(P, lo=0.6, hi=1.35):
    """pairs the neighbouring peaks: (centre, width, strength); single peaks go apart"""
    P = [
        z
        for j, z in enumerate(P)
        if not (
            0 < j < len(P) - 1
            and P[j + 1][0] - P[j - 1][0] < hi
            and z[1] < 0.55 * min(P[j - 1][1], P[j + 1][1])
        )
    ]
    o, soli, i = [], [], 0
    while i < len(P):
        if (
            i + 1 < len(P)
            and lo <= P[i + 1][0] - P[i][0] <= hi
            and not (i + 2 < len(P) and lo <= P[i + 2][0] - P[i + 1][0] <= hi and P[i + 2][1] > 1.8 * P[i][1])
        ):
            o.append(((P[i][0] + P[i + 1][0]) / 2, P[i + 1][0] - P[i][0], min(P[i][1], P[i + 1][1])))
            i += 2
        else:
            soli.append(P[i])
            i += 1
    return o, soli


# last row, always cut by the rafter: the lower position is not visible
L_ULT = lambda nome, n, k: nome == "orditura della falda bassa" and n == "sotto" and k == 5


# centre lines of the posts and pillars: here a series may change its step
MURI = [389.0, 451.0, 499.0, 562.0, 613.0, 626.0, 680.0]


def reticolo(nome, BAY, lati, T0, T1, B0, PUN, passo0, inc=None):
    """purlins and battens: rows of battens (pairs of verticals) between purlins. BAY: bays to read; lati(b,
    y): true ends; inc(b): bay cut by the rafter PUN(x)
    """

    def quota(y):
        v = []
        for b in BAY:
            a, c = lati(b, y)
            a, c = max(a, BAY[b][0]) + 0.5, min(c, BAY[b][1]) - 0.5
            if c - a < 5:
                continue
            q = [
                z
                for z in picchi(cut(a, y - 1.6, c, y + 1.6).mean(1), y - 1.6, 0.5, 6)
                if abs(z[0] - y) < 0.45
            ]
            if q:
                z = max(q, key=lambda z: z[1])
                v.append((z[0], z[1] * (c - a)))
        if not v:
            return None
        v = np.array(v)
        m = np.average(v[:, 0], weights=v[:, 1])
        return float(m), float(np.abs(v[:, 0] - m).max()), len(v)

    Q, NF = {}, len(T0)
    V = [
        (n, k, y, quota(y))
        for n, L in (("sopra", T0), ("sotto_arcareccio", T1), ("sotto", B0))
        for k, y in enumerate(L)
        if y is not None
    ]
    V = [(n, k, q[0] if q else y) for n, k, y, q in V if not (inc and L_ULT(nome, n, k))]
    no = ["sopra", "sotto_arcareccio", "sotto"]
    LETTO = {}
    A = np.array([[*(float(n == m) for m in no), k] for n, k, _ in V])
    q = np.linalg.lstsq(A, np.array([v[2] for v in V]), rcond=None)[0]
    Y = np.array([v[2] for v in V])
    D = Y - A @ q
    ok = np.abs(D) <= FUORI
    for _ in range(4):
        q = np.linalg.lstsq(A[ok], Y[ok], rcond=None)[0]
        D = Y - A @ q
        ok = np.abs(D) <= FUORI
    # three lines per row, one step for all
    for i, n in enumerate(no):
        g = [
            (k, float(q[i] + q[3] * k), float(d)) for (m, k, _), d in zip(V, D) if m == n and abs(d) <= FUORI
        ]
        so = [(k, y) for (m, k, y), d in zip(V, D) if m == n and abs(d) > FUORI]
        for k, y, d in g:
            Q[n, k] = round(y, 2)
            LETTO[n, k] = d
        for k, y in so:
            Q[n, k] = round(y, 2)
            LETTO[n, k] = 0.0
        scheda(
            nome
            + ", "
            + dict(
                sopra="filo alto dei travicelli",
                sotto_arcareccio="filo basso degli arcarecci",
                sotto="filo alto degli arcarecci",
            )[n],
            [(g[0][1], float(q[3]), g)],
            len(so),
            verso="orizzontale",
            estremi="da un capo all'altro di ogni campata",
            posizioni=[round(z[1], 2) for z in g],
            posizioni_fuori_serie=[round(y, 2) for _, y in so],
        )
    if nome == "orditura della falda bassa":
        Q["sotto", 5] = 392.0
    tutte, per, medie = [], {}, {}
    for b, (x0, x1) in BAY.items():
        R = []
        for k in range(NF):  # in the bay cut by the rafter only the part below is read
            y0, y1 = Q["sopra", k] + 0.7, Q["sotto", k] - 0.7
            q = cs(cut(x0 - 1, y0, x1 + 1, y1).mean(0))
            X = x0 - 1 + (np.arange(len(q)) + 0.5) / 20
            if inc(b):
                q[np.array([(y1 - PUN(x)) if inc(b) == 1 else (PUN(x) - y0) for x in X]) < 0.8] = np.nan
            R.append(q)
        R = np.array(R)
        m = (
            np.nan_to_num(np.nanmean(np.vstack([np.clip(R, 0, 4), np.full((1, R.shape[1]), np.nan)]), 0))
            if not np.isnan(R).all(0).any()
            else np.nan_to_num(np.nansum(np.clip(R, 0, 4), 0) / np.maximum((~np.isnan(R)).sum(0), 1))
        )
        R = np.nan_to_num(R, nan=-9.0)
        P = [z for z in picchi0(m.astype(np.float32), x0 - 1, 0.3) if x0 + 0.2 < z[0] < x1 + 0.3]
        c, soli = coppie(P)
        per[b] = (R, x0 - 1)
        medie[b] = m
        tutte += [(b,) + z for z in c] + [(b, z[0], 0.0, z[1]) for z in soli if z[1] > 1.5]
    w = np.array([z[2] for z in tutte])
    W = round(float(np.median(w[w > 0])), 2)
    nd = nv = 0
    el = []
    T = []
    FF = []
    NS = 0
    for b in BAY:
        c = [z[1] for z in tutte if z[0] == b and z[2] > 0]
        if len(c) < 2:
            T += [(b, z[1], None if z[2] == 0 else 0.0, 0) for z in tutte if z[0] == b and z[2] > 0]
            continue

        # both lines exist in at least half of the rows where they can be seen
        def chiaro(x, R=per[b][0], x0=per[b][1]):
            v = [
                np.minimum(
                    *[
                        q[
                            max(0, int((x + l * W / 2 - x0) * 20) - 3) : int((x + l * W / 2 - x0) * 20) + 4
                        ].max()
                        for l in (-1, 1)
                    ]
                )
                for q in R
            ]
            v = [z for z in v if z > -5]
            return np.mean(np.array(v) > 0.5) >= 0.34

        # places left empty: in the middle and at the ends, where at least one of the two lines is read
        g, so = combs(c, passo0, MURI, chiaro=chiaro)
        m, xm = medie[b], per[b][1]
        lin = lambda x: (
            lambda j: (
                float(m[max(0, j - 6) : j + 7].max()),
                xm + (max(0, j - 6) + int(np.argmax(m[max(0, j - 6) : j + 7])) + 0.5) / 20,
            )
        )(int((x - xm) * 20))
        tut = sorted([z[1] for f in g for z in f[2]] + so)
        pg = float(np.median(np.diff(tut)))
        el0, el1 = BAY[b]
        for u, w in [(tut[0] - 2 * pg, tut[0])] + list(zip(tut, tut[1:])) + [(tut[-1], tut[-1] + 2 * pg)]:
            if w - u < 1.6 * pg:
                continue
            x = (u + w) / 2
            if not el0 + W / 2 < x < el1 + 0.3 - W / 2:
                continue
            h = [lin(x + l * W / 2) for l in (-1, 1)]
            l = int(h[1][0] > h[0][0])
            if h[l][0] <= 0.5:
                print("   posto vuoto", b, round(x, 2), np.round(h, 2).tolist())
            if h[l][0] > 0.5:
                x2 = h[l][1] - (2 * l - 1) * W / 2
                so.append(x if abs(x2 - x) < FUORI else x2)
                print("   posto riempito", b, round(so[-1], 2), "forza %.1f %.1f" % (h[0][0], h[1][0]))
        FF += g
        T += [(b, x, d, k) for f in g for k, x, d in f[2]] + [(b, x, 0.0, -1) for x in so]
        NS += len(so)
    scheda(
        nome + ", travicelli",
        FF,
        NS,
        verso="verticale",
        campate="".join(b for b in BAY if sum(z[0] == b and z[2] > 0 for z in tutte) > 1),
        elemento=dict(tipo="coppia di linee", larghezza=W),
        estremi="da filo alto a filo basso di ogni fila",
        file_che_condividono="tutte le file della campata hanno le stesse coordinate",
    )
    for z in T:
        x = z[1]
        la = W
        R, x0 = per[z[0]]
        righe = []
        ric = z[2] is None
        kk = z[3]
        for l in (-1, 1) if la else (0,):
            # the other line of the pair counts as evidence
            X = x + l * la / 2
            su = (
                lambda X: np.array(
                    [q[max(0, int((X - x0) * 20) - 5) : int((X - x0) * 20) + 6].max() for q in R]
                )
                > 0.5
            )
            d = z[2] or 0.0
            si = su(X + d)
            co = si | su(x + d - l * la / 2)
            for j in range(NF):
                y0, y1 = Q["sopra", j], Q["sotto", j]
                yr = PUN(X)
                t = inc(z[0])
                e0, e1 = lati(z[0], y1 if t == 1 else y0 if t == 2 else (y0 + y1) / 2)
                if t == 1:
                    y0 = max(y0, yr)
                if t == 2:
                    y1 = min(y1, yr)
                if y1 - y0 < 0.5 or not e0 + 0.15 < X < e1 - 0.15:
                    continue
                verso_linea(
                    "v",
                    round(X, 2),
                    y0,
                    y1,
                    serie=nome + ", travicelli",
                    **({} if (si[j] or co[j]) and not ric else dict(ricostruito=1)),
                )
                nd += not (si[j] or co[j]) or ric
                nv += 1
                righe.append(j)
        el.append(
            dict(
                k=int(kk) if kk >= 0 else None,
                posizione=round(float(x), 2),
                scarto=None if ric or kk < 0 else round(float(z[2]), 3),
                campata=z[0],
                file=sorted(set(righe)),
                ricostruito=ric,
                **(dict(fuori_serie=True) if kk < 0 else {}),
            )
        )
    SER[-1]["elementi"] = el
    print("   verticali", nv, "ricostruite", nd)
    for (n, k), y in Q.items():
        if n == "sopra" and k == 0:
            continue
        for b in BAY:  # the purlin crosses the whole bay
            a, c = lati(b, y)
            if c - a < 1.5:
                continue
            q = sum(j - i for i, j in tratti_o(y + LETTO.get((n, k), 0.0), a, c)) / (c - a)
            verso_linea(
                "o",
                y,
                round(a, 2),
                round(c, 2),
                serie=nome + ", arcarecci",
                letto=round(min(1, q), 2),
                **({} if q > 0.3 else dict(ricostruito=1)),
            )

    def togli(v, c, a, b):  # from the general search: what the series draws again
        m = (a + b) / 2
        # pencil veins on the beams
        if (
            v == "o"
            and Q["sopra", 0] + 0.5 < c < Q["sotto", NF - 1]
            and any(lati(k, c)[0] - 0.6 < a and b < lati(k, c)[1] + 0.6 for k in BAY)
        ):
            return True
        if v == "o":
            return any(
                abs(c - y) < 0.55 and any(lati(k, y)[0] - 1 < m < lati(k, y)[1] + 1 for k in BAY)
                for (n, i), y in Q.items()
                if not (n == "sopra" and i == 0)
            )
        return (
            any(lati(k, m)[0] + 0.2 < c < lati(k, m)[1] - 0.2 for k in BAY)
            and Q["sopra", 0] - 0.5 < a
            and b < Q["sotto", NF - 1] + 0.8
            and b - a < 9
        )

    return togli


def orditura():
    PUN = lambda x: 294.39 + (384.27 - x) * 0.53390  # lower edge of the rafter, from the oblique i00224

    def lati(b, y):
        """ends of a bay at height y: columns and pillars; between 305 and 350 the inclined struts next to the
        posts cover the roof structure
        """
        t = (y - 307) / 35
        s = 304.5 < y < 349
        return dict(
            A=(max(330.0, 384.27 - (y - 294.39) / 0.5339), 385.5),
            B=(393.45 + 0.45 * t if s else 392.65, 448.0),
            C=(454.25, 497.1 - 0.9 * t if s else 495.6 if y < 296 else 498.3),
            D=(502.85 + 0.65 * t if s else 501.9, 559.1),
            # E ends and F starts on the edges of the post
            E=(565.3, 610.9 - 1.0 * t if s else 609.9 if y < 296 else 612.0),
            F=(616.25 + 1.25 * t if s else 615.3, 622.5),
            G=(630.3, 675.9),
        )[b]

    return reticolo(
        "orditura della sala",
        dict(
            A=(330.6, 385),
            B=(393.2, 447.6),
            C=(454.6, 496.0),
            D=(502.3, 558.6),
            E=(565.8, 609.6),
            F=(616, 622.4),
            G=(630.6, 675.2),
        ),
        lati,
        [288.02, 298.2, 308.7, 319.1, 328.95, 339.05, 349.45, 359.9, 370.15],
        [None, 297.15, 307.6, 318.0, 327.9, 337.85, 348.3, 358.75, 369.1],
        [293.4, 303.75, 314.0, 324.0, 333.75, 344.45, 355.0, 365.2, 375.2],
        PUN,
        4.03,
        lambda b: 1 if b == "A" else 0,
    )


def monaci():
    """brackets of the three posts (two equal rectangles per post, same element) and the vertical lines that
    were missing: post at x 612-615.3 and pillar at x 622.5-630.3
    """

    def fine(v, c, a, b, w=0.45):
        r = picchi0(
            cs(
                cut(
                    *((c - w - 0.4, a, c + w + 0.4, b) if v == "v" else (a, c - w - 0.4, b, c + w + 0.4))
                ).mean(0 if v == "v" else 1),
                2.2,
                7,
            ),
            c - w - 0.4,
            0.5,
        )
        r = [z for z in r if abs(z[0] - c) < w]
        return max(r, key=lambda z: z[1])[0] if r else None

    S3 = [
        (388.05, 389.95, 391.5, 393.35, 343.1, 349.35),
        (497.0, 499.05, 500.8, 502.85, 342.95, 348.6),
        (610.65, 612.85, 614.4, 616.55, 342.95, 349.0),
    ]
    n0 = len(LIN)
    L = []
    for a, b, c, d, y0, y1 in S3:
        x = [fine("v", z, y0 + 0.8, y1 - 0.8) or z for z in (a, b, c, d)]
        y = [
            np.median(
                [q for q in (fine("o", z, a + 0.4, b - 0.4), fine("o", z, c + 0.4, d - 0.4)) if q] or [z]
            )
            for z in (y0, y1)
        ]
        L.append((*x, *y))
    L = np.array(L)
    W = float(np.median(np.r_[L[:, 1] - L[:, 0], L[:, 3] - L[:, 2]]))
    G = float(np.median(L[:, 2] - L[:, 1]))
    H = float(np.median(L[:, 5] - L[:, 4]))
    el = []
    k = dict(serie="staffe dei monaci")
    d = []
    for r in L:
        c = r[:4].mean()
        y0 = r[4:].mean() - H / 2
        X = [c - G / 2 - W, c - G / 2, c + G / 2, c + G / 2 + W]
        d += list(r[:4] - X) + [r[4] - y0, r[5] - y0 - H]
        el.append(dict(posizione=round(c, 2), y=[round(y0, 2), round(y0 + H, 2)]))
        for a, b in (X[:2], X[2:]):
            for x in (a, b):
                verso_linea("v", round(x, 2), round(y0, 2), round(y0 + H, 2), **k)
            for y in (y0, y0 + H):
                verso_linea("o", round(y, 2), round(a, 2), round(b, 2), **k)
    d = np.array(d)
    SER.append(
        dict(
            nome="staffe dei monaci",
            numero=3,
            verso="verticale",
            elemento=dict(
                tipo="due rettangoli", larghezza=round(W, 2), altezza=round(H, 2), distanza=round(G, 2)
            ),
            scarto_rms=round(float(np.sqrt((d**2).mean())), 3),
            scarto_max=round(float(np.abs(d).max()), 3),
            elementi=el,
        )
    )
    print(
        "STAFFE larghezza %.2f altezza %.2f distanza %.2f, rms %.2f max %.2f"
        % (W, H, G, np.sqrt((d**2).mean()), np.abs(d).max())
    )
    y2 = el[2]["y"][1]
    V = [
        (612.0, 294.4, 317.7, 0),
        (612.0, y2, 375.25, 1),
        (615.3, 291.6, 304.6, 0),
        (615.3, y2, 375.25, 1),
        (622.5, 288.13, 375.25, 0),
        (630.3, 288.13, 375.25, 0),
    ]
    for x, a, b, r in V:
        verso_linea("v", x, a, b, serie="monaci e pilastro", **(dict(ricostruito=1) if r else {}))
    # outer edge of the struts, from the same numbers as lati()
    for x, m in ((393.45, 0.45), (497.1, -0.9), (502.85, 0.65), (610.9, -1.0), (616.25, 1.25)):
        obliqua(
            (x + m * (304.6 - 307) / 35, 304.6), (x + m * (349.05 - 307) / 35, 349.05), "saette dei monaci"
        )
    return (
        lambda v, c, a, b: v == "v"
        and any(
            abs(c - x) < 0.45 and a > y0 - 1.5 and b < y1 + 1.5
            for x, y0, y1 in ((612.0, 291, 376), (615.3, 291, 376), (622.5, 287, 376), (630.3, 287, 376))
        )
        or any(
            r[0] - 0.5 < (c if v == "v" else (a + b) / 2) < r[3] + 0.5
            and r[4] - 0.5 < (c if v == "o" else (a + b) / 2) < r[5] + 0.5
            and b - a < 7
            for r in L
        )
    )


def tettoia():
    PUN = lambda x: 287.34 + (386.8 - x) * 0.53390  # upper edge of the rafter, i00226
    return reticolo(
        "orditura della falda bassa",
        dict(H=(190.6, 268)),
        lambda b, y: (190.1, 386.8 - (y - 287.34) / 0.5339),
        [349.2, 355.7, 363.3, 370.4, 377.7, 384.75],
        [None, 355.05, 362.15, 369.1, 376.35, 383.7],
        [351.7, 358.6, 366.0, 373.4, 380.6, 392.0],
        PUN,
        4.1,
        lambda b: 2,
    )


def serie_coppie(nome, x0, x1, ya, yb, lo, hi, passo0, y0, y1, thr=0.8, testa=None, tagli=()):
    """a single row of equal elements made of two verticals: read between ya and yb, drawn from y0 to y1, with
    the horizontal head if there is one
    """
    P = picchi0(cs(cut(x0, ya, x1, yb).mean(0)), x0, thr)
    n = len(LIN)
    C = []
    i = 0
    while i < len(P):
        k = [j for j in range(i + 1, min(i + 4, len(P))) if lo <= P[j][0] - P[i][0] <= hi]
        if k:
            j = max(k, key=lambda j: P[j][1])
            C.append(((P[i][0] + P[j][0]) / 2, P[j][0] - P[i][0]))
            i = j + 1
        else:
            i += 1
    C = [c for i, c in enumerate(C) if i == 0 or c[0] - C[i - 1][0] > 0.55 * passo0]
    W = round(float(np.median([c[1] for c in C])), 2)
    F = []
    soli = []
    FZ = {round((P_[0]), 2): P_[1] for P_ in P}
    chiaro = (
        lambda x: min(max([h for u, h in FZ.items() if abs(u - x - l * W / 2) < 0.3] + [0]) for l in (-1, 1))
        > 1.2
    )
    for u, w in zip((x0, *tagli), (*tagli, x1)):
        g = [c[0] for c in C if u < c[0] < w]
        f_, s_ = combs(g, passo0, MURI, chiaro=chiaro) if len(g) > 2 else ([], g)
        F += f_
        soli += s_
    el = [
        dict(
            k=k,
            posizione=round(x, 2),
            larghezza=W,
            scarto=None if d is None else round(d, 3),
            ricostruito=d is None,
        )
        for f in F
        for k, x, d in f[2]
    ] + [
        dict(k=None, posizione=round(x, 2), larghezza=W, scarto=None, ricostruito=False, fuori_serie=True)
        for x in soli
    ]
    for e in el:
        f = dict(serie=nome, **(dict(ricostruito=1) if e["ricostruito"] else {}))
        a, b = e["posizione"] - e["larghezza"] / 2, e["posizione"] + e["larghezza"] / 2
        for x in (a, b):
            verso_linea("v", round(x, 2), y0, y1, **f)
        if testa:
            verso_linea("o", testa, round(a, 2), round(b, 2), **f)
    el.sort(key=lambda e: e["posizione"])
    scheda(
        nome,
        F,
        len(soli),
        verso="verticale",
        elemento=dict(tipo="coppia di linee" + (" con testa" if testa else ""), larghezza=W),
        estremi=[y0, y1],
        elementi=el,
    )
    return (
        lambda v, c, a, b: x0 < (c if v == "v" else (a + b) / 2) < x1
        and (
            v == "v"
            and min(y0, testa or y0) - 0.8 < a
            and b < y1 + 0.8
            or v == "o"
            and testa is not None
            and abs(c - testa) < 0.4
            and b - a < 1.6 * W
        ),
        el,
    )


def volta():
    """joists above the vault of the hall and the batten next to each of them"""
    f, el = serie_coppie(
        "travetti sopra la volta",
        333,
        628,
        383.7,
        386.2,
        0.85,
        1.75,
        8.45,
        380.95,
        389.86,
        testa=380.95,
        tagli=(451.0, 538.0, 562.0),
    )
    nl = 0
    for e in el:
        x = e["posizione"] - e["larghezza"] / 2
        r = picchi0(cs(cut(x - 3, 387.4, x + 0.1, 389.3).mean(0)), x - 3, 1.0)
        r = [z for z in r if 0.9 < x - z[0] < 1.75]
        if e["posizione"] > 365 and (r or e["ricostruito"]):
            a = x - 1.3
            q = dict(serie="listelli della volta", **({} if r else dict(ricostruito=1)))
            verso_linea("v", round(a, 2), 387.2, 389.86, **q)
            verso_linea("o", 387.2, round(a, 2), round(x, 2), **q)
            nl += 1
    print("   listelli", nl)
    return lambda v, c, a, b: f(v, c, a, b) or (v == "v" and 366 < c < 624 and a > 386.4 and b < 390.6)


FASCE = [  # direction, ends, positions, (threshold, share of blocks, largest gap, minimum length, density)
    ("o", 407.0, 622.3, 442.0, 446.95, 0.9, 0.3, 200, 60, 0.5),
    ("o", 407.0, 622.3, 457.0, 463.0, 0.9, 0.3, 200, 60, 0.5),
    ("o", 409.5, 622.3, 501.5, 507.0, 0.9, 0.3, 200, 60, 0.5),
    ("o", 409.5, 622.3, 547.5, 554.0, 0.9, 0.3, 200, 60, 0.5),
    ("o", 411.7, 622.3, 591.5, 599.0, 0.9, 0.3, 200, 60, 0.5),
    ("o", 639.2, 669.2, 460.0, 462.2, 0.9, 0.3, 30, 15, 0.6),
    ("o", 639.2, 669.2, 500.0, 507.0, 0.9, 0.3, 30, 15, 0.6),
    ("o", 639.2, 669.2, 547.5, 554.5, 0.9, 0.3, 30, 15, 0.6),
    ("o", 639.2, 669.2, 591.5, 599.0, 0.9, 0.3, 30, 15, 0.6),
    ("o", 616.2, 686.0, 443.8, 452.0, 0.9, 0.3, 80, 30, 0.6),
    ("o", 622.3, 686.0, 457.0, 463.5, 0.9, 0.3, 80, 30, 0.5),
    ("v", 462.0, 645.9, 622.0, 622.6, 0.8, 0.3, 200, 50, 0.4),
    ("v", 462.0, 645.9, 638.8, 639.6, 0.8, 0.3, 200, 50, 0.4),
    ("v", 462.0, 645.9, 668.8, 669.6, 0.8, 0.3, 200, 50, 0.4),
    ("v", 284.0, 645.9, 685.6, 686.4, 0.8, 0.3, 200, 50, 0.4),
]


def cornici():
    n0 = len(LIN)
    F = []
    for z in FASCE:
        r = fascia(*z)
        E = (z[1], z[2])
        for c, a, b, d in r:
            if z[1] == 616.2 and any(j == 622.3 and abs(k - c) < 0.7 for w, k, i, j in F):
                a = 622.3
            a, b = (E[0] if a - E[0] < 6 else a), (E[1] if E[1] - b < 6 else b)
            verso_linea(z[0], round(c, 2), a, b, serie="cornici", letto=round(d, 2))
            F.append((z[0], c, a, b))
    print("cornici", len(LIN) - n0, [(v, round(c, 2)) for v, c, _, _ in F])
    return lambda v, c, a, b: any(v == w and abs(c - k) < 0.3 and a > i - 2 and b < j + 2 for w, k, i, j in F)


# rails of the walkways: the lines of the background stop below them
PASSA = [
    (407.67, 409.42),
    (416.81, 418.46),
    (425.79, 428.54),
    (465.63, 467.43),
    (474.99, 476.65),
    (483.47, 486.53),
    (523.42, 525.2),
    (532.74, 534.52),
    (541.86, 544.98),
]


def ballatoi():
    """three walkways of the stage tower: uprights in pairs (in front) and rails that stop against every
    upright
    """
    n0 = len(LIN)
    XP = [686.35, 712.9, 739.1, 765.2, 790.4, 815.8, 840.0]
    Y = [], []
    R = []
    PX = []
    el = []
    vic = lambda P, c, t: (lambda q: max(q, key=lambda z: z[1] - 4 * abs(z[0] - c))[0] if q else None)(
        [z for z in P if abs(z[0] - c) < t]
    )
    for liv, (yr, yp, xs) in enumerate(
        (
            ((407.6, 409.3, 416.7, 418.3, 425.75, 427.2, 427.7, 428.4), 431.7, XP),
            ((465.5, 467.4, 474.9, 476.7, 483.5, 485.3, 485.9, 486.4), 489.5, XP),
            ((523.4, 525.2, 532.7, 534.5, 541.9, 543.7, 544.3, 544.8), 548.0, XP[:5] + [813.4]),
        )
    ):
        P = []
        for x in xs:  # upright: two lines about 1.1 mm apart, read between one rail and the next
            h = cs(
                np.concatenate(
                    [
                        cut(x - 2.5, a + 0.5, x + 2.5, b - 0.5)
                        for a, b in ((yr[1], yr[2]), (yr[3], yr[4]), (yr[7], yp))
                    ]
                ).mean(0),
                1.4,
                5,
            )
            q = picchi0(h, x - 2.5, 0.6, 8)
            l, r = vic(q, x - 0.55, 0.45), vic(q, x + 0.55, 0.45)
            P.append((l if l else (r - 1.1 if r else x - 0.55), r if r else (l + 1.1 if l else x + 0.55)))
        C = []
        for y in yr:
            q = [
                vic(
                    picchi0(cs(cut(u[1] + 0.5, y - 1, w[0] - 0.5, y + 1).mean(1), 1.0, 4), y - 1, 0.5, 5),
                    y,
                    0.28,
                )
                for u, w in zip(P, P[1:])
            ]
            q = [z for z in q if z]
            if len(q) >= 2:
                C.append(float(np.median(q)))
        # edge of the floor: lines dense enough to merge, so the two edges of the strip and its centre line
        # are kept
        if len(C) < 8:
            C = [c for c in C if c < yr[4] + 0.5]
            B = []
            for u, w in zip(P, P[1:]):
                r = cv2.GaussianBlur(
                    cut(u[1] + 0.5, yr[5] - 1, w[0] - 0.5, yr[7] + 1).mean(1)[None], (0, 0), 1.0
                )[0]
                j = np.flatnonzero(r > 0.5 * r.max())
                B.append((yr[5] - 1 + j[0] / 20 + 0.12, yr[5] - 1 + (j[-1] + 1) / 20 - 0.12))
            e = np.median(B, 0)
            C += [float(e[0]), float(e.mean()), float(e[1])]
        PX.append(P)
        R.append((C, yp, P))
    for i in range(7):  # the same upright has the same x on the three walkways
        z = [P[i] for l, P in enumerate(PX) if len(P) > i and not (l == 2 and i == 5)]
        if z:
            m = np.median(z, 0)
            for l, P in enumerate(PX):
                if len(P) > i and not (l == 2 and i == 5) and max(abs(np.array(P[i]) - m)) < 0.3:
                    P[i] = tuple(m)
    # same step and same phase on the three walkways
    ctr = [sum(u) / 2 for u in PX[0][1:]]
    F2 = [comb(ctr[:3], 26.0, np.arange(3)), comb(ctr[3:], 25.0, np.arange(3))]
    f = (0, 0, F2[0][2] + F2[1][2])
    W = round(float(np.median([u[1] - u[0] for P in PX for u in P])), 2)
    PX[:] = [
        [(P[0][0], P[0][0] + W)]
        + [(x - W / 2, x + W / 2) for _, x, _ in f[2][: 4 if l == 2 else 6]]
        + ([(P[5][0], P[5][0] + W)] if l == 2 else [])
        for l, P in enumerate(PX)
    ]
    R[:] = [(C, yp, P) for (C, yp, _), P in zip(R, PX)]
    scheda(
        "ballatoi della torre, montanti",
        F2,
        verso="verticale",
        elemento=dict(tipo="montante di due linee", larghezza=W),
        file_che_condividono="i tre ballatoi (il terzo ha quattro montanti nel passo e uno proprio contro il muro)",
        posizioni=[round(z[1], 2) for z in f[2]],
        correnti=[[round(c, 2) for c in C] for C, _, _ in R],
    )
    F = []
    k = dict(serie="ballatoi della torre")
    for l, (C, yp, P) in enumerate(R):
        for x0, x1 in P:
            verso_linea("v", round(x0, 2), round(C[0], 2), yp, **k)
            verso_linea("v", round(x1, 2), round(C[0], 2), yp, **k)
            verso_linea("o", yp, round(x0, 2), round(x1, 2), **k)
            F.append((x0, x1, C[0], yp))
        fine = 815.55 if l == 2 else None
        for y in C:
            for u, w in zip(P, P[1:] + ([(fine, fine)] if fine else [])):
                verso_linea("o", round(y, 2), round(u[1], 2), round(w[0], 2), **k)
    return (
        lambda v, c, a, b: any(
            (
                v == "v"
                and min(abs(c - P[i][0]), abs(c - P[i][1]), abs(c - sum(P[i]) / 2)) < 0.35
                and a > C[0] - 1
                and b < yp + 1.5
            )
            for C, yp, P in R
            for i in range(len(P))
        )
        or v == "o"
        and any(
            (
                min(abs(c - y) for y in C) < 0.4
                or C[-3] - 0.3 < c < C[-1] + 0.3
                or abs(c - yp) < 0.3
                and b - a < 2
            )
            and a > P[0][0] - 1.5
            and b < P[-1][1] + 3
            for C, yp, P in R
        )
    )


# sills of the three tiers: reading window, left end, number of lines
DAV = [(488.0, 494.3, 409.5, 5), (534.8, 541.0, 409.5, 5), (579.0, 585.2, 411.7, 5)]


def davanzali():
    """under each tier: the red pastel band (two edges) and the fillets of the cornice, read as brightness
    minima shared by four stretches of the hall; the field between the two pillars of the proscenium has
    its own positions
    """
    R = np.load("work/col20.npy", mmap_mode="r")
    a = lambda v, o: int(round((v - o) * 20))
    n0 = len(LIN)
    O_ = []
    fuori = []
    for k, (y0, y1, xs, _) in enumerate(DAV):
        for X, (u, v) in (
            ([(425, 475), (480, 540), (540, 600), (600, 617)], (xs, 622.3)),
            ([(641, 654), (654, 667)], (639.19, 669.3)),
        ):
            P = []
            for x0, x1 in X:
                L = np.median(
                    np.asarray(
                        R[a(y0, ORIGINE[1]) : a(y1, ORIGINE[1]), a(x0, ORIGINE[0]) : a(x1, ORIGINE[0])], float
                    ).mean(2),
                    1,
                )
                g = [
                    i
                    for i in range(4, len(L) - 4)
                    if L[i] == L[i - 4 : i + 5].min()
                    and max(L[max(0, i - 12) : i].max(), 0) - L[i] > 3
                    and L[i : i + 13].max() - L[i] > 3
                ]
                P += [y0 + (i + 0.5) / 20 for i in g]
            P.sort()
            G = [[P[0]]]
            for y in P[1:]:
                (G[-1].append(y) if y - G[-1][-1] < 0.2 else G.append([y]))
            G = [float(np.median(g)) for g in G if len(g) >= len(X) * 0.5]
            r = [
                np.median(
                    np.asarray(
                        R[a(y0, ORIGINE[1]) : a(y1, ORIGINE[1]), a(x0, ORIGINE[0]) : a(x1, ORIGINE[0])], float
                    )
                    @ [0, -1, 1],
                    1,
                )
                for x0, x1 in X
            ]
            r = np.mean(r, 0)
            b = np.median(r)
            t = np.flatnonzero(r > b + (r.max() - b) * 0.5)
            alto, basso = y0 + t[0] / 20, y0 + (t[-1] + 1) / 20
            # 583.5: minimum between the fillets 583.05 and 584.05, there is no line in any of the four
            # stretches (read separately on the profiles)
            G = [y for y in G if alto - 0.3 < y < alto + 4.2 and not alto + 0.3 < y < basso - 0.4]
            G = ([alto] if not G or G[0] > alto + 0.3 else []) + G
            G = [y for i, y in enumerate(G) if i == 0 or y - G[i - 1] > 0.35 or y == G[-1]]
            G = [y for y in G if abs(y - 583.5) > 0.1]
            for y in G:
                verso_linea("o", round(y, 2), u, v, serie="cornici", letto=1.0)
            O_.append([round(y, 2) for y in G])
            fuori.append((u, v, G[0] - 1.2, G[-1] + 0.35))
    print("davanzali", O_)
    SER.append(
        dict(
            nome="davanzali dei palchi",
            numero=3,
            verso="orizzontale",
            quote_sala=O_[::2],
            quote_fra_i_pilastri=O_[1::2],
            nota="il primo filetto e' il bordo alto della fascia rossa",
        )
    )
    for k in range(3):
        ORDINI[k][1] = O_[2 * k][0]
        ORDINI[k][3] = O_[2 * k + 1][0]
    return lambda v, c, a, b: v == "o" and any(p < c < q and a > u - 3 and b < w + 3 for u, w, p, q in fuori)


# field of the boxes: cornice above, cornice below, approximate height of the lintels
ORDINI = [[462.27, 489.25, 477.6, 488.68], [506.61, 536.1, 522.3, 535.73], [553.62, 580.73, 568.4, 580.23]]


def palchi():
    """dividers between boxes (pilaster with two fillets, equal everywhere) and jambs of the openings in the
    background. Same x on the three tiers: each one is the median of the readings of the three, on the dark
    fillet or on the edge between field and band. The step is NOT constant and is not imposed: the hall is
    horseshoe-shaped and the boxes at the back are seen at an angle
    """
    R = np.load("work/col20.npy", mmap_mode="r")
    D = np.load("work/scu20.npy", mmap_mode="r")
    a = lambda v, o: int(round((v - o) * 20))
    n0 = len(LIN)

    def leggi(x, y0, y1, w=1.3, vert=True):
        """dark fillet close to x; if there is none, the sharpest edge between a dark field and a light band"""
        q = lambda M: np.asarray(
            (
                M[a(y0, ORIGINE[1]) : a(y1, ORIGINE[1]), a(x - w, ORIGINE[0]) : a(x + w, ORIGINE[0])]
                if vert
                else M[a(x - w, ORIGINE[1]) : a(x + w, ORIGINE[1]), a(y0, ORIGINE[0]) : a(y1, ORIGINE[0])]
            ),
            np.float32,
        )
        ax = 0 if vert else 1
        d = np.minimum(q(D) / 100, 12).mean(ax)
        r = cs(d, 1.6, 7)
        r[:9] = r[-9:] = -9
        j = int(r.argmax())
        col = np.median(q(R).mean(2), ax)
        g = np.gradient(cv2.GaussianBlur(col[None], (0, 0), 3)[0])
        g[:6] = g[-6:] = 0
        i = int(np.abs(g).argmax())
        return (
            (x - w + (j + 0.5) / 20, float(r[j]), "filetto")
            if r[j] > 1.4
            else (x - w + (i + 0.5) / 20, float(abs(g[i])), "bordo")
        )

    DRITTO = [(471, 484), (515, 531), (561, 575)]
    cop = [(419.7, 422.1), (444.3, 447.3), (475.95, 479.15), (512.4, 515.4), (549.2, 552.3), (584.3, 586.9)]
    el = []
    L = [[[leggi(x, *y) for y in DRITTO] for x in c] for c in cop]
    scarti = []
    # the width is read where both sides have a fillet; the others have brackets
    med = lambda r: float(np.median([z[0] for z in r]))
    W = round(
        float(
            np.median(
                [med(q) - med(p) for p, q in L if all(sum(z[2] == "filetto" for z in r) > 1 for r in (p, q))][
                    :3
                ]
            )
        ),
        2,
    )
    for (p, q), c in zip(L, cop):
        xc = (med(p) + med(q)) / 2
        u, v = round(xc - W / 2, 2), round(xc - W / 2, 2) + W
        scarti += [z[0] - X for r, X in ((p, u), (q, v)) for z in r]
        el.append(
            dict(
                posizione=round(xc, 2),
                lettura_per_ordine=[[round(z[0], 2) for z in r] for r in (p, q)],
                come=[[z[2] for z in r] for r in (p, q)],
                scarti_per_ordine=[[round(z[0] - X, 2) for z in r] for r, X in ((p, u), (q, v))],
            )
        )
        for y0, y1, _, _ in ORDINI:
            for x in (u, v):
                verso_linea("v", round(x, 2), y0, y1, serie="palchi, divisori")
    fi = np.array(
        [
            z[0] - X
            for (p, q), e in zip(L, el)
            for r, X in ((p, e["posizione"] - W / 2), (q, e["posizione"] + W / 2))
            for z in r
            if z[2] == "filetto"
        ]
    )
    capi = []  # the two end pilasters, half covered by the walls: a single fillet
    for x, ordini in ((409.7, (0, 1)), (619.25, (0, 1, 2))):
        r = [leggi(x, *DRITTO[k]) for k in ordini]
        X = round(med(r), 2)
        capi.append(X)
        scarti += [z[0] - X for z in r]
        for k in ordini:
            verso_linea("v", X, ORDINI[k][0], ORDINI[k][1], serie="palchi, divisori")
    c = np.array([e["posizione"] for e in el])
    d = np.array(scarti)
    SER.append(
        dict(
            nome="palchi, divisori",
            numero=6,
            verso="verticale",
            elemento=dict(tipo="lesena di due filetti", larghezza=W),
            interassi=[round(float(v), 2) for v in np.diff(c)],
            passo_costante=False,
            nota="i tre ordini hanno le stesse x; gli interassi calano verso il fondo della sala (ferro di cavallo visto di scorcio), quindi nessun passo uguale",
            scarto_rms=round(float(np.sqrt((d**2).mean())), 3),
            scarto_max=round(float(np.abs(d).max()), 3),
            scarto_dei_soli_filetti=dict(
                letture=len(fi),
                rms=round(float(np.sqrt((fi**2).mean())), 3),
                max=round(float(np.abs(fi).max()), 3),
            ),
            filetti_di_testa=capi,
            elementi=el,
        )
    )
    print(
        "   sui filetti veri (%d letture su %d): rms %.2f max %.2f"
        % (len(fi), len(d), np.sqrt((fi**2).mean()), np.abs(fi).max())
    )
    print(
        "PALCHI divisori: larghezza %.2f, interassi %s, scarto rms %.2f max %.2f"
        % (W, np.diff(c).round(2), np.sqrt((d**2).mean()), np.abs(d).max())
    )
    # jambs: shared x, from the lower cornice to the lintel (shadow edge read tier by tier); 487.6 runs over
    # the whole height
    ST = [
        (487.6, None, 0),
        (525.0, (526.5, 533.5), 0),
        (534.8, (526.5, 533.5), 0),
        (562.0, (563.5, 576), 1.4),
        (577.8, (563.5, 576), 1.4),
        (595.75, (597.5, 602.5), 0.9),
        (604.35, (597.5, 602.5), 0.9),
        (606.0, (607.5, 612), 0.3),
        (652.55, (653.5, 657), 3.2),
        (659.85, (661, 666), 1.8),
    ]
    el = []
    d = []
    for x, arch, dy in ST:
        r = [
            leggi(x, y + (6 if arch else -9), ORDINI[k][1] - 2, 0.8) for k, (_, _, y, _) in enumerate(ORDINI)
        ]
        X = round(float(np.median([z[0] for z in r])), 2)
        d += [z[0] - X for z in r]
        T = []
        for k, (y0, y1, y, _) in enumerate(ORDINI):
            if arch:
                t = leggi(y + dy, *arch, 1.6, False)
                y0 = round(t[0], 2)
            if x > 630:
                y1 = ORDINI[k][3]
            verso_linea(
                "v",
                X,
                y0,
                y1,
                serie="palchi, stipiti",
                **({} if not arch else dict(capo_libero="bordo d'ombra")),
            )
            T.append(y0)
        el.append(dict(posizione=X, letture=[round(z[0], 2) for z in r], sommita=T))
    d = np.array(d)
    SER.append(
        dict(
            nome="palchi, stipiti",
            numero=len(el),
            verso="verticale",
            scarto_rms=round(float(np.sqrt((d**2).mean())), 3),
            scarto_max=round(float(np.abs(d).max()), 3),
            nota="stesse x nei tre ordini; in alto finiscono sul bordo d'ombra dell'architrave, che nasce nella 3C",
            elementi=el,
        )
    )
    print(
        "PALCHI stipiti: %d per ordine, scarto fra ordini rms %.2f max %.2f"
        % (len(el), np.sqrt((d**2).mean()), np.abs(d).max())
    )
    [print("  ", e) for e in el]
    print("   linee", len(LIN) - n0)
    X = lambda y0, y1: [z for z in ORDINI if y0 > z[0] - 1.5 and y1 < z[1] + 1.5]
    return (
        lambda v, c, a, b: v == "v"
        and (408 < c < 621.5 or 640.2 < c < 668.2)
        and bool(X(a, b))
        or v == "o"
        and b - a < 20
        and bool([z for z in ORDINI if z[0] + 1.5 < c < z[1] - 1.5])
        and (409 < a and b < 622 or 639.5 < a and b < 669)
    )


# verticals: rectangles where only the verticals of the series are valid; bands: (x0, x1, y0, y1) that no
# vertical crosses
VETI = dict(verticali=[], fasce=[])


def graticcio():
    """boards of the grid seen from the end: rectangles side by side on the beam. The two ends of each are
    read on the upper edge, which is a single line as wide as the board
    """
    x0, x1 = 684.0, 861.0
    H = cut(x0, 352.05, x1, 352.85)
    r = cv2.GaussianBlur(
        np.maximum.reduce([H[i : i + 4].mean(0) for i in range(0, len(H) - 3, 2)])[None], (0, 0), 2.0
    )[0]
    sg = np.quantile(r, 0.8) * 0.5
    on = np.flatnonzero(np.diff(np.r_[0, (r > sg).astype(int), 0])).reshape(-1, 2)
    B = []
    for i, j in on:
        a, b = x0 + i / 20 + 0.14, x0 + j / 20 - 0.14
        if b - a > 1.2:
            B.append((a, b))
    W = float(np.median([b - a for a, b in B]))
    C = []
    for a, b in B:
        n = max(1, int(round((b - a + 1.5) / 4.08))) if b - a > 4.5 else 1
        if n == 1:
            C.append([(a + b) / 2, b - a, 0])
        else:
            C += [[a + W / 2 + (b - a - W) * k / (n - 1), W, 1] for k in range(n)]
    W = round(W, 2)
    F, so = combs([c[0] for c in C], 4.03)
    yh, yb = 352.45, 353.75
    el = [
        dict(k=k, posizione=round(x, 2), scarto=None if d is None else round(d, 3), ricostruito=d is None)
        for f in F
        for k, x, d in f[2]
    ] + [dict(k=None, posizione=round(x, 2), scarto=None, ricostruito=False, fuori_serie=True) for x in so]
    el.sort(key=lambda e: e["posizione"])
    for e in el:
        q = dict(serie="graticcio della torre", **(dict(ricostruito=1) if e["ricostruito"] else {}))
        u, v = round(e["posizione"] - W / 2, 2), round(e["posizione"] + W / 2, 2)
        verso_linea("v", u, yh, yb, **q)
        verso_linea("v", v, yh, yb, **q)
        verso_linea("o", yh, u, v, **q)
    scheda(
        "graticcio della torre",
        F,
        len(so),
        verso="verticale",
        elemento=dict(tipo="coppia di linee con testa", larghezza=W),
        estremi=[yh, yb],
        elementi=el,
    )
    return (
        lambda v, c, a, b: v == "o"
        and 351.9 < c < 353.1
        and b > 684
        and a < 861
        or v == "v"
        and a > 351.6
        and b < 354.6
        and 684 < c < 861
    )


def riquadri():
    """panels of the two pillars of the proscenium: outer moulding and, where it can be read, inner edge. The
    vertical sides of a column lie on the same line
    """
    n0 = len(LIN)
    pic = lambda y0, y1, x0, x1, v, h: picchi0(
        cs(cut(x0, y0, x1, y1).mean(0 if v == "v" else 1)), x0 if v == "v" else y0, h
    )
    mig = lambda P, c, t: (lambda q: min(q, key=lambda z: abs(z[0] - c) - 0.15 * z[1])[0] if q else None)(
        [z for z in P if abs(z[0] - c) < t]
    )
    RY = [(463.1, 488.6), (491.2, 502.6), (505.5, 535.5), (538.5, 549.8), (552.4, 582.9), (586.1, 594.0)]
    CX = ((624.9, 636.8), (671.9, 683.2))
    U = []
    k = dict(serie="riquadri dei pilastri")
    med = lambda v, d: float(np.median(v)) if len(v) else d
    # the two columns have the same panels: shared positions
    Y = [
        [
            med(
                [
                    y
                    for X0, X1 in CX
                    for y in [mig(pic(c - 1.6, c + 1.6, X0 + 1, X1 - 1, "o", 0.5), c, 0.8)]
                    if y
                ],
                c,
            )
            for c in r
        ]
        for r in RY
    ]
    X = [
        [
            med(
                [x for a, b in Y for x in [mig(pic(a + 1, b - 1, c - 1.8, c + 1.8, "v", 0.5), c, 0.8)] if x],
                c,
            )
            for c in r
        ]
        for r in CX
    ]
    W = (X[0][1] - X[0][0] + X[1][1] - X[1][0]) / 2
    X = [((a + b - W) / 2, (a + b + W) / 2) for a, b in X]
    dentro = []  # inner edge: a single distance for all
    for x in X:
        for y in Y:
            for v, c, d, a, b in (
                ("v", x[0], 1, *y),
                ("v", x[1], -1, *y),
                ("o", y[0], 1, *x),
                ("o", y[1], -1, *x),
            ):
                w = sorted((c + d * 0.1, c + d * 1.9))
                P = pic(a + 1.5, b - 1.5, *w, "v", 0.8) if v == "v" else pic(*w, a + 1.5, b - 1.5, "o", 0.8)
                dentro += [(z[0] - c) * d for z in P if 0.45 < (z[0] - c) * d < 1.5][:1]
    q = med(dentro, 0.9)
    for x in X:
        for y in Y:
            for u, r in ((0, {}), (q, {})):
                x0, x1, y0, y1 = [round(float(v), 2) for v in (x[0] + u, x[1] - u, y[0] + u, y[1] - u)]
                for c in (x0, x1):
                    verso_linea("v", c, y0, y1, **k)
                for c in (y0, y1):
                    verso_linea("o", c, x0, x1, **k)
            U.append((x[0], x[1], y[0], y[1], 0))
        for y, z in zip(Y, Y[1:]):
            VETI["fasce"].append((x[0] - 0.6, x[1] + 0.6, y[1], z[0]))
    SER.append(
        dict(
            nome="riquadri dei pilastri",
            numero=len(U),
            larghezza=round(W, 2),
            distanza_del_filo_interno=round(q, 2),
            colonne=[[round(v, 2) for v in x] for x in X],
            quote=[[round(v, 2) for v in y] for y in Y],
            nota="due colonne con gli stessi sei riquadri; il filo interno e' letto su %d lati su 48"
            % len(dentro),
        )
    )
    print(
        "riquadri",
        len(U),
        "larghezza %.2f filo interno %.2f letto su %d lati" % (W, q, len(dentro)),
        np.round(Y, 1).tolist(),
    )
    return lambda v, c, a, b: any(
        (
            (x0 - 0.5 < c < x1 + 0.5 and min(abs(c - x0), abs(c - x1)) < 1.7 and b > y0 - 1 and a < y1 + 1)
            if v == "v"
            else (
                y0 - 0.6 < c < y1 + 0.6
                and min(abs(c - y0), abs(c - y1)) < 1.7
                and a > x0 - 1.5
                and b < x1 + 1.5
            )
        )
        for x0, x1, y0, y1, _ in U
    )


def veti():
    for q, b in (("orditura della sala", None),):
        for x0, x1 in (
            (330, 384.6),
            (394.1, 447.2),
            (455.1, 495.2),
            (503.6, 558.3),
            (566.1, 609.1),
            (631.1, 675.1),
        ):
            VETI["verticali"].append((x0, x1, 288.6, 374.6))
    # above the rafter of the lower slope
    for x in range(191, 267, 4):
        VETI["verticali"].append((x, x + 4, 349.4, min(391.5, 287.34 + (386.8 - x - 2) * 0.5339)))
    for y0, y1 in ((442.8, 462.0), (489.9, 506.0), (536.5, 553.6), (581.1, 598.0)):
        VETI["fasce"].append((407, 622, y0, y1))
        VETI["fasce"].append((639.6, 668.9, y0, y1))
    for y0, y1 in ((696.6, 699.9), (704.7, 707.6), (712.5, 715.4), (719.6, 722.3)):
        VETI["fasce"].append((948.5, 982.6, y0, y1))
    for y0, y1 in PASSA:
        VETI["fasce"].append((745, 811, y0, y1))
    # y0, y1, x0, x1: wall of the tower, the horizontals do not cross it
    VETI["muri"] = [(290, 445, 681.4, 684.4)]
    json.dump(VETI, open("work/veti.json", "w"))
    return lambda v, c, a, b: v == "v" and any(
        x0 < c < x1 and y0 - 1 < a and b < y1 + 1 for x0, x1, y0, y1 in VETI["verticali"]
    )


def minuti(hv):
    """key section: the short strokes (small windows, doors of the boxes, steps) that the general search does
    not keep; clean paper, they read well in the new channel
    """
    n0 = len(LIN)
    B = {
        v: np.array(
            [
                [
                    (z["p"][1 - i] + z["q"][1 - i]) / 20 + O[1 - i] + 0.05,
                    *sorted((z["p"][i] / 10 + O[i], z["q"][i] / 10 + O[i])),
                ]
                for z in hv
                if z["verso"] == v
            ]
        )
        for i, v in enumerate("ov")
    }
    M = (
        S[
            int((666 + SCARTO[1]) * 20) : int((736 + SCARTO[1]) * 20),
            int((906 + SCARTO[0]) * 20) : int((1026 + SCARTO[0]) * 20),
        ]
        / 100.0
    )
    M = np.minimum(M, 12).astype(np.float32)
    X, Y = 906.0, 666.0
    for v in "ov":
        A = M if v == "o" else M.T
        c0, a0 = (Y, X) if v == "o" else (X, Y)
        G = cv2.GaussianBlur(A, (0, 0), sigmaX=6, sigmaY=1.3)
        R = G - np.maximum(np.roll(G, 7, 0), np.roll(G, -7, 0))
        pk = (R > 1.0) & (R >= np.roll(R, 1, 0)) & (R >= np.roll(R, -1, 0))
        pk = cv2.dilate(pk.astype(np.uint8), np.ones((3, 1), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(
            cv2.morphologyEx(pk, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8)), connectivity=8
        )
        for k in range(1, n):
            a, c, w, h, _ = st[k]
            if w < 30 or h > 6 + 0.03 * w or R[lab == k].mean() < 2.6:
                continue
            y = c0 + (cen[k][1] + 0.5) / 20
            x0, x1 = a0 + (a + 3) / 20, a0 + (a + w - 3) / 20
            q = B[v]
            m = q[(np.abs(q[:, 0] - y) < 0.32)]
            cop = sum(max(0, min(x1, z[2]) - max(x0, z[1])) for z in m) / (x1 - x0)
            if cop > 0.3 or not 0.9 < x1 - x0 < 14:
                continue
            verso_linea(v, round(y, 2), round(x0, 2), round(x1, 2))
            LIN[-1].update(zona="chiave", canale=0, A=5.0, larg=3.0)
    T = [
        (
            z["verso"],
            (np.array(z["p"]) + np.array(z["q"])) / 20 + O + 0.05,
            np.array(z["p"]) / 10 + O + 0.05,
            np.array(z["q"]) / 10 + O + 0.05,
        )
        for z in LIN[n0:] + [z for z in hv if z.get("zona") == "chiave"]
    ]

    def tocca(z):  # at least one end on a perpendicular, and outside the letters F, P, S
        i = 0 if z["verso"] == "o" else 1
        p, q = [np.array(z[k]) / 10 + O + 0.05 for k in "pq"]
        m = (p + q) / 2
        if any(a < m[0] < b and 705.5 < m[1] < 712.5 for a, b in ((923, 928), (966, 971), (1004, 1009))):
            return False
        return any(
            v != z["verso"]
            and abs(c[i] - e[i]) < 0.7
            and min(a[1 - i], b[1 - i]) - 0.7 < e[1 - i] < max(a[1 - i], b[1 - i]) + 0.7
            for e in (p, q)
            for v, c, a, b in T
        )

    LIN[n0:] = [z for z in LIN[n0:] if tocca(z)]
    print("minuti della chiave", len(LIN) - n0)


def corsi():
    """brick courses of the pillar between hall and tower: drawn lightly but with a nearly constant step, from
    edge to edge of the wall
    """
    r = [z for z in fascia("o", 623.2, 629.2, 315.5, 374.8, 0.9, 0.3, 3, 2.5, 0.6, passo=0.6)]
    r.sort()
    C = []
    for z in r:
        if C and z[0] - C[-1][0] < 1.15:
            C[-1] = max(C[-1], z, key=lambda z: (z[2] - z[1]) * z[3])
        else:
            C.append(z)
    F, so = [], []
    for g, p in (([z[0] for z in C if z[0] < 329], 1.55), ([z[0] for z in C if z[0] > 329], 2.2)):
        f_, s_ = combs(g, p)
        F += f_
        so += s_
    el = [
        dict(k=k, posizione=round(x, 2), scarto=None if d is None else round(d, 3), ricostruito=d is None)
        for f in F
        for k, x, d in f[2]
    ] + [dict(k=None, posizione=round(x, 2), scarto=None, ricostruito=False, fuori_serie=True) for x in so]
    el.sort(key=lambda e: e["posizione"])
    for z in el:
        verso_linea(
            "o",
            z["posizione"],
            622.5,
            630.3,
            serie="corsi del muro",
            **(dict(ricostruito=1) if z["ricostruito"] else {}),
        )
    scheda(
        "corsi del muro",
        F,
        len(so),
        verso="orizzontale",
        elemento="linea",
        estremi=[622.5, 630.3],
        elementi=el,
    )
    return lambda v, c, a, b: v == "o" and 622 < a and b < 631 and 315 < c < 375


def obliqua(p, q, nome):
    d = np.hypot(q[0] - p[0], q[1] - p[1])
    LIN.append(
        dict(
            p=px(*p),
            q=px(*q),
            verso="i",
            canale=0,
            fisso=1,
            zona="edificio",
            A=5.0,
            larg=3.5,
            lung=d * 10,
            serie=nome,
        )
    )


def platea():
    """floor line: flat, sloping, flat. The slope is read from the channel at ten points"""
    P = []
    for x in np.arange(450, 585, 9.0):
        q = picchi0(
            np.maximum(
                cs(cut(x - 2, 634, x + 2, 648).mean(1)), cs(cut(x - 2, 634, x + 2, 648).mean(1), 3, 11)
            ),
            634,
            1.5,
        )
        w = 637.4 + 0.0586 * (x - 449)
        q = [z for z in q if abs(z[0] - w) < 0.6]
        if q:
            P.append((x, max(q, key=lambda z: z[1])[0]))
    P = np.array(P)
    a, b = 0, 0
    w = np.ones(len(P))
    for _ in range(6):
        A = np.stack([np.ones(len(P)), P[:, 0] - 500], 1)
        c = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * P[:, 1]))
        r = P[:, 1] - A @ c
        w = np.clip(1 - (r / 0.3) ** 2, 0.01, None)
    l = lambda x0, x1, y0, y1: np.median(
        [
            z[0]
            for x in np.arange(x0, x1, 4.0)
            for z in picchi0(
                np.maximum(
                    cs(cut(x - 2, y0, x + 2, y1).mean(1)), cs(cut(x - 2, y0, x + 2, y1).mean(1), 3, 11)
                ),
                y0,
                2.0,
            )
        ]
    )
    y0, y1 = float(l(414, 432, 635.8, 637.6)), float(l(608, 666, 645, 647))
    X0, X1 = [500 + (y - c[0]) / c[1] for y in (y0, y1)]
    print(
        "platea: piana %.2f fino a x %.1f, pendenza %.2f gradi (rms %.3f), piana %.2f da x %.1f"
        % (y0, X0, np.degrees(np.arctan(c[1])), r[w > 0.1].std(), y1, X1)
    )
    obliqua((X0, y0), (X1, y1), "pavimento della platea")
    verso_linea("o", round(y0, 2), 412.0, round(X0, 2), serie="pavimento della platea")
    verso_linea("o", round(y1, 2), round(X1, 2), 686.0, serie="pavimento della platea")
    return lambda v, c, a, b: (
        v == "o"
        and (
            abs(c - y0) < 0.5
            and a > 409
            and b < X0 + 6
            or abs(c - y1) < 0.5
            and a > X1 - 8
            and b < 688
            or a > X0 - 8
            and b < X1 + 8
            and b - a < 20
            and abs(c - (c_(a, b))) < 0.7
        )
        if (c_ := lambda a, b: y0 + (y1 - y0) * ((a + b) / 2 - X0) / (X1 - X0))
        else False
    )


def scala():
    """scale bar 0-5 m: two rows of alternating cells. The changes between full and empty are read on the two
    rows together; the bar is pasted on with a tilt of 0.4 degrees: here it is horizontal, at the mean
    height
    """
    inc = (859.05 - 858.45) / 84
    y = lambda x: 858.45 + (x - 784) * inc
    R = np.load("work/col20.npy", mmap_mode="r")
    x0, x1 = 777.0, 881.0
    X = x0 + (np.arange(int((x1 - x0) * 20)) + 0.5) / 20
    f = []
    for d in (0.7, 2.2):
        r = [
            R[
                int((y(x) + d - 0.25 + SCARTO[1]) * 20) : int((y(x) + d + 0.25 + SCARTO[1]) * 20),
                int((x + SCARTO[0]) * 20),
                1,
            ].mean()
            for x in X
        ]
        f.append(cv2.GaussianBlur(np.array([r], np.float32), (0, 0), 3)[0])
    # D > 0 where the upper row is full
    D = f[1] - f[0]
    V = []
    nom = [778.9, 788.9, 798.9, 818.9, 838.9, 858.9, 878.9]
    for i, n in enumerate(nom):
        if i in (0, 6):
            r = f[0] if i == 0 else f[1]
            g = np.gradient(r) * (-1 if i == 0 else 1)
            k = np.abs(X - n) < 1.5
            V.append(float(X[k][np.argmax(g[k])]) + (0.1 if i == 0 else -0.1))
        else:
            k = np.where((np.abs(X[:-1] - n) < 2) & (np.sign(D[:-1]) != np.sign(D[1:])))[0]
            j = k[np.argmax(np.abs(D[k + 6] - D[k - 6]))]
            V.append(float(X[j] + 0.05 * D[j] / (D[j] - D[j + 1])))
    q = np.array([0, 0.5, 1, 2, 3, 4, 5])
    p, a = np.polyfit([0, 1, 2, 3, 4, 5], [V[i] for i in (0, 2, 3, 4, 5, 6)], 1)
    r = np.array(V) - (a + p * q)
    P = [round(a + p * k, 2) for k in q]
    yt, ym, yb = [round(y((P[0] + P[-1]) / 2) + d, 2) for d in (0, 1.45, 2.93)]
    f = dict(serie="scala grafica")
    n0 = len(LIN)
    for c in (yt, ym, yb):
        verso_linea("o", c, P[0], P[-1], **f)
    for x, t in zip(P, (0.95, 0.95, 0.95, 0, 0, 0, 0.95)):
        verso_linea("v", x, round(yt - t, 2), yb, **f)
    for s in LIN[n0:]:
        s["zona"] = "scala"
    SER.append(
        dict(
            nome="scala grafica",
            verso="verticale",
            scarto_rms=round(float(np.sqrt((r**2).mean())), 3),
            scarto_max=round(float(np.abs(r).max()), 3),
            pettini=[dict(origine=round(a, 3), passo=round(p, 3), numero=6)],
            origine=round(a, 3),
            passo=round(p, 3),
            unita_del_passo="1 m a 1:50",
            numero=7,
            quote=[yt, ym, yb],
            elementi=[
                dict(
                    metri=float(m),
                    posizione=x,
                    letta=round(v, 2),
                    nel_pettine=bool(abs(z) <= TOL),
                    scarto=round(float(z), 2),
                )
                for m, x, v, z in zip(q, P, V, r)
            ],
            caselle_piene=dict(fila_alta=[[0, 0.5], [1, 2], [3, 4]], fila_bassa=[[0.5, 1], [2, 3], [4, 5]]),
            nota="la fila si legge storta di 0,4 gradi nel mosaico",
        )
    )
    print("scala: passo %.3f" % p, "scarti", r.round(2), P, (yt, ym, yb))
    return (
        lambda v, c, a, b: 770 < (c if v == "v" else (a + b) / 2) < 889
        and 856 < (c if v == "o" else (a + b) / 2) < 866
    )


def picchi0(r, x0, h, dist=8):
    """like picchi, but the profile is already a contrast"""
    k, _ = find_peaks(r, height=h, distance=dist)
    o = []
    for i in k:
        j = np.arange(max(0, i - 3), min(len(r), i + 4))
        w = np.maximum(r[j], 0)
        o.append((x0 + ((w * j).sum() / w.sum() + 0.5) / 20, float(r[i])))
    return o


if __name__ == "__main__":
    T = [
        orditura(),
        monaci(),
        tettoia(),
        volta(),
        serie_coppie("travicelli sotto i coppi", 388, 877, 281.9, 283.0, 0.6, 1.5, 4.03, 281.3, 283.4)[0],
        graticcio(),
        cornici(),
        davanzali(),
        palchi(),
        riquadri(),
        veti(),
        corsi(),
        platea(),
        scala(),
        ballatoi(),
    ]
    f = "work/hv20.json" if len(sys.argv) < 2 else sys.argv[1]
    hv = json.load(open(f)) if os.path.exists(f) else []
    # the long lines of the first pass that the new channel did not find come back in, then go through the
    # same filters
    B = {
        v: np.array(
            [
                [(z["p"][1 - i] + z["q"][1 - i]) / 2, *sorted((z["p"][i], z["q"][i]))]
                for z in hv
                if z["verso"] == v
            ]
        )
        for i, v in enumerate("ov")
    }
    rie = 0
    for z in json.load(open("work/hv.json")) if len(sys.argv) < 2 else []:
        i = "ov".index(z["verso"])
        c = (z["p"][1 - i] + z["q"][1 - i]) / 2
        a, b = sorted((z["p"][i], z["q"][i]))
        q = B[z["verso"]]
        q = q[(np.abs(q[:, 0] - c) < 4) & (q[:, 2] > a) & (q[:, 1] < b)]
        m = np.zeros(int(b - a) + 2, bool)
        for _, u, w in q:
            m[max(0, int(u - a)) : max(0, int(w - a))] = True
        if b - a > 80 and m.mean() < 0.4:
            hv.append(z)
            rie += 1
    sp = []  # the verticals of the background break behind the rails of the walkways
    for z in hv:
        if z["verso"] == "v" and 745 < z["p"][0] / 10 + O[0] < 811:
            a, b = sorted((z["p"][1] / 10 + O[1], z["q"][1] / 10 + O[1]))
            I = [(a, b)]
            for u, w in PASSA:
                I = [
                    r
                    for i, j in I
                    for r in ([(i, j)] if j <= u + 0.3 or i >= w - 0.3 else [(i, u), (w, j)])
                    if r[1] - r[0] > 1.5
                ]
            if I != [(a, b)]:
                sp += [
                    dict(z, p=[z["p"][0], (i - O[1]) * 10], q=[z["q"][0], (j - O[1]) * 10], lung=(j - i) * 10)
                    for i, j in I
                ]
                continue
        sp.append(z)
    hv = sp
    minuti(hv)
    print("rientrate dalla 3A", rie)
    n = len(hv)
    ok = []
    for s in hv:
        p, q = [np.array(s[k]) / 10 + O + 0.05 for k in "pq"]
        v = s["verso"]
        i = 0 if v == "o" else 1
        a, b = sorted((p[i], q[i]))
        if not any(t(v, (p[1 - i] + q[1 - i]) / 2, a, b) for t in T):
            ok.append(s)
    json.dump(ok + LIN, open("work/hv_serie.json", "w"))
    json.dump(SER, open("vector/model/serie.json", "w"), indent=1)
    print("motore", n, "tolte", n - len(ok), "serie", len(LIN))
