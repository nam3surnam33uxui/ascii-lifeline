"""lifeline2.py - a line of life draws a heart, the heart wakes up, and light circles it"""
import cv2
import numpy as np

import engine

engine.set_cell(5, 10)                  # a fine ascii grid, small letters
from engine import Field, blit, pal, run, smooth

COLS, ROWS, CW, CH, ART_H = engine.COLS, engine.ROWS, engine.CW, engine.CH, engine.ART_H
NICK = "@nam3surnam33 · 2026"
BPM = 72
PERIOD = 60 / BPM                       # seconds per heartbeat
PALETTE = [(255, 214, 222), (255, 48, 84), (255, 255, 255)]
RED = [(40, 0, 10), (118, 3, 30), (208, 14, 52), (255, 66, 96), (255, 168, 184), (255, 236, 240)]
LIGHT = np.array([-0.5, -0.6, 0.65])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
KICK = np.array([0.85, 0.2, 0.45]) / np.linalg.norm([0.85, 0.2, 0.45])
S, CX, CY, ZC = 200.0, 360.0, 330.0, 0.075       # heart: px per unit, centre on screen
P_PX, U0, AMP = 117.0, 20.7, 105.0               # ecg: one beat in px, phase, height
V = P_PX / PERIOD                                # ecg scroll speed, px per second
T_TIP, T_OUT, T_TAIL = 2.6, 5.0, 5.7             # line reaches the tip, closes the heart
T_FILL0, T_FILL1, T_S, T_END = 5.0, 7.7, 8.4, 22.9
T_B = T_S + (U0 + 0.4 * P_PX + 6 * P_PX - 720) / V   # a beat lands as the ecg spike enters
WAKE = T_B - PERIOD                              # the very first beat, just after it is full
T_FIN = T_B + 10 * PERIOD                        # the big last beat, the hearts fly out
HS = 1.25                                        # px per sub-pixel of the line canvas
R_ORB = 1.5                                      # orbit radius, heart units


def heart_f(x, y, z):                           # f < 0 inside the heart (z is up)
    a = x * x + 2.25 * y * y + z * z - 1
    return a * a * a - (x * x + 0.1125 * y * y) * z ** 3


def march(X, Y, th, sc, normals=True):         # walk every ray through the heart
    xc, zc = (X - CX) / (S * sc), ZC - (Y - CY) / (S * sc)
    c, s = np.cos(th), np.sin(th)
    f = lambda d: heart_f(c * xc + s * d, -s * xc + c * d, zc)
    n_, dt = 96, 2.8 / 96
    d0 = np.full(X.shape, -1.4)
    hit, got = np.zeros(X.shape, bool), np.zeros(X.shape, bool)
    depth, leave, prev = np.zeros(X.shape), np.zeros(X.shape), f(d0)
    for k in range(n_):
        d1 = d0 + dt
        cur = f(d1)
        cross = ~hit & (prev > 0) & (cur <= 0)              # the ray goes in
        out = hit & ~got & (prev <= 0) & (cur > 0)          # and comes out
        depth = np.where(cross, d0 + dt * prev / (prev - cur + 1e-12), depth)
        leave = np.where(out, d0 - dt * prev / (cur - prev + 1e-12), leave)
        hit |= cross
        got |= out
        d0, prev = d1, cur
    if not normals:
        return hit, None, depth, None, zc
    xo, yo = c * xc + s * depth, -s * xc + c * depth       # hit points in the heart's own frame
    e = 0.004
    g = np.stack([heart_f(xo + e, yo, zc) - heart_f(xo - e, yo, zc),
                  heart_f(xo, yo + e, zc) - heart_f(xo, yo - e, zc),
                  heart_f(xo, yo, zc + e) - heart_f(xo, yo, zc - e)], -1)
    n = np.stack([c * g[:, 0] - s * g[:, 1], s * g[:, 0] + c * g[:, 1], g[:, 2]], -1)
    thick = np.where(got, leave - depth, 0.2)
    return hit, n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12), depth, thick, zc


def contour():                                  # the heart's silhouette, as one loop of points
    xs, ys = np.arange(CX - 300, CX + 300, 2.0), np.arange(CY - 300, CY + 300, 2.0)
    X, Y = np.meshgrid(xs, ys)
    hit = march(X.ravel(), Y.ravel(), 0.0, 1.0, normals=False)[0]
    mask = hit.reshape(X.shape).astype(np.uint8)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = max(cs, key=len)[:, 0, :].astype(float) * 2.0 + [xs[0], ys[0]]
    p = np.roll(p, -int(p[:, 1].argmax()), axis=0)          # start at the tip
    k = np.ones(7) / 7
    p = np.stack([np.convolve(np.r_[p[-3:, i], p[:, i], p[:3, i]], k, "valid") for i in range(2)], 1)
    p = np.r_[p, p[:1]]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.linspace(0, d[-1], 700)                          # equal steps along the line
    return np.stack([np.interp(u, d, p[:, 0]), np.interp(u, d, p[:, 1])], 1)


CONTOUR = contour()
X_TIP, Y0 = CONTOUR[0]                          # the ecg baseline runs through the tip
Y_TOP = CONTOUR[:, 1].min()
G0, G1 = int((CX - 280) / CW), int((CX + 280) / CW)           # cells the heart can reach
H0, H1 = int((CY - 290) / CH), int((CY + 290) / CH)
SX, SY = np.meshgrid((np.arange(G0 * 2, G1 * 2) + 0.5) * CW / 2,
                     (np.arange(H0 * 2, H1 * 2) + 0.5) * CH / 2)
HEART = np.array([[16 * np.sin(a) ** 3, -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a)
                                          - np.cos(4 * a))] for a in np.linspace(0, 2 * np.pi, 60)]) / 32
MINI = np.random.default_rng(11).random((34, 6))
EMBER = np.random.default_rng(21).random((90, 5))
BURST = np.random.default_rng(5).random((140, 4))
NOISE = np.random.default_rng(3).random((ROWS, COLS))
ORBITS = [(0.9, 0.0, (0.9, 0.31, 0.0), (0.0, 0.0, 0.0, 0.5)),          # speed, start, swing, lean
          (-0.75, 1.3, (0.9, 0.27, 1.0), (0.0, 0.0, 0.0, -0.5)),
          (0.6, 2.6, (0.3, 0.10, 0.0), (0.45, 0.23, 2.0, 0.55))]
TT = np.linspace(0, 1, 400)


def lubdub(t):                                  # the two soft knocks of one beat
    ph = ((t - T_B) / PERIOD) % 1.0
    return float(np.exp(-((ph - 0.03) / 0.045) ** 2) + 0.55 * np.exp(-((ph - 0.30) / 0.055) ** 2))


def vigor(t):                                   # how strongly it beats: silent, then alive
    return float(smooth((t - WAKE + 0.06) / 0.1)) * (0.6 + 0.4 * float(smooth((t - 9.0) / 2.5)))


def ecg_y(u):                                   # one heartbeat: P, Q, R, S, T
    ph = ((u - U0) / P_PX) % 1.0
    g = lambda c, w: np.exp(-((ph - c) / w) ** 2)
    return 0.12 * g(.18, .05) - 0.12 * g(.35, .012) + g(.40, .012) - 0.3 * g(.45, .016) + 0.2 * g(.70, .07)


def angle(t):                                   # one slow turn, then a gentle sway
    turn = 2 * np.pi * smooth((t - 8.6) / 7.0)
    return turn + 0.5 * np.sin(0.8 * (t - 15.6)) * smooth((t - 15.6) / 1.2)


def canvas():
    return np.zeros((int(ART_H / HS), int(720 / HS)), np.float32)


def stroke(cv, pts, val, th=3, closed=False):
    p = (np.asarray(pts) / HS * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(cv, [p], closed, float(val), th, cv2.LINE_8, 4)


def solid(cv, pts, val):
    cv2.fillPoly(cv, [(np.asarray(pts) / HS * 16).astype(np.int32).reshape(-1, 1, 2)], float(val),
                 cv2.LINE_8, 4)


def dot(cv, x, y, r, val):
    cv2.circle(cv, (int(x / HS * 16), int(y / HS * 16)), int(r * 16), float(val), -1, cv2.LINE_8, 4)


def cells(cv):                                  # line canvas -> one value per letter cell
    return np.clip(cv2.resize(cv, (COLS, ROWS), interpolation=cv2.INTER_AREA) * 2.6, 0, 1)


def over(lum, rgb, l, color):                   # paint a layer on top
    a = np.clip(1.5 * l, 0, 1)[..., None]
    return np.maximum(lum, l), rgb * (1 - a) + np.asarray(color) * a


def shade3(n, thick, zc, t):                    # polished glass: window light, inner glow, a wave
    nv = np.clip(-n[:, 1], 0, 1)
    dif = np.clip(n @ LIGHT, 0, 1)
    r = -2 * n[:, 1:2] * n + [0, 1, 0]                       # where the view ray bounces to
    toward = smooth(-r[:, 1] * 3)                            # only lights in front of the heart
    win = smooth(1 - np.abs(r[:, 0] + 0.5) / 0.3) * smooth(1 - np.abs(r[:, 2] - 0.5) / 0.55) * toward
    lamp = smooth(1 - np.linalg.norm(r - [0.6, -0.55, -0.35], axis=1) / 0.32)
    rim = (1 - nv) ** 2.6 * (0.4 + 0.6 * np.clip(n @ KICK, 0, 1))
    inner = np.exp(-thick * 1.8)                             # thin parts let the light through
    ph = ((t - T_B) / PERIOD) % 1.0 * PERIOD                 # seconds since the last beat
    band = np.exp(-((zc - (1.35 - 3.6 * ph)) / 0.2) ** 2) * np.exp(-ph * 2.2) * vigor(t)
    lum = np.clip(0.17 + 0.42 * dif ** 0.9 + 0.26 * rim + 0.22 * inner + 0.3 * band, 0, 1)
    shine = 0.3 * win + 0.22 * lamp
    rgb = pal(RED, lum * 0.82) + shine[:, None] * [1.0, 0.9, 0.93] + 0.35 * band[:, None] * [1.0, 0.42, 0.5]
    return np.clip(lum + 0.7 * shine, 0, 1), np.clip(rgb, 0, 1)


def heart(t):                                   # the 3D heart, filled up from the tip like a glass
    fa = smooth((t - T_FILL0) / (T_FILL1 - T_FILL0))
    if fa <= 0:
        return None
    v = vigor(t)
    sc = (1 + 0.075 * lubdub(t) * v + 0.07 * np.exp(-((t - WAKE - 0.05) / 0.12) ** 2)
          + 0.06 * np.exp(-((t - T_FIN - 0.05) / 0.14) ** 2))
    hit, n, depth, thick, zc = march(SX.ravel(), SY.ravel(), angle(t), sc)
    lum, rgb = shade3(n, thick, zc, t)
    lum = lum * (1 + 0.14 * lubdub(t) * v)
    level = Y0 + 20 - fa * (Y0 - Y_TOP + 50) + 7 * np.sin(np.pi * fa) * np.sin(SX.ravel() * 0.06 + t * 7)
    vis = hit & (SY.ravel() >= level)
    edge = vis & (SY.ravel() < level + 9) & (fa < 1)       # a bright line where the scarlet ends
    lum, rgb = np.where(edge, 1.0, lum), np.where(edge[:, None], [1.0, 0.8, 0.84], rgb)
    lum, rgb = np.where(vis, np.clip(lum, 0, 1), 0), np.where(vis[:, None], rgb, 0)
    sh = (H1 - H0, 2, G1 - G0, 2)
    cl, cr, cv = lum.reshape(sh), rgb.reshape(sh + (3,)), vis.reshape(sh)
    w = cv.sum((1, 3))
    out_l, out_r, dep = np.zeros((ROWS, COLS)), np.zeros((ROWS, COLS, 3)), np.full((ROWS, COLS), 9.0)
    out_l[H0:H1, G0:G1] = cl.sum((1, 3)) / 4
    out_r[H0:H1, G0:G1] = (cr.sum((1, 3))) / np.maximum(w, 1)[..., None]
    dep[H0:H1, G0:G1] = np.where(vis, depth, 9.0).reshape(sh).min((1, 3))
    out_l = out_l + 0.07 * (NOISE - 0.5) * (out_l > 0)       # break up the scan lines
    return np.where(out_l > 0, 0.14 + 0.86 * out_l, 0), out_r, dep


def rings(t):                                   # heart-shaped ripples sent out by every beat
    cv, c = canvas(), np.array([CX, CY])
    a = t - T_OUT                                            # the closed outline sends one out
    if 0 < a < 1.5:
        stroke(cv, c + (CONTOUR - c) * (1.0 + 0.55 * a ** 0.75), 0.9 * (1 - a / 1.5) ** 1.5, 3)
    k0 = int(np.floor((t - T_B) / PERIOD))
    for k in range(k0 - 2, k0 + 1):
        a = t - (T_B + PERIOD * (k + 0.03))
        if k >= -1 and 0 < a < 1.9:
            big = 1.5 if k in (-1, 10) else 1.0                # the first and the last beat are loudest
            v = min(1.0, 0.95 * big * (1 - a / 1.9) ** 1.7)
            stroke(cv, c + (CONTOUR - c) * (1.1 + 0.95 * big ** 0.5 * a ** 0.8), v, 3 if big > 1 else 2)
    return cv


def boost(t):                                   # extra turning once the hearts fly
    x = max(0.0, (t - T_FIN) / 1.5)
    return 1.5 * (x ** 3 - x ** 4 / 2) if x <= 1 else 1.5 * (0.5 + x - 1)


def orbits(t, dep):                             # rings of light, behind and in front of the heart
    warm, pale, heads = canvas(), canvas(), []
    grow = float(smooth((t - 8.6) / 1.8))
    if grow <= 0:
        return warm, pale, heads
    for j, (w, a0, (ba, bf, bp), (ga, gf, gp, gb)) in enumerate(ORBITS):
        n = int(8 + 82 * grow)
        k = np.arange(n)
        aa = a0 + w * (t + 0.9 * boost(t)) - np.sign(w) * 0.045 * k      # the tail trails behind
        x0, z0 = R_ORB * np.cos(aa), R_ORB * np.sin(aa)                    # a ring facing us ...
        beta, gam = ba * np.sin(bf * t + bp), gb + ga * np.sin(gf * t + gp)
        x1, y1 = x0 * np.cos(beta), x0 * np.sin(beta)                      # ... swung and leaned,
        xs, ys, z2 = x1, y1 * np.cos(gam) - z0 * np.sin(gam), y1 * np.sin(gam) + z0 * np.cos(gam)
        X, Y = CX + S * xs, CY - S * z2
        for i in k[::-1]:
            r_, c_ = int(Y[i] // CH), int(X[i] // CW)
            if not (0 <= r_ < ROWS and 0 <= c_ < COLS) or ys[i] > dep[r_, c_] - 0.02:
                continue                                             # hidden behind the heart
            fall = (1 - i / n) ** 1.3
            near = 0.7 + 0.3 * (1 - (ys[i] + R_ORB) / (2 * R_ORB))
            dot(pale if j == 1 else warm, X[i], Y[i], (1.2 + 2.1 * fall) * (1.25 - 0.4 * (ys[i] / R_ORB)),
                min(1.0, fall * near))
            if i == 0:
                heads.append((X[i], Y[i]))
    return warm, pale, heads


def ecg(t):                                     # the line of life, and the heart it draws
    cv, head = canvas(), None
    off = V * max(0.0, t - T_S)
    if t < T_TIP:
        x1 = X_TIP * np.clip((t - 0.3) / (T_TIP - 0.3), 0, 1)
    elif t < T_TAIL:
        x1 = X_TIP + (720 - X_TIP) * smooth((t - T_OUT) / (T_TAIL - T_OUT))
    else:
        x1 = 720.0
    xs = np.arange(0, x1 + 1, 1.0)
    if len(xs) > 2:
        stroke(cv, np.stack([xs, Y0 - AMP * ecg_y(xs + off)], 1), 0.9, 2)
        head = (xs[-1], Y0 - AMP * float(ecg_y(xs[-1] + off)))
    n = int(smooth((t - T_TIP) / (T_OUT - T_TIP)) * len(CONTOUR))
    out = np.zeros_like(cv)
    if n > 2:
        for i in range(0, n, 70):                          # newest part brightest
            stroke(out, CONTOUR[i:min(i + 71, n)], 0.55 + 0.45 * i / n, 3)
        head = tuple(CONTOUR[n - 1])
    keep = 1 - smooth((t - 7.6) / 1.6)                     # the outline hands over to the glass
    return cv, out * keep, head, n / len(CONTOUR)


def minis(t):                                   # tiny hearts, shaded in letters, floating up
    warm, pale, cnt = canvas(), canvas(), 0
    for i, (a, b, c_, d, e, f) in enumerate(MINI):
        age = t - (T_FIN + 0.14 * i + 0.1 * a)
        if age < 0 or age > 5.2:
            continue
        x = CX + (b - 0.5) * 300 + 26 * np.sin(1.2 * age + 6 * c_) + (b - 0.5) * 110 * age
        y = CY + (d - 0.5) * 160 - (50 + 70 * e) * age
        v = smooth(age / 0.5) * smooth((5.2 - age) / 1.4)
        w = 16 + 40 * f
        solid(warm if i % 4 else pale, np.array([x, y]) + HEART * w, 0.22 + 0.3 * v)
        cnt += v > 0.2
    return warm, pale, cnt


def glow(t, head, heads):                       # aura, embers, sparks, bright pen
    img = np.zeros((ART_H, 720, 3), np.float32)
    amp = smooth((t - 6.0) / 2.0)
    blit(img, CX, CY, 260, np.array([1.0, 0.03, 0.16]) * (0.09 + 0.1 * lubdub(t)) * amp)
    for t0, big in ((WAKE, 0.16), (T_FIN, 0.14)):             # a flash when it wakes, and at the end
        if t > t0:
            blit(img, CX, CY, 300, np.array([1.0, 0.3, 0.45]) * big * np.exp(-(t - t0) * 3.5))
    for k in range(30):
        r = np.random.default_rng(300 + k)
        y = ART_H + 20 - (t * (12 + 28 * r.random()) + 760 * r.random()) % 760
        x = 360 + (r.random() - 0.5) * 660 + 16 * np.sin(t * (0.6 + r.random()) + 7 * r.random())
        tw = 0.5 + 0.5 * np.sin(t * (1 + 2 * r.random()) + 6 * r.random())
        blit(img, x, y, 1.6, np.array([1.0, 0.7, 0.8]) * 0.5 * tw * float(smooth(t / 1.5)))
    if T_TIP < t < T_OUT + 1.4:                              # embers fall off the drawing line
        for i, (a, b, c_, d, e) in enumerate(EMBER):
            f = (i + a) / len(EMBER)
            age = t - (T_TIP + (T_OUT - T_TIP) * np.interp(f, smooth(TT), TT))
            if 0 < age < 1.3:
                x0, y0 = CONTOUR[int(f * (len(CONTOUR) - 1))]
                v = 22 + 48 * c_
                x, y = x0 + np.cos(6.28 * b) * v * age, y0 + np.sin(6.28 * b) * v * age + 36 * age ** 2 - 16 * age
                blit(img, x, y, 1.7 + 1.5 * d, np.array([1.0, 0.55 + 0.3 * e, 0.6]) * (1 - age / 1.3) ** 1.5)
    age = t - T_FIN - 0.03
    if 0 < age < 2.4:                                        # the last beat throws sparks outward
        for a, b, c_, d in BURST:
            sp = 150 + 330 * b
            x = CX + np.cos(6.28 * a) * sp * (1 - np.exp(-1.7 * age)) / 1.7
            y = CY + np.sin(6.28 * a) * sp * (1 - np.exp(-1.7 * age)) / 1.7 + 22 * age ** 2
            blit(img, x, y, 1.6 + 1.6 * d, np.array([1.0, 0.55 + 0.4 * c_, 0.7]) * np.exp(-age / 1.1))
    for hx, hy in heads:
        blit(img, hx, hy, 8, np.array([1.0, 0.8, 0.88]) * 0.55 * float(smooth((t - 8.6) / 1.5)))
    if head is not None and t < T_TAIL + 0.3:
        blit(img, head[0], head[1], 16, np.array([1.0, 0.95, 0.95]) * 0.9)
    return img


def render(t):
    lum, rgb, dep = np.zeros((ROWS, COLS)), np.zeros((ROWS, COLS, 3)), np.full((ROWS, COLS), 9.0)
    h = heart(t)
    if h is not None:
        lum, rgb, dep = h
    line, outline, head, p = ecg(t)
    lum, rgb = over(lum, rgb, cells(rings(t)), (1.0, 0.36, 0.5))
    ow, op, heads = orbits(t, dep)
    lum, rgb = over(lum, rgb, cells(ow), (1.0, 0.5, 0.64))
    lum, rgb = over(lum, rgb, cells(op), (1.0, 0.88, 0.92))
    warm, pale, n_minis = minis(t)
    lum, rgb = over(lum, rgb, cells(warm), (1.0, 0.36, 0.52))
    lum, rgb = over(lum, rgb, cells(pale), (1.0, 0.8, 0.86))
    lum, rgb = over(lum, rgb, cells(outline), (1.0, 0.3, 0.45))
    lum, rgb = over(lum, rgb, cells(line), (1.0, 0.74, 0.8))
    body = cv2.resize((rgb * lum[..., None]).astype(np.float32), (COLS * CW, ROWS * CH),
                      interpolation=cv2.INTER_LINEAR)         # a soft painted body under the letters
    fade = float(1 - smooth((t - T_END) / 0.9))               # everything dims, so it can loop
    f = Field(lum * (lum >= 0.07) * fade, rgb, None, (glow(t, head, heads) + 0.13 * body) * fade, calm=True)
    f.info = dict(p=p, n=n_minis, beats=max(0, int((t - T_B) / PERIOD) + 1),
                  deg=int(np.degrees(angle(t))) % 360, level=smooth((t - T_FILL0) / (T_FILL1 - T_FILL0)))
    return f


def line(t, u):                                 # the line of life draws a heart
    f = render(t)
    f.stats = dict(trace=f"{f.info['p']:.0%}", bpm=BPM, beats=0)
    return f


def fill(t, u):                                 # scarlet rises into it, and it wakes
    f = render(t)
    f.stats = dict(level=f"{f.info['level']:.0%}", bpm=BPM, beats=f.info["beats"])
    return f


def beat(t, u):                                 # it turns, it beats, light circles it
    f = render(t)
    f.stats = dict(bpm=BPM, beats=f.info["beats"], angle=f"{f.info['deg']}°")
    return f


def release(t, u):                              # the last beat, and little hearts fly away
    f = render(t)
    f.stats = dict(hearts=f.info["n"], bpm=BPM, beats=f.info["beats"])
    return f


line.walk, fill.walk = ["ecg_y", "ecg"], ["heart_f", "march"]
beat.walk, release.walk = ["shade3", "orbits"], ["minis"]
SCENES = [(line, 5.2), (fill, 3.2), (beat, T_FIN - 8.4), (release, 23.8 - T_FIN)]
if __name__ == "__main__":
    run(__file__, SCENES, NICK, PALETTE)
