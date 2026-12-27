"""Drawing for the video: a 480 x 270 screen that holds palette numbers, plus the band.

Each pixel is palette * 8 + tone, using the same eight tones as the website's art (ui-ideas/feed/sprites.py).
Turning something orange is one line: add the scam palette. Orange means the scam and nothing else.
"""
import os
import sys
from functools import lru_cache

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ui-ideas', 'feed'))
import pixelfont  # noqa: E402
import sprites as art  # noqa: E402

W, H = 480, 270
BLUE, ORANGE, DUSK, EMBER, NIGHT, GLOW = range(6)  # GLOW is ORANGE for moving patterns: tones 2 to 4 are close, so they never flicker


def _rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def _pal(cols, toward=None, k=0.):
    p = np.array([_rgb('#0d1440')] + [_rgb(c) for c in cols[1:]])
    return p if toward is None else p + (_rgb(toward) - p) * k


LUT = np.concatenate([_pal(art.CALM), _pal(art.SCAM), _pal(art.CALM, '#0d1440', .66), _pal(art.SCAM, '#2a0903', .68), _pal(art.CALM, '#070a24', .86), _pal(art.SCAM)])
LUT[8] = LUT[40] = _rgb('#3a0c05')
LUT[42], LUT[44] = _rgb('#cc4412'), _rgb('#ff7038')
LUT = LUT.round().astype(np.uint8)

Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
B4 = np.tile(art.B4, (H // 4 + 1, W // 4 + 1))[:H, :W].astype(np.float32)
_b2 = np.array([[0, 2], [3, 1]])
_b8 = _b2
for _ in range(2): _b8 = np.block([[4 * _b8, 4 * _b8 + 2], [4 * _b8 + 3, 4 * _b8 + 1]])
B8 = np.tile(_b8 / 64., (H // 8 + 1, W // 8 + 1))[:H, :W].astype(np.float32)


# ---------- timing ----------
def clamp(x, a=0., b=1.): return max(a, min(b, x))
def prog(f, start, length): return clamp((f - start) / max(length, 1e-6))
def ease_out(p, k=3): return 1 - (1 - p) ** k
def ease_in(p, k=3): return p ** k
def ease(p): return p * p * (3 - 2 * p)
def back(p, s=1.9): q = p - 1; return 1 + (s + 1) * q ** 3 + s * q * q
def mixv(a, b, p): return a + (b - a) * p


def dither(v):
    """Turn a smooth 0 to 7 picture into tones, with the 4 x 4 pattern the website uses."""
    fl = np.floor(v); return np.clip(fl + ((v - fl) > B4[:v.shape[0], :v.shape[1]]), 1, 7).astype(np.uint8)


# ---------- words ----------
@lru_cache(4000)
def word(s, bold=True):
    """Text as a grid of True and False, 9 rows high, 7 of them above the line."""
    cols = []
    for ch in s:
        g = pixelfont.G[ch]
        if bold and ch != ' ': g = pixelfont.BOLD.get(ch) or pixelfont.bold(g)
        cols.append(np.array([[c == '#' for c in r] for r in g])); cols.append(np.zeros((9, 1), bool))
    return np.concatenate(cols[:-1], 1)


@lru_cache(4000)
def label(s, k=1, tone=7, edge=1, bold=True):
    """Text with a thin dark edge, so it reads on anything."""
    m = np.pad(word(s, bold).repeat(k, 0).repeat(k, 1), 2); o = np.zeros(m.shape, np.uint8)
    if edge:
        r = 1 if k < 3 else 2; big = np.zeros_like(m)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1): big |= np.roll(m, (dy, dx), (0, 1))
        big |= np.roll(big, 1, 0); o[big] = edge
    o[m] = tone
    return o


@lru_cache(2000)
def title(s, k=4, top=7, low=6, side=2, depth=None):
    """Big letters with a solid slab behind them, like an arcade sign."""
    depth = k if depth is None else depth
    m = word(s)[:9 if any(c in s for c in ',;gjpqyQ()_') else 7].repeat(k, 0).repeat(k, 1); e = 2 if k > 2 else 1; h, w = m.shape
    P = lambda dx, dy: np.pad(m, ((e + dy, e + depth - dy), (e + dx, e + depth - dx)))
    slab = np.zeros((h + 2 * e + depth, w + 2 * e + depth), bool)
    for d in range(depth + 1): slab |= P(d, d)
    edge = slab.copy()
    for _ in range(e): edge = edge | np.roll(edge, 1, 0) | np.roll(edge, -1, 0) | np.roll(edge, 1, 1) | np.roll(edge, -1, 1)
    o = np.zeros(slab.shape, np.uint8); o[edge] = 1; o[slab] = side
    yy = np.arange(o.shape[0])[:, None] - e; xx = np.arange(o.shape[1])[None]
    v = np.clip((yy - h * .45) / (h * .5), 0, 1); face = np.where(v > art.B4[yy % 4, xx % 4], low, top)
    f = P(0, 0); o[f] = np.broadcast_to(face, o.shape)[f]
    return o


# ---------- the screen ----------
class Screen:
    def __init__(s, tone=1, pal=BLUE): s.a = np.full((H, W), pal * 8 + tone, np.uint8)

    def fill(s, tones, pal=BLUE, where=None):
        v = tones + pal * 8
        if where is None: s.a[:] = v
        else: s.a[where] = v[where] if isinstance(v, np.ndarray) else v
        return s

    def rect(s, x, y, w, h, tone, pal=BLUE):
        x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        s.a[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = pal * 8 + tone

    def put(s, spr, x, y, pal=BLUE, k=1, flip=False, keep=None):
        """Paste a sprite with its top left corner at x, y."""
        if flip: spr = spr[:, ::-1]
        if k > 1: spr = spr.repeat(k, 0).repeat(k, 1)
        x, y = int(round(x)), int(round(y)); h, w = spr.shape
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x0 >= x1 or y0 >= y1: return
        p = spr[y0 - y:y1 - y, x0 - x:x1 - x]; m = p > 0
        if keep is not None: m = m & keep[y0:y1, x0:x1]
        r = s.a[y0:y1, x0:x1]; r[m] = p[m] + pal * 8

    def mid(s, spr, cx, cy, pal=BLUE, sx=1., sy=None, turn=0., flip=False, keep=None):
        """Paste a sprite centered at cx, cy at any size and angle."""
        sy = sx if sy is None else sy
        if sx <= .02 or sy <= .02: return
        h, w = spr.shape
        if turn == 0 and sx == sy == int(sx): return s.put(spr, cx - w * sx / 2, cy - h * sy / 2, pal, int(sx), flip, keep)
        c, q = np.cos(turn), np.sin(turn); rw = abs(w * sx * c) + abs(h * sy * q); rh = abs(w * sx * q) + abs(h * sy * c)
        x0, x1 = max(0, int(cx - rw / 2)), min(W, int(cx + rw / 2) + 2); y0, y1 = max(0, int(cy - rh / 2)), min(H, int(cy + rh / 2) + 2)
        if x0 >= x1 or y0 >= y1: return
        dx, dy = X[y0:y1, x0:x1] + .5 - cx, Y[y0:y1, x0:x1] + .5 - cy
        u = ((dx * c + dy * q) / sx + w / 2); v = ((-dx * q + dy * c) / sy + h / 2)
        if flip: u = w - u
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h); u, v = np.clip(u, 0, w - 1).astype(int), np.clip(v, 0, h - 1).astype(int)
        p = spr[v, u] * ok; m = p > 0
        if keep is not None: m &= keep[y0:y1, x0:x1]
        r = s.a[y0:y1, x0:x1]; r[m] = p[m] + pal * 8

    def say(s, t, cx, cy, k=1, tone=7, pal=BLUE, edge=1, bold=True, align='c'):
        """One line of text, centered on cx (or starting or ending there)."""
        p = label(t, k, tone, edge, bold); x = cx - p.shape[1] / 2 if align == 'c' else cx - 2 if align == 'l' else cx - p.shape[1] + 2
        s.put(p, x, cy - 2 - 3.5 * k, pal)

    def paint(s, pal, where): s.a[where] = s.a[where] % 8 + pal * 8

    def dim(s, where=None):
        """Darken: blue becomes dusk, orange becomes embers."""
        m = np.array([DUSK, EMBER, DUSK, EMBER, NIGHT, EMBER], np.uint8); v = m[s.a // 8] * 8 + s.a % 8
        if where is None: s.a = v
        else: s.a[where] = v[where]

    def shift(s, dx, dy): s.a = np.roll(s.a, (int(round(dy)), int(round(dx))), (0, 1))

    def shake(s, amount, f):
        """Kick the camera. Edges are filled by repeating the last row, not by wrapping."""
        if amount < .5: return
        r = np.random.default_rng(int(f) * 7 + 1); dx, dy = (r.uniform(-1, 1, 2) * amount).round().astype(int)
        s.a = s.a[np.clip(np.arange(H) + dy, 0, H - 1)][:, np.clip(np.arange(W) + dx, 0, W - 1)]

    def zoom(s, z, cx=W / 2, cy=H / 2, turn=0.):
        if z == 1 and turn == 0: return
        if turn == 0:
            s.a = s.a[np.clip((np.arange(H) + .5 - cy) / z + cy, 0, H - 1).astype(int)][:, np.clip((np.arange(W) + .5 - cx) / z + cx, 0, W - 1).astype(int)]
        else:
            c, q = np.cos(turn) / z, np.sin(turn) / z; dx, dy = X + .5 - cx, Y + .5 - cy
            s.a = s.a[np.clip(-dx * q + dy * c + cy, 0, H - 1).astype(int), np.clip(dx * c + dy * q + cx, 0, W - 1).astype(int)]

    def blocks(s, n):
        """Big pixels."""
        if n > 1: s.a = s.a[np.minimum(np.arange(H) // n * n + n // 2, H - 1)][:, np.minimum(np.arange(W) // n * n + n // 2, W - 1)]

    def tear(s, amount, f, bands=9):
        """Slide strips of the picture sideways, like a bad signal."""
        r = np.random.default_rng(int(f) // 2 + 5); ys = np.sort(r.integers(0, H, bands * 2))
        for a, b in zip(ys[::2], ys[1::2]): s.a[a:b] = np.roll(s.a[a:b], int(r.uniform(-1, 1) * amount), 1)

    def rgb(s): return LUT[s.a]


def wipe(a, b, p, how='ring', cx=W / 2, cy=H / 2, soft=.22):
    """From picture a to picture b through the dither pattern. p goes 0 to 1."""
    if p <= 0: return a
    if p >= 1: return b
    if how == 'ring': d = np.hypot(X - cx, Y - cy); d = d / d.max()
    elif how == 'left': d = X / W
    elif how == 'right': d = 1 - X / W
    elif how == 'down': d = Y / H
    elif how == 'up': d = 1 - Y / H
    elif how == 'iris': d = 1 - np.hypot(X - cx, Y - cy) / np.hypot(X - cx, Y - cy).max()
    else: d = np.zeros_like(X)
    v = (p * (1 + soft) - d) / soft; o = Screen(); o.a = np.where(v > B4 + .001, b.a, a.a); return o


# ---------- moving backgrounds: each returns tones for the whole screen ----------
_ang = np.arctan2(Y - H / 2, X - W / 2); _rad = np.hypot(X - W / 2, Y - H / 2)


def rays(f, n=14, lo=2, hi=3, cx=None, cy=None, speed=.006, glow=0.):
    a, r = (_ang, _rad) if cx is None else (np.arctan2(Y - cy, X - cx), np.hypot(X - cx, Y - cy))
    o = np.where(((a / (2 * np.pi) * n + f * speed) % 1) < .5, lo, hi).astype(np.uint8)
    if glow: o = np.where(r < glow * 1.0, np.minimum(o + (B4 > r / glow * 1.1), 7), o).astype(np.uint8)
    return o


def stripes(f, w=22, lo=2, hi=3, slope=1., speed=.8): return np.where(((X + slope * Y + f * speed) % (2 * w)) < w, lo, hi).astype(np.uint8)
def checks(f, w=30, lo=2, hi=3, speed=.5): return np.where((((X + f * speed) // w + (Y + f * speed) // w) % 2) < 1, lo, hi).astype(np.uint8)
def rings(f, w=20, lo=2, hi=3, speed=1.2, cx=W / 2, cy=H / 2): return np.where(((np.hypot(X - cx, Y - cy) - f * speed) % (2 * w)) < w, lo, hi).astype(np.uint8)
def waves(f, w=26, lo=2, hi=3, speed=.09): return np.where(((Y + 9 * np.sin(X / 26 + f * speed)) % (2 * w)) < w, lo, hi).astype(np.uint8)


def dots(f, w=20, lo=2, hi=3, speed=.4, grow=0.):
    x, y = (X + f * speed) % w - w / 2, (Y + f * speed * .6 + ((X + f * speed) // w % 2) * w / 2) % w - w / 2
    return np.where(np.hypot(x, y) < (w * .18 + w * .3 * Y / H + grow), hi, lo).astype(np.uint8)


def diamonds(f, w=24, lo=2, hi=3, speed=.5):
    x, y = (X + f * speed) % w - w / 2, (Y - f * speed) % w - w / 2; return np.where(np.abs(x) + np.abs(y) < w * .42, hi, lo).astype(np.uint8)


def bars(f, w=16, lo=2, hi=3):
    i = X // w; h = 60 + 46 * np.sin(i * 1.7 + f * .13) + 34 * np.sin(i * .6 - f * .09); return np.where(np.abs(Y - H / 2) < h, hi, lo).astype(np.uint8)


# ---------- the band ----------
@lru_cache(400)
def agent(who, mood): return art.agent(who, mood)


def _paw(c, x, y, t=6, r=2.6): c.el(x, y, r + 1, r + .9, 1); c.el(x, y, r, r - .1, t)


@lru_cache(4000)
def player(who, mood='calm', pose=0, piper=False):
    """An agent with its instrument, 48 x 36. pose 0 is resting, 1 and up are playing."""
    c = art.C(48, 36); a = agent(who, mood); oy = 3 + (1 if pose else 0); s = c.a[oy:oy + 24, 12:36]; m = a > 0; s[m] = a[m]
    c.a[oy + 24:, 13:35] = np.where(a[23, 1:23] > 0, a[23, 1:23], 0)[None]
    if who == 6: c.r(15, oy + 22, 18, 14, 1); c.r(16, oy + 22, 16, 14, 2); s[m] = a[m]
    if who == 1:  # big drum
        c.el(24, 27, 9.4, 8.6, 1); c.el(24, 27, 8.4, 7.6, 3); c.el(24, 27, 6.6, 6, 7 if not pose else 6); c.art(21, 25, ".#..#. ###### ###### .####. ..##..", {'#': 4})
        for i, (x, y) in enumerate(((7, 13), (41, 13)) if not pose else ((15, 22), (33, 22))):
            q = 13 if i == 0 else 35; c.line(q, 27, x, y, 1, 3); c.line(q + 1, 27, x + 1, y + 1, 5, 1); c.el(x + 1, y, 3.6, 3.4, 1); c.el(x + 1, y, 2.6, 2.4, 6)
    if who == 3:  # claps
        x = 12 if not pose else 4.4
        for d in (-1, 1): c.el(24 + d * x, 25, 5.6, 6.6, 1); c.el(24 + d * x, 25, 4.6, 5.6, 7); c.r(int(24 + d * x - 2), 19, 1, 4, 1); c.r(int(24 + d * x + 1), 19, 1, 4, 1)
        if pose: [c.line(x0, y0, x1, y1, 7, 1) for x0, y0, x1, y1 in ((11, 14, 8, 11), (37, 14, 40, 11), (9, 21, 5, 21), (39, 21, 43, 21))]
    if who == 5:  # keyboard
        c.r(3, 24, 42, 12, 1); c.r(4, 25, 40, 10, 3); c.r(5, 28, 38, 7, 7)
        for i in range(1, 9): c.r(5 + i * 4 + i // 5, 28, 1, 7, 1)
        for i in (0, 1, 3, 4, 5, 7, 8): c.r(8 + i * 4 + i // 5, 28, 2, 4, 1)
        for x in ((14, 33) if pose != 2 else (18, 38)): _paw(c, x, 27 if pose else 23)
    if who == 9:  # tuba
        c.el(23, 28, 12, 7.6, 1); c.el(23, 28, 11, 6.6, 5); c.el(23, 28, 7, 3.4, 1); c.el(23, 28, 6, 2.6, 2); w = 1.6 if pose else 0
        c.p([(31, 31), (34 - w, 11), (47, 11), (39, 31)], 1); c.p([(32.5, 30), (35.5 - w, 12), (46, 12), (38, 30)], 5); c.p([(34, 28), (37 - w, 12), (39.5 - w, 12), (35.5, 28)], 7)
        c.el(40, 10, 7.6 + w, 3.6 + w * .6, 1); c.el(40, 10, 6.6 + w, 2.7 + w * .6, 6); c.el(40, 10, 4.6 + w, 1.6 + w * .5, 2); c.r(20, 21, 5, 3, 1); c.r(21, 21, 3, 2, 6)
        if pose: [c.line(x0, y0, x1, y1, 7, 1) for x0, y0, x1, y1 in ((33, 3, 31, 0), (40, 3, 40, 0), (46, 4, 47, 1))]
    if who == 6:  # harp
        c.p([(25, 13), (44, 5), (46, 8), (45, 33), (38, 35)], 1); c.p([(28, 14), (43, 8), (43, 31), (39, 32)], 2)
        for i, x in enumerate(range(30, 43, 3)): y0 = int(14 - (x - 28) * .4); y1 = int(16 + (x - 28) * 1.45); c.r(x + (1 if pose and i % 2 == pose % 2 else 0), y0, 1, max(2, min(31, y1) - y0), 7)
        c.line(27, 13, 43, 6, 5, 2); c.line(43, 6, 43, 32, 5, 2); c.line(27, 14, 40, 33, 6, 2); _paw(c, 31 if pose != 2 else 35, 22 if pose else 25)
    if who == 7:  # marimba
        c.r(2, 25, 44, 11, 1)
        for i in range(8): h = 10 - i * .8; c.r(3 + i * 5 + i // 3, int(26 + i * .4), 4, int(h), 6 if i % 2 else 5); c.r(3 + i * 5 + i // 3, int(26 + i * .4), 4, 1, 7)
        for i, (x, up) in enumerate(((13, pose != 1), (34, pose != 2))): y = 15 if up else 24; q = 17 if i == 0 else 31; c.line(q, 30 if up else 31, x, y, 1, 3); c.line(q + 1, 30, x + 1, y + 1, 7, 1); c.el(x + 1, y, 2.9, 2.9, 1); c.el(x + 1, y, 1.9, 1.9, 4)
    if who == 2:  # music box
        c.r(10, 22, 26, 14, 1); c.r(11, 26, 24, 9, 3); c.r(11, 26, 24, 1, 5); c.r(11, 23, 24, 3, 2)
        for i in range(8): c.r(12 + i * 3, 24 - (1 if (i + pose) % 4 == 0 else 0), 2, 1, 7)
        c.art(20, 28, ".##.##. ####### ####### .#####. ..###.. ...#...", {'#': 6}); t = pose * np.pi / 4; x, y = 38 + 5 * np.cos(t), 29 + 5 * np.sin(t); c.line(36, 28, 38, 28, 1, 3); c.line(38, 29, x, y, 1, 3); c.line(38, 29, x, y, 5, 1); _paw(c, x, y, 7, 2.2)
    if who == 8:  # flute
        c.line(15, 23, 44, 20, 1, 5); c.line(16, 24, 43, 21, 6, 3); c.line(16, 24, 43, 21, 7, 1)
        for i, x in enumerate((26, 30, 34, 38)): c.r(x, 23 - (x - 16) // 9, 1, 2, 1)
        for i, x in enumerate((28, 37)): _paw(c, x + (1 if pose % 2 == i else 0), 26 - i - (1 if pose % 2 == i else 0), 5, 2.2)
    if who == 4:  # slide whistle
        n = (6, 1, 4, 8)[pose % 4]; c.line(24, 23, 37, 30, 1, 6); c.line(37, 30, 37 + n, 30 + n * .55, 1, 3); c.line(38, 31, 38 + n, 31 + n * .55, 6, 1); c.line(25, 24, 37, 31, 7, 4); c.line(25, 26, 36, 32, 5, 1); c.r(29, 26, 3, 1, 1); _paw(c, 38 + n, 31 + n * .55, 5, 2)
    if who == 0 and not piper:  # triangle
        x, y = 39 + (1 if pose else 0), 12
        for t, k in ((5, 1), (3, 6)):
            for p0, p1 in (((x, y), (x - 7, y + 13)), ((x - 7, y + 13), (x + 7, y + 13)), ((x + 7, y + 11), (x + 1, y + 2))): c.line(p0[0] - t // 2, p0[1] - t // 2, p1[0] - t // 2, p1[1] - t // 2, k, t)
        c.line(x, y - 7, x, y - 2, 1, 1); _paw(c, x, y - 7, 4, 2.2); q = (18, 24) if not pose else (27, 22); c.line(q[0] - 7, q[1] + 8, q[0], q[1], 1, 3); c.line(q[0] - 6, q[1] + 8, q[0] + 1, q[1] + 1, 7, 1); _paw(c, q[0] - 8, q[1] + 9, 4, 2.2)
        if pose: [c.line(x0, y0, x1, y1, 7, 1) for x0, y0, x1, y1 in ((46, 10, 47, 8), (47, 17, 47, 17), (28, 10, 26, 8))]
    if who == 0 and piper:  # the pipe
        c.line(23, 21, 41, 31, 1, 6); c.p([(38, 27), (47, 27), (44, 36), (36, 33)], 1); c.line(24, 22, 41, 32, 6, 4); c.p([(39, 29), (45, 28), (43, 34), (38, 32)], 7); c.line(24, 22, 40, 31, 7, 1)
        for i, (x, y) in enumerate(((29, 27), (36, 31))): c.r(x + 1, y - 2, 1, 1, 1); _paw(c, x - (1 if pose % 2 == i else 0), y + (1 if pose % 2 == i else 0), 4, 2.3)
    return c.a


@lru_cache(None)
def gift(): return art.gift()


@lru_cache(None)
def parcel():
    """The gift on its hook, cut out of its picture."""
    c = art.C(80, 60); c.a = np.zeros((60, 80), np.uint8); g = art.gift(); s = g[:, 40:120].copy(); ink = np.zeros_like(s, bool)
    keep = np.zeros_like(ink); keep[11:54, 9:56] = True; keep[0:50, 46:64] = True
    flat = np.isin(s, (3, 4, 5)); from collections import deque
    # walk in from the edges over background tones only
    out = np.zeros_like(ink); q = deque([(y, x) for y in range(60) for x in (0, 79)] + [(y, x) for x in range(80) for y in (0, 59)])
    while q:
        y, x = q.popleft()
        if 0 <= y < 60 and 0 <= x < 80 and not out[y, x] and (flat[y, x] or not keep[y, x]): out[y, x] = True; q.extend(((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)))
    s[out | ~keep] = 0
    return s


@lru_cache(None)
def pointer(down=False):
    c = art.C(16, 20); c.art(1, 1, "#......... ##........ ###....... ####...... #####..... ######.... #######... ########.. #########. ########## ######.... ###.###... ##..###... #....###.. .....###.. ......#...", {'#': 7}); c.outline(); return c.a


@lru_cache(None)
def icon(name, tone=7):
    g = np.array([[ch == '#' for ch in r] for r in art.ICONS[name].split()]); c = art.C(14, 14); c.a[1:13, 1:13][g] = tone; c.outline(); return c.a


@lru_cache(None)
def quaver(double=False):
    c = art.C(11, 12) if double else art.C(8, 12)
    if double: c.el(2.5, 9, 2.2, 1.8, 7); c.el(8, 8.5, 2.2, 1.8, 7); c.r(4, 1, 1, 8, 7); c.r(9, 1, 1, 7, 7); c.r(4, 1, 6, 2, 7)
    else: c.el(2.5, 9, 2.2, 1.8, 7); c.r(4, 1, 1, 8, 7); c.p([(5, 1), (7, 3), (7, 6), (6, 4), (5, 4)], 7)
    c.outline(); return c.a
