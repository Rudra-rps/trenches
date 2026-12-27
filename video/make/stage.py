"""The set and the actors: the town, the sheet of music, speech bubbles and moving words."""
from bisect import bisect_right
from functools import lru_cache

import numpy as np

from draw import B4, BLUE, DUSK, EMBER, H, NIGHT, ORANGE, W, X, Y, Screen, agent, art, back, clamp, ease, ease_out, label, player, prog, quaver, title, word
from song import ALL, BEAT, BRAMBLE, CLOVER, DIGBY, DOT, FLIP, MARLOW, NAMES, NOTES, PIP, QUILL, ROLY, SORREL, VIX, at, flipped

# ---------- who is playing right now ----------
QUIET = {'vox', 'shake', 'chat', 'ohat'}
ON = [[n for n in NOTES if n.who == w and n.voice not in QUIET and n.t >= at(4)] for w in range(10)]
STARTS = [[n.t for n in ns] for ns in ON]


def last(w, f):
    """Frames since this agent's last note, how many it has played, and the note."""
    i = bisect_right(STARTS[w], f + .5) - 1
    return (f - STARTS[w][i], i, ON[w][i]) if i >= 0 else (999, 0, None)


def pulse(f, every=BEAT, fade=6.): return float(np.exp(-(f % every) / fade))


def act(w, f, mood=None, orange=None):
    age, i, n = last(w, f); o = flipped(w, f) if orange is None else orange; long = n.d if n else 1
    busy = age < (clamp(long * .85, 5, 40) if w in (DOT, ROLY, PIP) else 6)
    if w == CLOVER: pose = int(f / 3.4) % 8 if age < 30 else i % 8
    elif w == PIP: pose = 1 + int(clamp(age / max(long, 1)) * 2.99) if busy else 0
    else: pose = 1 + i % 2 if busy else 0
    if mood is None: mood = ('villain' if w == VIX else 'clicked') if o else 'shared' if busy and w not in (DOT, ROLY, VIX) else 'calm'
    return player(w, mood, pose, w == VIX and o), float(np.exp(-age / 3.6))


def actor(s, w, cx, by, k, f, mood=None, pal=None, hop=0., turn=0., keep=None, flip=False):
    """An agent and its instrument, standing on by, squashing a little on every note it plays."""
    o = flipped(w, f) if pal is None else pal in (ORANGE, EMBER)
    spr, sq = act(w, f, mood, o); pal = pal if pal is not None else ORANGE if o else BLUE
    if sq < .12 and turn == 0 and k == int(k): return s.put(spr, cx - 24 * k, by - 36 * k - hop, pal, int(k), flip, keep)
    sx, sy = k * (1 + .07 * sq), k * (1 - .1 * sq)
    s.mid(spr, cx, by - 18 * sy - hop, pal, sx, sy, turn, flip, keep)


def face(s, w, cx, cy, k, mood='calm', pal=BLUE, turn=0.): s.mid(agent(w, mood), cx, cy, pal, k, turn=turn)


# ---------- words ----------
@lru_cache(4000)
def letters(text):
    out, x = [], 0
    for ch in text: w = word(ch).shape[1]; out.append((ch, x, w)); x += w + 1
    return out, x - 1


def pop(s, text, cx, cy, k, f, t0, pal=BLUE, each=.9, hop=0., wave=0., **kw):
    """Big letters that spring up one after another. hop makes them jump on the beat."""
    ls, tw = letters(text); e = 2 if k > 2 else 1
    for i, (ch, x, w) in enumerate(ls):
        p = prog(f, t0 + i * each, 6)
        if ch == ' ' or p <= 0: continue
        spr = title(ch, k, **kw); lift = hop * max(0., np.sin((f - t0) / BEAT * np.pi * 2 - i * .55)) + wave * np.sin(f * .16 - i * .6)
        px, py = cx + (x - tw / 2) * k - e + spr.shape[1] / 2, cy - 3.5 * k - e + spr.shape[0] / 2 - lift + (1 - p) * k * 4
        if p >= 1: s.put(spr, px - spr.shape[1] / 2, py - spr.shape[0] / 2, pal)
        else: s.mid(spr, px, py, pal, max(.1, back(p)))


def slam(s, text, cx, cy, k, f, t0, pal=BLUE, turn=0., big=2.6, **kw):
    """A whole line that drops onto the screen in five frames."""
    p = prog(f, t0, 5)
    if f < t0: return
    s.mid(title(text, k, **kw), cx, cy, pal, big + (1 - big) * p ** 2 if p < 1 else 1, turn=turn)


def hit(f, t0, size=7., fade=5.):
    """How hard the camera should shake t frames after something lands."""
    return size * float(np.exp(-(f - t0) / fade)) if f >= t0 else 0.


def tag(s, text, cx, cy, k=1, pal=BLUE, tone=7, bg=1, align='c'):
    """Small print on a solid strip."""
    p = label(text, k, tone, 0); w, h = p.shape[1] + 6 * k, 7 * k + 6 * k; x = cx - w / 2 if align == 'c' else cx if align == 'l' else cx - w
    s.rect(x, cy - h / 2, w, h, bg, pal); s.put(p, x + 3 * k, cy - h / 2 + 3 * k - 2, pal)


def bubble(s, x, y, w, h, tail, pal=BLUE, grow=1.):
    """White speech bubble. tail is the point it comes from."""
    if grow < 1: cx, cy = tail; x, y, w, h = cx + (x - cx) * grow, cy + (y - cy) * grow, w * grow, h * grow
    x, y, w, h = int(x), int(y), int(max(6, w)), int(max(6, h)); tx, ty = tail; bx = clamp(tx, x + 26, x + w - 26); by = clamp(ty, y + 12, y + h - 12)
    for t, g in ((1, 0), (7, 3)):
        if ty > y + h or ty < y:  # tail from the top or bottom edge
            edge = y + h - 4 if ty > y else y + 4; n = abs(ty - edge)
            for i in range(int(n) - g): q = i / n; ww = (1 - q) * 13 - g * .8; yy = edge + (i if ty > y else -i); s.rect(bx + (tx - bx) * q - ww, yy, 2 * ww, 1, t, pal)
        else:
            edge = x + 4 if tx < x else x + w - 4; n = abs(tx - edge)
            for i in range(int(n) - g): q = i / n; ww = (1 - q) * 11 - g * .8; xx = edge + (i if tx > x else -i); s.rect(xx, by + (ty - by) * q - ww, 1, 2 * ww, t, pal)
        s.rect(x + g + 3, y + g, w - 2 * g - 6, h - 2 * g, t, pal); s.rect(x + g, y + g + 3, w - 2 * g, h - 2 * g - 6, t, pal)


def typed(s, rows, x, y, k, n, pal=BLUE, tone=1, step=None, caret=True, f=0):
    """The first n letters of some rows of text."""
    step = step or 11 * k
    for i, r in enumerate(rows):
        part = r[:max(0, int(n))]; n -= len(r) + 1
        if part: p = label(part, k, tone, 0); s.put(p, x - 2, y + i * step - 2, pal)
        if caret and 0 <= n + len(r) + 1 <= len(r) and f % 16 < 10: s.rect(x + (word(part).shape[1] + 2 if part else 0) * k, y + i * step - k, 2 * k, 9 * k, 3, pal)


# ---------- the town ----------
POS = {DIGBY: (0, 0), BRAMBLE: (1, 0), VIX: (2, 0), MARLOW: (3, 0), QUILL: (4, 0), ROLY: (0, 1), PIP: (1, 1), CLOVER: (2, 1), SORREL: (3, 1), DOT: (4, 1)}


def spot(w): c, r = POS[w]; return c * 96 + 48, 128 + r * 80  # where this agent stands on the town screen


@lru_cache(None)
def town_art():
    """The town cut open: sky, grass and ten rooms, drawn at half size so its pixels match the actors."""
    c = art.C(240, 135); c.grad(0, 24, 1.3, 4.6); art.stars(c, 5, 34, 15, 7); art.moon(c, 206, 9, 6); art.cloud(c, 40, 9, 5); art.cloud(c, 140, 6, 4)
    art.hill(c, 19, 3, 17, .4, 3); art.hill(c, 23, 2, 23, 2, 2); top = 26 + np.round(.8 * np.sin(c.x / 9)); c.put(c.y >= top, 2); c.put((c.y >= top) & (c.y < top + 2), 3); c.put(c.y == top, 1)
    r = np.random.default_rng(3)
    for x in range(1, 240, 3): y = int(top[0, x]); c.r(x, y - int(r.integers(1, 4)), 1, 3, 1 if x % 2 else 3)
    for x, h in ((22, 9), (118, 8), (168, 10)):  # little houses and a tree
        c.r(x, 26 - h, 15, h, 1); c.r(x + 1, 27 - h, 13, h, 5); c.p([(x - 2, 27 - h), (x + 7.5, 19 - h), (x + 17, 27 - h)], 1); c.p([(x + .5, 26 - h), (x + 7.5, 20.5 - h), (x + 14.5, 26 - h)], 3); c.r(x + 3, 29 - h, 3, 3, 7); c.r(x + 9, 29 - h, 3, h, 1)
    c.put(c.y > 109 + np.round(1.6 * np.sin(c.x / 17)), 1)
    for _ in range(130): x, y = int(r.integers(0, 240)), int(r.integers(29, 135)); t = c.a[y, x]; c.r(x, y, int(r.integers(1, 4)), 1, 3 if t == 2 else 2)
    for x, y in ((20, 121), (92, 126), (150, 119), (221, 127)): c.el(x, y, 4, 2.4, 2); c.el(x, y - .5, 2.6, 1.3, 4)
    for w, (i, j) in POS.items():
        x, y = i * 48 + 1, 27 + j * 40; c.r(x, y, 46, 38, 1); c.r(x + 1, y + 1, 44, 36, 5); c.put((c.x > x) & (c.x < x + 45) & (c.y > y) & (c.y < y + 32) & (((c.x - x - 22) / 19) ** 2 + ((c.y - y - 7) / 17) ** 2 < 1), 6)
        c.r(x + 1, y + 33, 44, 4, 4); c.r(x + 1, y + 32, 44, 1, 1)
        c.r(x + 22, y + 1, 1, 3, 1); c.r(x + 20, y + 4, 5, 2, 1); c.r(x + 21, y + 6, 3, 1, 7)
        if i % 2: c.r(x + 3, y + 10, 8, 7, 1); c.r(x + 4, y + 11, 6, 5, 7); c.p([(x + 4, y + 16), (x + 7, y + 12), (x + 10, y + 16)], 4)
        else: c.r(x + 34, y + 9, 9, 1, 1); [c.r(x + 35 + q * 2, y + 6 + q % 2, 1, 3 - q % 2, (3, 1, 2, 4)[q]) for q in range(4)]
    for j in (0, 1):  # doorways between the rooms
        for i in range(4): c.r(i * 48 + 46, 27 + j * 40 + 22, 4, 11, 1); c.r(i * 48 + 46, 27 + j * 40 + 23, 4, 9, 4)
    for i in (0, 2, 4): c.r(i * 48 + 7, 64, 7, 4, 1); [c.r(i * 48 + 8, 64 + q * 2, 5, 1, 6) for q in range(2)]
    return c.a.repeat(2, 0).repeat(2, 1)


def _room(w): c, r = POS[w]; return slice(56 + r * 80, 128 + r * 80), slice(c * 96 + 4, c * 96 + 92)


@lru_cache(None)
def _floating(w):
    """Notes worth drawing above an agent: not more often than every 13 frames."""
    out, prev = [], -99
    for n in ON[w]:
        if n.t - prev >= 13: out.append((n.t, n.scam)); prev = n.t
    return out


def town(f, here=ALL, dark=(), names=True, notes=True, fresh=None, moods=None, bg=BLUE):
    """The whole town at frame f. Agents outside `here` have left, and their lights are off."""
    s = Screen(); s.fill(town_art(), bg)
    for w in POS:
        ys, xs = _room(w); r = s.a[ys, xs]; o = fresh if fresh is not None else flipped(w, f)
        if w not in here or w in dark: s.a[ys, xs] = r % 8 + NIGHT * 8; continue
        if o:
            p = prog(f, FLIP[w], 12); cy, cx = (ys.start + ys.stop) / 2, (xs.start + xs.stop) / 2; d = np.hypot(X[ys, xs] - cx, Y[ys, xs] - cy) / 58
            m = (p * 1.4 - d) / .4 > B4[ys, xs]; r[m] = r[m] % 8 + ORANGE * 8
    if notes:
        for w in here:
            for t, scam in _floating(w):
                age = f - t
                if 0 <= age < 40: x, y = spot(w); i = int(t) % 3; s.put(quaver(i == 1), x - 34 + i * 26 + 5 * np.sin(age * .16 + i), y - 58 - age * .9, ORANGE if scam else BLUE, 2 if age < 30 else 1)
    for w in here:
        x, y = spot(w); actor(s, w, x, y, 2, f, mood=(moods or {}).get(w), pal=ORANGE if (fresh if fresh is not None else flipped(w, f)) else BLUE)
    if names:
        for w in here: x, y = spot(w); tag(s, NAMES[w].upper(), x - 43, y - 66, 1, ORANGE if (fresh if fresh is not None else flipped(w, f)) else BLUE, align='l')
    return s


# ---------- the sheet of music: one line per agent, and you can see what is coming ----------
ORDER = [VIX, DIGBY, QUILL, BRAMBLE, MARLOW, DOT, PIP, ROLY, CLOVER, SORREL]
ROWS = dict(boom=5, kick=5, rim=-5, clap=-5, ohat=-1, shake=-1, chat=3, triangle=0, whistle=0)
SHEET = []
for _w in range(10):
    ns = [n for n in NOTES if n.who == _w and n.voice != 'vox']; low = [min(n.m) if isinstance(n.m, tuple) else n.m for n in ns if n.voice not in ROWS]; a, b = (min(low), max(low)) if low else (0, 1)
    SHEET.append([(n.t, n.d, ROWS[n.voice] if n.voice in ROWS else 7 - 14 * (((min(n.m) if isinstance(n.m, tuple) else n.m) - a) / max(1, b - a)), n.scam, isinstance(n.m, tuple) and n.voice != 'whistle', n.voice) for n in ns])


def sheet(now, speed=2.3, head=92, intro=1., faces=True, tint=None):
    """tint: palette for an agent's line at the playhead (defaults to whoever has switched)."""
    s = Screen()
    for i, w in enumerate(ORDER):
        y = i * 27; o = (flipped(w, now) if tint is None else tint(w)); pal = ORANGE if o else BLUE; dark = EMBER if o else DUSK; q = ease_out(clamp(intro * 1.9 - i * .09)); off = int((1 - q) * (W + 30))
        if off >= W: continue
        s.rect(off, y, W, 27, 3 if i % 2 else 2, dark); s.rect(off, y + 26, W, 1, 1, dark)
        for b in range(int((now - head / speed) // BEAT), int((now + (W - head) / speed) // BEAT) + 1):
            s.rect(off + head + (b * BEAT - now) * speed, y, 1, 26, 1 if b % 4 else 4, dark)
        for t, d, dy, scam, thick, voice in SHEET[w]:
            x = head + (t - now) * speed; ww = max(3, d * speed * .86) if voice not in ('boom', 'kick', 'rim', 'clap', 'ohat', 'shake', 'chat') else (9 if voice in ('kick', 'clap') else 6)
            if x > W or x + ww < 34: continue
            live = t <= now < t + max(d, 6); np_ = ORANGE if scam else BLUE; tone = 7 if live else 5 if t > now else 4; h = 7 if thick else 6
            s.rect(off + x, y + 10 + dy - (1 if live else 0), ww, h + (2 if live else 0), 1, np_); s.rect(off + x, y + 10 + dy - (1 if live else 0), ww - 1, h - 1 + (2 if live else 0), tone, np_)
        if faces:
            s.rect(off, y, 34, 26, 4, pal); s.rect(off + 34, y, 2, 27, 1, pal); age = last(w, now)[0]; m = 'villain' if w == VIX and o else 'clicked' if o else 'shared' if age < 5 else 'calm'
            s.put(agent(w, m), off + 5, y + 2 - (2 if age < 4 else 0), pal)
    if intro >= 1: s.rect(head - 1, 0, 3, H, 1); s.rect(head, 0, 1, H, 7)
    return s


def swap(a, b, p, way=1):
    """Whip from one picture to the next."""
    off = int(ease(clamp(p)) * W); j = np.concatenate([a.a, b.a] if way > 0 else [b.a, a.a], 1); o = Screen(); o.a = j[:, off:off + W] if way > 0 else j[:, W - off:2 * W - off]; return o


def door(s, p, pal=BLUE):
    """Two steel halves that slide shut. p = 1 is closed."""
    w = int(W / 2 * clamp(p)); yy, xx = np.mgrid[0:H, 0:W // 2]
    if w <= 0: return
    t = np.where(yy % 54 < 2, 1, np.where(yy % 54 < 5, 5, 4)); t = np.where((yy % 54 > 44) & (B4[:, :W // 2] > .5), 3, t)
    for x, y in ((14, 14), (14, 40), (220, 14), (220, 40)): t = np.where((np.abs(xx - x) < 3) & (np.abs(yy % 54 - y) < 3), 1, t); t = np.where((np.abs(xx - x) < 2) & (np.abs(yy % 54 - y) < 2), 7, t)
    left = np.where(xx >= W // 2 - 8, np.where((yy // 9 + xx // 9) % 2 == 0, 7, 1), t); s.a[:, :w] = left[:, W // 2 - w:] + pal * 8; s.a[:, W - w:] = left[:, ::-1][:, :w] + pal * 8


def planks(s, i, f, t0, cx, cy, k=2, turn=0., pal=BLUE):
    """One board, hammered on at t0."""
    p = prog(f, t0 - 4, 4)
    if p <= 0: return
    b = art.planks()[:10]; b = np.concatenate([b, b, b[:, :8]], 1); c = np.zeros((14, b.shape[1] + 4), np.uint8); c[1:-1, 1:-1] = 1; c[2:12, 2:-2] = b
    for x in (6, c.shape[1] - 9): c[4:7, x:x + 3] = 1; c[5, x + 1] = 7
    s.mid(c, cx, cy, pal, k * (2.2 - 1.2 * p), turn=turn)


@lru_cache(None)
def sky_art():
    """A very tall night sky that ends exactly where the town begins (half size)."""
    c = art.C(240, 300); c.a[:] = 1; c.grad(0, 300, 1, 1.32); art.stars(c, 31, 170, 296, 6); art.stars(c, 32, 60, 296, 7); art.stars(c, 33, 60, 296, 4)
    for x, y, t in ((30, 40, 2), (200, 78, 2), (100, 120, 2), (222, 150, 3), (36, 176, 3), (150, 214, 3), (60, 250, 3), (208, 262, 3)): art.cloud(c, x, y, t); art.cloud(c, x + 7, y + 3, t)
    art.moon(c, 198, 30, 14); return c.a.repeat(2, 0).repeat(2, 1)


@lru_cache(None)
def small_gift():
    c = art.C(20, 20); c.r(2, 8, 16, 11, 1); c.r(3, 9, 14, 9, 7); c.r(1, 6, 18, 4, 1); c.r(2, 7, 16, 2, 6); c.r(8, 6, 4, 13, 1); c.r(9, 7, 2, 11, 3)
    for d in (-1, 1): c.p([(10, 6), (10 + d * 3, 1), (10 + d * 7, 2), (10 + d * 6, 6)], 1); c.p([(10 + d * 1.6, 5), (10 + d * 3.4, 2.4), (10 + d * 5.4, 3), (10 + d * 5, 5)], 3)
    return c.a


@lru_cache(None)
def mascot(arms='rest'):
    """Digby in his helmet, put together from the website's layers."""
    L = art.mascot(); o = np.zeros((64, 64), np.uint8)
    for n in ('body', 'arms-' + arms, 'head', 'eyes', 'muzzle', 'nose', 'helmet'):
        a = L[n]; o[a > 0] = a[a > 0]
    for x in (22, 38): o[26:30, x:x + 4] = 1; o[26, x] = 7; o[27, x] = 7
    if arms.startswith('hit'): a = L['arms-' + arms]; o[a > 0] = a[a > 0]
    return o


__all__ = [n for n in dir() if not n.startswith('__')]
