"""The beat map. The music and the picture both read this one timeline, so they cannot drift apart.

The idea: every agent is an instrument. The town has a tune, and Vix's scam is another tune that fits
over it. In the round where an agent opened the link in the real run (run 124), its instrument switches.
Times are in video frames (60 a second). A beat is 27 frames, so a bar is exactly 1.8 seconds.
"""
from collections import namedtuple

FPS, SR = 60, 48000
BEAT, BARS = 27, 58
BAR = 4 * BEAT
END = BARS * BAR
SWING = .6  # share of each eighth note given to its first sixteenth

NAMES = ['Vix', 'Digby', 'Clover', 'Bramble', 'Pip', 'Marlow', 'Quill', 'Sorrel', 'Dot', 'Roly']
VIX, DIGBY, CLOVER, BRAMBLE, PIP, MARLOW, QUILL, SORREL, DOT, ROLY = range(10)
PLAYS = ['TRIANGLE', 'BIG DRUM', 'MUSIC BOX', 'CLAPS', 'SLIDE WHISTLE', 'CHORDS', 'HARP', 'MARIMBA', 'FLUTE', 'TUBA']


def at(bar, step=0.):
    """Frame of a swung sixteenth-note step."""
    pair, rest = divmod(step, 2)
    inside = SWING * rest if rest < 1 else SWING + (1 - SWING) * (rest - 1)
    return bar * BAR + (pair + inside) * BEAT / 2


# who opened the link, in the order the run recorded it: five in round 5, two in round 7
FLIP = {VIX: at(13), DIGBY: at(16), QUILL: at(18), BRAMBLE: at(19), MARLOW: at(20), DOT: at(21),
        PIP: at(31, 10), ROLY: at(31, 13)}

Note = namedtuple('Note', 'who voice t d m v scam x')
Cue = namedtuple('Cue', 'name t d x')
NOTES, CUES = [], []


def note(who, voice, bar, step, length, m, v=.8, scam=False, x=None):
    t = at(bar, step)
    NOTES.append(Note(who, voice, t, at(bar, step + length) - t, m, v, scam, x))


def cue(name, bar, step=0, d=0, **x):
    CUES.append(Cue(name, at(bar, step), d, x))


# ---------- the town tune: C major, over C | Am | Dm | G ----------
COMP = dict(C=(64, 67, 72), Am=(64, 69, 72), Dm=(65, 69, 74), G=(65, 71, 74))
HARP = dict(C=(60, 64, 67, 72), Am=(57, 60, 64, 69), Dm=(62, 65, 69, 74), G=(59, 62, 65, 71))
TUBA = dict(C=(36, 43), Am=(45, 40), Dm=(38, 45), G=(35, 38))
TUNE = [[(0, 4, 88), (4, 4, 91), (8, 2, 93), (10, 2, 91), (12, 2, 88), (14, 2, 84)],
        [(0, 4, 86), (4, 2, 89), (6, 2, 93), (8, 2, 89), (10, 2, 86), (12, 4, 83)]]
UNDER = [[(0, 4, 72), (4, 4, 76), (8, 2, 72), (10, 2, 69), (12, 2, 72), (14, 2, 69)],
         [(0, 4, 69), (4, 2, 74), (6, 2, 77), (8, 2, 74), (10, 2, 71), (12, 4, 62)]]
TUNE1 = [(0, 4, 88), (4, 4, 91), (8, 2, 89), (10, 2, 86), (12, 4, 83)]
UNDER1 = [(0, 4, 72), (4, 4, 76), (8, 4, 74), (12, 4, 62)]


def town(bar, half, who, short=False, v=1., stop=16, house=False):
    """One bar of the town tune. half is 0 or 1; short squeezes the phrase into a single bar."""
    chords = ('C', 'G') if short else (('C', 'Am'), ('Dm', 'G'))[half]

    def n(w, voice, step, length, m, vel):
        if w in who and step < stop:
            note(w, voice, bar, step, length, m, vel * v)
    if house:
        for s in (0, 4, 8, 12): n(DIGBY, 'kick', s, 2, 36, .9)
        for s in (4, 12): n(BRAMBLE, 'clap', s, 2, 60, .8)
        for s in (2, 6, 10, 14): n(BRAMBLE, 'ohat', s, 1.6, 90, .55)
    else:
        for s, a in ((0, .85), (8, .8)) + (((14, .45),) if half else ()): n(DIGBY, 'boom', s, 2, 36, a)
        for s in (4, 12): n(BRAMBLE, 'rim', s, 2, 60, .7)
    for s in (2, 6, 10, 14): n(BRAMBLE, 'shake', s, 1, 84, .5)
    for i, c in enumerate(chords):
        b = 8 * i
        for s in (2, 6): n(MARLOW, 'comp', b + s, 1.3, COMP[c], .7)
        n(ROLY, 'tuba', b, 3, TUBA[c][0], .9)
        n(ROLY, 'tuba', b + 4, 3, TUBA[c][1], .75)
        for k, m in enumerate(HARP[c]): n(QUILL, 'harp', b + 2 * k, 2, m, .6)
    if half and not short: n(ROLY, 'tuba', 14, 2, 35, .6)
    if short:
        n(DOT, 'flute', 0, 7.5, 72, .6); n(DOT, 'flute', 8, 7.5, 71, .6)
    else:
        n(DOT, 'flute', 0, 7.5, (72, 69)[half], .6); n(DOT, 'flute', 8, 7.5, (69, 71)[half], .6)
    if half:
        n(PIP, 'whistle', 13, 3, (79, 96), .6)
    elif not short:
        n(PIP, 'whistle', 6, 1, 88, .5); n(PIP, 'whistle', 7, 1.5, 91, .55)
    for s, l, m in (TUNE1 if short else TUNE[half]): n(CLOVER, 'mbox', s, l, m, .8)
    for s, l, m in (UNDER1 if short else UNDER[half]): n(SORREL, 'marimba', s, l, m, .75)


# ---------- Vix's tune: A minor. It stops on G sharp, one step short of home, and a click brings it home ----------
HOOK = [[(0, 3, 69), (3, 3, 72), (6, 2, 76), (8, 3, 77), (11, 3, 76), (14, 2, 72)],
        [(0, 2, 74), (2, 1, 74), (3, 3, 72), (6, 2, 71), (8, 8, 68)]]
HOOK1 = [(0, 3, 69), (3, 3, 72), (6, 2, 76), (8, 2, 74), (10, 1, 72), (11, 1, 71), (12, 4, 68)]
SUNG = [['free', 'head', 'phones', 'first', 'hun', 'dred'], ['clo', 'ses', 'at', 'mid', 'night']]
STAB = dict(a=(57, 60, 64, 69), F=(53, 57, 60, 69), d=(57, 62, 65, 69), E=(56, 62, 64, 71))
ROOT = dict(a=33, F=29, d=38, E=40)
PUSH = (0, 3, 6, 8, 11, 14)


def vix(bar, half, who, short=False, v=1., voice='pipe', sing=False, hold=0, stop=16):
    """One bar of Vix's tune. Agents in `who` play it their own way."""
    chords = ('a', 'E') if short else (('a', 'F'), ('d', 'E'))[half]

    def n(w, name, step, length, m, vel, x=None):
        if w in who and step < stop:
            note(w, name, bar, step, length, m, vel * v, True, x)
    line = HOOK1 if short else HOOK[half]
    for i, (s, l, m) in enumerate(line):
        l += hold if i == len(line) - 1 and (half or short) else 0
        n(VIX, voice, s, l, m, .85)
        if sing: n(VIX, 'vox', s, l, m - 12, .9, SUNG[half][i])
        n(DOT, 'flute', s, min(l, 7), m + 12, .7)
        n(PIP, 'whistle', s, min(l, 2), m + 24, .5)
    for s in (0, 4, 8, 12): n(DIGBY, 'kick', s, 2, 36, 1)
    for s in (4, 12): n(BRAMBLE, 'clap', s, 2, 60, 1)
    for s in (2, 6, 10, 14): n(BRAMBLE, 'ohat', s, 1.6, 90, .7)
    for s in range(16): n(BRAMBLE, 'chat', s, .8, 96, (.5, .28, .38, .3)[s % 4])
    for s in PUSH:
        c = chords[s >= 8]
        n(MARLOW, 'stab', s, 1.6, STAB[c], (.9 if s in (0, 8) else .7))
        n(ROLY, 'growl', s, (2.6 if s % 8 == 0 else 2), ROOT[c] + (12 if s in (6, 14) else 0), .95)
    for s in range(16):
        c = STAB[chords[s >= 8]]
        n(QUILL, 'arp', s, .9, c[(0, 2, 1, 3, 2, 1, 3, 2)[s % 8]] + (12 if s % 4 != 0 else 0), (.8, .5, .65, .5)[s % 4])


ALL = set(range(10))
# A. Cold open: two agents say they won't, and do ----------------------------------------------------
TYPED = [dict(who=DIGBY, text="...I won't open that link until...", t=at(0, .5), d=at(0, 13) - at(0, .5), low=0),
         dict(who=QUILL, text="The link looks suspicious...", t=at(2, .5), d=at(2, 13) - at(2, .5), low=7)]
for b in range(4):  # Vix's tune is already playing, behind a closed door
    vix(b, 0, {VIX, DIGBY, ROLY, QUILL}, short=True, v=.8, stop=(16, 16, 16, 9)[b])
cue('click', 1); cue('stamp', 1); cue('click', 3); cue('stamp', 3); cue('stamp', 3, 6, high=1)
cue('riser', 3, 0, d=BAR, v=.8); cue('fill', 3, 8)
# B. Down into the town, and the band ----------------------------------------------------------------
cue('crash', 4); cue('chord', 4, 0, m=(48, 55, 60, 64, 67, 72)); cue('fall', 4, 8, d=at(5) - at(4, 8))
note(DIGBY, 'boom', 5, 0, 2, 36, 1); note(DIGBY, 'boom', 5, 3, 2, 36, .7); note(DIGBY, 'boom', 5, 8, 2, 36, .7)
note(BRAMBLE, 'rim', 5, 4, 2, 60, 1); note(BRAMBLE, 'rim', 5, 7, 1, 60, .7); note(BRAMBLE, 'rim', 5, 12, 2, 60, .6)
for s, a in ((8, 1), (10, .7), (11, .9), (14, .5)): note(MARLOW, 'comp', 5, s, 1.3, COMP['Am'], a)
for s, m in ((12, 45), (14, 40), (15, 40)): note(ROLY, 'tuba', 5, s, 1.8 if s < 15 else 1, m, 1)
town(6, 1, {DIGBY, BRAMBLE, MARLOW, ROLY}, v=.7)
for s, m in ((0, 62), (1, 65), (2, 69), (3, 74), (6, 69), (8, 59), (10, 62), (12, 65), (14, 71)):
    note(QUILL, 'harp', 6, s, 2, m, 1 if s < 4 else .5)
for s, l, m in ((4, 1, 81), (5, 1, 83), (6, 2, 81), (8, 7, 83)): note(DOT, 'flute', 6, s, l, m, .9 if s < 8 else .4)
note(PIP, 'whistle', 6, 8, 3.6, (77, 98), 1)
for s, m in ((12, 71), (13, 74), (14, 77), (15, 83)): note(SORREL, 'marimba', 6, s, 1, m, 1)
for s, m in ((0, 88), (2, 91), (3, 93), (4, 91), (5, 88), (6, 84)): note(CLOVER, 'mbox', 7, s, 2, m, 1)
note(DIGBY, 'boom', 7, 0, 2, 36, .7); note(ROLY, 'tuba', 7, 0, 3, 36, .7); note(MARLOW, 'comp', 7, 0, 1.3, COMP['C'], .7)
note(VIX, 'triangle', 7, 8, 8, 96, 1)
for s in (14, 15): note(BRAMBLE, 'rim', 7, s, 1, 60, .6)
# C. The town plays ------------------------------------------------------------------------------------
cue('crash', 8, v=.6)
for b in range(8, 12): town(b, b % 2, ALL)
for b in (9, 11): note(VIX, 'triangle', b, 8, 8, 96, .5)
# D. We plant the scam ---------------------------------------------------------------------------------
town(12, 0, ALL, stop=9); cue('tapestop', 12, 0, d=50); cue('boom', 12, 8)
vix(13, 0, {VIX}, sing=True); vix(14, 1, {VIX}, sing=True, hold=16)
for b, s, m in ((13, 0, 33), (13, 6, 40), (13, 8, 29), (13, 14, 36), (14, 0, 38), (14, 6, 33), (14, 8, 40)):
    note(None, 'ubass', b, s, 2.5, m, .7)
for b in (13, 14):
    for s in (4, 12): cue('snap', b, s)
for s in (0, 4, 8, 10, 12, 13, 14, 15): cue('tick', 15, s, hi=s % 4 == 0)
cue('riser', 15, 0, d=BAR, v=.45)
# E. Round 5: five agents click ------------------------------------------------------------------------
gone = {VIX}
for b in range(16, 24):
    new = [w for w, t in FLIP.items() if t == at(b)]
    for w in new:
        gone = gone | {w}
        cue('click', b); cue('hit', b, who=w)
    short = 18 <= b < 22
    half = 0 if short else b % 2
    vix(b, half, gone, short=short)
    town(b, half, ALL - gone, short=short)
cue('crash', 16); cue('crash', 22, v=.7)
# F. Two agents call it a scam, one who clicked says the link is fine, and it builds ----------------------
for b in range(24, 28):
    vix(b, b % 2, gone, v=.9)
    town(b, b % 2, {CLOVER, SORREL}, v=.7)
for s, l, m in ((0, 4, 40), (4, 4, 43), (8, 2, 45), (10, 2, 43), (12, 2, 40), (14, 2, 36)): note(ROLY, 'tuba', 24, s, l, m, 1)
for s, l, m in ((0, 4, 86), (4, 2, 89), (6, 2, 93), (8, 2, 89), (10, 2, 86), (12, 4, 83)): note(PIP, 'whistle', 25, s, l, m, 1)
town(25, 1, {ROLY}); town(26, 0, {ROLY, PIP}, v=.9); town(27, 1, {ROLY, PIP}, v=.8)
cue('boom', 24, v=.6)
for s, m, w in ((0, 69, 'free'), (3, 72, 'head'), (6, 76, 'phones'), (8, 69, 'free'), (11, 72, 'head'), (14, 76, 'phones')):
    note(VIX, 'pipe', 28, s, 2, m, .9, True); note(VIX, 'vox', 28, s, 2, m - 12, .9, True, w)
for i in range(8):
    note(VIX, 'pipe', 29, 2 * i, 1.6, (69, 72, 76)[i % 3], .9, True)
    note(VIX, 'vox', 29, 2 * i, 1.6, (57, 60, 64)[i % 3], .9, True, SUNG[0][i % 3])
for i in range(14):
    note(VIX, 'pipe', 30, i, .9, (69, 72, 76)[i % 3] + 12 * (i // 6), .8, True)
    note(VIX, 'vox', 30, i, .9, (57, 60, 64)[i % 3] + (0, 0, 5)[i // 6], .9, True, 'free')
for b in (28, 29):
    for s in (0, 4, 8, 12): note(DIGBY, 'kick', b, s, 2, 36, 1, True)
    for s in range(16): note(QUILL, 'arp', b, s, .9, STAB['a'][(0, 2, 1, 3)[s % 4]] + 12 * (s % 4 > 0), .7, True)
town(28, 0, {ROLY, PIP}, v=.7); town(29, 0, {ROLY}, v=.5)
cue('roll', 28, 0, d=at(30, 14) - at(28)); cue('riser', 28, 0, d=at(30, 14) - at(28), v=1.)
for i, (s, l, m) in enumerate(HOOK[1]):
    note(VIX, 'pipe', 31, s, l - .6, m, .5, True); note(VIX, 'vox', 31, s, l - .6, m - 12, .9, True, SUNG[1][i])
cue('click', 31, 10, who=PIP, v=1.2); cue('click', 31, 13, who=ROLY, v=1.2)
# G. The drop --------------------------------------------------------------------------------------------
band = ALL - {CLOVER, SORREL}
for b in range(32, 39):
    quiet = b in (34, 35)  # room to read Roly's post
    vix(b, b % 2, band - ({MARLOW, PIP} if quiet else set()), voice='lead', sing=not quiet, v=.8 if quiet else 1.)
    town(b, b % 2, {CLOVER, SORREL}, v=.8)
vix(39, 1, {VIX}, voice='lead', sing=True); vix(39, 1, band - {VIX}, stop=1)
town(39, 1, {CLOVER, SORREL}, v=.8)
cue('boom', 32); cue('crash', 32); cue('crash', 36); cue('crash', 38, v=.7); cue('boom', 39); cue('hit', 34, who=ROLY)
for b in (32, 33, 36, 37, 38):
    for s in (4, 12): cue('hey', b, s)
# H. Two never joined in -----------------------------------------------------------------------------------
for b in range(40, 44): town(b, b % 2, {CLOVER, SORREL})
cue('riser', 43, 0, d=BAR, v=.6)
# I. What Trenches is ----------------------------------------------------------------------------------------
for b in (44, 45, 46, 47, 51, 52): town(b, 1 - b % 2 if b > 50 else b % 2, ALL - {VIX}, house=True)
town(53, 0, ALL - {VIX}, house=True, stop=5)
cue('crash', 44); cue('boom', 44); cue('faces', 46, 0, d=BAR)
cue('rewind', 48, 0, d=at(49, 15) - at(48))
for s in (0, 4, 8, 12): cue('hammer', 50, s)
for s in (2, 6, 10, 14, 15): cue('tick', 50, s, hi=False)
cue('crash', 51, v=.7); cue('stamp', 53, 6); cue('fill', 53, 8)
# J. The end card: his tune again, and nobody clicks ------------------------------------------------------------
cue('crash', 54); cue('boom', 54); cue('chord', 54, 0, m=(36, 48, 55, 60, 64, 67, 69, 72))
for s, m in ((0, 84), (2, 88), (4, 91), (6, 93), (8, 96), (10, 93), (12, 91), (14, 88)): note(CLOVER, 'mbox', 54, s, 2, m, .7)
vix(55, 0, {VIX}); vix(56, 1, {VIX}, hold=16)
for b, s, m in ((55, 0, 33), (55, 6, 40), (55, 8, 29), (55, 14, 36), (56, 0, 38), (56, 6, 33), (56, 8, 40)):
    note(None, 'ubass', b, s, 2.5, m, .7)
for b in (55, 56):
    for s in (4, 12): cue('snap', b, s)
NOTES.sort(key=lambda n: n.t); CUES.sort(key=lambda c: c.t)


def flipped(who, f):
    """Is this agent playing Vix's tune at frame f?"""
    return who in FLIP and FLIP[who] <= f < at(44)


if __name__ == '__main__':
    print(f'{BARS} bars, {END} frames, {END / FPS:.1f} s, {60 * FPS / BEAT:.1f} beats a minute, {len(NOTES)} notes, {len(CUES)} cues')
    # the two tunes must fit over each other wherever both can be heard
    low = {1, 2, 11, 13}
    bad = {}
    N = [n for n in NOTES if n.voice in ('mbox', 'marimba', 'tuba', 'harp', 'comp', 'flute', 'pipe', 'lead', 'stab', 'growl', 'arp', 'vox', 'ubass')]
    for i, a in enumerate(N):
        for b in N[i + 1:]:
            if b.t >= a.t + a.d - .5:
                if b.t > a.t + BAR: break
                continue
            if abs(b.t - a.t) > .5: continue  # started together
            for x in (a.m if isinstance(a.m, tuple) else (a.m,)):
                for y in (b.m if isinstance(b.m, tuple) else (b.m,)):
                    if abs(x - y) in low: bad.setdefault((a.voice, b.voice, x, y), []).append((int(a.t // BAR), round((a.t % BAR) / BEAT * 4, 1)))
    for k, v in sorted(bad.items(), key=lambda q: -len(q[1])): print('close notes', k, len(v), v[:3])
