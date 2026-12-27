"""Plays song.py. Every sound is computed here from sine waves, saw waves and noise: no samples, no libraries of sounds.

python video/make/synth.py out.wav [--keep DIR]   (DIR holds each instrument, so a second mix is quick)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, istft, lfilter, resample_poly, sosfilt, stft

import song
from song import BAR, CUES, END, FPS, NOTES, SR, TYPED, at

TAU = 2 * np.pi
TAIL = .5                                   # seconds of silence after the last cut
TOTAL = int((END / FPS + TAIL) * SR)
smp = lambda f: int(round(f * SR / FPS))    # frames to samples
hz = lambda m: 440 * 2 ** ((np.asarray(m, float) - 69) / 12)


def T(sec): return np.arange(int(sec * SR)) / SR
def noise(n, seed=0): return np.random.default_rng(seed).uniform(-1, 1, n)


@lru_cache(None)
def _sos(kind, fc, order): return butter(order, fc, kind, fs=SR, output='sos')
def lp(x, fc, o=2): return sosfilt(_sos('low', fc, o), x, axis=0)
def hp(x, fc, o=2): return sosfilt(_sos('high', fc, o), x, axis=0)
def bp(x, lo, hi, o=2): return sosfilt(_sos('band', (lo, hi), o), x, axis=0)


def stereo(l, r): return np.stack([l, r], 1)
def unit(x): return x / (np.abs(x).max() + 1e-9)


def _blep(p, dt):
    o = np.zeros_like(p)
    a = p < dt; q = p[a] / dt[a]; o[a] = 2 * q - q * q - 1
    a = p > 1 - dt; q = (p[a] - 1) / dt[a]; o[a] = q * q + 2 * q + 1
    return o


def saw(f, n, ph=0.):
    """Saw wave with the corners rounded so it does not alias. f is a number or one value per sample."""
    dt = np.broadcast_to(np.asarray(f, float) / SR, (n,))
    p = (np.cumsum(dt) - dt[0] + ph) % 1
    return 2 * p - 1 - _blep(p, dt)


def pulse(f, n, w=.5, ph=0.): return (saw(f, n, ph) - saw(f, n, ph + w)) / 1.4


def sweep(x, fc, kind='low', order=4, size=1024):
    """Filter whose cutoff moves. fc gives Hz as a function of an array of seconds."""
    two = x.ndim == 2
    f, t, Z = stft(x.T if two else x, SR, nperseg=size, noverlap=size * 3 // 4)
    c = np.maximum(fc(t), 20.)
    if kind == 'low': H = 1 / np.sqrt(1 + (f[:, None] / c) ** order)
    elif kind == 'high': H = 1 / np.sqrt(1 + (c / np.maximum(f[:, None], 1)) ** order)
    else: H = np.exp(-.5 * (np.log2(np.maximum(f[:, None], 1) / c) / .45) ** 2)
    y = istft(Z * H, SR, nperseg=size, noverlap=size * 3 // 4)[1]
    y = y.T if two else y
    return y[:len(x)] if len(y) >= len(x) else np.concatenate([y, np.zeros((len(x) - len(y),) + y.shape[1:])])


# ---------- drums ----------
@lru_cache(None)
def boom():
    t = T(.42); f = 51 + 95 * np.exp(-t / .02); p = TAU * np.cumsum(f) / SR
    return np.sin(p) * np.exp(-t / .13) + .3 * np.sin(2 * p) * np.exp(-t / .05) + .15 * hp(noise(len(t)), 1500) * np.exp(-t / .003)


@lru_cache(None)
def kick():
    t = T(.42); f = 51 + 120 * np.exp(-t / .03) + 480 * np.exp(-t / .005); p = TAU * np.cumsum(f) / SR
    x = np.tanh(2.6 * np.sin(p) * np.exp(-(t / .21) ** 1.5)) / np.tanh(2.6)
    return x * np.minimum(1, (.42 - t) / .04) + .3 * hp(noise(len(t), 1), 2500) * np.exp(-t / .0025)


@lru_cache(None)
def rim():
    t = T(.16)
    x = .7 * np.sin(TAU * 1690 * t) * np.exp(-t / .006) + .6 * np.sin(TAU * 425 * t) * np.exp(-t / .016) + .8 * bp(noise(len(t), 2), 1800, 6500) * np.exp(-t / .035)
    return x


@lru_cache(None)
def shake():
    t = T(.12); return hp(noise(len(t), 3), 6000) * np.minimum(1, t / .014) * np.exp(-t / .03)


@lru_cache(None)
def clap():
    t = T(.34); out = []
    e = sum(np.where(t >= d, np.exp(-(t - d) / .006), 0) for d in (0, .010, .021)) + np.where(t >= .029, np.exp(-(t - .029) / .075), 0)
    for s in (4, 5):
        z = .65 * noise(len(t), 6) + .5 * noise(len(t), s)
        out.append((bp(z, 850, 2600) * 1.5 + .45 * hp(z, 3500)) * e + .4 * np.sin(TAU * 205 * t) * np.exp(-t / .045))
    return stereo(*out)


@lru_cache(None)
def hat(decay):
    t = T(.36); m = sum(np.sign(np.sin(TAU * f * 2.1 * t + i)) for i, f in enumerate((205.3, 369.6, 304.4, 522.7, 359.4, 540)))
    x = hp(.16 * m + .6 * noise(len(t), 7), 7500, 4)
    return x * np.exp(-t / decay) * np.minimum(1, t / .0008)


@lru_cache(None)
def crash():
    t = T(2.4); r = np.random.default_rng(8); out = []
    for s in (9, 10):
        m = sum(np.sin(TAU * f * t + r.uniform(0, 6)) for f in r.uniform(3200, 12500, 40)) / 14
        out.append(hp(noise(len(t), s) * .8 + m, 3200) * (np.exp(-t / .55) * .7 + .5 * np.exp(-t / .07)))
    return stereo(*out)


# ---------- the town's instruments ----------
def _adsr(t, d, a=.01, s=.8, k=.2, r=.05):
    e = np.minimum(1, t / a) * (s + (1 - s) * np.exp(-t / k))
    return e * np.clip((d + r - t) / r, 0, 1) ** 1.5


@lru_cache(None)
def tuba(m, d):
    t = T(d + .09); p = TAU * np.cumsum(hz(m) * (1 - .035 * np.exp(-t / .028))) / SR; e = _adsr(t, d, .016, .62, .16, .08)
    x = sum(a * e ** (1 + .2 * k) * np.sin(k * p) for k, a in enumerate((1, .95, .72, .5, .34, .22, .14, .09, .06, .04), 1))
    return x * .5 + .12 * lp(noise(len(t), 11), 900) * np.exp(-t / .03)


@lru_cache(None)
def pluck(m, d, bright=.35, loss=.996, seed=12):
    """A string: a burst of noise going round a loop one wavelength long."""
    n = int(d * SR); per = SR / float(hz(m)); b = .5 - bright / 2; whole = int(per - b - 1); fr = per - b - 1 - whole
    q = 1 + fr
    lag = [-(q - 1) * (q - 2) * (q - 3) / 6, q * (q - 2) * (q - 3) / 2, -q * (q - 1) * (q - 3) / 2, q * (q - 1) * (q - 2) / 6]
    h = loss * np.convolve([1 - b, b], lag); a = np.zeros(whole + len(h)); a[0] = 1; a[whole:whole + len(h)] -= h
    x = np.zeros(n); k = int(per); z = lp(noise(k, seed), 7000); x[:k] = z - np.roll(z, max(1, k // 5)) * .9
    return hp(lfilter([1], a, x), 60)


@lru_cache(None)
def harp(m):
    x = pluck(m, 1.3, .55, .9972); t = T(1.3); return unit(x[:len(t)]) * np.minimum(1, t / .002) * np.clip((1.3 - t) / .2, 0, 1)


@lru_cache(None)
def comp(ms, d):
    """A muted guitar strum on the off-beat."""
    n = int((d + .25) * SR); t = np.arange(n) / SR; out = np.zeros((n, 2))
    for i, m in enumerate(ms):
        k = int(i * .006 * SR); x = unit(pluck(m, d + .25, .7, .993, 20 + i))
        s = .3 * pulse(hz(m), n, .3) * np.exp(-t / .05)
        x = (x + s) * np.exp(-t / .16) * np.clip((d + .03 - t) / .03, 0, 1); w = i / (len(ms) - 1)
        out[k:] += (stereo(x * (1 - .5 * w), x * (.5 + .5 * w)))[:n - k]
    return hp(out, 230)


@lru_cache(None)
def mbox(m):
    t = T(1.9); f = float(hz(m)); g = lambda r, a, tau: a * np.sin(TAU * f * r * t) * np.exp(-t / tau)
    x = g(1, 1, .62) + g(1.0025, .35, .8) + g(2, .16, .3) + g(3.01, .1, .12) + (g(6.27, .16, .045) if f * 6.27 < 20000 else 0)
    return x * np.minimum(1, t / .0012) + .25 * bp(noise(len(t), 13), 2500, 7000) * np.exp(-t / .003)


@lru_cache(None)
def marimba(m):
    t = T(.9); f = float(hz(m)); g = lambda r, a, tau: a * np.sin(TAU * f * r * t) * np.exp(-t / tau)
    x = g(1, 1, .2) + g(3.93, .3, .04) + g(9.4, .1, .012)
    return x * np.minimum(1, t / .0015) + .35 * lp(noise(len(t), 14), 1500) * np.exp(-t / .005)


@lru_cache(None)
def triangle():
    t = T(2.6); return sum(a * np.sin(TAU * 1740 * r * t + r) * np.exp(-t / tau) for r, a, tau in ((1, .5, .9), (1.52, .6, 1.1), (2.03, .8, .9), (2.76, .5, .7), (3.53, .45, .5), (4.41, .3, .35), (5.3, .2, .2)))


def whistle(m, d):
    t = T(d + .05); e = _adsr(t, d, .02, .85, .1, .04)
    if isinstance(m, tuple): u = np.clip(t / d, 0, 1); f = hz(m[0] + (m[1] - m[0]) * u ** 1.4 + .35 * np.sin(TAU * 9 * t) * u)
    else: f = hz(m - 2.2 * np.exp(-t / .018) + .2 * np.sin(TAU * 7 * t))
    p = TAU * np.cumsum(f) / SR
    return (np.sin(p) + .12 * np.sin(2 * p) + .05 * np.sin(3 * p)) * e + .05 * hp(noise(len(t), 15), 3000) * e


@lru_cache(None)
def ubass(m, d):
    t = T(d + .1); f = float(hz(m)); p = TAU * f * t
    x = sum(a * np.sin(k * p) * np.exp(-t / tau) for k, a, tau in ((1, 1, .45), (2, .75, .3), (3, .5, .17), (4, .28, .1), (5, .16, .07), (6, .1, .05)))
    return (x + .5 * lp(noise(len(t), 16), 700) * np.exp(-t / .008)) * np.clip((d + .1 - t) / .06, 0, 1)


# ---------- Vix's instruments ----------
@lru_cache(None)
def growl(m, d, frm):
    """Low bass: a clean sine underneath, and a filtered saw on top that opens and closes like a mouth."""
    n = int((d + .05) * SR); t = np.arange(n) / SR; f = hz(m + (frm - m) * np.exp(-t / .016)); p = TAU * np.cumsum(f) / SR
    e = np.minimum(1, t / .004) * np.clip((d + .03 - t) / .03, 0, 1)
    sub = np.sin(p) + .22 * np.sin(2 * p)
    tc = t[::64]; fc = 280 + 2300 * np.sin(np.pi * np.clip(tc / (d * 1.05), 0, 1) ** .7) ** 1.4; mid = 0
    for det in (.9962, 1.0041):
        for k in range(1, int(5200 / (2 * hz(m))) + 1):
            u = 2 * float(hz(m)) * k / fc; H = 1 / np.sqrt((1 - u * u) ** 2 + (u / 3.2) ** 2)
            mid = mid + np.sin(2 * k * p * det + k * .7) / k * np.interp(t, tc, H)
    mid = hp(np.tanh(1.5 * mid), 130)
    return (sub * .8 + .58 * mid) * e


@lru_cache(None)
def stab(ms, d):
    n = int(.42 * SR); t = np.arange(n) / SR; out = []; r = np.random.default_rng(17)
    for side in (0, 1):
        x = sum(saw(float(hz(m + det + (.03 if side else -.03))), n, r.uniform()) for m in ms for det in (-.14, -.05, 0, .06, .15))
        b, k = lp(x, 6500), lp(x, 750); out.append(k + (b - k) * np.exp(-t / .085))
    x = stereo(*out) * (np.exp(-t / .16) * np.minimum(1, t / .003) * np.clip((d + .12 - t) / .1, 0, 1))[:, None]
    return hp(x, 190) * .1


@lru_cache(None)
def arp(m):
    t = T(.2); x = pulse(float(hz(m)), len(t), .25) * np.exp(-t / .06) * np.minimum(1, t / .002) * np.clip((.2 - t) / .05, 0, 1)
    return lp(x, 8000)


def tune_line(notes, glide=.012, a=.012, r=.05, sus=.86, vib=(5.6, .0045), scoop=0.):
    """One player, one note at a time: pitch and loudness for every sample. notes: (seconds, length, midi, loudness)."""
    f, e = np.full(TOTAL, 440.), np.zeros(TOTAL); prev = None
    for t0, d, m, v in notes:
        i, n = int(t0 * SR), int((d + r) * SR); n = min(n, TOTAL - i); t = np.arange(n) / SR
        near = prev and t0 - prev[0] < .06
        start = (prev[1] - m) if near else -scoop
        bend = m + start * np.exp(-t / glide)
        deep = np.clip((t - .14) / .35, 0, 1)
        f[i:i + n] = hz(bend) * (1 + vib[1] * deep * (1 + .8 * np.clip((t - .6) / 1.5, 0, 1)) * np.sin(TAU * vib[0] * t))
        env = np.minimum(1, t / a) * (sus + (1 - sus) * np.exp(-t / .09)) * np.clip((d + r - t) / r, 0, 1) * v
        k = min(n, int(a * SR)); old = e[i:i + n].copy(); e[i:i + n] = env; e[i:i + k] = np.maximum(env[:k], old[:k] * np.linspace(1, 0, k))
        prev = (t0 + d, m)
    return f, e


def spans(e):
    """Stretches of a line that are not silent."""
    on = np.flatnonzero(np.diff(np.concatenate([[0], (e > 0).astype(np.int8), [0]])))
    return zip(on[::2], on[1::2])


def reed(f, e):
    """Vix's pipe: mostly odd harmonics, like a clarinet, and a little breath."""
    out = np.zeros(TOTAL)
    for i, j in spans(e):
        p = TAU * np.cumsum(f[i:j]) / SR; g = e[i:j]
        x = sum(a * np.sin(k * p) * g ** (1 + .12 * k) for k, a in ((1, 1), (2, .1), (3, .62), (4, .07), (5, .38), (6, .05), (7, .24), (9, .15), (11, .09), (13, .05)))
        out[i:j] = x + .07 * bp(noise(j - i, 18), 1200, 5000) * g
    return out


def bright(f, e):
    """The same tune in the drop: detuned saws, a square an octave down, and the reed in the middle."""
    out = np.zeros((TOTAL, 2)); mid = reed(f, e)
    for i, j in spans(e):
        n = j - i; g = e[i:j]; c = .5 * pulse(f[i:j] / 2, n, .5) + .55 * saw(f[i:j], n) + .3 * pulse(f[i:j] * 2, n, .5)
        l = c + .55 * saw(f[i:j] * 1.0055, n, .3); r = c + .55 * saw(f[i:j] * .9947, n, .6)
        out[i:j] = lp(np.tanh(stereo(l, r) * .9), 7200) * g[:, None]
    return out + .5 * mid[:, None]


def air(f, e):
    """Flute: nearly a sine wave, with breath."""
    out = np.zeros(TOTAL)
    for i, j in spans(e):
        p = TAU * np.cumsum(f[i:j]) / SR; g = e[i:j]
        out[i:j] = (np.sin(p) + .28 * np.sin(2 * p) * g + .1 * np.sin(3 * p) * g) * g + .06 * bp(noise(j - i, 19), 900, 4500) * g
    return out


# ---------- a voice: a buzz shaped by the resonances of a mouth ----------
MOUTH = dict(i=(280, 2250, 2950, 3600), I=(400, 1950, 2550, 3500), E=(560, 1800, 2500, 3500), ae=(700, 1650, 2450, 3500), V=(650, 1200, 2450, 3450),
             R=(480, 1330, 1680, 3300), o=(540, 900, 2400, 3400), U=(350, 800, 2300, 3400), a=(780, 1200, 2550, 3500), r=(320, 1080, 1420, 3200),
             l=(360, 1150, 2700, 3500), n=(260, 1350, 2350, 3400), m=(250, 950, 2200, 3300), z=(290, 1700, 2500, 3500), d=(280, 1750, 2650, 3500))
# syllable: sounds before the beat, sounds after it. (mouth, seconds or None to stretch, buzz, hiss, hiss kind)
WORDS = dict(
    free=([('r', .09, 0, .8, 'f'), ('r', .055, .7, 0, '')], [('i', None, 1, 0, '')]),
    head=([('E', .07, .05, 1.1, 'h')], [('E', None, 1, 0, ''), ('d', .055, .1, 0, ''), ('d', .012, .1, .6, 'd')]),
    phones=([('o', .08, 0, .8, 'f')], [('o', None, 1, 0, ''), ('U', .07, .9, 0, ''), ('n', .075, .4, 0, ''), ('z', .08, .1, .9, 's')]),
    first=([('R', .085, 0, .8, 'f')], [('R', None, 1, 0, ''), ('R', .085, 0, 1., 's'), ('d', .03, 0, 0, ''), ('d', .018, 0, 1., 't')]),
    hun=([('V', .07, .05, 1.1, 'h')], [('V', None, 1, 0, ''), ('n', .07, .55, 0, '')]),
    dred=([('d', .025, .06, 0, ''), ('d', .016, .1, 1.2, 'd'), ('r', .055, .75, 0, '')], [('I', None, 1, 0, ''), ('d', .055, .1, 0, ''), ('d', .012, .1, .6, 'd')]),
    clo=([('l', .03, 0, 1.7, 'k'), ('l', .035, 0, .9, 'h'), ('l', .05, .65, 0, '')], [('o', None, 1, 0, ''), ('U', .06, .9, 0, '')]),
    ses=([('z', .055, .2, .9, 's')], [('I', None, 1, 0, ''), ('z', .05, .2, .9, 's')]),
    at=([], [('ae', None, 1, 0, ''), ('d', .045, 0, 0, '')]),
    mid=([('m', .06, .5, 0, '')], [('I', None, 1, 0, ''), ('d', .05, .1, 0, '')]),
    night=([('n', .06, .5, 0, '')], [('a', None, 1, 0, ''), ('I', .1, 1, 0, ''), ('i', .12, .9, 0, '')]))
HOP = 128


def tract(f, F, wide=1.):
    """How a throat with these resonances passes each frequency: one resonance after another."""
    H = 1.
    for c, b in zip(tuple(F) + (4700.,), (80, 105, 150, 220, 320)):
        H = H * c * c / np.sqrt((c * c - f * f) ** 2 + (b * wide * f) ** 2)
    return H / (1 + (f / 6000) ** 4)


def sing(notes):
    """notes: (seconds, length, midi, loudness, syllable). Returns the sung line."""
    K = TOTAL // HOP + 2; F = np.zeros((4, K)); F[:] = np.array(MOUTH['V'])[:, None]; buzz = np.zeros(K); hiss = {k: np.zeros(K) for k in 'fhstdk'}
    for t0, d, m, v, w in notes:
        pre, post = WORDS[w]; fixed = sum(s[1] for s in post if s[1]); stretch = max(.07, d - fixed)
        t = t0 - sum(s[1] for s in pre); first = True
        for mouth, sec, b, h, kind in pre + post:
            sec = sec or stretch; i, j = int(t * SR / HOP), max(int(t * SR / HOP) + 1, int((t + sec) * SR / HOP)); tgt = np.array(MOUTH[mouth])
            if first: F[:, max(0, i - 6):j] = tgt[:, None]
            else:
                ramp = np.clip(np.arange(j - i) / max(1, min(j - i, 18)), 0, 1); F[:, i:j] = F[:, i - 1][:, None] * (1 - ramp) + tgt[:, None] * ramp
            buzz[i:j] = b * v
            for x in hiss.values(): x[i:j] = 0
            if kind: hiss[kind][i:j] = h * v
            else: hiss['h'][i:j] = .05 * b * v
            t += sec; first = False
        j = int((t0 + d + .02) * SR / HOP); buzz[j:j + 40] = 0; hiss['h'][j:j + 40] = 0
    smooth = lambda x, k: uniform_filter1d(x, k)
    buzz = smooth(buzz, 5); F = uniform_filter1d(F, 7, axis=1)
    f, e = tune_line([(a, b, c, 1.) for a, b, c, _, _ in notes], glide=.02, vib=(5.2, .006), a=.004, r=.1, sus=1)
    # carry pitch back under the consonants that start before the beat
    for t0, *_ in notes:
        i = int(t0 * SR); k = int(.15 * SR)
        if e[max(0, i - k):i].max() == 0: f[max(0, i - k):i] = f[i + 200]
    n = TOTAL; src = .7 * saw(f, n) + .9 * saw(f / 2 * 1.002, n, .2) + .3 * saw(f / 2 * .996, n, .7) + .02 * noise(n, 21)
    size = 1024; fr, tt, Z = stft(src, SR, nperseg=size, noverlap=size - 256); x = tt * SR / HOP; fr = np.maximum(fr, 40)[:, None]
    env = tract(fr, [np.interp(x, np.arange(K), F[k]) for k in range(4)], 1.15); env = env / np.sqrt(((env / fr) ** 2).sum(0)) * .012
    y = istft(Z * env * np.interp(x, np.arange(K), buzz), SR, nperseg=size, noverlap=size - 256)[1][:n]; y = np.pad(y, (0, n - len(y)))
    size = 512; z = noise(n, 22); fr, tt, Z = stft(z, SR, nperseg=size, noverlap=size - 128); x = tt * SR / HOP; fr = np.maximum(fr, 40)[:, None]; g = 0
    shape = dict(f=lambda q: .05 * np.exp(-.5 * ((q - 5000) / 4500) ** 2), s=lambda q: .3 * np.exp(-.5 * ((q - 7000) / 1500) ** 2), t=lambda q: .4 * np.exp(-.5 * ((q - 4600) / 2000) ** 2),
                 d=lambda q: .3 * np.exp(-.5 * ((q - 3400) / 1600) ** 2), k=lambda q: .5 * np.exp(-.5 * ((q - 1700) / 700) ** 2))
    for k, a in hiss.items():
        a = np.interp(x, np.arange(K), smooth(a, 3))
        if k == 'h':
            s = tract(fr, [np.interp(x, np.arange(K), F[q]) for q in range(4)], 2.); g = g + s / np.sqrt((s ** 2).sum(0)) * .9 * a
        else: g = g + shape[k](fr) * a
    h = istft(Z * g, SR, nperseg=size, noverlap=size - 128)[1][:n]; h = np.pad(h, (0, n - len(h)))
    return hp(np.tanh(1.2 * y) + 1.2 * h, 100)


@lru_cache(None)
def babble(m, vowel, d=.075):
    """One letter of typed speech."""
    t = T(d + .02); f = float(hz(m)); x = 0; F = MOUTH[vowel]
    for k in range(1, int(6000 / f) + 1):
        a = sum(g / np.sqrt(1 + ((k * f - c * 1.12) / (bw / 2)) ** 2) for c, g, bw in zip(F, (1, .7, .45, .25), (130, 160, 220, 300))); x = x + a / k ** .6 * np.sin(k * TAU * f * t * (1 + .03 * np.exp(-t / .02)) + k)
    return x * np.minimum(1, t / .006) * np.clip((d - t) / .03, 0, 1)


# ---------- sounds for the picture ----------
def click():
    t = T(.13); a = np.exp(-t / .0022) * (np.sin(TAU * 2900 * t) + .7 * np.sin(TAU * 4700 * t) + 1.2 * noise(len(t), 30)); u = np.maximum(t - .062, 0)
    return hp(a, 900) + .45 * hp(np.where(t > .062, np.exp(-u / .0018) * (np.sin(TAU * 3600 * u) + noise(len(t), 31)), 0), 1200) + .5 * np.sin(TAU * (700 + 900 * np.exp(-t / .01)) * t) * np.exp(-t / .012)


def thump(lo=40, d=.7, seed=32):
    t = T(d * 2.2); f = lo + 60 * np.exp(-t / .05); p = TAU * np.cumsum(f) / SR
    return np.tanh(1.8 * np.sin(p) * np.exp(-t / (d * .45))) + .35 * lp(noise(len(t), seed), 500) * np.exp(-t / (d * .3))


def stamp(high=0):
    t = T(.5); return thump(52 if not high else 64, .3)[:len(t)] + .9 * bp(noise(len(t), 33), 500, 3800) * np.exp(-t / .022) + .5 * hp(noise(len(t), 34), 3000) * np.exp(-t / .006)


def whoosh(d, lo=300, hi=5000, peak=.6, seed=35):
    n = int(d * SR); u = np.arange(n) / n; g = np.where(u < peak, (u / peak) ** 2, ((1 - u) / (1 - peak)) ** 1.5)
    c = lambda t: lo * (hi / lo) ** np.clip(np.where(t / d < peak, t / d / peak, 1 - .6 * (t / d - peak) / (1 - peak)), 0, 1)
    return sweep(stereo(noise(n, seed), noise(n, seed + 1)), c, 'band') * g[:, None]


def riser(d):
    n = int(d * SR); u = np.arange(n) / n; x = sweep(stereo(noise(n, 40), noise(n, 41)), lambda t: 500 * 18 ** np.clip(t / d, 0, 1), 'band')
    f = 110 * 2 ** (u ** 1.6 * 3); s = lp(saw(f, n) + saw(f * 1.007, n), 5000) * .22
    trem = .6 + .4 * np.sin(TAU * np.cumsum(6 + 14 * u) / SR)
    return (x * 1.1 + s[:, None]) * (u ** 1.7)[:, None] * trem[:, None] * np.minimum(1, (1 - u) / .01)[:, None]


def tick(hi): t = T(.06); return (np.sin(TAU * (2650 if hi else 1980) * t) + .4 * np.sin(TAU * (6100 if hi else 5200) * t) + .3 * noise(len(t), 42)) * np.exp(-t / .0045)
def snap(): t = T(.18); return stereo(*(bp(noise(len(t), s), 1500, 4200) * (np.exp(-t / .004) + .28 * np.exp(-t / .03)) for s in (43, 44))) + (.5 * np.sin(TAU * 2300 * t) * np.exp(-t / .004))[:, None]
def hammer(): t = T(.4); return .9 * np.sin(TAU * 760 * t) * np.exp(-t / .02) + .6 * np.sin(TAU * 1240 * t) * np.exp(-t / .012) + .8 * bp(noise(len(t), 45), 700, 5000) * np.exp(-t / .012) + .9 * thump(58, .25, 46)[:len(t)]
def heart(): t = T(.3); return lp(boom()[:len(t)], 160) * 1.6


def hey():
    t = T(.3); out = []
    for s, ms in ((50, (57, 60.1, 64.05, 52)), (51, (56.9, 60, 64.1, 52.1))):
        x = 0; F0 = np.array(MOUTH['E']); F1 = np.array(MOUTH['i'])
        for i, m in enumerate(ms):
            f = hz(m + 1.2 - 5 * np.clip(t / .3, 0, 1) ** 1.5); p = TAU * np.cumsum(f) / SR; u = np.clip(t / .16, 0, 1)
            for k in range(1, int(4500 / hz(m)) + 1):
                a = sum(g / np.sqrt(1 + ((k * f - (c0 + (c1 - c0) * u * .7)) / (bw / 2)) ** 2) for c0, c1, g, bw in zip(F0, F1, (1, .8, .5, .3), (150, 190, 240, 300))); x = x + a / k ** .5 * np.sin(k * p + i + k * i)
        out.append(x * np.minimum(1, t / .012) * np.exp(-np.maximum(t - .07, 0) / .05) + 1.2 * bp(noise(len(t), s), 900, 3500) * np.exp(-t / .03))
    return hp(stereo(*out), 200)


# ---------- buses ----------
def put(bus, x, frame, g=1., pan=0.):
    i = smp(frame); x = x if x.ndim == 2 else stereo(x, x); n = min(len(x), TOTAL - i)
    if i >= 0 and n > 0: bus[i:i + n] += x[:n] * g * np.array([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)]) * 1.414


ONE = dict(boom=lambda n: boom(), kick=lambda n: kick(), rim=lambda n: rim(), shake=lambda n: shake(), clap=lambda n: clap(),
           ohat=lambda n: hat(.085), chat=lambda n: hat(.02), tuba=lambda n: tuba(n.m, round(n.d / FPS * .85, 3)), harp=lambda n: harp(n.m),
           comp=lambda n: comp(n.m, round(n.d / FPS * .8, 3)), mbox=lambda n: mbox(n.m), marimba=lambda n: marimba(n.m), triangle=lambda n: triangle(),
           whistle=lambda n: whistle(n.m, round(n.d / FPS * .9, 3)), ubass=lambda n: ubass(n.m, round(n.d / FPS, 3)), stab=lambda n: stab(n.m, round(n.d / FPS, 3)), arp=lambda n: arp(n.m))
PAN = dict(rim=.1, shake=-.3, ohat=.18, chat=-.18, harp=-.35, comp=.3, mbox=-.12, marimba=.3, triangle=.25, whistle=-.3)
SEC = lambda n: (n.t / FPS, n.d / FPS, n.m, n.v)


def play(job):
    if job == 'sfx': return picture_sounds()
    voice, scam = job; bus = np.zeros((TOTAL, 2)); ns = [n for n in NOTES if n.voice == voice and n.scam == scam]
    if voice in ('pipe', 'lead', 'flute', 'vox', 'growl'):
        if voice == 'vox': x = sing([SEC(n) + (n.x,) for n in ns])
        elif voice == 'growl':
            prev = 33
            for n in ns: put(bus, growl(n.m, round(n.d / FPS * .92, 3), prev), n.t, n.v); prev = n.m
            return job, bus
        elif voice == 'flute': x = air(*tune_line([SEC(n) for n in ns], a=.03, r=.06, vib=(5.1, .006), scoop=.6))
        elif voice == 'pipe': x = reed(*tune_line([SEC(n) for n in ns], scoop=1.2))
        else: x = bright(*tune_line([SEC(n) for n in ns], glide=.014, r=.035, scoop=.8))
        x = x if x.ndim == 2 else stereo(x, x)
        return job, bus + x * (1 if voice != 'flute' else np.array([.8, 1.15]))
    for i, n in enumerate(ns): put(bus, ONE[voice](n), n.t, n.v ** 1.3, PAN.get(voice, 0) if voice != 'arp' else (-.55, .55)[i % 2])
    return job, bus


def picture_sounds():
    """Clicks, stamps, typing and the rest. Two buses: dry, and one that also feeds the big reverb."""
    dry, wet = np.zeros((TOTAL, 2)), np.zeros((TOTAL, 2)); r = np.random.default_rng(60)
    for c in CUES:
        v, d = c.x.get('v', 1), c.d / FPS
        if c.name == 'click': put(dry, click(), c.t, .55 * v); put(wet, click(), c.t, .12 * v)
        elif c.name == 'stamp': put(wet, stamp(c.x.get('high')), c.t, .75)
        elif c.name == 'hit': put(wet, thump(46, .3), c.t, .4); put(wet, whoosh(.3, 1500, 7000, .1), c.t, .5)
        elif c.name == 'boom': put(wet, thump(36, 1.1), c.t, .75 * v)
        elif c.name == 'crash': put(wet, crash(), c.t, .34 * v)
        elif c.name == 'riser': put(wet, riser(d), c.t, .5 * v)
        elif c.name == 'heart': put(dry, heart(), c.t, .75)
        elif c.name == 'tick': put(wet, tick(c.x['hi']), c.t, .22, .25 if c.x['hi'] else -.25)
        elif c.name == 'snap': put(wet, snap(), c.t, .55, .1)
        elif c.name == 'hammer': put(wet, hammer(), c.t, .6)
        elif c.name == 'hey': put(wet, hey(), c.t, .16)
        elif c.name == 'fall': put(wet, whistle((98, 60), d), c.t, .3); put(wet, whoosh(d + .1, 300, 4000, .85), c.t, .6)
        elif c.name == 'chord':
            for i, m in enumerate(c.x['m']): put(wet, harp(m), c.t + i * .6, .22, -.5 + i / len(c.x['m'])); put(wet, mbox(m), c.t + i * .6, .1); put(wet, tuba(m, .9), c.t, .07)
        elif c.name == 'fill':
            for s, a in ((8, .7), (10, .5), (11, .7), (12, .9), (13, .6), (14, .8), (15, 1)): put(dry, rim() if s % 3 else boom(), c.t + at(0, s) - at(0, 8), .6 * a, (s - 11) / 8)
        elif c.name == 'roll':
            t = c.t; u = 0
            while t < c.t + c.d - 1:
                u = (t - c.t) / c.d; step = 13.5 if u < .36 else 6.75 if u < .72 else 3.375
                put(dry, clap() * .6, t, .12 + .4 * u); put(dry, rim(), t, .1 + .3 * u); t += step
        elif c.name == 'faces':
            for i in range(40):
                if i < 31: put(dry, tick(i % 4 == 0), c.t + i * c.d / 40, .16, -.6 + 1.2 * (i % 8) / 7); put(dry, arp((69, 72, 76, 81)[i % 4] + 12 * (i // 16)), c.t + i * c.d / 40, .13)
    for q in TYPED:
        text = [ch for ch in q['text'].lower() if ch.isalpha()]; s = 0; k = 0
        f = q['t']
        while f < q['t'] + q['d'] - 2:
            v = {'a': 'ae', 'e': 'E', 'i': 'i', 'o': 'o', 'u': 'V'}.get(text[(k * 2) % len(text)], 'I'); m = 45 + q['low'] + int(r.choice([0, 3, 5, 7, 10])); put(dry, babble(m, v), f, .32, -.15); k += 1
            f = at(0, k + .5) - at(0, .5) + q['t']
    crackle = np.zeros((TOTAL, 2)); g = np.random.default_rng(61)
    for a, b in ((0, 4), (13, 16), (55, 58)):
        for _ in range(int((b - a) * 16)): i = int(g.uniform(at(a), at(b)) * SR / FPS); crackle[i:i + 24] += np.exp(-np.arange(24) / 3)[:, None] * g.uniform(.05, 1) ** 3 * g.uniform(.3, 1, 2)
    dry += hp(crackle, 700)[:TOTAL] * .2
    return 'sfx', (dry, wet)


# ---------- mixing ----------
def curve(*pts):
    """Gain over time from (bar, value) points, as one value per sample."""
    return np.interp(np.arange(TOTAL) / SR * FPS / BAR, [p[0] for p in pts], [p[1] for p in pts])[:, None]


def k_weight(x):
    """Loudness filter from the broadcast standard (BS.1770) at 48 kHz."""
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x, axis=0)
    return lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], y, axis=0)


def loud(x, a=0, b=None):
    """Loudness of a stretch of bars, ignoring silence."""
    y = k_weight(x[smp(a * BAR):smp((b or song.BARS) * BAR)]); w = int(.1 * SR); n = len(y) // w
    p = (y[:n * w].reshape(n, w, 2) ** 2).mean(1).sum(1); p = p[p > max(p.max() * 1e-3, 1e-12)]
    return -.691 + 10 * np.log10(p.mean() + 1e-12)


def room(sec, dark, seed, pre=.012):
    n = int(sec * 1.6 * SR); t = np.arange(n) / SR; x = stereo(noise(n, seed), noise(n, seed + 1)) * np.exp(-6.9 * t / sec)[:, None]
    x = lp(x, dark) * .6 + lp(x, dark / 3.5) * .8; x = hp(x, 180); x[:int(.004 * SR)] = 0
    return np.concatenate([np.zeros((int(pre * SR), 2)), x]) / np.sqrt((x ** 2).sum(0).mean())


def wash(x, ir): return np.stack([fftconvolve(x[:, i], ir[:, i])[:len(x)] for i in (0, 1)], 1)


def echo(x, steps=3, fb=.38, n=5):
    d = smp(steps * song.BEAT / 4); y = hp(lp(x, 3200), 350); out = np.zeros_like(x)
    for i in range(1, n + 1):
        k = d * i
        if k < len(x): out[k:] += (y[:-k, ::-1] if i % 2 else y[:-k]) * fb ** (i - 1) * np.array([1.2, .7] if i % 2 else [.7, 1.2])
    return out


# how loud each sound should be (loudness units), and the bars to measure it in
LEVEL = {('boom', False): (-17, 8, 12), ('rim', False): (-23, 8, 12), ('shake', False): (-31, 8, 12), ('comp', False): (-20, 8, 12), ('tuba', False): (-17.5, 8, 12), ('harp', False): (-23, 8, 12),
         ('flute', False): (-23, 8, 12), ('whistle', False): (-25, 8, 12), ('mbox', False): (-18, 8, 12), ('marimba', False): (-20.5, 8, 12), ('triangle', False): (-25, 7, 12),
         ('kick', False): (-16, 44, 47), ('clap', False): (-20, 44, 47), ('ohat', False): (-26, 44, 47), ('ubass', False): (-20, 13, 15),
         ('kick', True): (-14.5, 32, 34), ('clap', True): (-18.5, 32, 34), ('ohat', True): (-24, 32, 34), ('chat', True): (-30, 32, 34), ('growl', True): (-15, 32, 34), ('stab', True): (-19.5, 32, 34),
         ('arp', True): (-24.5, 32, 34), ('flute', True): (-23, 32, 34), ('whistle', True): (-29, 32, 34), ('lead', True): (-15.5, 32, 34), ('pipe', True): (-17, 13, 15), ('vox', True): (-15.5, 32, 34)}


def limit(x, top=.87, look=.004):
    """Stops peaks without clipping: turns down just before each one, counting the peaks between samples too."""
    n = int(look * SR); fine = np.abs(resample_poly(x, 4, 1)).max(1).reshape(-1, 4).max(1); over = np.maximum(1, np.maximum(fine, np.abs(x).max(1)) / top); g = maximum_filter1d(over, 2 * n + 1)
    g = 1 / uniform_filter1d(uniform_filter1d(g, n), n); s = 1 / np.maximum(1, np.exp(lfilter([1 - np.exp(-1 / (.09 * SR))], [1, -np.exp(-1 / (.09 * SR))], np.log(1 / g))))
    return x * np.minimum(g, s)[:, None]


def voices(keep=None):
    """Every instrument on its own. With a folder in `keep`, sounds already played are read from it."""
    jobs = sorted({(n.voice, n.scam) for n in NOTES}, key=lambda j: (j[0] not in ('vox', 'lead', 'pipe', 'growl'), j)) + ['sfx']
    path = lambda j: f'{keep}/{j if isinstance(j, str) else j[0] + ("-vix" if j[1] else "-town")}.npy'
    B = {j: np.load(path(j)).astype(float) for j in jobs if keep and os.path.exists(path(j))}
    todo = [j for j in jobs if j not in B]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for j, x in ex.map(play, todo):
            B[j] = np.array(x)
            if keep: os.makedirs(keep, exist_ok=True); np.save(path(j), B[j].astype(np.float32))
    return B


def mix(keep=None, spy=None):
    B = voices(keep); dry, wet = B.pop('sfx')
    for j, x in B.items():
        want, a, b = LEVEL[j]; x *= 10 ** ((want - loud(x, a, b)) / 20)
    # the kick makes room for itself
    duck = np.ones(TOTAL)
    for n in NOTES:
        if n.voice == 'kick': i = smp(n.t); k = min(int(.24 * SR), TOTAL - i); duck[i:i + k] = np.minimum(duck[i:i + k], 1 - n.v * np.exp(-(np.arange(k) / SR / .085) ** 1.6))
    D = lambda a: (1 - a + a * duck)[:, None]
    dip = dict(growl=.92, stab=.75, arp=.6, comp=.55, harp=.5, tuba=.75, flute=.35, lead=.3, vox=.2, pipe=.2, marimba=.2, mbox=.1, ubass=0)
    for (v, s), x in B.items(): x *= D(dip.get(v, 0))
    # loudness of parts over the story
    A = {('mbox', False): curve((7, 1.5), (7.9, 1.5), (8, 1), (12, 1), (16, .8), (24, .5), (32, .45), (39.4, .45), (40, 1.7), (44, 1.7), (44.05, 1.15), (53.9, 1.15), (54, 1.5)),
         ('marimba', False): curve((6, 1.4), (7, 1.4), (8, 1), (16, .8), (24, .5), (32, .4), (39.4, .4), (40, 1.05), (44, 1.05), (44.05, 1)),
         ('pipe', True): curve((13, 1.25), (16, 1.2), (16.1, 1.05), (24, 1), (28, .9), (31, .9), (32, 1), (54, 1), (55, 1.3), (58, 1.3)),
         ('vox', True): curve((13, 1.05), (15, 1.05), (28, .75), (30.9, .9), (31, 1.25), (31.95, 1.25), (32, 1), (39, 1), (39.2, 1.15)),
         ('tuba', False): curve((23.9, 1), (24, 1.35), (26, 1.2), (28, 1)), ('whistle', False): curve((5, 1.6), (7, 1.6), (8, 1), (24, 1), (25, 2.2), (26, 2.2), (26.1, 1)),
         ('harp', False): curve((6, 1.8), (6.5, 1.8), (7, 1), (56, 1)), ('flute', False): curve((6, 1.7), (7, 1.2), (8, 1), (56, 1)), ('kick', True): curve((16, .9), (32, 1), (56, 1)),
         ('arp', True): curve((18, 1.9), (19, 1.5), (22, 1.2), (24, 1.2), (28, 1.2), (32, 1)), ('stab', True): curve((20, 1.25), (24, 1), (56, 1)), ('flute', True): curve((21, 1.6), (22, 1.3), (32, 1))}
    for j, g in A.items(): B[j] *= g
    if spy is not None: spy.update(B, dry=dry, wet=wet)
    # behind a closed door while two agents object, then the door opens
    door = lambda t: np.interp(t * FPS / BAR, [0, 2.9, 3.9, 4, 23.94, 24.0, 26, 28, 30.8, 31, 99], [650, 750, 2500, 20000, 20000, 330, 420, 1100, 15000, 20000, 20000])
    behind = [j for j in B if j[1] and j[0] not in ('vox',)]
    scam = sum(B[j] for j in behind); f = int(.02 * SR)
    for i, k in ((0, smp(at(4, 1))), (smp(at(23, 12)), smp(at(31, 2)))):
        part = sweep(scam[i:k], lambda t: door(t + i / SR)); w = np.ones(k - i); w[:f] = np.linspace(0, 1, f); w[-f:] = np.linspace(1, 0, f)
        scam[i:k] = scam[i:k] * (1 - w[:, None]) + part * w[:, None] * 1.35
    rest = sum(x for j, x in B.items() if j not in behind)
    # space
    small, hall = room(.45, 7000, 70), room(1.9, 5200, 72, .02)
    get = lambda *v: sum(B[j] for j in B if j[0] in v)
    near = get('clap', 'rim', 'comp', 'stab', 'harp', 'marimba', 'triangle', 'whistle', 'arp') * .5 + get('lead', 'vox', 'pipe') * .35
    far = get('mbox') * curve((0, .35), (39.5, .3), (40, .8), (44, .7), (44.1, .3)) + get('flute', 'whistle', 'triangle', 'harp') * .3 + get('pipe', 'vox') * curve((0, .3), (13, .55), (16, .5), (16.2, .16), (31, .6), (32, .1), (39, .5), (40, .1), (54.9, .1), (55, .55), (58, .55)) + get('lead') * curve((0, .12), (39, .12), (39.1, .5), (40, .1)) + get('ubass') * .1
    fx = wash(near, small) * .3 + wash(far, hall) * .55 + wash(wet, hall) * .3 + wash(dry, small) * .1
    fx += echo(get('pipe', 'lead', 'vox')) * curve((0, .2), (13, .3), (16, .3), (16.2, .12), (31, .3), (32, .13), (39, .3), (40, .1), (54.9, .1), (55, .3), (58, .3))
    # his unfinished note may ring, but not into the click that ends it
    for b in (16, 32): i = smp(at(b)); f = int(.03 * SR); fx[i - f:i] *= np.linspace(1, .15, f)[:, None]; fx[i:i + 4 * f] *= np.linspace(.15, 1, 4 * f)[:, None]
    music = scam + rest + fx
    # tape stop: the town's record slows down and dies
    i, k = smp(at(12)), smp(at(12) + 50); u = np.arange(k - i) / (k - i); pos = i + np.cumsum((1 - u) ** 1.3)
    slow = np.stack([np.interp(pos, np.arange(i, k), music[i:k, c]) for c in (0, 1)], 1); music[i:k] = slow * (1 - u ** 6)[:, None]; j = smp(at(12, 9.5)); music[k:j] = 0
    out = music + dry + wet
    # one bar of near silence before the drop
    # rewind: the drop, backwards and four times too fast
    i, k = smp(at(48)), smp(at(49, 15)); a = smp(at(39)); t = np.arange(k - i) / SR; pos = a - np.cumsum(4 + .5 * np.sin(TAU * 5 * t) + 2 * np.clip(t / t[-1], 0, 1)); pos = np.maximum(pos, smp(at(30)))
    back = np.stack([np.interp(pos, np.arange(TOTAL), out[:, c]) for c in (0, 1)], 1); f = int(.015 * SR); w = np.ones(k - i); w[:f] = np.linspace(0, 1, f); w[-f:] = np.linspace(1, 0, f)
    out[i:k] = out[i:k] * (1 - w[:, None]) + hp(back, 500) * .5 * w[:, None]
    # the end stops in the middle of the note
    i = smp(END); f = int(.004 * SR); out[i - f:i] *= np.linspace(1, 0, f)[:, None]; out[i:] = 0
    # finishing
    out = hp(out, 27); out = out + .12 * hp(out, 6000) - .1 * bp(out, 220, 480, 1)
    out *= curve((0, .62), (3.8, .7), (4, .95), (8, .92), (12, .92), (12.5, .7), (15.9, .62), (16, .8), (18, .84), (22, .92), (23.9, .92), (24, .74), (28, .8), (30.9, .95), (31, .5), (31.99, .5), (32, 1.06),
                 (39, 1.06), (39.4, .75), (40, .4), (43.9, .46), (44, .95), (48, .95), (48.1, .62), (50, .7), (50.9, .85), (51, .98), (54, .95), (55, .6), (57, .55), (58, .55))
    lev = np.sqrt(np.maximum(uniform_filter1d((k_weight(out) ** 2).mean(1), int(.06 * SR)), 0)); comp_ = np.minimum(1, (.16 / np.maximum(lev, 1e-6)) ** .28); out *= uniform_filter1d(comp_, int(.03 * SR))[:, None]
    out *= 10 ** ((-11.6 - loud(out, 32, 39)) / 20); out = np.where(np.abs(out) > .6, np.sign(out) * (.6 + .4 * np.tanh((np.abs(out) - .6) / .4)), out)
    return limit(out)


if __name__ == '__main__':
    out = mix(sys.argv[sys.argv.index('--keep') + 1] if '--keep' in sys.argv else None)
    wavfile.write(sys.argv[1], SR, out.astype(np.float32))
    print('peak', round(20 * np.log10(np.abs(out).max()), 2), 'dB')
