"""The music for "Play the town": two loops for each agent, played by the video's instruments.

python ui-ideas/feed/band.py            writes band.mp3 (needs numpy, scipy and ffmpeg; about a minute)
python ui-ideas/feed/band.py --keep DIR also saves every loop there as a .wav file

One loop is the agent's part in the town's tune, the other its part in Vix's tune. All twenty are two bars long and
fit over each other, so any mix works. The file holds them one after another, each with a little of its own repeat
before and after, so a player can start anywhere near the edge and still loop without a gap.
"""
import argparse, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / 'video' / 'make'))
import song  # noqa: E402
from song import (BAR, BRAMBLE, CLOVER, DIGBY, DOT, FPS, HOOK, MARLOW, PIP, PUSH, QUILL, ROLY, SORREL, STAB, VIX)  # noqa: E402

LOOP = 2 * BAR / FPS  # seconds
PAD = .25             # seconds of the repeat kept on each side
PARTS = [(who, scam) for who in range(10) for scam in (False, True)]
STARTS = [round(k * (LOOP + 2 * PAD) + PAD, 3) for k in range(len(PARTS))]  # where each loop begins in the file
PAN = {QUILL: -.35, MARLOW: .3, CLOVER: -.15, SORREL: .3, VIX: .1, PIP: -.3, DOT: .2}
LIFT = {(PIP, False): 7, (PIP, True): 7, (QUILL, True): 4, (SORREL, True): 5, (MARLOW, True): 2}  # dB louder than in the video, so that every switch is heard
SOFT = {'shake', 'chat', 'ohat', 'vox'}  # sounds that do not move the player's arms


def notes(who, scam, loops, wait=0):
    """The notes one agent plays when its loop is repeated, after waiting for this many loops."""
    keep = song.NOTES[:]; song.NOTES.clear()
    for bar in range(2 * wait, 2 * (wait + loops)):
        half = bar % 2
        if not scam:
            song.town(bar, half, {who})
            if who == VIX:
                for step, v in ((8, .45),) if not half else ((8, .5), (12, .3)): song.note(VIX, 'triangle', bar, step, 8, 96, v)
        elif who == CLOVER:  # never clicked in the video's run, so its song has no part for it: chords as sparkle
            for i, step in enumerate(PUSH): song.note(CLOVER, 'mbox', bar, step, 2, STAB[(('a', 'F'), ('d', 'E'))[half][step >= 8]][(3, 2, 1, 3, 2, 1)[i]] + 24, .8, True)
        elif who == SORREL:  # the same: it plays Vix's melody, and rolls the long last note
            for step, length, m in HOOK[half]:
                for k in range(0, length if length == 8 else 1, 2): song.note(SORREL, 'marimba', bar, step + k, 2, m, .8 - .08 * k, True)
        else:
            song.vix(bar, half, {who}, sing=who == VIX)
    out = sorted(song.NOTES, key=lambda n: n.t); song.NOTES[:] = keep
    return out


def moves():
    """When each part's notes start, and how long they last, in seconds from the start of the loop."""
    return [[[round(n.t / FPS, 3), round(n.d / FPS, 3)] for n in notes(who, scam, 1) if n.voice not in SOFT] for who, scam in PARTS]


def render(part):
    """One loop with its repeat on both sides, as one channel of samples."""
    import numpy as np
    import synth
    who, scam = part; N = notes(who, scam, 4, 1); SR = synth.SR; one = int(round(LOOP * SR))  # the wait is for "free", which starts before the beat
    synth.NOTES = N; synth.TOTAL = one * 5; dry = np.zeros((synth.TOTAL, 2)); near = dry.copy(); far = dry.copy(); tail = dry.copy()
    for voice in sorted({n.voice for n in N}):
        x = synth.play((voice, scam))[1]; y = synth.k_weight(x[3 * one:4 * one]); w = int(.1 * SR); n = len(y) // w
        p = (y[:n * w].reshape(n, w, 2) ** 2).mean(1).sum(1); p = p[p > max(p.max() * 1e-3, 1e-12)]
        want = synth.LEVEL.get((voice, scam)) or synth.LEVEL[voice, False]
        x = x * 10 ** ((want[0] + LIFT.get(part, 0) - (-.691 + 10 * np.log10(p.mean()))) / 20); dry += x
        near += x * (.5 if voice in ('clap', 'rim', 'comp', 'stab', 'harp', 'marimba', 'triangle', 'whistle', 'arp') else .35 if voice in ('pipe', 'vox') else 0)
        far += x * (.3 if voice in ('mbox', 'flute', 'whistle', 'triangle', 'harp') else .22 if voice in ('pipe', 'vox') else 0)
        tail += x * (.18 if voice in ('pipe', 'vox') else 0)
    x = dry + synth.wash(near, synth.room(.45, 7000, 70)) * .3 + synth.wash(far, synth.room(1.9, 5200, 72, .02)) * .55 + synth.echo(tail)
    x = synth.hp(x, 27); x = x + .12 * synth.hp(x, 6000) - .1 * synth.bp(x, 220, 480, 1)
    x = x.mean(1); level = lambda k: np.sqrt((x[k * one:k * one + 14400].reshape(3, -1) ** 2).mean(1)); a, b = level(3), level(2)
    assert np.abs(a - b).max() < .1 * a.max(), f'{song.NAMES[who]}: the last repeat should already be ringing when the loop starts'
    # long notes are not in the same phase each time round, so the end is blended into the run-up to the start
    y = x[3 * one:4 * one].copy(); f = int(.02 * SR); w = .5 - .5 * np.cos(np.linspace(0, np.pi, f)); y[-f:] = y[-f:] * (1 - w) + x[3 * one - f:3 * one] * w
    pad = int(PAD * SR); return np.concatenate([y[-pad:], y, y[:pad]])


def main():
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('--keep'); a = a.parse_args()
    with ProcessPoolExecutor(max_workers=8) as ex: loops = list(ex.map(render, PARTS))
    top = max(np.abs(x).max() for x in loops); loops = [x / top * .8 for x in loops]
    if a.keep:
        from scipy.io import wavfile
        out = pathlib.Path(a.keep); out.mkdir(parents=True, exist_ok=True)
        for (who, scam), x in zip(PARTS, loops): wavfile.write(out / f'{who}-{song.NAMES[who]}-{"vix" if scam else "town"}.wav', 48000, x.astype(np.float32))
    subprocess.run(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-f', 'f32le', '-ar', '48000', '-ac', '1', '-i', '-', '-c:a', 'libmp3lame', '-b:a', '64k', '-map_metadata', '-1', str(HERE / 'band.mp3')],
                   input=np.concatenate(loops).astype(np.float32).tobytes(), check=True, timeout=120)
    print('band.mp3', (HERE / 'band.mp3').stat().st_size // 1024, 'KB,', len(loops), 'loops of', LOOP, 'seconds')


if __name__ == '__main__':
    main()
