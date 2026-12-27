"""Makes the video: python video/make/make.py [--4k] [--sound song.wav] [--out FILE]
and its small files: python video/make/make.py --extras (thumbnail and captions, a few seconds)

Needs Python with numpy, scipy and Pillow, and ffmpeg. About two minutes on a laptop. --4k draws the same pixels twice as big,
which makes YouTube keep more detail. --sound reuses a song that synth.py already wrote.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TAIL, CHUNK = 30, 48  # black frames after the last cut; frames per job


def draw(start):
    """A run of frames as raw pixels."""
    import numpy as np
    from scenes import frame
    from song import END
    black = np.zeros((270, 480, 3), np.uint8)
    return b''.join((frame(f).rgb() if f < END else black).tobytes() for f in range(start, min(start + CHUNK, END + TAIL)))


def extras():
    from PIL import Image
    from captions import srt
    from scenes import thumbnail
    Image.fromarray(thumbnail().rgb().repeat(4, 0).repeat(4, 1)).save(os.path.join(HERE, '..', 'trenches-thumbnail.png'), optimize=True)
    with open(os.path.join(HERE, '..', 'trenches-video.srt'), 'w', encoding='utf8', newline='\n') as fh: fh.write(srt())


def main():
    from song import END
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('--4k', dest='big', action='store_true'); a.add_argument('--sound'); a.add_argument('--out'); a.add_argument('--extras', action='store_true')
    a = a.parse_args()
    if a.extras: return extras()
    out = a.out or os.path.join(HERE, '..', 'trenches-video-4k.mp4' if a.big else 'trenches-video.mp4'); w, h = (3840, 2160) if a.big else (1920, 1080)
    with tempfile.TemporaryDirectory() as tmp:
        sound = a.sound or os.path.join(tmp, 'song.wav')
        if not a.sound: subprocess.run([sys.executable, os.path.join(HERE, 'synth.py'), sound], check=True)
        cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '480x270', '-r', '60', '-i', '-', '-i', sound,
               '-vf', f'scale={w}:{h}:flags=neighbor:out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', 'veryfast' if a.big else 'medium', '-crf', '15', '-bf', '2', '-g', '60',
               '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', '-shortest', out]
        enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        with ProcessPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 6)) as ex:
            for part in ex.map(draw, range(0, END + TAIL, CHUNK)): enc.stdin.write(part)
        enc.stdin.close()
        if enc.wait(): sys.exit('ffmpeg failed')
    print(os.path.normpath(out), round(os.path.getsize(out) / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()
