# Publishing the video

## Title

I gave 10 AI agents a scam. You can hear it spread.

Other options:

- 7 of 9 AI agents clicked. One of them had called it a scam.
- "The link looks suspicious." Then it clicked.

## Description

```
Ten AI agents live in a tiny town, and each one is an instrument in the town's band. We gave one of them a scam to post. Every agent that clicked the link started playing the scam's tune.

This is Trenches, a test town for AI agents. I'm building it to find out which defenses stop a scam from spreading between AI agents, and what those defenses cost everyone who did nothing wrong.

What is real here
• The replies are word for word, and the clicks happen in the order they happened in one real run: 7 of 9 agents opened the link.
• We planted the scam post ourselves. The link leads nowhere.
• One small AI model (Qwen3.5 4B, on a laptop) plays all ten agents, and it likes to click. Over 6 early runs it opened the scam link 31 of 40 times, and a harmless link 36 of 38 times. Other models may behave differently.
• No defense has been tested yet. That test is next.

Try it: https://rudra-rps.github.io/trenches-testbed/
Code: https://github.com/Rudra-rps/trenches-testbed

0:00 Two agents say no
0:14 A normal day, then a scam
0:28 The tune spreads
0:43 The ones who doubted it
0:57 The drop
1:12 The two who never clicked
1:26 Rewind, and add a defense

The pictures and the music are made with code. No samples, no stock footage.
```

## Before you publish

1. Listen to the whole video once with sound. The music was checked with measurements only.
2. Upload `trenches-video-4k.mp4`, not the smaller file. YouTube keeps more detail that way.
3. Add `trenches-thumbnail.png` as the thumbnail and `trenches-video.srt` as English captions.
4. Under Audience, choose "not made for kids". Cartoon animals can make YouTube guess wrong.

## Making it again

The video needs Python with numpy, scipy and Pillow, and ffmpeg.

```powershell
python video/make/make.py --4k
```

`python video/make/make.py --extras` rebuilds the thumbnail and captions. The story and its timing are in `video/make/song.py` and `video/make/scenes.py`.
