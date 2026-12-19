"""A far crowd of small lights that reads as a photograph: make the lights live, in the edit.

  python -m filmkit.layers.lightsalive <clip.mp4> <out.mp4> --song-in <s> [--amp 0.4] [--sway 3.5] [--seed 7]
        [--cell 7] [--warm 0.3] [--beat S --beat-at S]

When to use it: a wide shot where the people are specks and the crowd IS its lights (thousands of warm lights - phones,
lamps, candles - seen from high up). A video model asked for a camera move AND a moving crowd in one take gives the
move and freezes the crowd (one take does one thing), and a second take "with the crowd alive" came back with a weaker
move and a crowd no livelier. From that far, a real crowd's life is two things, and both are cheap and honest to add:
  - each light flickers on its own and now and then winks out as a head passes in front of it (a gain on the light
    alone, different for every light, about five changes a second);
  - the hands holding the lights move: up on the beat of the song, each a little off it and each by its own amount,
    plus a small wander. Near lights move by a few pixels, far ones by one (--sway is the near figure).
The lights are lifted off the picture first (warm halo plus the white-hot middle inside it; the hole is filled from
the dark crowd round it), dimmed and moved as a layer, and laid back. Steel, sky, cold light, wet floor and the
people's bodies stay exactly as they were. Run it on the DRY clip, before the rain layer (layers/rain).
A first version that only scaled warm pixels and nudged the crowd by 1.3 px changed nothing you could see: the
middles of the lights are white, not warm, so the gain missed them, and a camera move hides a one-pixel sway.

The beat: --beat (seconds a beat) and --beat-at (a song time on a beat) default to beats.json (audio/listen).
Not for a crowd near enough to see bodies: that needs a take of its own for the crowd (layers/persons).
"""
import argparse
import json
import sys

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def field(rng, n, h, w, cell, every):
    """Smooth random field per frame: fresh values every `every` frames on a grid of `cell` px, eased between."""
    gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
    keys = [rng.standard_normal((gh, gw)).astype(np.float32) for _ in range(n // every + 3)]
    out = []
    for i in range(n):
        k, t = divmod(i / every, 1.0)
        k = int(k)
        t = (1 - np.cos(np.pi * t)) / 2
        g = keys[k] * (1 - t) + keys[k + 1] * t
        out.append(cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--amp", type=float, default=0.4)
    ap.add_argument("--sway", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cell", type=int, default=7)
    ap.add_argument("--warm", type=float, default=0.3,
                    help="how warm a pixel must be to count as a light (lower = more pixels)")
    ap.add_argument("--song-in", type=float, default=0.0,
                    help="the shot's start in the song: the lights rise on the beat")
    ap.add_argument("--beat", type=float, help="seconds a beat (default: beats.json)")
    ap.add_argument("--beat-at", type=float, help="a song time on a beat (default: beats.json's first beat)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    beat, beat_at = a.beat, a.beat_at
    if beat is None or beat_at is None:
        f = cfg.beats_file
        bt = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        beat = beat if beat is not None else bt.get("beat_s")
        beat_at = beat_at if beat_at is not None else bt.get("first_beat_s")
        if beat is None or beat_at is None:
            sys.exit("no beats.json: give --beat <seconds a beat> and --beat-at <a song time on a beat>")
    fr = cvio.read(a.clip)
    n = len(fr)
    h, w = fr[0].shape[:2]
    rng = np.random.default_rng(a.seed)
    tw = field(rng, n, h, w, a.cell, 5)          # flicker: every light on its own, about five changes a second
    wave = field(rng, n, h, w, 220, 30)                    # a slow swell across the crowd
    dxn = field(rng, n, h, w, 14, 11)
    dyn = field(rng, n, h, w, 14, 9)                       # each hand wanders a little on its own
    phase = cv2.resize(rng.uniform(-1.0, 1.0, (h // 14 + 2, w // 14 + 2)).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
    reach = cv2.resize(rng.uniform(0.45, 1.0, (h // 14 + 2, w // 14 + 2)).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out, share, top = [], [], None
    for i, f in enumerate(fr):
        x = f.astype(np.float32) / 255.0
        b, g, r = x[:, :, 0], x[:, :, 1], x[:, :, 2]
        warm = np.clip((r - b) * 3.0 - a.warm, 0, 1) * np.clip((r - 0.2) * 4.0, 0, 1)       # the warm halo of a light
        lum = 0.114 * b + 0.587 * g + 0.299 * r
        core = np.clip((lum - 0.5) * 4.0, 0, 1) * (cv2.dilate(warm, ker) > 0.05)            # its white-hot middle
        area = np.clip(cv2.GaussianBlur(warm, (0, 0), 22) * 6.0, 0, 1)                      # where lights are dense
        lit = np.maximum(warm, core) * (area > 0.05)
        if top is None:
            rows = np.where((area > 0.2).mean(1) > 0.05)[0]
            top = int(rows[0]) if len(rows) else h // 2
        hole = cv2.dilate((lit > 0.08).astype(np.uint8) * 255, ker)
        base = cv2.inpaint(f, hole, 2, cv2.INPAINT_TELEA).astype(np.float32) / 255.0        # the crowd, lights out
        lights = np.clip(x - base, 0, 1)                                                    # the lights alone
        wink = np.clip((tw[i] - 0.9) / 0.5, 0, 1)
        wink = wink * wink * (3 - 2 * wink)                                                 # a head passes in front
        gain = (1 + a.amp * 0.45 * np.clip(tw[i], -2, 2)) * (1 - 0.9 * wink) * (1 + 0.12 * wave[i])
        lights *= np.clip(gain, 0.05, 1.6)[:, :, None]
        size = np.clip((yy - top) / max(1.0, h - top), 0, 1) * 0.72 + 0.28                  # near people move more
        t = a.song_in + i / fps
        bt = -np.cos(2 * np.pi * (t - beat_at) / beat + phase)                              # up on the beat, a bit off
        my = yy - a.sway * size * reach * (0.75 * bt + 0.45 * dyn[i])
        mx = xx - a.sway * size * 0.45 * dxn[i]
        lights = cv2.remap(lights, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
        out.append((np.clip(base + lights, 0, 1) * 255 + 0.5).astype(np.uint8))
        share.append(float((lit > 0.2).mean()))
    cvio.write(a.out, out, fps=fps, crf=8)
    print(f"lights alive: {n} frames, light pixels {100 * np.mean(share):.1f}% of the picture, flicker +-{a.amp}, "
          f"sway {a.sway} px -> {a.out}")


if __name__ == "__main__":
    main()
