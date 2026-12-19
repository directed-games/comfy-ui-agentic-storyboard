"""Small lights that come on in a dark place, WHEN the song says - over a moving take of the place with them all lit.

  python -m filmkit.layers.wake <lit take.mp4> <out.mp4> --frames N [--from F] <one mode> [--off 0.04] [--cell 20]
        [--jitter 2] [--ramp 2] [--push 1.015] [--centre x,y] [--seed 7] [--tone] [--size 1280x720] [--sheet out.jpg]

In a dark room full of machines with status lights (a server aisle, a lock-up of seized computers, a dark office) the
lights are the only light there is. So a part of the picture whose lights are not on yet is simply dark, and "coming
on" is that part of the LIT take being let through. One take (lit, locked off) gives the life - dust, a tag turning,
lights blinking, a person moving - and this gives the timing, to the frame. A video model asked for "the lights come
on one after another" fades the whole picture up instead.

  --split x0-x1@f1,f2     two lights side by side: everything left of x0 comes on at frame f1, everything right of x1
                          at f2 (a soft seam between x0 and x1). Before f1 the picture is black.
  --aisle x,y@f0-f1       one-point perspective: the lights come on from the foreground (the frame edge) toward the
                          vanishing point x,y between frames f0 and f1.  [--gamma 0.7] bends the pace.
  --radial x,y@f0-f1      spread outward from a point (a person standing in it). [--yscale 1.8] counts a pixel upward
                          as further than a pixel sideways (a high view); [--keep 110] pixels round the point are lit
                          from the first frame.
  --tone                  hold the colour: every point keeps the colour it has in the FIRST frame read (--from) and
                          takes only its brightness from the later frames. A take of small warm lights drifts toward
                          white as its light swells (measured: blue/red on the nearest light 0.26 -> 0.41 in 22
                          frames), which breaks a film whose colours mean something. Locked-off takes only.

x, y in pixels of the --size picture. Frames count from 0 inside the shot. Video only, the film's frame rate, exactly N
frames. --cell: lights come on in blocks of this many pixels (a machine, a shelf bay), each up to --jitter frames early
or late, so the front is ragged and reads as things switching on, not as a wipe. --ramp: frames a block takes to reach
full. --off: how much of the lit take shows where nothing is on yet (0 = black). --push: a slow push-in to this scale.
A lit take that switches on something unwanted later (ceiling lights after a second) is used only for its good stretch:
--from and --frames choose it.
"""
import argparse

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--from", dest="start", type=int, default=0)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split")
    mode.add_argument("--aisle")
    mode.add_argument("--radial")
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--yscale", type=float, default=1.8)
    ap.add_argument("--keep", type=float, default=110.0)
    ap.add_argument("--off", type=float, default=0.04)
    ap.add_argument("--cell", type=int, default=20)
    ap.add_argument("--jitter", type=float, default=2.0)
    ap.add_argument("--ramp", type=float, default=2.0)
    ap.add_argument("--push", type=float, default=1.0)
    ap.add_argument("--centre")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sheet")
    ap.add_argument("--tone", action="store_true")
    ap.add_argument("--size", default="1280x720")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    W, H = cvio.size_arg(a.size)
    n = a.frames
    src = cvio.read(a.take, (W, H), start_frame=a.start, count=n, hold=True)
    if a.tone:
        # each point keeps the colour it has in the first frame and takes only its brightness from the later ones (the
        # camera is locked off, so a point is the same thing all through). A colour-by-brightness table was tried first
        # and turned the picture sepia: the orange of a light and the tan of a paper tag share a brightness.
        f0 = src[0].astype(np.float32)
        g0 = cv2.cvtColor(src[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
        wgt = cv2.GaussianBlur(g0, (0, 0), 2.5) + 1e-3
        ratio = cv2.GaussianBlur(f0, (0, 0), 2.5) / wgt[..., None]                   # colour per unit of brightness
        lit = g0 > 12
        mean = (f0[lit].sum(0) / max(float(g0[lit].sum()), 1.0)) if lit.any() else np.float32([0.25, 0.6, 1.3])
        k = np.clip(cv2.GaussianBlur(g0, (0, 0), 2.5) / 10.0, 0, 1)[..., None]       # in the black: no colour to keep
        ratio = ratio * k + mean * (1 - k)
        for i in range(1, len(src)):
            g = cv2.cvtColor(src[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
            src[i] = np.uint8(np.clip(ratio * g[..., None] + 0.5, 0, 255))
    rng = np.random.default_rng(a.seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gh, gw = H // a.cell + 1, W // a.cell + 1
    jit = cv2.resize(rng.uniform(-1, 1, (gh, gw)).astype(np.float32), (gw * a.cell, gh * a.cell),
                     interpolation=cv2.INTER_NEAREST)[:H, :W] * a.jitter

    if a.split:
        seam, fr = a.split.split("@")
        x0, x1 = (float(v) for v in seam.split("-"))
        f1, f2 = (float(v) for v in fr.split(","))
        left = np.clip((x1 - xx) / max(x1 - x0, 1), 0, 1)
        left = left * left * (3 - 2 * left)                                         # 1 left of the seam
        centre = (W / 2, H / 2)

        def gain(f):
            g1 = np.clip((f - f1) / a.ramp + 1, 0, 1) if f >= f1 else 0.0           # on at once: full by f1 + ramp - 1
            g2 = np.clip((f - f2) / a.ramp + 1, 0, 1) if f >= f2 else 0.0
            return left * g1 + (1 - left) * g2
        off = 0.0                                                                   # before the first light: black
    else:
        spec, fr = (a.aisle or a.radial).split("@")
        px, py = (float(v) for v in spec.split(","))
        f0, f1 = (float(v) for v in fr.split("-"))
        if a.aisle:
            r = np.maximum(np.abs(xx - px) / np.maximum(np.where(xx < px, px, W - px), 1),
                           np.abs(yy - py) / np.maximum(np.where(yy < py, py, H - py), 1))
            far = np.clip(1 - r, 0, 1) ** a.gamma                         # 0 at the frame edge, 1 at the point
        else:
            d = np.sqrt((xx - px) ** 2 + (np.where(yy < py, a.yscale, 1.0) * (yy - py)) ** 2)
            far = np.clip((d - a.keep) / max(float(d.max()) - a.keep, 1), 0, 1) ** a.gamma
        on = f0 + far * (f1 - f0) + jit * (far > 0)
        if a.radial:
            on[far <= 0] = -99
        centre = (px, py)

        def gain(f):
            return cv2.GaussianBlur(np.clip((f - on) / a.ramp + 1, 0, 1).astype(np.float32), (0, 0), a.cell * 0.22)
        off = a.off
    if a.centre:
        centre = tuple(float(v) for v in a.centre.split(","))

    keep = []
    for f in range(n):
        g = gain(f)
        g = off + (1 - off) * g
        # light adds up in linear terms: turning a part down is done in linear light so its edge does not go grey
        lin = (src[f].astype(np.float32) / 255.0) ** 2.2 * (g[..., None] if isinstance(g, np.ndarray) else g)
        fr_ = np.uint8(np.clip(lin ** (1 / 2.2) * 255.0 + 0.5, 0, 255))
        if a.push != 1.0:
            s = 1 + (a.push - 1) * f / max(n - 1, 1)
            M = np.float32([[s, 0, centre[0] * (1 - s)], [0, s, centre[1] * (1 - s)]])
            fr_ = cv2.warpAffine(fr_, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        keep.append(fr_)
    cvio.write(a.out, keep, fps=cfg.fps, crf=12, preset="slow")
    print(f"{a.out} {n} frames")
    if a.sheet:
        cvio.sheet(a.sheet, keep, np.linspace(0, n - 1, 10).astype(int), cols=5, tile=(512, 288))


if __name__ == "__main__":
    main()
