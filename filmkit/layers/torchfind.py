"""A torch finds a face on the beat, made in the edit, when the take that did it itself burnt the skin to white.

  python -m filmkit.layers.torchfind <take.mp4> --start <seconds into the take> --hit <frame of the shot>
        (--shot ID | --out FILE) [--frames N] [--gain 1.9] [--before 0.8] [--size 1920x1080]

Asked for "a blinding torch beam hits his face", a video model bleaches the face to a flat white shape in half a second
(12-15% of the picture at pure white) - next to shots that keep the skin. So the take is one where the person is
already lit and holds detail (ask for "bright, the skin keeps its lines, its creases and its colour, never burnt out to
white": the take then makes no arrival at all), and the arrival is made here: an exposure step over two frames at
--hit (one frame over, then it settles: the beam lands), with a film shoulder so nothing reaches pure white, a little
bloom off the brightest skin, and the frames before the hit held slightly down (--before). Put --hit on a beat.

With --shot the shot's frame count is the count of cut/shots/<ID>.mp4 (the edit's own trim), else the board's; the
clip goes to cut/post/<ID>.mp4 and a picked shot is refused.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio


def shoulder(x, knee=170.0, top=246.0):
    """Straight below the knee, then bends over so the brightest skin stops short of white and keeps its creases."""
    y = x.copy()
    m = x > knee
    y[m] = knee + (top - knee) * (1 - np.exp(-(x[m] - knee) / (top - knee)))
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--hit", type=int, required=True)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--gain", type=float, default=1.9)
    ap.add_argument("--before", type=float, default=0.8)
    ap.add_argument("--size", default="1920x1080")
    cvio.add_target_args(ap)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    out, want, _ = cvio.target(a)
    n = a.frames
    if not n and a.shot:
        trim = cfg.cut / "shots" / f"{a.shot}.mp4"
        n = len(cvio.read(trim)) if trim.is_file() else want
    if not n:
        raise SystemExit("--frames is needed")
    size = cvio.size_arg(a.size)
    i0 = int(round(a.start * fps))
    F = cvio.read(a.take, size, interp=cv2.INTER_LANCZOS4)[i0:i0 + n]    # read through, not seeked: frame-exact
    if len(F) != n:
        raise SystemExit(f"the take has {len(F)} frames from {a.start} s, the shot needs {n}")
    frames = []
    for i, f in enumerate(F):
        k = 0.0 if i < a.hit else (0.6 if i == a.hit else 1.0)          # two frames to arrive, like a beam swinging on
        k *= 1.0 + (0.12 if i == a.hit + 1 else 0.0)                    # one frame over, then it settles: it lands
        g = a.before + (a.gain - a.before) * min(k, 1.12)
        x = f.astype(np.float32) * g
        if k > 0:
            lum = x.max(axis=2)
            hot = np.clip((lum - 150) / 80, 0, 1)[..., None]
            bloom = cv2.GaussianBlur(x * hot, (0, 0), 22)
            x = x + 0.22 * bloom * min(k, 1.0)
        frames.append(np.clip(shoulder(x), 0, 255).astype(np.uint8))
    cvio.write(out, frames, fps=fps, crf=14)
    if a.shot and not a.out:
        cvio.mark(Path(out), "torchfind")
    print("->", out, n, "frames; the torch lands at frame", a.hit)


if __name__ == "__main__":
    main()
