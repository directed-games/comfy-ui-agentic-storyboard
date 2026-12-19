"""Lift the cold, dark parts of a clip and leave everything warm alone: match a second angle of a surface to the
first when the model made it darker.

  python -m filmkit.edit.coolgrade <clip> <out.mp4> [--gain B,G,R] [--frames N] [--from F] [--size WxH] [--knee 140]

Made for a reverse angle on a steel door that came out three times darker and less teal than the same door in the
shot before it (luma 12 against 37), so the cut read as two different doors. Skin and warm accent light must not move
with it, so the gain is applied only where the picture is cold (blue above red), through a blurred mask, and it fades
out toward the highlights (--knee: the brightness at which nothing is added any more).

Measure both shots first (mean B, G, R of the same surface) and choose the gain from the ratio; do not go all the way
if the second angle is in the person's own shadow. Run this on the take, before rain (layers/rain.py): rain is drawn
on top.
"""
import argparse
import subprocess

import cv2
import numpy as np

from filmkit import config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--gain", default="2.0,1.9,1.6", help="B,G,R gain where the picture is cold and dark")
    ap.add_argument("--frames", type=int, default=0, help="frames to write (default all)")
    ap.add_argument("--from", dest="f0", type=int, default=0, help="first frame of the clip to read")
    ap.add_argument("--size", help="WxH of the written clip (default the clip's own)")
    ap.add_argument("--knee", type=float, default=140, help="brightness at which nothing is added any more")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    gain = np.float32([float(x) for x in a.gain.split(",")])
    cap = cv2.VideoCapture(a.src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.f0)
    w, h = (int(x) for x in a.size.split("x")) if a.size else (int(cap.get(3)), int(cap.get(4)))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                           "-r", str(cfg.fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                           a.dst],
                          stdin=subprocess.PIPE)
    k = 0
    while not a.frames or k < a.frames:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
        y = f.mean(2)
        cold = np.clip((f[..., 0] - f[..., 2]) / (y + 8) * 2 + 0.5, 0, 1)     # 1 where blue is above red, 0 on skin
        cold = cv2.GaussianBlur(cold, (0, 0), 5)
        room = np.clip(1 - cv2.GaussianBlur(y, (0, 0), 3) / a.knee, 0, 1)      # nothing added near the highlights
        m = (cold * room)[..., None]
        ff.stdin.write(np.uint8(np.clip(f * (1 + m * (gain - 1)), 0, 255)).tobytes())
        k += 1
    ff.stdin.close()
    ff.wait()
    print(f"{a.src} -> {a.dst}: {k} frames, cold parts x{gain[0]:.2f},{gain[1]:.2f},{gain[2]:.2f} (B,G,R)")


if __name__ == "__main__":
    main()
