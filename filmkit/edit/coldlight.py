"""Turn the warm light in a clip cold, and leave red alone.

When a film keeps one colour for one thing in its story (say, warm amber for whatever is spreading, cold white and
crimson for the side that holds power), every other warm light in the picture spends that colour before its time.
An image model asked for a night street gives it sodium lamps and tungsten windows, which reads as the reserved
colour before the story has brought it in. This takes orange and yellow (lamps, lit windows, their reflections on wet
ground, skin under them) to a cold white of the same brightness; red (tail lights, beacons) and everything already
neutral or blue is untouched.

  python -m filmkit.edit.coldlight <in.mp4> <out.mp4> [--amount 0.85] [--hues 12,20,62,80] [--sheet out.jpg]

--hues: the hue band (degrees) that is turned: fully from the 2nd to the 3rd value, fading in from the 1st and out
by the 4th (the default takes orange to yellow and spares red below 12 and green above 80).
Writes the same size, frame count and frame rate (audio is not carried: these are picture clips for cut/post). The
source may be the destination: it is replaced only once the new clip is written.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import config


def cold(f, amount, hues=(12, 20, 62, 80)):
    h0, h1, h2, h3 = hues
    x = f.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)                 # H 0-360, S 0-1, V 0-1
    h, s = hsv[..., 0], hsv[..., 1]
    w = (np.clip((h - h0) / max(h1 - h0, 1e-3), 0, 1) * np.clip((h3 - h) / max(h3 - h2, 1e-3), 0, 1)
         * np.clip(s / 0.18, 0, 1) * amount)
    lum = (0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2])[..., None]
    white = lum * np.array([1.07, 1.0, 0.93], np.float32)    # cold white of the same brightness (B, G, R)
    out = x * (1 - w[..., None]) + white * w[..., None]
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--amount", type=float, default=0.85)
    ap.add_argument("--hues", default="12,20,62,80", help="hue band in degrees: fade in, full, full, fade out")
    ap.add_argument("--sheet", help="before (top) and after (bottom) every 10th frame, six of them")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    hues = tuple(float(v) for v in a.hues.split(","))
    cap = cv2.VideoCapture(a.src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    W, H = int(cap.get(3)), int(cap.get(4))
    dst = Path(a.dst)
    tmp = dst.with_suffix(".cold.tmp.mp4")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "12", "-preset", "slow",
                           "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    n, keep = 0, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cold(f, a.amount, hues)
        ff.stdin.write(g.tobytes())
        if n % 10 == 0:
            keep.append(np.vstack([cv2.resize(f, (480, 270)), cv2.resize(g, (480, 270))]))
        n += 1
    cap.release()                      # the source may be the destination: let go of it before replacing it
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    tmp.replace(dst)
    if a.sheet and keep:
        cv2.imwrite(a.sheet, np.hstack(keep[:6]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{dst}: {n} frames, warm light turned cold (amount {a.amount})")


if __name__ == "__main__":
    main()
