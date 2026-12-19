"""Where the fists are at the top: the frames of a take on which a crowd's punches land.

  python -m filmkit.timing.punches <take.mp4> [--zone x0,y0,x1,y1]   (fractions of the frame; default the whole frame)

A chanting crowd in a take pumps at its own rhythm; the edit has to put each punch on a shouted syllable
(timing/actioncut.py re-times the parts between them). This prints the frames where the upward movement stops (the
top of a punch) and where the downward movement stops (the bottom), from the mean vertical optical flow in the zone,
summed to a height curve. Look at the frames it names before cutting on them. CPU, plain Python.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def heights(path, zone=(0, 0, 1, 1)):
    """The crowd's height curve, one value per frame pair (up is positive, slow drift removed)."""
    z = zone
    cap = cv2.VideoCapture(str(path))
    prev = None
    vy = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY)
        g = g[int(z[1] * 180):int(z[3] * 180), int(z[0] * 320):int(z[2] * 320)]
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.abs(fl[..., 1])
            w = mag > np.percentile(mag, 70)                 # the parts that move: the arms
            vy.append(float(fl[..., 1][w].mean()))
        prev = g
    cap.release()
    h = -np.cumsum(vy)                                     # height: up is positive
    return h - np.convolve(h, np.ones(25) / 25, "same")    # without the slow drift


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--zone", default="0,0,1,1", help="x0,y0,x1,y1 as fractions of the frame")
    a = ap.parse_args()
    h = heights(a.take, [float(v) for v in a.zone.split(",")])
    tops = [i + 1 for i in range(1, len(h) - 1) if h[i] > h[i - 1] and h[i] >= h[i + 1] and h[i] > 0.15 * h.max()]
    bots = [i + 1 for i in range(1, len(h) - 1) if h[i] < h[i - 1] and h[i] <= h[i + 1] and h[i] < 0.15 * h.min()]
    print(Path(a.take).name, "|", len(h) + 1, "frames")
    print("  fists at the top on frames:", tops, "| gaps", [b - c for c, b in zip(tops, tops[1:])])
    print("  at the bottom on frames:   ", bots)
    print("  height curve (0-9):", "".join(str(int(np.clip((v - h.min()) / (h.max() - h.min() + 1e-6) * 9.99, 0, 9)))
                                           for v in h))


if __name__ == "__main__":
    main()
