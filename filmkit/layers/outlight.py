"""A lit window that has to go dark in a locked-off take -> a copy of the take in which it does.

  python -m filmkit.layers.outlight <take.mp4> <out.mp4> --box x0,y0,x1,y1 --dy <pixels to the dark neighbour> --from F
        [--size 1280x720]

Asked for "the one window where the torches move goes dark, then the others light up", a video model lit the others
but left that window lit. On a locked-off facade the fix is a patch from the picture itself: from frame F on, the
window's box is replaced by the same box one floor up or down (--dy, minus = above), as it looked at frame F while that
neighbour was still dark. The patch is one still piece (the film's grain goes on top later), soft at its edge. One
frame: a light goes out at once. box and dy are in pixels of the --size picture.

Only for a camera that does not move (check the drift first: cv2.phaseCorrelate of a still region, first and last
frame).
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
    ap.add_argument("--box", required=True)
    ap.add_argument("--dy", type=int, required=True)
    ap.add_argument("--from", dest="start", type=int, required=True)
    ap.add_argument("--size", default="1280x720")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    x0, y0, x1, y1 = (int(v) for v in a.box.split(","))
    fr = cvio.read(a.take, cvio.size_arg(a.size), interp=cv2.INTER_LANCZOS4)
    patch = fr[a.start][y0 + a.dy:y1 + a.dy, x0:x1].astype(np.float32)
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    m[6:-6, 6:-6] = 1
    m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
    out = []
    for i, f in enumerate(fr):
        if i >= a.start:
            f = f.copy()
            f[y0:y1, x0:x1] = np.clip(f[y0:y1, x0:x1] * (1 - m) + patch * m, 0, 255).astype(np.uint8)
        out.append(f)
    cvio.write(a.out, out, fps=cfg.fps)
    print(f"{a.out}: {len(fr)} frames, the box goes dark from frame {a.start}")


if __name__ == "__main__":
    main()
