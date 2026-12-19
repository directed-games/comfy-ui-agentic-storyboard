"""Two takes of one locked-off shot joined along a line: one side of the picture from take A, the other from take B.

For when the director likes the movement of one part of the frame in one take and of another part in another take
("keep this" on the people at the left of the old take, "keep this" on the hands at the right of the new one). Both
takes must come from the same start frame with the camera locked off, so everything outside the moving parts lines up.
The line is a polyline in frame fractions (as the board's pen marks give it), drawn top to bottom where nothing
crosses; A is kept on its left. Optional --extra-b: a box (x0,y0,x1,y1 fractions) where B wins wherever B has a person
the cut-out model finds (a hand reaching over the line), from --bmatte (layers/matte.py of B).

  python -m filmkit.layers.seamjoin <A.mp4> <B.mp4> <out.mp4> --line "x,y x,y ..." [--feather 14] [--frames N]
                                    [--extra-b x0,y0,x1,y1 --bmatte <B matte.mp4>] [--check sheet.jpg]
"""
import argparse
import subprocess

import cv2
import numpy as np

from filmkit import config


def read(p):
    c = cv2.VideoCapture(str(p))
    out = []
    while True:
        ok, f = c.read()
        if not ok:
            return out
        out.append(f)


def keep_a(pts, w, h, feather):
    """A soft mask, 1 left of the polyline (extended to the top and bottom edges), 0 right of it."""
    poly = [(pts[0][0], 0)] + pts + [(pts[-1][0], 1)]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array([(0, 0)] + [(round(x * w), round(y * h)) for x, y in poly] + [(0, h)], np.int32)], 255)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), feather)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="the take kept left of the line")
    ap.add_argument("b", help="the take kept right of the line")
    ap.add_argument("out")
    ap.add_argument("--line", required=True, help='"x,y x,y ...": points in frame fractions, top to bottom')
    ap.add_argument("--feather", type=float, default=14, help="softness of the seam, pixels")
    ap.add_argument("--frames", type=int, help="frames to write (default: the shorter take)")
    ap.add_argument("--extra-b", help="x0,y0,x1,y1 fractions: inside it B's person wins over the line")
    ap.add_argument("--bmatte", help="B's cut-out clip, for --extra-b")
    ap.add_argument("--check", help="a sheet of six frames of the result")
    config.add_args(ap, only={"fps"})
    a = ap.parse_args()
    fps = config.from_args(a).fps
    A, B = read(a.a), read(a.b)
    if not A or not B:
        raise SystemExit("a take has no frames")
    H, W = A[0].shape[:2]
    B = [cv2.resize(f, (W, H)) if f.shape[:2] != (H, W) else f for f in B]
    n = a.frames or min(len(A), len(B))
    pts = [tuple(map(float, p.split(","))) for p in a.line.split()]
    base_keep = keep_a(pts, W, H, a.feather)
    bm = read(a.bmatte) if a.bmatte else None
    box = None
    if a.extra_b and bm:
        x0, y0, x1, y1 = (float(v) for v in a.extra_b.split(","))
        box = np.zeros((H, W), np.float32)
        box[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 1
        box = cv2.GaussianBlur(box, (0, 0), 6)
    res = []
    for k in range(n):
        ka = base_keep
        if box is not None:
            m = cv2.cvtColor(bm[min(k, len(bm) - 1)], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
            m = cv2.resize(m, (W, H))
            grown = cv2.dilate((m > 0.4).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
            ka = ka * (1 - cv2.GaussianBlur(grown, (0, 0), 1.5) * box)
        al = ka[..., None]
        img = A[min(k, len(A) - 1)].astype(np.float32) * al + B[min(k, len(B) - 1)].astype(np.float32) * (1 - al)
        res.append(np.clip(img, 0, 255).astype(np.uint8))
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                          str(a.out)],
                         stdin=subprocess.PIPE)
    for f in res:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    if a.check:
        ks = np.linspace(0, n - 1, 6).astype(int)
        cv2.imwrite(a.check, np.vstack([np.hstack([cv2.resize(res[k], (640, 360)) for k in ks[:3]]),
                                        np.hstack([cv2.resize(res[k], (640, 360)) for k in ks[3:]])]))
    print(f"{a.out}: {n} frames, A left of the line, B right")


if __name__ == "__main__":
    main()
