"""Small faces come back from the stack after the one-photograph pass. Run with ComfyUI's Python (COMFY_PYTHON:
insightface); no ComfyUI server needed.

  python -m filmkit.layers.keepfaces <stack.mp4> <one.mp4> <out.mp4> [--inside front.mp4] [--under 120]
                                     [--check sheet.jpg]

The one-photograph pass (unify.py) redraws the whole picture lightly, which is what takes the cut-out look off a stack
of people. A face that is big in the frame comes through it as the same person. A small one is redrawn from too few
pixels: in a wide shot of five people one lost the shimmer of a stylised hair crest and got red lips, another lost
their freckles, while the stack underneath had them right. So every face narrower than --under (pixels, at 1280 wide)
is laid back from the stack inside a soft oval that covers the head, and the rest of the picture stays redrawn.

--inside: the cut-outs of the people laid over the base (white = a person in front). The oval stops a few pixels
short of every cut-out edge, on both sides, so the edge of a head against the room is still the redrawn one (that
edge is where a stack shows). A face in the base layer has no cut-out edge and comes back whole.

Faces are found with InsightFace on the processor (never the video card) in every frame of the stack; the ovals are
averaged over five frames so a face that is missed for a frame does not flicker.
"""
import argparse

import cv2
import numpy as np

from filmkit import config, faces
from filmkit.layers.common import frames as read, write


def oval(shape, box):
    """A soft oval over the whole head: the face box reaches from brow to chin, hair (or a crest) stands well above."""
    h, w = shape
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    top, bot = y0 - 0.95 * bh, y1 + 0.12 * bh
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (int(round((x0 + x1) / 2)), int(round((top + bot) / 2))),
                (int(round(0.95 * bw)), int(round((bot - top) / 2))), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), max(2.0, 0.12 * bw))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stack")
    ap.add_argument("one")
    ap.add_argument("out")
    ap.add_argument("--inside")
    ap.add_argument("--under", type=float, default=120.0)
    ap.add_argument("--check")
    config.add_args(ap, only={"insightface_home"})
    a = ap.parse_args()
    config.from_args(a)
    S, O = read(a.stack), read(a.one)
    n = min(len(S), len(O))
    h, w = O[0].shape[:2]
    S = [cv2.resize(f, (w, h)) if f.shape[:2] != (h, w) else f for f in S[:n]]
    app = faces.load(["detection"], det_size=(1280, 1280))      # small faces: look at the frame at its full size
    lim = a.under * w / 1280.0
    M, found, widths = [], 0, []
    for f in S:
        m = np.zeros((h, w), np.float32)
        for face in app.get(f):
            x0, y0, x1, y1 = face.bbox
            if face.det_score < 0.5 or x1 - x0 >= lim:
                continue
            m = np.maximum(m, oval((h, w), (x0, y0, x1, y1)))
            found += 1
            widths.append(float(x1 - x0))
        M.append(m)
    if not found:
        write(a.out, O[:n])
        print(f"no face under {a.under:.0f} px: the redrawn picture is used as it is")
        return
    M = [np.mean(M[max(0, i - 2):i + 3], axis=0) for i in range(n)]
    if a.inside:                                             # not across a cut-out's edge: that band stays redrawn
        k = np.ones((9, 9), np.uint8)
        inside = []
        for g in read(a.inside, grey=True):
            g = cv2.resize(g, (w, h))
            band = (cv2.dilate(g, k).astype(np.float32) - cv2.erode(g, k).astype(np.float32)) / 255.0
            inside.append(1 - np.clip(cv2.GaussianBlur(band, (0, 0), 2.5) * 1.5, 0, 1))
        M = [m * inside[min(i, len(inside) - 1)] for i, m in enumerate(M)]
    out = [np.uint8(np.clip(O[i].astype(np.float32) * (1 - M[i][..., None]) + S[i].astype(np.float32) * M[i][..., None],
                            0, 255)) for i in range(n)]
    write(a.out, out)
    if a.check:
        i = n - 1
        cv2.imwrite(a.check, np.hstack([S[i], O[i], out[i], cv2.cvtColor(np.uint8(M[i] * 255), cv2.COLOR_GRAY2BGR)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{found / n:.1f} small faces a frame kept from the stack ({min(widths):.0f}-{max(widths):.0f} px wide, "
          f"limit {a.under:.0f}); they cover {float(np.mean([m.mean() for m in M])):.1%} of the picture")


if __name__ == "__main__":
    main()
