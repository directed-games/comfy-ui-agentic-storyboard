"""Paste only what an edit changed back onto the original frame: the regions where the edited picture differs clearly
(a changed prop and its light), grown a little and feathered. Every other pixel stays the original's.

  python -m filmkit.frames.patchdiff <orig> <edited> <out> [--thr 18] [--grow 21] [--min-area 400] [--mask <mask.png>]
                                     [--box x0,y0,x1,y1]

Why: an image edit (GPT image, Qwen, Ideogram) asked to change one thing makes the whole picture again - the skin
texture shifts, faces drift, a scar or a mark comes out a different length. Approved frames must not drift, so the
edit is only a source of pixels: take the ones that changed where the change was asked for, keep the rest. --box
limits the paste to one region (fractions of the frame), for an edit that also changed things it was not asked to.
Look at the result next to the original. CPU, plain Python.
"""
import argparse

import cv2
import numpy as np


def patch(orig, edit, thr=18.0, grow=21, min_area=400, box=None):
    """(the patched picture, the paste weight 0..1, the kept region as 0/1) from two BGR pictures."""
    o = orig.astype(np.float32)
    e = cv2.resize(edit, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = np.abs(cv2.GaussianBlur(o, (0, 0), 2) - cv2.GaussianBlur(e, (0, 0), 2)).max(2)
    m = (d > thr).astype(np.uint8)
    if box:
        x0, y0, x1, y1 = box
        H, W = m.shape
        inside = np.zeros_like(m)
        inside[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 1
        m *= inside
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == k] = 1
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    w = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), grow / 3)[..., None]
    return (o * (1 - w) + e * w).round().astype(np.uint8), w[..., 0], keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orig")
    ap.add_argument("edit")
    ap.add_argument("out")
    ap.add_argument("--thr", type=float, default=18, help="how much a pixel must change (0-255) to count")
    ap.add_argument("--grow", type=int, default=21, help="pixels the changed regions are grown and feathered by")
    ap.add_argument("--min-area", type=int, default=400, help="smaller changed regions are left out")
    ap.add_argument("--mask", help="also write the paste weight as a grey picture")
    ap.add_argument("--box", help="x0,y0,x1,y1 as fractions of the frame: paste nothing outside it")
    a = ap.parse_args()
    o, e = cv2.imread(a.orig), cv2.imread(a.edit)
    if o is None or e is None:
        raise SystemExit("cannot read the original or the edited picture")
    box = [float(v) for v in a.box.split(",")] if a.box else None
    out, w, keep = patch(o, e, a.thr, a.grow, a.min_area, box)
    cv2.imwrite(a.out, out)
    if a.mask:
        cv2.imwrite(a.mask, (w * 255).astype(np.uint8))
    ys, xs = np.nonzero(keep)
    print(a.out, f"pasted {keep.mean() * 100:.1f}% of the frame",
          f"box x {xs.min()}-{xs.max()} y {ys.min()}-{ys.max()}" if len(xs) else "nothing")


if __name__ == "__main__":
    main()
