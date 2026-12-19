"""Is the head the right size? Image and video models like to make a character's head bigger than its reference -
a stylised head (a crest, big hair, a helmet) most of all, and every frame drawn from the reference drifts the same way.

  python -m filmkit.measure.headcheck <sheet.jpg> <picture> [<picture> ...] --ref <reference headshot>
                                      [--top 2.5 --half-width 1.65]          (COMFY_PYTHON: insightface, CPU)

For each picture: finds the face most like the reference (InsightFace ArcFace; in a group picture that is the
character, not the biggest face), scales the picture so the distance from the eyes to the mouth equals the
reference's, and crops the same window round the face as from the reference. The reference itself is the first tile,
so every tile is at one scale and a bigger head shows as a bigger head.

--top and --half-width draw the reference head's outline on every tile, in eye-to-mouth units: the top of the head
above the eye line, and its widest point either side of the point between the eyes. Read them off the reference tile
once by eye (a crested head measured 2.5 and 1.65), then a head that runs past the cyan lines is bigger than the
reference. An approved frame that measured about 8% over still read as right: flag only what is clearly over.
Also prints `like` (ArcFace similarity to the reference; close-ups of the same character sit around 0.6-0.8).
Rows go to <sheet>.json. A picture with no face found gets a tile with "no face".
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from filmkit import config

D = 70                         # eye-midpoint to mouth-midpoint, in tile pixels
BOX = (-3.0, -4.2, 3.0, 2.6)   # crop window in units of D round the eye midpoint: left, top, right, bottom


def face_of(app, img, like=None):
    """(face, eye midpoint, eye-to-mouth distance) of the biggest face, or of the face most like `like`."""
    found = app.get(img)
    if not found:
        return None
    if like is None:
        f = max(found, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    else:
        f = max(found, key=lambda f: float(np.dot(like, f.normed_embedding)))
    k = f.kps
    eye = (k[0] + k[1]) / 2
    mouth = (k[3] + k[4]) / 2
    return f, eye, float(np.linalg.norm(mouth - eye))


def tile(img, eye, d):
    s = D / d
    big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    cx, cy = eye * s
    x0, y0 = int(cx + BOX[0] * D), int(cy + BOX[1] * D)
    w, h = int((BOX[2] - BOX[0]) * D), int((BOX[3] - BOX[1]) * D)
    out = np.zeros((h, w, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(big.shape[1], x0 + w), min(big.shape[0], y0 + h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = big[sy0:sy1, sx0:sx1]
    return out


def mark(t, label, sub, top=None, half=None):
    t = t.copy()
    eye_y = int(-BOX[1] * D)
    mid_x = int(-BOX[0] * D)
    if half:
        for x in (int(mid_x - half * D), int(mid_x + half * D)):
            cv2.line(t, (x, 0), (x, eye_y), (255, 255, 0), 1)
    if top:
        y = int(eye_y - top * D)
        cv2.line(t, (0, y), (t.shape[1], y), (255, 255, 0), 1)
    cv2.rectangle(t, (0, t.shape[0] - 34), (t.shape[1], t.shape[0]), (0, 0, 0), -1)
    cv2.putText(t, label[:30], (4, t.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(t, sub, (4, t.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", help="the contact sheet to write (.jpg); the rows go beside it as .json")
    ap.add_argument("pictures", nargs="+")
    ap.add_argument("--ref", required=True, help="the character's reference headshot (front, neutral, plain backdrop)")
    ap.add_argument("--top", type=float, help="the reference head's top, eye-to-mouth units above the eye line")
    ap.add_argument("--half-width", type=float, help="the reference head's widest point, units either side")
    config.add_args(ap, only={"insightface_home"})
    a = ap.parse_args()
    config.from_args(a)
    from filmkit import faces
    app = faces.load(["detection", "recognition"])
    m = cv2.imread(a.ref)
    if m is None:
        raise SystemExit(f"cannot read {a.ref}")
    ref = face_of(app, m)
    if ref is None:
        raise SystemExit(f"no face found in {a.ref}")
    mf, meye, md = ref
    mt = tile(m, meye, md)
    sub = "reference" + (f"  top {a.top:.2f}D" if a.top else "") + (f"  width {2 * a.half_width:.2f}D"
                                                                     if a.half_width else "")
    tiles = [mark(mt, "REFERENCE", sub, a.top, a.half_width)]
    memb = mf.normed_embedding
    rows_out = []
    for p in a.pictures:
        img = cv2.imread(p)
        r = {"file": p}
        fo = face_of(app, img, memb) if img is not None else None
        if not fo:
            r["face"] = None
            tiles.append(mark(np.zeros_like(mt), Path(p).stem, "no face found"))
        else:
            f, eye, d = fo
            like = float(np.dot(memb, f.normed_embedding))
            r.update(face=True, like=round(like, 3), eye_to_mouth_px=round(d, 1))
            tiles.append(mark(tile(img, eye, d), Path(p).stem, f"like {like:.2f}  e-m {d:.0f}px", a.top, a.half_width))
        rows_out.append(r)
        print(json.dumps(r), flush=True)
    cols_n = min(6, len(tiles))
    h, w = mt.shape[:2]
    nrows = (len(tiles) + cols_n - 1) // cols_n
    sheet = np.full((nrows * h, cols_n * w, 3), 20, np.uint8)
    for i, t in enumerate(tiles):
        sheet[(i // cols_n) * h:(i // cols_n + 1) * h, (i % cols_n) * w:(i % cols_n + 1) * w] = t
    cv2.imwrite(a.sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    Path(a.sheet).with_suffix(".json").write_text(json.dumps(rows_out, indent=1), encoding="utf-8")
    print(a.sheet, sheet.shape)


if __name__ == "__main__":
    main()
