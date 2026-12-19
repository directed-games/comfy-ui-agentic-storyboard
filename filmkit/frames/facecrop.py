"""Tighter likeness on small figures in a frame: cut a crop round them, redraw their faces at crop size from the
cast's references, and lay only the heads back.

  python -m filmkit.frames.facecrop cut  <frame.png> <x0,y0,x1,y1> <crop.png> [--long 1024]
  python -m filmkit.frames.facecrop ideo <crop.png> <out.png> "<prompt>" <ref.png> [<ref.png> ...] [--seed 1]
  python -m filmkit.frames.facecrop put  <frame.png> <x0,y0,x1,y1> <edited crop.png> <out.png>
                                         [--heads "x0,y0,x1,y1;..."] [--feather 0.08]

Boxes are fractions: the crop's box of the frame, and --heads boxes of the crop.
- `cut` enlarges the crop so its long side is --long (a multiple of 16 on both sides): a face 60 px wide in the frame
  is redrawn at three or four times that.
- `ideo` runs the local Ideogram 4.6 edit graph: image 1 = the crop, then the references (heads cut from the cast's
  reference sheets work best); snapback keeps what the prompt leaves alone. Any other editor can make the crop: GPT
  image (frames/codex_image.py) redraws faces closer to a reference; ask it for the crop's own shape (a 3:2 crop for a
  3:2 output), or it squeezes the picture.
- `put` lines the edited crop up on the original (ECC, affine) before laying it back, so an edit that slid or rescaled
  the picture a little does not double an edge. With --heads only those (as soft ellipses) go back, after the edit's
  colour is matched to the original crop (LAB mean and spread) and the original's grain is added back where the edit
  smoothed it; an editor redraws the whole crop and its smoother grain shows as a patch otherwise. Without --heads the
  whole crop goes back with its border feathered (as a fraction of its short side).

What the rounds taught: a local photographic model repaints a room well but draws the cast's faces loosely; a whole
frame passed to GPT image with the cast's reference sheets holds faces best (frames/codex_image.py); this tool is for
when the frame is right and only the faces are not.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from filmkit import comfy, config
from filmkit.frames import common


def box_px(img, box):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box.split(","))
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def imread(p):
    im = cv2.imread(str(p))
    if im is None:
        raise SystemExit(f"cannot read {p}")
    return im


def cut(frame, box, out, long=1024):
    a = imread(frame)
    x0, y0, x1, y1 = box_px(a, box)
    c = a[y0:y1, x0:x1]
    s = long / max(c.shape[:2])
    w, h = round(c.shape[1] * s / 16) * 16, round(c.shape[0] * s / 16) * 16
    cv2.imwrite(str(out), cv2.resize(c, (w, h), interpolation=cv2.INTER_LANCZOS4))
    print(f"{out}: {c.shape[1]}x{c.shape[0]} -> {w}x{h}")


def put(frame, box, edited, out, feather=0.08, heads=None):
    a = imread(frame)
    x0, y0, x1, y1 = box_px(a, box)
    W, H = x1 - x0, y1 - y0
    orig = a[y0:y1, x0:x1].copy()
    e = cv2.resize(imread(edited), (W, H), interpolation=cv2.INTER_AREA)
    if heads:
        lo, le = (cv2.cvtColor(v, cv2.COLOR_BGR2LAB).astype(np.float32) for v in (orig, e))
        le = (le - le.mean((0, 1))) / (le.std((0, 1)) + 1e-3) * lo.std((0, 1)) + lo.mean((0, 1))
        e = cv2.cvtColor(np.clip(le, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    M = np.eye(2, 3, dtype=np.float32)
    try:
        cc, M = cv2.findTransformECC(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32),
                                     cv2.cvtColor(e, cv2.COLOR_BGR2GRAY).astype(np.float32), M, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
        e = cv2.warpAffine(e, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        print(f"lined up: match {cc:.2f}, moved {M[0, 2]:+.1f},{M[1, 2]:+.1f} px, scale {M[0, 0]:.3f}")
    except cv2.error:
        print("could not line up: laid as it is")
    f = max(2, int(feather * min(W, H)))
    m = np.zeros((H, W), np.float32)
    if heads:
        for hb in heads.split(";"):
            hx0, hy0, hx1, hy1 = (float(v) for v in hb.split(","))
            cv2.ellipse(m, (int((hx0 + hx1) / 2 * W), int((hy0 + hy1) / 2 * H)),
                        (int((hx1 - hx0) / 2 * W), int((hy1 - hy0) / 2 * H)), 0, 0, 360, 1.0, -1)
        g = orig.astype(np.float32) - cv2.GaussianBlur(orig, (0, 0), 1.2).astype(np.float32)
        ge = e.astype(np.float32) - cv2.GaussianBlur(e, (0, 0), 1.2).astype(np.float32)
        add = float(np.sqrt(max(0.0, g.std() ** 2 - ge.std() ** 2)))
        noise = np.random.default_rng(0).normal(0, add, e.shape[:2])[..., None]
        e = np.clip(e.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        print(f"grain added: {add:.1f}")
    else:
        m[f:H - f, f:W - f] = 1
    m = cv2.GaussianBlur(m, (0, 0), f / 2)[..., None]
    a[y0:y1, x0:x1] = (e * m + orig * (1 - m)).astype(np.uint8)
    cv2.imwrite(str(out), a)
    print(out)


def ideo(crop, out, prompt, refs, seed=1, model="ideogram46"):
    fr, fm, client = common.image_client()
    tpl = fm.graph_template(common.model_entry(fm, model), "edit_graph")
    if tpl is None:
        raise SystemExit(f"image model {model!r} has no edit graph")
    comfy.wait_idle(minutes=600)
    names = [client.upload(Path(p).read_bytes(), Path(p).name) for p in [crop] + list(refs)]
    im = imread(crop)
    g = fr.edit_graph(tpl, prompt, seed, names, "filmkit/facecrop", width=im.shape[1], height=im.shape[0],
                      magic_prompt=False, snapback=True, match_source_size=True)
    data, el = client.run_image(g)
    Path(out).write_bytes(data)
    print(out, f"{el:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut", help="cut and enlarge the crop")
    c.add_argument("frame"); c.add_argument("box"); c.add_argument("crop")
    c.add_argument("--long", type=int, default=1024, help="the crop's long side after enlarging")
    i = sub.add_parser("ideo", help="redraw the crop's faces on the local edit model")
    i.add_argument("crop"); i.add_argument("out"); i.add_argument("prompt"); i.add_argument("refs", nargs="+")
    i.add_argument("--seed", type=int, default=1)
    i.add_argument("--model", default="ideogram46", help="an image model of the storyboard app with an edit graph")
    p = sub.add_parser("put", help="lay the edited crop (or only its heads) back into the frame")
    p.add_argument("frame"); p.add_argument("box"); p.add_argument("edited"); p.add_argument("out")
    p.add_argument("--heads", help='"x0,y0,x1,y1;..." in crop fractions: only these go back')
    p.add_argument("--feather", type=float, default=0.08)
    for s in (c, i, p):
        config.add_args(s, only={"root", "comfy_url"})
    a = ap.parse_args()
    config.from_args(a)
    if a.cmd == "cut":
        cut(a.frame, a.box, a.crop, a.long)
    elif a.cmd == "ideo":
        ideo(a.crop, a.out, a.prompt, a.refs, a.seed, a.model)
    else:
        put(a.frame, a.box, a.edited, a.out, a.feather, a.heads)


if __name__ == "__main__":
    main()
